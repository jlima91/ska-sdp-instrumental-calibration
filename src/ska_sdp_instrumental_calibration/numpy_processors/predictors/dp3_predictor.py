import logging
import os
import tempfile

import numpy as np
from astropy.coordinates import SkyCoord
from ska_sdp_datamodels.configuration import Configuration

from inst_cli_tools.ska_lsm_to_sourcedb import (
    SOURCEDB_FORMAT,
    component_to_sourcedb_row,
)

from ...data_managers.beams import BeamsFactory
from ...data_managers.sky_model import LocalSkyModel
from ..solvers.dp3_solvers import DP3ObservationInfo, _create_dp_info
from ..solvers.dp3_threading import (
    default_dp3_n_threads,
    get_dp3_lock,
    require_dp3,
    set_dp3_n_threads,
)
from .predictor import Predictor

logger = logging.getLogger(__name__)

__all__ = ["Dp3Predictor"]


class Dp3Predictor(Predictor):
    """
    Predictor using an in-memory DP3 ``predict`` step.

    The local sky model is written to a temporary sourcedb file, and the
    visibilities are streamed one timeslot at a time through the DP3
    ``predict`` step. The predicted visibilities are collected by a python
    DP3 step following it.

    Unlike :py:class:`PythonPredictor`, DP3 evaluates the beam at the time
    of every timeslot, instead of once per solution interval. The horizon
    filtering of the sky model is still done once per solution interval,
    by :py:meth:`GlobalSkyModel.get_local_sky_model`.

    If a beams factory is given, DP3 loads the EveryBeam telescope from
    the measurement set of its telescope, with the element response model
    of the telescope.

    Requires the optional ``dp3`` package.

    Parameters
    ----------
    configuration
        Antenna configuration of the visibilities.
    integration_time
        Time interval between two timeslots in seconds.
    n_threads
        Number of threads for DP3's internal thread pool. If None, it is
        chosen by :py:func:`default_dp3_n_threads`.
    **_ : dict
        Additional keyword arguments (ignored).

    Raises
    ------
    ImportError
        If the optional ``dp3`` package is not available.
    """

    _PREDICTOR_NAME_ = "dp3"

    def __init__(
        self,
        configuration: Configuration,
        integration_time: float,
        n_threads: int | None = None,
        **_,
    ):
        require_dp3("dp3 predictor")
        super().__init__()
        # Keep only the small numpy arrays, as the predictor is embedded
        # in every dask task
        self.antenna_names = list(np.asarray(configuration.names.data))
        self.antenna_positions = np.asarray(configuration.xyz.data)
        self.antenna_diameters = np.asarray(configuration.diameter.data)
        self.integration_time = float(integration_time)
        self.n_threads = n_threads

    def predict(
        self,
        uvw: np.ndarray,
        time: np.ndarray,
        frequency: np.ndarray,
        channel_bandwidth: np.ndarray,
        local_sky_model: LocalSkyModel,
        beams_factory: BeamsFactory | None,
        station_rm: np.ndarray | None,
        polarisation: np.ndarray,
        antenna1: np.ndarray,
        antenna2: np.ndarray,
        phasecentre: SkyCoord,
        output_dtype: type = np.complex64,
    ) -> np.ndarray:
        """
        Predict model visibilities with an in-memory DP3 ``predict`` step.

        See :py:meth:`Predictor.predict` for the parameters.

        Raises
        ------
        NotImplementedError
            If ``station_rm`` is given, or the visibilities do not have 4
            polarisations.
        """
        if station_rm is not None:
            raise NotImplementedError(
                "dp3 predictor: station_rm (Faraday rotation) is not supported"
            )
        if polarisation.size != 4:
            raise NotImplementedError(
                "dp3 predictor: only 4 polarisations are supported"
            )

        # predict_vis passes these as DataArrays. pybind11 converts those
        # element by element, which is slow, so convert them to numpy.
        antenna1 = np.asarray(antenna1)
        antenna2 = np.asarray(antenna2)

        n_time, n_baseline, _ = uvw.shape
        n_freq = frequency.size
        output_shape = (n_time, n_baseline, n_freq, polarisation.size)

        # DP3 can not predict an empty sky model
        if len(local_sky_model.components) == 0:
            return np.zeros(output_shape, dtype=output_dtype)

        import dp3
        from dp3.parameterset import (  # noqa: E501
            ParameterSet,
        )

        observation = DP3ObservationInfo(
            antenna_names=self.antenna_names,
            antenna_positions=self.antenna_positions,
            antenna_diameters=self.antenna_diameters,
            frequency=frequency,
            channel_bandwidth=channel_bandwidth,
            time=time,
            integration_time=self.integration_time,
            uvw=uvw,
            phasecentre=(phasecentre.ra.rad, phasecentre.dec.rad),
        )
        dpinfo = _create_dp_info(
            antenna1,
            antenna2,
            len(self.antenna_names),
            n_time,
            n_freq,
            observation,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            sourcedb_path = os.path.join(tmpdir, "local_sky_model.skymodel")
            _write_sourcedb(local_sky_model, sourcedb_path)

            parset = ParameterSet()
            parset.add("predict.sourcedb", sourcedb_path)
            if beams_factory is not None:
                # DP3 loads the everybeam telescope from the MS in DPInfo
                telescope = beams_factory.telescope
                dpinfo.ms_name = str(telescope.ms_path)
                parset.add("predict.usebeammodel", "true")
                parset.add(
                    "predict.elementmodel",
                    telescope.element_response_model_name,
                )

            # Serialise all DP3 calls within this process, see get_dp3_lock
            with get_dp3_lock():
                # DP3's thread pool is process-wide, so check it on every call
                set_dp3_n_threads(
                    default_dp3_n_threads()
                    if self.n_threads is None
                    else self.n_threads
                )
                step = dp3.make_step(
                    "predict", parset, "predict.", dp3.MsType.regular
                )
                collector = _make_collector_step()
                step.set_next_step(collector)
                step.set_info(dpinfo)

                data_shape = (n_baseline, n_freq, polarisation.size)
                for time_idx in range(n_time):
                    dpbuffer = dp3.DPBuffer()
                    dpbuffer.set_time(time[time_idx])
                    # DP3 uses the opposite uvw sign convention
                    dpbuffer.set_uvw(-uvw[time_idx])
                    dpbuffer.set_data(np.zeros(data_shape, np.complex64))
                    dpbuffer.set_weights(np.ones(data_shape, np.float32))
                    dpbuffer.set_flags(np.zeros(data_shape, bool))
                    step.process(dpbuffer)
                step.finish()

        return np.stack(collector.data).astype(output_dtype, copy=False)


def _write_sourcedb(local_sky_model: LocalSkyModel, path: str) -> None:
    """
    Write the components of a local sky model to a sourcedb file.

    Parameters
    ----------
    local_sky_model
        Local sky model to write.
    path
        Path of the sourcedb file.
    """
    with open(path, "w", encoding="utf-8") as f:
        f.write(SOURCEDB_FORMAT + "\n")
        for component in local_sky_model.components:
            f.write(component_to_sourcedb_row(component) + "\n")


def _make_collector_step():
    """
    Create a DP3 python step collecting the data of every buffer.

    The class is defined here, as ``dp3`` is an optional package which is
    only imported on use.

    Returns
    -------
    dp3.Step
        Step whose ``data`` attribute holds the data of each processed
        buffer. Shape of each: (baseline, freq, pol).
    """
    import dp3

    class _CollectorStep(dp3.Step):
        def __init__(self):
            super().__init__()
            self.data = []

        def process(self, buffer):
            # Copy, as the buffer memory is owned by DP3
            self.data.append(np.array(buffer.get_data(), copy=True))

        def finish(self):
            pass

        def _update_info(self, dpinfo):
            super()._update_info(dpinfo)

        def get_required_fields(self):
            return dp3.Fields.DATA

        def get_provided_fields(self):
            return dp3.Fields()

    return _CollectorStep()
