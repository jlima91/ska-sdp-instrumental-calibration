import numpy as np
from astropy.coordinates import SkyCoord

from ...data_managers.beams import BeamsFactory
from ...data_managers.sky_model import LocalSkyModel
from .predictor import Predictor


class PythonPredictor(Predictor):
    """
    Predictor using the INST python DFT, i.e.
    :py:meth:`LocalSkyModel.create_vis`.

    The beam and the horizon of the sky model are evaluated once, at the
    solution time of ``local_sky_model``, for all timeslots.
    """

    _PREDICTOR_NAME_ = "python"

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
        Predict model visibilities with :py:meth:`LocalSkyModel.create_vis`.

        ``time`` and ``channel_bandwidth`` are not used. See
        :py:meth:`Predictor.predict` for the parameters.
        """
        return local_sky_model.create_vis(
            uvw,
            frequency,
            polarisation,
            phasecentre,
            antenna1,
            antenna2,
            beams_factory,
            station_rm,
            output_dtype,
        )
