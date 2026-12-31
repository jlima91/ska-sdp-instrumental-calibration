from typing import Literal, Union

import dask.array as da
import numpy as np
import xarray as xr
from ska_sdp_datamodels.visibility import Visibility

from .h5parm import read_h5parm_gains
from .msv4 import MSv4Node, msv4_time_to_mjd_seconds
from .schema.calibration_set import GainCalibrationSetXds
from .schema.polarization import (
    CIRCULAR_POLS,
    LINEAR_POLS,
    jones_to_pol,
    npol_to_nrec,
    pol_to_jones,
)
from .solution_interval import SolutionIntervals


def _check_polarization(polarization) -> np.ndarray:
    """
    Check polarization labels are all 4 linear or circular correlations in
    row-major Jones order.

    Parameters
    ----------
    polarization
        Polarization labels of the visibilities.

    Returns
    -------
        Polarization labels as a string array, e.g. ``XX XY YX YY``.

    Raises
    ------
    ValueError
        If the labels are not ``XX XY YX YY`` or ``RR RL LR LL``.
    """
    polarization = np.asarray(polarization, dtype=str)
    if tuple(polarization) not in (LINEAR_POLS, CIRCULAR_POLS):
        raise ValueError(
            f"Unsupported visibility polarizations {polarization.tolist()}. "
            f"Expected {list(LINEAR_POLS)} or {list(CIRCULAR_POLS)}"
        )
    return polarization


def _get_vis_polarization(vis: Visibility) -> np.ndarray:
    """
    Polarization labels of a Visibility, checked to be all 4 linear or
    circular correlations in row-major Jones order.

    Parameters
    ----------
    vis
        Visibility to read the ``polarisation`` coordinate from.

    Returns
    -------
        Polarization labels, e.g. ``XX XY YX YY``.

    Raises
    ------
    ValueError
        If the labels are not ``XX XY YX YY`` or ``RR RL LR LL``.
    """
    return _check_polarization(vis.polarisation.data)


def _create_gaintable(
    time: np.ndarray,
    frequency: np.ndarray,
    polarization: np.ndarray,
    antenna_names: np.ndarray,
    frequency_chunks: Union[tuple[int, ...], None],
    timeslice: Union[float, Literal["auto", "full"], None],
    jones_type: Literal["T", "G", "B"],
    lower_precision: bool,
    skip_default_chunk: bool,
) -> GainCalibrationSetXds:
    """
    Create an identity-initialised gaintable for visibilities sampled at
    the given times and frequencies.

    Shared by :func:`create_gaintable_from_visibility` and
    :func:`create_gaintable_from_msv4`, see those for the parameters.
    ``polarization`` must already be checked with
    :func:`_check_polarization`, and ``frequency_chunks`` are the chunks of
    the visibility frequency axis, or None if it is not chunked.
    """
    # Backward compatibility. Should be removed as "auto" is vary vague
    if timeslice == "auto":
        timeslice = None

    soln_intervals = SolutionIntervals(time, timeslice)
    ntimes = soln_intervals.size

    nants = len(antenna_names)

    if jones_type == "B":
        gain_frequency = frequency
        nfrequency = len(gain_frequency)
    elif jones_type in ("G", "T"):
        gain_frequency = np.mean(frequency, keepdims=True)
        nfrequency = 1
    else:
        raise ValueError(f"Unknown Jones type {jones_type}")

    npol = len(polarization)
    nrec = npol_to_nrec(npol)

    gain_shape = [ntimes, nants, nfrequency, npol]

    # Create data variables with provided precision and backend
    if lower_precision:
        complex_dtype, float_dtype = np.complex64, np.float32
    else:
        complex_dtype, float_dtype = np.complex128, np.float64

    gain = da.broadcast_to(
        jones_to_pol(da.eye(nrec, dtype=complex_dtype)), gain_shape
    )
    gain_weight = da.ones(gain_shape, dtype=float_dtype)
    gain_residual = da.zeros([ntimes, nfrequency, npol], dtype=float_dtype)

    gain_table = GainCalibrationSetXds.constructor(
        gain=gain,
        time=soln_intervals.solution_time,
        interval=soln_intervals.intervals,
        weight=gain_weight,
        residual=gain_residual,
        frequency=gain_frequency,
        antenna_name=antenna_names,
        polarization=polarization,
        jones_type=jones_type,
    )

    # Attach solution interval slices as attribute
    gain_table.attrs["soln_interval_slices"] = soln_intervals.indices
    # Chunk data variables

    if skip_default_chunk:
        return gain_table

    gain_table = gain_table.chunk(time=1)
    if gain_table.frequency.size == len(frequency) and frequency_chunks:
        gain_table = gain_table.chunk(frequency=frequency_chunks)

    return gain_table


def create_gaintable_from_visibility(
    vis: Visibility,
    timeslice: Union[float, Literal["auto", "full"], None] = None,
    jones_type: Literal["T", "G", "B"] = "T",
    lower_precision: bool = True,
    skip_default_chunk: bool = False,
) -> GainCalibrationSetXds:
    """
    Create an identity-initialised GainCalibrationSetXds consistent with the
    given Visibility.

    The gaintable holds 2x2 complex-valued Jones matrices, flattened into
    the polarization axis and initialised to the identity matrix. The
    antenna names and polarization labels are taken from the Visibility,
    which must carry all 4 linear or circular correlations.

    Parameters
    ----------
    vis
        Visibility to create gaintable from
    timeslice
        Defines the time scale over which each gain solution is
        valid. This is used to define the time axis of the gaintable. This
        parameter is interpreted as follows depending on its type:

        - ``float``: this is a custom time interval in seconds.
          Input timestamps are grouped by intervals of this duration,
          and said groups are separately averaged to produce
          the output time axis.
        - "full": create a single solution across the entire visibility time
        - "auto" or ``None``: match the time resolution of the input
          visibility, i.e. copy the time axis of the input Visibility

    jones_type
        Type of Jones term, one of {"T", "G", "B"}.
        The frequency axis of the output gaintable depends on the value
        provided:

        - "B": the output frequency axis is the same as that of the input
          Visibility.
        - "T" or "G": solution is assumed to be frequency-independent,
          and the frequency axis of the output contains a single value: the
          average frequency of the input Visibility's channels.

    lower_precision
        Used to set up the float bit sizes while initialising the gaintable.
        If true, uses np.complex64 and np.float32 instead of higher precision
        np.complex128 and np.float64. Useful for memory optimization.
    skip_default_chunk
        If set to true, skips Dask/Xarray chunking of data in alignment to the
        input visibility. Useful in cases of chunk alignment issues.
        Default: False

    Returns
    -------
        Gaintable suitable for storing calibration solutions of given
        visibility

    Raises
    ------
    ValueError
        If ``jones_type`` is unknown, or the Visibility polarizations are
        not ``XX XY YX YY`` or ``RR RL LR LL``.
    """
    return _create_gaintable(
        time=vis.time.data,
        frequency=vis.frequency.data,
        polarization=_get_vis_polarization(vis),
        antenna_names=vis.configuration.names.data,
        # Chunks are read from the data only: Dataset.chunksizes raises if
        # variables are chunked differently in time, as they are after gains
        # with several solution intervals are applied to the visibilities
        frequency_chunks=vis.vis.chunksizes.get("frequency"),
        timeslice=timeslice,
        jones_type=jones_type,
        lower_precision=lower_precision,
        skip_default_chunk=skip_default_chunk,
    )


def create_gaintable_from_msv4(
    ms_xdt: MSv4Node,
    timeslice: Union[float, Literal["auto", "full"], None] = None,
    jones_type: Literal["T", "G", "B"] = "T",
    lower_precision: bool = True,
    skip_default_chunk: bool = False,
) -> GainCalibrationSetXds:
    """
    Create an identity-initialised GainCalibrationSetXds consistent with the
    given MSv4 visibilities.

    Same as :func:`create_gaintable_from_visibility`, for an MSv4 node.
    The antenna names and their order are taken from the node's
    ``antenna_xds``, and the polarization labels from its ``polarization``
    coordinate.

    The gaintable time is in UTC seconds since the MJD epoch, as required
    by the gaintable schema and as for a Visibility. The MSv4 ``time``
    coordinate (UTC seconds since the Unix epoch) is converted, which is
    exact for the times of an MSv2 converted by xradio.

    Parameters
    ----------
    ms_xdt
        MSv4 node to create gaintable from.
    timeslice
        See :func:`create_gaintable_from_visibility`.
    jones_type
        See :func:`create_gaintable_from_visibility`.
    lower_precision
        See :func:`create_gaintable_from_visibility`.
    skip_default_chunk
        See :func:`create_gaintable_from_visibility`.

    Returns
    -------
        Gaintable suitable for storing calibration solutions of given
        visibilities

    Raises
    ------
    ValueError
        If ``jones_type`` is unknown, or the polarizations are not
        ``XX XY YX YY`` or ``RR RL LR LL``.
    """
    ds = ms_xdt.ds
    return _create_gaintable(
        time=msv4_time_to_mjd_seconds(ds.time.data),
        frequency=ds.frequency.data,
        polarization=_check_polarization(ds.polarization.data),
        antenna_names=ms_xdt.antenna_names,
        # Chunks are read from the data only: Dataset.chunksizes raises if
        # variables are chunked differently in time, as they are after gains
        # with several solution intervals are applied to the visibilities
        frequency_chunks=ms_xdt.correlated_data.variable.chunksizes.get(
            "frequency"
        ),
        timeslice=timeslice,
        jones_type=jones_type,
        lower_precision=lower_precision,
        skip_default_chunk=skip_default_chunk,
    )


def reset_gaintable(gaintable: GainCalibrationSetXds) -> GainCalibrationSetXds:
    """
    Returns a new dask-backed gaintable with all data variables resetted
    to their initial sensible values.

    Parameters
    ----------
    gaintable
        Gaintable object to be reset

    Returns
    -------
        Gaintable with data variables resetted to their intial sensible values.
    """
    gain_shape = gaintable.CALPARAM_GAIN.shape
    nrec = npol_to_nrec(gaintable.sizes["polarization"])
    gain = da.broadcast_to(
        jones_to_pol(da.eye(nrec, dtype=gaintable.CALPARAM_GAIN.dtype)),
        gain_shape,
    )

    weight = da.ones(
        gaintable.CALPARAM_WEIGHT.shape, dtype=gaintable.CALPARAM_WEIGHT.dtype
    )

    residual = da.zeros(
        gaintable.CALPARAM_RESIDUAL.shape,
        dtype=gaintable.CALPARAM_RESIDUAL.dtype,
    )

    # Deepcopy and change data variables
    # Simpler and less prone to errors than "assign"
    new_gaintable = gaintable.copy(deep=True)
    new_gaintable.CALPARAM_GAIN.data = gain
    new_gaintable.CALPARAM_WEIGHT.data = weight
    new_gaintable.CALPARAM_RESIDUAL.data = residual

    return new_gaintable


def carry_over_flags(
    gaintable: GainCalibrationSetXds, reference: GainCalibrationSetXds
) -> GainCalibrationSetXds:
    """
    Keep the solutions flagged in ``reference`` flagged in ``gaintable``.

    A stage that solves into a :py:func:`reset_gaintable` starts with
    every weight at 1, which drops the flags set upstream by the solver
    or by gain flagging.

    Flags are applied per Jones matrix: where any polarization of
    ``reference`` has zero weight, every polarization of that time,
    antenna and frequency is flagged. A partly flagged Jones matrix is
    not a usable solution, and its cross-pols carry the Faraday rotation
    after the RM stage. Flagged entries get weight 0 and the gains of
    ``reference``, so a flagged Jones passes through unchanged (for
    example, zeroed by ``flag_gain`` with ``apply_flag``).

    Parameters
    ----------
    gaintable
        Gaintable to update, e.g. a fresh solution.
    reference
        Gaintable whose zero weights mark the flagged solutions. Must
        have the same dimensions and coordinates as ``gaintable``.

    Returns
    -------
        New gaintable with the flags of ``reference`` applied.
    """
    # One flag per Jones matrix, broadcast back over polarization by where
    flagged = (reference.CALPARAM_WEIGHT == 0).any(dim="polarization")

    gain = xr.where(
        flagged,
        reference.CALPARAM_GAIN,
        gaintable.CALPARAM_GAIN,
        keep_attrs=True,
    )
    weight = xr.where(
        flagged,
        0.0,
        gaintable.CALPARAM_WEIGHT,
        keep_attrs=True,
    ).astype(gaintable.CALPARAM_WEIGHT.dtype)

    return gaintable.assign(
        CALPARAM_GAIN=gain.transpose(*gaintable.CALPARAM_GAIN.dims),
        CALPARAM_WEIGHT=weight.transpose(*gaintable.CALPARAM_WEIGHT.dims),
    )


def divide_bandpass_by_ref_ant_preserve_phase(
    gaintable: GainCalibrationSetXds, ref_ant: int
) -> GainCalibrationSetXds:
    """
    Original code referred from https://github.com/flint-crew/flint.git
    Divide the bandpass complex gains (solved for initially by something
    like calibrate) by a nominated reference antenna. In the case of
    ``calibrate`` there is no implicit reference antenna. This is valid for
    cases where the xy-phase is set to 0 (true via the ASKAP on-dish
    calibrator).

    This particular function is most appropriate for the `calibrate` style
    solutions, which solve for the Jones in one step. In HMS notation this
    are normally split into two separate 2x2 matrices, one for the gains
    with zero off-diagonal elements and a leakage matrix with ones on
    the diagonal.

    This is the preferred function to use whena attempting to set a
    phase reference antenna to precomputed Jones bandpass solutions.

    The input complex gains should be in the form:
    >> (ant, channel, pol)

    Internally reference phasores are constructed for the G_x and G_y
    terms of the reference antenna. They are then applied:
    >> G_x = G_x / G_xref
    >> G_xyp = G_xy / G_yref
    >> G_yxp = G_yx / G_xref
    >> G_y = G_y / G_yref

    which is applied to all antennas in ``complex_gains``.

    Parameters
    ----------
    gaintable
        Gaintable whose complex gains will be normalised.
    ref_ant
        The desired reference antenna to use.

    Returns
    -------
        The normalised bandpass solutions.
    """
    gain = gaintable.CALPARAM_GAIN

    # Reference antenna's XX and YY gains, ordered to match the reference
    # each polarization is divided by: XX/x, XY/y, YX/x, YY/y
    ref_gain = gain.isel(
        antenna_name=[ref_ant], polarization=[0, 3, 0, 3]
    ).data
    ref_phasor = ref_gain / np.abs(ref_gain)

    return gaintable.assign(
        CALPARAM_GAIN=gain.copy(data=gain.data / ref_phasor)
    )


def multiply_gaintables(
    gt: GainCalibrationSetXds, dgt: GainCalibrationSetXds
) -> GainCalibrationSetXds:
    """
    Multiply two GainCalibrationSetXds.

    Computes ``gt * dgt``: the 2x2 Jones matrix product ``G_gt @ G_dgt``
    per time, antenna and frequency. Weights are multiplied
    element-wise. Neither input is modified.

    Both gaintables are assumed to have 4 polarizations (linear or
    circular) and the same time, antenna and frequency coordinates.

    Parameters
    ----------
    gt
        First gaintable.
    dgt
        Second gaintable.

    Returns
    -------
        A new gaintable holding the product, with the coordinates and
        attributes of ``gt``.
    """
    gain = jones_to_pol(
        np.einsum(
            "...ki,...ij->...kj",
            pol_to_jones(gt["CALPARAM_GAIN"].data),
            pol_to_jones(dgt["CALPARAM_GAIN"].data),
        )
    )

    return gt.assign(
        {
            "CALPARAM_GAIN": gt["CALPARAM_GAIN"].copy(data=gain),
            "CALPARAM_WEIGHT": gt["CALPARAM_WEIGHT"].copy(
                data=gt["CALPARAM_WEIGHT"].data * dgt["CALPARAM_WEIGHT"].data
            ),
        }
    )


def _check_antennas(
    h5parm_antennas: list[str] | None, vis_antennas: list[str]
) -> None:
    """
    Check that the h5parm antennas match the visibility antennas.

    Parameters
    ----------
    h5parm_antennas
        Antenna names along the antenna axis of the h5parm, or None if the
        antenna axis is absent in the h5parm.
    vis_antennas
        Antenna names of the visibility configuration.

    Raises
    ------
    ValueError
        If the antennas or their order differ, or the h5parm has no
        antenna axis while the visibility has more than one antenna.
    """
    if h5parm_antennas is None:
        if len(vis_antennas) != 1:
            raise ValueError(
                "h5parm has no antenna axis, but visibility has "
                f"{len(vis_antennas)} antennas"
            )
        return

    if h5parm_antennas != vis_antennas:
        raise ValueError(
            "h5parm antennas do not match the visibility antennas "
            f"(in order). h5parm: {h5parm_antennas}, "
            f"visibility: {vis_antennas}"
        )


def create_gaintable_from_h5parm(
    h5parm_path: str,
    interval: np.ndarray,
    vis: Visibility | None = None,
    jones_type: Literal["T", "G", "B"] = "T",
) -> GainCalibrationSetXds:
    """
    Load an H5Parm file and convert it to a GainCalibrationSetXds.

    Supports H5Parm files written by INST and DP3 (gaincal).

    Data axes are reordered to (time, antenna, frequency, receptor1,
    receptor2) based on the AXES attribute. The receptor dimensions
    are then flattened into the polarization dimension required by
    GainCalibrationSetXds.

    If only diagonal polarisations are present, cross-polarization
    terms are set to zero. If either the amplitude or phase soltab
    is absent, unit amplitude or zero phase is assumed. If both are
    present, the minimum of their weights is used.

    If vis is provided, the antennas in the H5Parm file must match
    the visibility configuration in the same order, and the antenna
    names and polarization labels are taken from vis. Missing time or
    frequency axes are restored using the mean values from vis.

    Without vis, the antenna names are taken from the H5Parm antenna
    axis and the polarization labels are ``XX XY YX YY``.

    Parameters
    ----------
    h5parm_path
        Path to the H5Parm file.
    interval
        Interval array for the gain table, typically derived from
        SolutionIntervals.intervals.
    vis
        Visibility used to obtain the antenna names and polarization
        labels. Required if the H5Parm has no time, frequency or
        antenna axis.
    jones_type
        Jones term type: "T", "G", or "B".

    Returns
    -------
    GainCalibrationSetXds
        Calibration solutions represented using the new schema.

    Raises
    ------
    ValueError
        If the H5Parm has no time, frequency or antenna axis and ``vis``
        is not given, its antennas differ from those of ``vis``, or the
        ``vis`` polarizations are not ``XX XY YX YY`` or ``RR RL LR LL``.

    Examples
    --------
    >>> vis = load_ms_as_dataset_with_time_chunks(mspath, 10)
    >>> interval = SolutionIntervals(vis.time.data, "full").intervals
    >>> gaintable = create_gaintable_from_h5parm(h5parm_path, interval, vis)
    """
    gain, weight, _, soltab = read_h5parm_gains(h5parm_path)

    time = soltab.time
    frequency = soltab.frequency

    if vis is None and (time is None or frequency is None):
        raise ValueError(
            f"H5Parm {h5parm_path} has no time or frequency axis; "
            "vis is required to restore them"
        )

    if time is None:
        time = np.mean(vis.time.data, keepdims=True)

    if frequency is None:
        frequency = np.mean(vis.frequency.data, keepdims=True)

    if vis is not None:
        _check_antennas(
            soltab.antenna,
            [str(name) for name in vis.configuration.names.data],
        )
        antenna_name = vis.configuration.names.data
        polarization = _get_vis_polarization(vis)
    else:
        if soltab.antenna is None:
            raise ValueError(
                f"H5Parm {h5parm_path} has no antenna axis; "
                "vis is required to provide the antenna names"
            )
        antenna_name = soltab.antenna
        # read_h5parm_gains returns 2x2 Jones in XX XY YX YY index order
        polarization = LINEAR_POLS

    gain = jones_to_pol(gain)
    weight = jones_to_pol(weight)

    residual = np.zeros(
        (len(time), len(frequency), gain.shape[-1]),
        dtype=np.float32,
    )

    gaintable = GainCalibrationSetXds.constructor(
        gain=gain,
        time=time,
        interval=interval,
        weight=weight,
        residual=residual,
        frequency=frequency,
        antenna_name=antenna_name,
        polarization=polarization,
        jones_type=jones_type,
    )

    return gaintable
