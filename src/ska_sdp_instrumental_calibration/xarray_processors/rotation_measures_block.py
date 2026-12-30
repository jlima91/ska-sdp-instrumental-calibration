"""
Prototype: fit rotation measures for all antennas in a single block.

Spike code. ``rotation_measures.model_rotations`` creates one dask task per
antenna and solution interval. Here a single task fits all the antennas of a
solution interval. The variants in ``BLOCK_FITS`` differ only in how the
antennas are processed inside that task.
"""

import logging
from concurrent.futures import ThreadPoolExecutor

import dask.array as da
import numpy as np
import xarray as xr

from ..data_managers.schema.polarization import jones_to_pol, pol_to_jones
from .rotation_measures import (
    RotationMeasureData,
    calculate_phi_raw,
    compute_rm_parameters,
    fit_curve,
    get_stn_masks,
    model_rotations_ufunc,
    update_jones_with_masks,
)

__all__ = ["BLOCK_FITS", "model_rotations_block"]

logger = logging.getLogger(__name__)

# RM grid points per slice of the phasor matrix, as in get_rm_spec
RM_CHUNK_SIZE = 4096


def model_rotations_block(
    gaintable: xr.Dataset,
    peak_threshold: float = 0.5,
    refine_fit: bool = True,
    refant: int = 0,
    oversample: int = 5,
    max_rm: float | None = None,
    variant: str = "numpy",
    **fit_options,
) -> RotationMeasureData:
    """
    Fit a rotation measure per antenna, with one task per solution interval.

    Takes the parameters of
    :func:`~.rotation_measures.model_rotations`, and in addition:

    Parameters
    ----------
    variant
        Name of the fit to run inside the task, a key of ``BLOCK_FITS``.
    fit_options
        Extra keyword arguments of that fit.

    Returns
    -------
        Same dataset as ``model_rotations``, with all antennas in one chunk.
    """
    if variant not in BLOCK_FITS:
        raise ValueError(
            f"Unknown RM fit variant: {variant}. "
            f"Expected one of {sorted(BLOCK_FITS)}"
        )

    gaintable = gaintable[["CALPARAM_GAIN", "CALPARAM_WEIGHT"]].chunk(
        time=1, antenna_name=-1, frequency=-1
    )
    lambda_sq, rm_vals = compute_rm_parameters(
        gaintable["frequency"].values, oversample, max_rm
    )

    n_time, n_ant, n_freq, n_pol = (
        gaintable.sizes[dim]
        for dim in ("time", "antenna_name", "frequency", "polarization")
    )

    def empty(*shape, dtype):
        return da.empty((n_time, *shape), chunks=(1, *shape), dtype=dtype)

    template = RotationMeasureData.constructor(
        time=gaintable["time"].values,
        antenna_name=gaintable["antenna_name"].values,
        frequency=gaintable["frequency"].values,
        resolution=rm_vals,
        polarization=gaintable["polarization"].values,
        lambda_sq=lambda_sq,
        rm_spec=empty(n_ant, rm_vals.size, dtype=np.complex128),
        rm_est=empty(n_ant, dtype=np.float64),
        rm_peak=empty(n_ant, dtype=np.float64),
        const_rot=empty(n_ant, dtype=np.float64),
        J=empty(n_ant, n_freq, n_pol, dtype=gaintable["CALPARAM_GAIN"].dtype),
    )

    return template.map_blocks(
        _fit_block_,
        args=(gaintable,),
        kwargs=dict(
            refant=refant,
            variant=variant,
            peak_threshold=peak_threshold,
            refine_fit=refine_fit,
            **fit_options,
        ),
        template=template,
    )


def _fit_block_(
    template_block: xr.Dataset,
    gaintable: xr.Dataset,
    refant: int,
    variant: str,
    **fit_kwargs,
) -> xr.Dataset:
    """Run a fit on the numpy arrays of one solution interval."""
    logger.info("model_rotations block started")
    J, *others = BLOCK_FITS[variant](
        gain=pol_to_jones(gaintable["CALPARAM_GAIN"].values[0]),
        weight=pol_to_jones(gaintable["CALPARAM_WEIGHT"].values[0]),
        refant=refant,
        rm_vals=template_block["resolution"].values,
        lambda_sq=template_block["lambda_sq"].values,
        **fit_kwargs,
    )

    logger.info("model_rotations block finished")

    names = ("J", "rm_spec", "rm_est", "rm_peak", "const_rot")
    return template_block.assign(
        {
            name: (template_block[name].dims, values[np.newaxis])
            for name, values in zip(names, (jones_to_pol(J), *others))
        }
    )


def fit_block_numpy(
    gain: np.ndarray,
    weight: np.ndarray,
    refant: int,
    rm_vals: np.ndarray,
    lambda_sq: np.ndarray,
    peak_threshold: float = 0.5,
    refine_fit: bool = True,
) -> tuple[np.ndarray, ...]:
    """
    Fit all antennas with array operations over an antenna axis.

    Follows ``model_rotations_ufunc`` step by step. Only the refinement of
    detected peaks loops over antennas, as it is a scalar minimisation.

    Parameters
    ----------
    gain
        Gains of one solution interval. Shape: (ant, freq, rec1, rec2)
    weight
        Weights of the gains. Shape: (ant, freq, rec1, rec2)
    refant
        Reference antenna index
    rm_vals
        Rotation measure search grid. Shape: (resolution,)
    lambda_sq
        Wavelength squared. Shape: (freq,)
    peak_threshold
        Height of peak in the RM spectrum required for a detection
    refine_fit
        Whether to refine the peak between grid points

    Returns
    -------
        J (ant, freq, rec1, rec2), rm_spec (ant, resolution), rm_est (ant,),
        rm_peak (ant,) and const_rot (ant,)
    """
    J = np.einsum(
        "fpx,afqx->afpq", gain[refant].conj(), gain, dtype=gain.dtype
    )

    # Non-finite channels carry no information
    finite = np.all(np.isfinite(J), axis=(-2, -1))  # Shape: (ant, freq)
    J[~finite] = 0

    norms = np.linalg.norm(J, axis=(-2, -1), keepdims=True)
    mask = _station_masks(weight, weight[refant]) & finite
    mask &= norms[..., 0, 0] > 0
    J = update_jones_with_masks(J, mask, norms)

    phi_raw = _rotation_angles(J)  # Shape: (ant, freq)
    rm_spec = _rm_spectra(phi_raw, mask, rm_vals, lambda_sq)
    abs_rm_spec = np.abs(rm_spec)

    # The reference station has no rotation relative to itself.
    is_refant = np.all(gain == gain[refant], axis=(1, 2, 3))
    detected = (
        mask.any(axis=1)
        & ~is_refant
        & (abs_rm_spec.max(axis=1) > peak_threshold)
    )

    # The grid is float32, while the refined estimates need float64
    rm_peak = rm_vals[abs_rm_spec.argmax(axis=1)].astype(np.float64)
    rm_peak[~detected] = 0
    rm_est = rm_peak.copy()
    const_rot = np.zeros_like(rm_peak)

    if refine_fit:
        rm_step = _rm_step(rm_vals)
        for ant in np.flatnonzero(detected):
            rm_est[ant], const_rot[ant] = fit_curve(
                lambda_sq,
                phi_raw[ant],
                float(rm_peak[ant]),
                mask=mask[ant],
                rm_step=rm_step,
            )

    return J, rm_spec, rm_est, rm_peak, const_rot


def fit_block_threads(
    gain: np.ndarray,
    weight: np.ndarray,
    refant: int,
    rm_vals: np.ndarray,
    lambda_sq: np.ndarray,
    peak_threshold: float = 0.5,
    refine_fit: bool = True,
    n_threads: int = 4,
    share_matrix: bool = True,
) -> tuple[np.ndarray, ...]:
    """
    Fit the antennas in a loop, run by a thread pool.

    Takes the parameters of :func:`fit_block_numpy`, and in addition:

    Parameters
    ----------
    n_threads
        Threads in the pool. Dask does not know about these.
    share_matrix
        If True, the phasor matrix is built once for all antennas. If False,
        ``model_rotations_ufunc`` runs as is, and builds it per antenna.

    Returns
    -------
        Same as :func:`fit_block_numpy`
    """
    antennas = range(len(gain))

    def fit_unshared(ant):
        return model_rotations_ufunc(
            gain=gain[ant],
            weight=weight[ant],
            gain_refant=gain[refant],
            weight_refant=weight[refant],
            rm_vals=rm_vals,
            lambda_sq=lambda_sq,
            peak_threshold=peak_threshold,
            refine_fit=refine_fit,
        )

    with ThreadPoolExecutor(n_threads) as pool:
        if not share_matrix:
            fits = zip(*pool.map(fit_unshared, antennas))
            return tuple(np.stack(values) for values in fits)

        prepared = list(
            pool.map(
                lambda ant: _prepare_antenna(
                    gain[ant], weight[ant], gain[refant], weight[refant]
                ),
                antennas,
            )
        )

        rm_spec = np.zeros((len(gain), rm_vals.size), dtype=np.complex128)
        for slc, matrix in _phasor_matrices(rm_vals, lambda_sq):

            def transform(ant):
                _, phi_raw, mask = prepared[ant]
                if mask.any():
                    masked_phi = np.where(mask, np.exp(2j * phi_raw), 0j)
                    rm_spec[ant, slc] = masked_phi @ matrix
                    rm_spec[ant, slc] /= mask.sum(dtype=np.float32)

            # list() waits for the slice, and raises errors of the threads
            list(pool.map(transform, antennas))

        def find_peak(ant):
            _, phi_raw, mask = prepared[ant]
            abs_rm_spec = np.abs(rm_spec[ant])
            detected = (
                mask.any()
                and not np.array_equal(gain[ant], gain[refant])
                and abs_rm_spec.max() > peak_threshold
            )
            if not detected:
                return 0.0, 0.0, 0.0

            rm_peak = float(rm_vals[abs_rm_spec.argmax()])
            if not refine_fit:
                return rm_peak, rm_peak, 0.0

            rm_est, const_rot = fit_curve(
                lambda_sq,
                phi_raw,
                rm_peak,
                mask=mask,
                rm_step=_rm_step(rm_vals),
            )
            return rm_est, rm_peak, const_rot

        peaks = np.array(list(pool.map(find_peak, antennas)))

    J = np.stack([jones for jones, _, _ in prepared])
    return J, rm_spec, *peaks.T


def _prepare_antenna(
    gain: np.ndarray,
    weight: np.ndarray,
    gain_refant: np.ndarray,
    weight_refant: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Steps of ``model_rotations_ufunc`` which precede the RM spectrum.

    Returns J (freq, rec1, rec2), rotation angles (freq,) and mask (freq,).
    """
    J = np.einsum("fpx,fqx->fpq", gain_refant.conj(), gain, dtype=gain.dtype)
    finite = np.all(np.isfinite(J), axis=(1, 2))
    J[~finite] = 0

    norms = np.linalg.norm(J, axis=(1, 2), keepdims=True)
    mask = get_stn_masks(weight, weight_refant) & finite
    mask = mask & (norms[:, 0, 0] > 0)

    J = update_jones_with_masks(J, mask, norms)
    return J, calculate_phi_raw(J), mask


def _rm_step(rm_vals: np.ndarray) -> float:
    """RM grid spacing, which bounds the search of the refinement."""
    return float(rm_vals[1] - rm_vals[0]) if rm_vals.size > 1 else 1.0


def _phasor_matrices(rm_vals: np.ndarray, lambda_sq: np.ndarray):
    """
    Yield ``exp(-2i * lambda^2 * RM)`` in slices of the RM grid.

    Slicing bounds the memory needed for large grids, as in get_rm_spec.
    """
    for start in range(0, rm_vals.size, RM_CHUNK_SIZE):
        slc = slice(start, start + RM_CHUNK_SIZE)
        yield slc, np.exp(-2j * lambda_sq[:, np.newaxis] * rm_vals[slc])


def _rm_spectra(
    phi_raw: np.ndarray,
    mask: np.ndarray,
    rm_vals: np.ndarray,
    lambda_sq: np.ndarray,
) -> np.ndarray:
    """RM spectra of all antennas. Shape: (ant, resolution)"""
    masked_phi = np.where(mask, np.exp(2j * phi_raw), 0j)
    counts = mask.sum(axis=1, dtype=np.float32, keepdims=True)

    rm_spec = np.empty((len(phi_raw), rm_vals.size), dtype=np.complex128)
    for slc, matrix in _phasor_matrices(rm_vals, lambda_sq):
        rm_spec[:, slc] = masked_phi @ matrix

    # Fully masked antennas have a zero spectrum, so any divisor works
    return rm_spec / np.maximum(counts, 1)


def _rotation_angles(jones: np.ndarray) -> np.ndarray:
    """``calculate_phi_raw`` for any leading dimensions."""
    co_sum = jones[..., 0, 0] + jones[..., 1, 1]
    cross_diff = 1j * (jones[..., 0, 1] - jones[..., 1, 0])
    return 0.5 * np.angle((co_sum + cross_diff) * np.conj(co_sum - cross_diff))


def _station_masks(
    weight: np.ndarray, weight_refant: np.ndarray
) -> np.ndarray:
    """``get_stn_masks`` for all antennas. Shape: (ant, freq)"""
    valid = weight > 0
    valid_refant = weight_refant > 0
    if np.all(weight_refant[:, [0, 1], [1, 0]] == 0):
        # No cross-pol solutions: use only the diagonal weights
        valid = valid[..., [0, 1], [0, 1]]
        valid_refant = valid_refant[..., [0, 1], [0, 1]]
        return valid.all(axis=-1) & valid_refant.all(axis=-1)
    return valid.all(axis=(-2, -1)) & valid_refant.all(axis=(-2, -1))


# All variants take and return the same arrays
BLOCK_FITS = {
    "numpy": fit_block_numpy,
    "threads": fit_block_threads,
}
