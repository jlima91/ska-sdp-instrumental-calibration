"""
Gain fits: the curve fits produced by gain flagging, kept in the
``derived/`` folder as a Zarr store for the QA plots.
"""

import logging
from typing import Optional

import xarray as xr

from ..exceptions import RunMetadataError
from .field_metadata import FieldMetadata
from .manifest_schema import ManifestSchema

logger = logging.getLogger(__name__)

_FIT_ATTRS = ("soltype", "normalize_gains")

_GAIN_VARIABLES = ("CALPARAM_GAIN", "CALPARAM_WEIGHT")


def export_gain_fits_to_zarr(
    fits: dict[str, xr.DataArray],
    gaintable: xr.Dataset,
    filename: str,
    attrs: Optional[dict] = None,
):
    """
    Export the curve fits produced by gain flagging to a Zarr store.

    The fits are combined into a single xarray Dataset, with one data
    variable per fit type (e.g. ``amp_fit``, ``phase_fit``), so that a
    separate diagnostic process can read them back with
    ``xr.open_zarr(filename)``.

    Parameters
    ----------
    fits : dict[str, xr.DataArray]
        Mapping from fit name to DataArray holding the fitted values.
        All DataArrays must share the dims and coords of the gaintable.
    gaintable : xr.Dataset
        Gaintable returned by gain flagging, the fits were fitted to.
    filename : str
        Path of the Zarr store to write. Any existing store is overwritten.
    attrs : dict, optional
        Attributes to attach to the Dataset. Zarr stores attrs as JSON, so
        values must be JSON-serialisable.
    """
    fits_ds = xr.Dataset(fits).assign(
        {name: gaintable[name] for name in _GAIN_VARIABLES}
    )
    if attrs:
        fits_ds = fits_ds.assign_attrs(attrs)

    logger.info("Writing gain flagging fits to %s", filename)
    fits_ds.to_zarr(filename, mode="w")


def get_gain_fits_paths(field_metadata: FieldMetadata) -> list[str]:

    gain_fits = field_metadata.get_data_for(ManifestSchema.FLAGGING.GAIN_FITS)
    if not gain_fits:
        raise RunMetadataError("No gain fits recorded")
    return list(gain_fits.values())


def read_gain_fits(gain_fits_paths: list[str]) -> xr.Dataset:

    if not gain_fits_paths:
        raise RunMetadataError("No gain fits recorded")

    stores = [_read_ms_gain_fits(path) for path in gain_fits_paths]
    try:
        gain_fits = xr.concat(
            stores, dim="time", join="exact", combine_attrs="override"
        )
    except ValueError as error:
        raise RunMetadataError(
            f"Gain fits {gain_fits_paths} do not have the same stations "
            f"and channels: {error}"
        ) from error

    return gain_fits.sortby("time")


def _read_ms_gain_fits(gain_fits_path: str) -> xr.Dataset:

    try:
        gain_fits = xr.open_zarr(gain_fits_path)
    except FileNotFoundError as error:
        raise RunMetadataError(
            f"Gain fits {gain_fits_path} were not produced"
        ) from error
    except (OSError, ValueError, KeyError) as error:
        raise RunMetadataError(
            f"Gain fits {gain_fits_path} cannot be read: {error}"
        ) from error

    missing = [name for name in _GAIN_VARIABLES if name not in gain_fits] + [
        name for name in _FIT_ATTRS if name not in gain_fits.attrs
    ]
    if missing:
        raise RunMetadataError(f"Gain fits {gain_fits_path} have no {missing}")

    return gain_fits.load()
