"""
A typed view of one MSv4 node with a single data group.
"""

import re
from types import MappingProxyType
from typing import Mapping

import astropy.units as u
import numpy as np
import xarray as xr
from astropy.coordinates import EarthLocation, SkyCoord
from dask.base import tokenize

# Seconds between the MJD epoch (1858-11-17) and the Unix epoch (1970-01-01),
# i.e. 40587 days. xradio subtracts exactly this from the MSv2 TIME column
# (casacore MJD seconds, UTC) to get the MSv4 time (Unix seconds, UTC).
MJD_UNIX_OFFSET_SECONDS = 3506716800.0

# xradio suffixes MSv2 field names with "_<FIELD_ID>" to make them unique
_XRADIO_FIELD_ID_SUFFIX = re.compile(r"_\d+$")

# Name used for a field without name, as by the MSv2 Visibility reader
UNKNOWN_FIELD_NAME = "UNKNOWN_FIELD"


def field_name_without_xradio_suffix(field_name: str) -> str:
    """
    Field name of an MSv4 node, without the ``_<FIELD_ID>`` suffix that
    xradio appends to MSv2 field names on conversion.

    For data converted from MSv2, this is the MSv2 ``FIELD.NAME``, which
    names the exported gaintables and their SDM directories, as before the
    MSv4 migration. Any trailing ``_<digits>`` is removed, so a field name
    written by another tool that ends so is truncated as well.

    Parameters
    ----------
    field_name
        MSv4 field name, e.g. ``3C286_0``.

    Returns
    -------
        Field name without the suffix, e.g. ``3C286``, or
        ``UNKNOWN_FIELD`` if that is empty (unnamed MSv2 field).
    """
    return _XRADIO_FIELD_ID_SUFFIX.sub("", field_name) or UNKNOWN_FIELD_NAME


def msv4_time_to_mjd_seconds(time: float | np.ndarray) -> float | np.ndarray:
    """
    Convert MSv4 times to MSv2 times.

    MSv4 times are UTC seconds since the Unix epoch. The beam and sky model
    code (and EveryBeam) works in UTC seconds since the MJD epoch, as in the
    MSv2 TIME column and the ska-sdp-datamodels Visibility.

    Parameters
    ----------
    time
        MSv4 time(s), e.g. the ``time`` coordinate of an MSv4 node or of a
        gaintable created from it.

    Returns
    -------
        The same time(s) in seconds since the MJD epoch.
    """
    return np.asarray(time) + MJD_UNIX_OFFSET_SECONDS


class MSv4Node:
    """
    Read-only view of one MSv4 node holding a single data group.

    The data group is resolved once, when the node is built, so variables
    are read by role (:attr:`correlated_data`, :attr:`flag`, ...) instead of
    looking up the data group each time. Metadata that the pipeline derives
    from the node (phase centre, array location, station layout, ...) are
    properties too.

    The node stays close to the ``xr.DataTree`` it wraps: :attr:`tree` is
    the DataTree itself, :attr:`ds` its dataset, and ``node[key]`` indexes
    it, e.g. ``node["antenna_xds"]`` or ``node["TIME_CENTROID"]``. DataTree
    methods return plain DataTrees: wrap the result again to get a node.

    Nodes are immutable: :meth:`assign`, :meth:`with_correlated_data` and
    :meth:`with_flag` return a new node, sharing unchanged variables and
    child datasets.

    Parameters
    ----------
    tree
        MSv4 node, selected with a single data group, e.g. with
        ``tree.xr_ms.sel(data_group_name=...)``. Usually obtained from
        :meth:`~.processing_set.ProcessingSet.node` or
        :meth:`~.reader.MSReader.read`.

    Raises
    ------
    ValueError
        If ``tree`` does not hold exactly one data group.
    """

    __slots__ = ("_tree", "_data_group_name", "_data_group")

    def __init__(self, tree: xr.DataTree):
        data_groups = tree.attrs.get("data_groups", {})
        if len(data_groups) != 1:
            raise ValueError(
                f"Expected a single data group in MSv4 node {tree.name}, "
                f"found {list(data_groups)}"
            )
        ((name, group),) = data_groups.items()
        self._tree = tree
        self._data_group_name: str = name
        self._data_group = MappingProxyType(dict(group))

    @property
    def tree(self) -> xr.DataTree:
        """The wrapped DataTree. Do not modify it in place."""
        return self._tree

    @property
    def ds(self):
        """Dataset of the node, without its children."""
        return self._tree.ds

    @property
    def name(self):
        """Name of the node in its Processing Set."""
        return self._tree.name

    @property
    def attrs(self) -> dict:
        """Attributes of the node."""
        return self._tree.attrs

    @property
    def children(self) -> Mapping[str, xr.DataTree]:
        """Child datasets, e.g. ``antenna_xds``, by name."""
        return self._tree.children

    def to_dataset(self) -> xr.Dataset:
        """Dataset of the node, as a new ``xr.Dataset``."""
        return self._tree.to_dataset()

    def __getitem__(self, key: str):
        """Index the DataTree: a variable, or a child dataset."""
        return self._tree[key]

    def __repr__(self) -> str:
        return (
            f"<MSv4Node {self.name!r} data group "
            f"{self._data_group_name!r}>\n{self._tree!r}"
        )

    def __dask_tokenize__(self):
        return (type(self).__name__, tokenize(self._tree))

    @property
    def data_group_name(self) -> str:
        """Name of the data group, e.g. ``base``."""
        return self._data_group_name

    @property
    def data_group(self) -> Mapping[str, str]:
        """
        The data group, mapping roles (``correlated_data``, ``flag``,
        ``weight``, ``uvw``, ...) to variable names.
        """
        return self._data_group

    @property
    def correlated_data(self) -> xr.DataArray:
        """
        Correlated data, e.g. ``VISIBILITY``, dims
        ``(time, baseline_id, frequency, polarization)``.

        Replaces ``Visibility.vis``.
        """
        return self._tree.ds[self._data_group["correlated_data"]]

    @property
    def flag(self) -> xr.DataArray:
        """Flags of the correlated data, e.g. ``FLAG``."""
        return self._tree.ds[self._data_group["flag"]]

    @property
    def weight(self) -> xr.DataArray:
        """Weights of the correlated data, e.g. ``WEIGHT``."""
        return self._tree.ds[self._data_group["weight"]]

    @property
    def uvw(self) -> xr.DataArray:
        """UVW, as stored, dims ``(time, baseline_id, uvw_label)``."""
        return self._tree.ds[self._data_group["uvw"]]

    @property
    def uvw_for_prediction(self) -> xr.DataArray:
        """
        UVW, in the sign convention of the prediction code.

        MSv4 keeps the UVW of the MSv2 as is. The ska-sdp-datamodels
        Visibility negates it (see ``_load_uvw_xdr`` in visibility.py), and
        ``dft_skycomponent`` expects that convention. So the UVW is negated.

        The MSv2 Visibility reader also swaps baselines with antenna1 >
        antenna2, flipping their UVW sign back and conjugating their
        visibilities. MSv4 does not reorder baselines, so negating every
        baseline is consistent with the unmodified visibilities and
        :attr:`baseline_antenna_indices`.
        """
        uvw = self.uvw
        return (-uvw).assign_attrs(uvw.attrs)

    @property
    def field_name(self) -> str:
        """
        Name of the single field of the node, as written by xradio, e.g.
        ``3C286_0``. See :func:`field_name_without_xradio_suffix`.
        """
        return str(np.asarray(self._tree.ds.field_name.values)[0])

    def _phase_centre_direction(self) -> xr.DataArray:
        """
        Phase centre direction of the field, as ``(ra, dec)`` in radians.

        Raises
        ------
        NotImplementedError
            If the phase centre varies with time (e.g. ephemeris fields), or
            is not given in radians in an FK5 or ICRS frame.
        """
        field_and_source = self._tree.xr_ms.get_field_and_source_xds()
        direction = field_and_source.FIELD_PHASE_CENTER_DIRECTION

        if "field_name" not in direction.dims:
            raise NotImplementedError(
                "Time dependent phase centres (e.g. ephemeris fields) are not "
                "supported"
            )
        direction = direction.sel(field_name=self.field_name)

        units = direction.attrs.get("units")
        frame = direction.attrs.get("frame")
        if units != "rad" or str(frame).lower() not in ("fk5", "icrs"):
            raise NotImplementedError(
                f"Unsupported phase centre with units {units!r} and frame "
                f"{frame!r}. Expected radians in an FK5 or ICRS frame."
            )
        return direction.transpose("sky_dir_label")

    @property
    def phase_centre(self) -> SkyCoord:
        """
        Phase centre of the field.

        Replaces ``Visibility.phasecentre``.
        """
        ra, dec = self._phase_centre_direction().values
        # xradio labels MSv2 PHASE_DIR (J2000) as FK5. It is read as ICRS,
        # like the MSv2 Visibility reader does, so that results match the
        # MSv2 path.
        return SkyCoord(ra=ra * u.rad, dec=dec * u.rad, frame="icrs")

    @property
    def delay_directions(self) -> np.ndarray:
        """
        EveryBeam delay direction of the field, ``(ra, dec)`` in radians.

        The MSv2 FIELD DELAY_DIR is not converted by xradio, so the phase
        centre is used. They are equal unless the visibilities were phase
        rotated after correlation.
        """
        return self._phase_centre_direction().values

    @property
    def antenna_names(self) -> np.ndarray:
        """
        Antenna names in ``antenna_xds`` order, which is also the antenna
        order of gaintables and of the EveryBeam telescope.
        """
        return self._tree["antenna_xds"].ds.antenna_name.values

    @property
    def station_names(self) -> np.ndarray:
        """
        Station name of each antenna, in :attr:`antenna_names` order.

        Replaces ``Visibility.configuration.stations``. The antenna names
        are used if the input has no station names.
        """
        antenna = self._tree["antenna_xds"].ds
        if "station_name" not in antenna.coords:
            return self.antenna_names
        return antenna.station_name.values

    @property
    def antenna_positions(self) -> np.ndarray:
        """
        Geocentric ITRS antenna positions in metres, of shape
        ``(antenna_name, 3)``, in :attr:`antenna_names` order.

        Replaces ``Visibility.configuration.xyz``.

        Raises
        ------
        NotImplementedError
            If antenna positions are not geocentric ITRS positions in metres.
        """
        positions = self._tree["antenna_xds"].ds.ANTENNA_POSITION
        units = positions.attrs.get("units")
        frame = positions.attrs.get("frame")
        if units != "m" or frame != "ITRS":
            raise NotImplementedError(
                f"Unsupported antenna positions with units {units!r} and "
                f"frame {frame!r}. Expected ITRS positions in metres."
            )
        return positions.transpose(
            "antenna_name", "cartesian_pos_label"
        ).values

    @property
    def time_mjd_seconds(self) -> np.ndarray:
        """
        Times in UTC seconds since the MJD epoch, as ``Visibility.time``.
        """
        return msv4_time_to_mjd_seconds(self._tree.ds.time.values)

    @property
    def integration_time(self) -> float:
        """Integration time in seconds, the same for all times."""
        return float(self._tree.ds.time.attrs["integration_time"]["data"])

    @property
    def array_location(self) -> EarthLocation:
        """
        Array location, i.e. the position of the first antenna.

        Replaces ``Visibility.configuration.location``. The first antenna is
        used, as in the MSv2 Visibility reader.

        Raises
        ------
        NotImplementedError
            If antenna positions are not geocentric ITRS positions in metres.
        """
        x, y, z = self.antenna_positions[0]
        return EarthLocation.from_geocentric(x, y, z, unit="m")

    @property
    def baseline_antenna_indices(self) -> tuple[np.ndarray, np.ndarray]:
        """
        ``(antenna1, antenna2)`` index arrays of shape ``(baseline_id,)``.

        Replaces ``Visibility.antenna1`` and ``Visibility.antenna2``.
        Indices are positions in :attr:`antenna_names`. Baselines keep the
        antenna order of the input data, which may have antenna1 > antenna2.
        """
        index = {name: i for i, name in enumerate(self.antenna_names)}
        ds = self._tree.ds
        return tuple(
            np.array(
                [index[name] for name in ds[coord].values], dtype=np.int64
            )
            for coord in ("baseline_antenna1_name", "baseline_antenna2_name")
        )

    @property
    def station_layout(self) -> dict[str, np.ndarray]:
        """
        Station layout needed by EveryBeam: station names, positions,
        coordinate axes, element offsets of shape (nstations, nelements, 3)
        and element flags of shape (nstations, nelements, 2).

        Unlike :attr:`antenna_response_data`, it does not depend on the
        field.

        Raises
        ------
        ValueError
            If the node has no ``phased_array_xds``.
        """
        return _station_layout(self._tree)

    @property
    def antenna_response_data(self) -> dict[str, np.ndarray]:
        """
        Antenna response data needed by EveryBeam: the
        :attr:`station_layout`, with the :attr:`delay_directions` of the
        field.

        MSv4 equivalent of
        :func:`~..visibility.read_antenna_response_data`, returning the
        same dictionary.

        Raises
        ------
        ValueError
            If the node has no ``phased_array_xds``.
        """
        return dict(
            self.station_layout, delay_directions=self.delay_directions
        )

    def _with_dataset(self, ds: xr.Dataset) -> "MSv4Node":
        tree = self._tree.copy(deep=False)
        tree.ds = ds
        return MSv4Node(tree)

    def assign(self, variables: Mapping[str, xr.DataArray]) -> "MSv4Node":
        """
        New node with variables added or replaced, by variable name.

        Parameters
        ----------
        variables
            Variables, as for :meth:`xarray.Dataset.assign`.

        Returns
        -------
            Node sharing the other variables and the child datasets.
        """
        return self._with_dataset(self._tree.to_dataset().assign(variables))

    def with_correlated_data(
        self, correlated_data: xr.DataArray
    ) -> "MSv4Node":
        """
        New node with its correlated data replaced.

        Replaces ``vis.assign({"vis": ...})``.

        Parameters
        ----------
        correlated_data
            New correlated data, with the same dims and dimension
            coordinates as the current one, in any dimension order.

        Returns
        -------
            Node sharing the other variables (flags, weights, UVW, ...) and
            the child datasets. The new correlated data keeps the attributes
            and non-dimension coordinates of the current one.

        Raises
        ------
        ValueError
            If the dims or dimension coordinate values differ.
        """
        return self._with_role_data("correlated_data", correlated_data)

    def with_flag(self, flag: xr.DataArray) -> "MSv4Node":
        """
        New node with the flags of its data group replaced, e.g. ``FLAG``.

        Parameters
        ----------
        flag
            New flags, with the same dims and dimension coordinates as the
            current ones, in any dimension order. Cast to the dtype of the
            current flags.

        Returns
        -------
            Node sharing the other variables and the child datasets. The
            new flags keep the attributes and non-dimension coordinates of
            the current ones.

        Raises
        ------
        ValueError
            If the dims or dimension coordinate values differ.
        """
        return self._with_role_data("flag", flag.astype(self.flag.dtype))

    def _with_role_data(self, role: str, data: xr.DataArray) -> "MSv4Node":
        """
        New node with the data of the variable of a data group role
        replaced, after checking it is on the same coordinates.
        """
        current = self._tree.ds[self._data_group[role]]
        label = role.replace("_", " ").capitalize()
        if set(data.dims) != set(current.dims):
            raise ValueError(
                f"{label} dims {data.dims} do not match {current.dims}"
            )
        data = data.transpose(*current.dims)
        for dim in current.dims:
            if dim in data.coords and not np.array_equal(
                data[dim].values, current[dim].values
            ):
                raise ValueError(f"{label} {dim} coordinate differs")

        return self._with_dataset(
            self._tree.to_dataset().assign(
                {current.name: current.copy(data=data.data)}
            )
        )


def _station_layout(tree: xr.DataTree) -> dict[str, np.ndarray]:
    """
    Station layout needed by EveryBeam, from any MSv4 node.

    Used by :attr:`MSv4Node.station_layout`, and for nodes not selected
    with a single data group, e.g. by
    :meth:`~.processing_set.ProcessingSet.station_layout`.

    Raises
    ------
    ValueError
        If the node has no ``phased_array_xds``.
    """
    if "phased_array_xds" not in tree.children:
        raise ValueError(
            f"MSv4 node {tree.name} has no phased_array_xds, which is "
            "required to create the EveryBeam telescope"
        )

    antenna = tree["antenna_xds"].ds
    phased_array = (
        tree["phased_array_xds"]
        .ds.sel(antenna_name=antenna.antenna_name)
        .transpose("antenna_name", "element_id", ...)
    )

    return dict(
        station_names=antenna.antenna_name.values,
        positions=antenna.ANTENNA_POSITION.values,
        coordinate_axes=phased_array.PHASED_ARRAY_COORDINATE_AXES.values,
        element_offsets=phased_array.PHASED_ARRAY_ELEMENT_OFFSET.values,
        element_flags=phased_array.PHASED_ARRAY_ELEMENT_FLAG.values,
    )
