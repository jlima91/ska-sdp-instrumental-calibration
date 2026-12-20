from abc import ABC, abstractmethod

from ...data_managers.msv4 import MSv4Node


class VisibilityFilter(ABC):
    """
    Abstract base class for implementing specific visibility filters.

    Classes inheriting from this must define a `_FILTER_NAME_` attribute to be
    registered by the `VisibilityFilter` metaclass and implement the `filter`
    class method.
    """

    _data_filters = {}

    def __init_subclass__(cls, **kwargs):
        """
        Hook that runs when a new subclass is defined.

        Registers the subclass if it has a `_FILTER_NAME_` attribute.
        """
        super().__init_subclass__(**kwargs)
        if hasattr(cls, "_FILTER_NAME_"):
            cls._data_filters[cls._FILTER_NAME_] = cls

    @classmethod
    @abstractmethod
    def _filter(cls, filters: str, ms_xdt: MSv4Node):
        """
        Apply specific filtering logic to the dataset.

        This method must be overridden by subclasses to define the specific
        filtering behavior.

        Parameters
        ----------
        filters : str
            The filter expression or configuration string specific to this
            filter implementation.
        ms_xdt : MSv4Node
            The MSv4 node to apply the filter on.

        Returns
        -------
        xr.DataArray
            The updated visibility flag.
        """
        raise NotImplementedError("Filter function not implemented")

    @classmethod
    def filter(cls, filters: dict, ms_xdt: MSv4Node):
        """
        Apply a set of registered filters to the visibility dataset.

        Iterates through the provided dictionary of filters, looks up the
        corresponding strategy in the registry, and updates the dataset's flags

        Parameters
        ----------
        filters : dict
            A dictionary where keys correspond to registered filter names
            (defined via `_FILTER_NAME_` in subclasses) and values are the
            filter expressions or configurations to be passed to the specific
            filter implementation.
        ms_xdt : MSv4Node
            The input MSv4 node containing the data to be filtered.

        Returns
        -------
        MSv4Node
            The MSv4 node with the flags of its data group (e.g. ``FLAG``)
            updated. Filters are applied in turn, each one adding to the
            flags of the previous ones, so flagged data stays flagged.

        Raises
        ------
        ValueError
            If a key in the `filters` dictionary does not correspond to a
            registered filter strategy.
        """
        filters = {} if filters is None else filters

        for key, filter_expr in filters.items():
            if key not in cls._data_filters:
                raise ValueError(f"Strategy for {key} filter not known")

            if filter_expr is not None:
                ms_xdt = ms_xdt.with_flag(
                    cls._data_filters[key]._filter(filter_expr, ms_xdt)
                )

        return ms_xdt
