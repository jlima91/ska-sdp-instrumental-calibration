import numpy as np
from astropy.coordinates import SkyCoord

from ...data_managers.beams import BeamsFactory
from ...data_managers.sky_model import LocalSkyModel


class Predictor:
    """
    Base class for visibility predictors.

    This class provides a common interface for predicting model
    visibilities of a local sky model. Subclasses should implement the
    `predict` method for specific backends. This class also acts as a
    central registry, allowing for the dynamic retrieval and instantiation
    of predictor classes based on string identifiers.

    Parameters
    ----------
    **_ : dict
        Additional keyword arguments (ignored by the base class).

    Class Attributes
    ----------
    _predictors : dict
        A registry dictionary mapping unique predictor names (str) to their
        corresponding classes (type).

    Examples
    --------
    >>> predictor = Predictor.get_predictor("python")
    >>> modelvis = predictor.predict(uvw, time, frequency, ...)
    """

    _predictors = {}

    def __init__(self, **_):
        pass

    def __init_subclass__(cls, **kwargs):
        """
        Hook that runs when a new subclass is defined.

        Registers the subclass if it has a `_PREDICTOR_NAME_` attribute.
        """
        super().__init_subclass__(**kwargs)
        if hasattr(cls, "_PREDICTOR_NAME_"):
            cls._predictors[cls._PREDICTOR_NAME_] = cls

    def __repr__(self):
        return f"<{self.__class__.__name__} {vars(self)}>"

    @classmethod
    def get_predictor(cls, predictor="python", **kwargs):
        """
        Retrieve and instantiate a predictor by name.

        Parameters
        ----------
        predictor : str, optional
            The unique identifier of the predictor to instantiate.
            Default is "python".
        **kwargs
            Keyword arguments passed directly to the predictor's
            constructor.

        Returns
        -------
        Predictor
            An instance of the requested predictor class.

        Raises
        ------
        ValueError
            If the requested predictor name is not found in the registry.
        """
        if predictor not in cls._predictors:
            raise ValueError(
                f"{predictor} not defined."
                f" Supported predictors: {', '.join(cls._predictors)}"
            )
        return cls._predictors[predictor](**kwargs)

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
        Predict model visibilities (abstract method).

        This method defines the standard signature for all predictor
        implementations.

        Parameters
        ----------
        uvw : np.ndarray
            UVW coordinates. Shape: (time, baseline, spatial). Units: [m]
        time : np.ndarray
            Centroid time of each timeslot in MJD seconds. Shape: (time,).
        frequency : np.ndarray
            Channel centre frequencies. Shape: (freq,). Units: [Hz]
        channel_bandwidth : np.ndarray
            Channel widths. Shape: (freq,). Units: [Hz]
        local_sky_model : LocalSkyModel
            Sky components to predict, valid for this solution interval.
        beams_factory : BeamsFactory or None
            Factory of the station beams. If None, no beam is applied.
        station_rm : np.ndarray or None
            Station rotation measures. Shape: (ant,). If None, no Faraday
            rotation is applied.
        polarisation : np.ndarray
            Polarisations of the visibilities. Shape: (pol,).
        antenna1 : np.ndarray
            Indices of antenna 1 for each baseline. Shape: (baseline,).
        antenna2 : np.ndarray
            Indices of antenna 2 for each baseline. Shape: (baseline,).
        phasecentre : SkyCoord
            Phase centre of the observation.
        output_dtype : type
            Data type of the predicted visibilities.

        Returns
        -------
        np.ndarray
            Predicted visibilities. Shape: (time, baseline, freq, pol).

        Raises
        ------
        NotImplementedError
            This method must be overridden by subclasses.
        """
        raise NotImplementedError("predict not implemented")
