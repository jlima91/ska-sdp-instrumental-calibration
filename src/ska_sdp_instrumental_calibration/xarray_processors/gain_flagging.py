import logging
import warnings

import numpy as np
import xarray as xr
from numpy.exceptions import ComplexWarning
from scipy.optimize import curve_fit

from ..data_managers.schema.calibration_set import GainCalibrationSetXds
from ..data_managers.schema.polarization import jones_to_pol, pol_index
from ..numpy_processors._utils import stack_2x2
from ..scheduler import delayed
from ._utils import with_chunks

logger = logging.getLogger()

# Scale factor converting a median absolute deviation into an estimate of
# the standard deviation of normally distributed data.
MAD_TO_SIGMA = 1.4826

# NaN in both real and imaginary parts. np.nan cast to complex is nan+0j,
# whose imaginary part would look like a valid value of 0.
NAN_COMPLEX = complex(np.nan, np.nan)


def log_flaging_statistics(
    weights: xr.DataArray, initial_weights: xr.DataArray
):
    """
    Calculate and log the percentage of flagged data.

    A (time, frequency) sample of an antenna counts as newly flagged when
    the weight of any of its polarizations changed.

    Parameters
    ----------
    weights
        A dask-backed dataarray holding new weight values post flagging
        Dims: (time, antenna_name, frequency, polarization)
    initial_weights
        A dask-backed dataarray holding original weights pre flagging
        Dims: (time, antenna_name, frequency, polarization)
    """
    newly_flagged = (weights != initial_weights).any(dim="polarization")
    current_flagged = newly_flagged.sum(dim=["time", "frequency"])

    total_elements = (
        newly_flagged.sizes["time"] * newly_flagged.sizes["frequency"]
    )
    antna_percent_flagged = (current_flagged / total_elements) * 100

    @delayed
    def log_stats(_antenna_percnt_flags):
        min_percent = float(_antenna_percnt_flags.min())
        max_percent = float(_antenna_percnt_flags.max())
        median_percent = float(np.median(_antenna_percnt_flags))

        logger.info(
            f"Gain flagging: Statistics "
            f" min: {min_percent:.2f}%,"
            f" median: {median_percent:.2f}%,"
            f" max: {max_percent:.2f}%."
        )

    return log_stats(antna_percent_flagged)


def _is_usable_sigma(sigma) -> bool:
    """
    Whether a noise estimate can be used as a flagging threshold.

    A zero or non-finite sigma means the noise could not be estimated
    (e.g. constant data), and thresholding on it would flag arbitrary points.
    """
    return bool(np.isfinite(sigma) and sigma > 0)


class PhasorPolyFit:
    def __init__(self, order, freq):
        """
        Fits a phasor with a complex polynomial envelope to the gains.

        Parameters
        ----------
            order: int
                Order of the polynomial envelope.
            freq: Array
                Frequency axis (Hz).
        """
        self.order = order
        self.freq = freq

        # The model is fitted on a centred and scaled axis, t in [-1, 1].
        # Raw frequencies (~1e8 Hz) raised to the polynomial order make
        # the least-squares problem so ill-conditioned that the fit can
        # run out of function evaluations. Centring also decorrelates
        # the delay from the constant phase.
        self._centre = (np.max(freq) + np.min(freq)) / 2
        half_span = (np.max(freq) - np.min(freq)) / 2
        self._scale = half_span if half_span > 0 else 1.0

    def _to_fit_axis(self, x):
        """Map frequencies onto the centred, scaled fitting axis."""
        return (x - self._centre) / self._scale

    def fit(self, gains, flags, freq_guess):
        """
        Fit a phasor model with polynomial envelope.

        Parameters
        ----------
            gains: Array
                Complex gains. Values at flagged channels are ignored.
            flags: Array
                Flags for the gains.
            freq_guess: float or None
                Initial guess for the phasor frequency, in cycles per
                unit of the frequency axis (i.e. the delay, in seconds,
                for a frequency axis in Hz). Estimated from an FFT of the
                gains if None.

        Returns
        -------
            Tuple of the fitted model, evaluated at every channel, and
            the initial phasor frequency guess that was used.
        """
        mask = ~flags
        if mask.sum() < self.order + 2:
            return np.full_like(gains, NAN_COMPLEX, dtype=complex), freq_guess

        x = self.freq[mask]
        y = gains[mask]

        if freq_guess is None:
            dx = np.median(np.diff(x))
            fft_freqs = np.fft.fftfreq(len(x), dx)
            fft_power = np.abs(np.fft.fft(y - y.mean()))
            # Keep the sign: the model uses exp(+i 2 pi f x), which peaks
            # at +f in np.fft.fft, so a negative delay needs a negative f.
            freq_guess = fft_freqs[fft_power.argmax()]

        # Same phasor, in cycles per unit of the fitting axis
        t = self._to_fit_axis(x)
        t_freq_guess = freq_guess * self._scale

        env_mean = np.mean(y * np.exp(-1j * 2 * np.pi * t_freq_guess * t))
        p0 = [t_freq_guess, env_mean.real, env_mean.imag]

        for _ in range(self.order):
            p0.extend([0.0, 0.0])

        y_real = np.concatenate([y.real, y.imag])

        try:
            params, _ = curve_fit(
                self.real_wrapper,
                t,
                y_real,
                p0=p0,
                maxfev=10000,
            )
            model = self.phasor_envelope_model(
                self._to_fit_axis(self.freq), *params
            )
            return model, freq_guess

        except RuntimeError:
            logger.warning("Phasor fit failed, returning NaNs")
            return np.full_like(gains, NAN_COMPLEX, dtype=complex), freq_guess

    def phasor_envelope_model(self, x_arr, freq, *params):
        """
        Phasor model with polynomial envelope.

        Parameters
        ----------
            x_arr: Array
                Axis to evaluate the model on.
            freq: float
                Phasor frequency, in cycles per unit of x_arr.
            *params: (tuple[float])
                Real and imaginary parts of the polynomial coefficients,
                interleaved, lowest order first.
        Returns
        -------
            Phasor model array.
        """
        n_coeffs = len(params) // 2
        envelope = np.zeros_like(x_arr, dtype=complex)

        for n in range(n_coeffs):
            coeff = params[2 * n] + 1j * params[2 * n + 1]
            envelope += coeff * x_arr**n

        return envelope * np.exp(1j * 2 * np.pi * freq * x_arr)

    def real_wrapper(self, x_arr, *params):
        """
        Wrapper for curve_fit to handle complex y_arr.

        Parameters
        ----------
            x_arr: Array
                Axis to evaluate the model on.
            *params: (tuple[float])
                Fitting parameters.
        Returns
        -------
            A complex array disguised as a real-valued one.
        """
        result = self.phasor_envelope_model(x_arr, *params)
        return np.concatenate([result.real, result.imag])


def _wrap(angle):
    """Wrap angles in radians to [-pi, pi]."""
    return np.angle(np.exp(1j * angle))


def _circular_deviation(angle, valid):
    """
    Deviation of angles from their circular median, wrapped to [-pi, pi].

    A linear median of angles that straddle +/-pi lands on one side of the
    wrap, so the other side looks 2 pi away. The centre is instead taken as
    the direction of the mean phasor, refined by the median of the wrapped
    deviations about it, which is robust to outliers.

    Parameters
    ----------
        angle : ndarray
            Angles in radians.
        valid : ndarray
            Boolean mask of the angles to take the centre from.

    Returns
    -------
        ndarray
            Wrapped deviation of every angle from the centre.
    """
    centre = np.angle(np.nanmean(np.exp(1j * angle[valid])))
    centre += np.nanmedian(_wrap(angle[valid] - centre))
    return _wrap(angle - centre)


class MADFlagger:
    def __init__(self, n_sigma):
        """
        Flags outliers using the Median Absolute Deviation (MAD).

        Parameters
        ----------
            n_sigma: float
                Flag values greater than n_sigma * sigma_hat.
                Where sigma_hat is 1.4826 * MedianAbsoluteDeviation
        """
        self.n_sigma = n_sigma

    def pre_flag(self, arr, flags, angular=False):
        """
        Flag outliers using Median Absolute Deviation (MAD).

        Parameters
        ----------
            arr : ndarray
                Input array containing the data to be flagged.
                Not modified.
            flags : ndarray
                Boolean mask indicating which elements are flagged.
            angular : bool
                If True, ``arr`` holds angles in radians. Deviations are
                then wrapped to [-pi, pi] about a circular median, so
                angles either side of +/-pi are not seen as 2 pi apart.

        Returns
        -------
            ndarray
                Boolean mask where True indicates a new outlier based on
                n_sigma. Already flagged elements are never returned.
        """
        valid = ~flags
        no_flags = np.zeros_like(flags, dtype=bool)
        if not np.any(valid):
            return no_flags

        if angular:
            deviation = _circular_deviation(arr, valid)
        else:
            deviation = arr - np.nanmedian(arr[valid])

        sigma = MAD_TO_SIGMA * np.nanmedian(np.abs(deviation[valid]))
        if not _is_usable_sigma(sigma):
            return no_flags

        return valid & (np.abs(deviation) > (self.n_sigma * sigma))

    def flag(self, arr, flags):
        """
        Flag outliers of detrended data (residuals, assumed zero-centred).

        Parameters
        ----------
            arr: Array
                Diff of fit and gains. Not modified.
            flags: Array
                Boolean mask indicating which elements are flagged.

        Returns
        -------
            Tuple of the new flags (already flagged elements are never
            returned) and the estimated sigma.
        """
        valid = ~flags
        no_flags = np.zeros_like(flags, dtype=bool)
        if not np.any(valid):
            return no_flags, np.nan

        sigma = MAD_TO_SIGMA * np.nanmedian(np.abs(arr[valid]))
        if not _is_usable_sigma(sigma):
            return no_flags, sigma

        return valid & (np.abs(arr) > (self.n_sigma * sigma)), sigma


class RollingRMSFlagger:
    def __init__(self, n_sigma, window):
        """
        Flags regions of high rolling RMS.

        Parameters
        ----------
            n_sigma: float
                Flag channels whose rolling RMS is greater than
                n_sigma * 1.4826 * median(rolling RMS).
            window: int
                Odd window size of the rolling RMS.
        """
        if window % 2 != 1:
            raise ValueError("window_size must be odd")
        self.n_sigma = n_sigma
        self.window = window

    def _rms(self, data):
        """
        Calculate the rolling Root Mean Square (RMS) of the input data.

        NaN values are ignored: each window averages over its finite
        samples only, so a flagged channel does not blank out its
        neighbours.

        Parameters
        ----------
            data : ndarray
                The 1D input signal to process.

        Returns
        -------
            The rolling RMS values, padded to match the original data length.
            NaN where a window holds no finite sample.
        """
        half = self.window // 2
        kernel = np.ones(self.window)
        finite = np.isfinite(data)

        sum_sq = np.convolve(
            np.pad(np.where(finite, data, 0.0) ** 2, half, mode="reflect"),
            kernel,
            "valid",
        )
        count = np.convolve(
            np.pad(finite.astype(float), half, mode="reflect"),
            kernel,
            "valid",
        )

        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(count > 0, np.sqrt(sum_sq / count), np.nan)

    def flag(self, arr, flags):
        """
        Does flagging using rolling rms.

        Parameters
        ----------
            arr: Array
                Diff of fit and gains. Not modified.
            flags : ndarray
                Boolean mask indicating which elements are flagged.
        Returns
        -------
            Tuple of the new flags (already flagged elements are never
            returned) and the estimated sigma.
        """
        valid = ~flags
        no_flags = np.zeros_like(flags, dtype=bool)
        if not np.any(valid):
            return no_flags, np.nan

        rms = self._rms(np.where(flags, np.nan, arr))

        sigma = MAD_TO_SIGMA * np.nanmedian(rms[valid])
        if not _is_usable_sigma(sigma):
            return no_flags, sigma

        return valid & (rms > (self.n_sigma * sigma)), sigma


class GainFlagger:
    SOLTYPE = {
        "amplitude": lambda a: {"amp_fit": np.abs(a)},
        "phase": lambda a: {"phase_fit": np.angle(a)},
        "amp-phase": lambda a: {
            "amp_fit": np.abs(a),
            "phase_fit": np.angle(a),
        },
        "real-imag": lambda a: {
            "real_fit": a.real,
            "imag_fit": a.imag,
        },
    }

    # Components that are angles, whose residuals must be wrapped
    ANGULAR_COMPONENTS = {"phase_fit"}

    # Soltypes pre-flagged on the gain amplitude instead of their own
    # components. Testing the real and imag parts separately doubled the
    # false flags on clean, near-constant gains. Skipping the pre-flag let a
    # gross outlier (e.g. RFI) drag the first fit and flag clean channels.
    PRE_FLAG_ON_AMPLITUDE = {"real-imag"}

    def __init__(
        self,
        soltype: str,
        order: int,
        max_ncycles: int,
        n_sigma: float,
        n_sigma_rolling: float,
        window_size: int,
        freq: np.ndarray,
    ):
        """
        Generates gain flagger for given soltype and fitting parameters.

        Parameters
        ----------
        soltype
            Solution type to flag. Can be "amplitude", "phase",
            "amp-phase" or "real-imag".
        order
            Order of the complex polynomial envelope of the phasor
            model fitted during detrending.
        max_ncycles
            Max number of independent flagging cycles, by default 5.
        n_sigma
            Flag values greater than n_sigma * sigma_hat.
            Where sigma_hat is 1.4826 * MedianAbsoluteDeviation
        n_sigma_rolling
            Do a running rms and then flag those regions that have a rms
            higher than n_sigma_rolling * 1.4826 * median(rmses).
            Disabled when 0.
        window_size
            Window size for the running rms, by default 11.
        freq
            Frequency axis.
        """

        if n_sigma <= 0:
            raise ValueError("n_sigma must be greater than zero")

        if order < 0:
            raise ValueError("order must be zero or greater")

        self.freq = freq
        self.order = order
        self.max_ncycles = max_ncycles
        self.soltype_name = soltype
        self.soltype = self.SOLTYPE[soltype]
        self.fitter = PhasorPolyFit(order, freq)

        self.preflagger = MADFlagger(n_sigma)
        self.flaggers = [MADFlagger(n_sigma)]

        if n_sigma_rolling:
            self.flaggers.append(
                RollingRMSFlagger(n_sigma_rolling, window_size)
            )

    def _residuals(self, data_components, fit_components):
        """
        Residuals of the data components about the fitted components.

        Angular residuals are wrapped to [-pi, pi], so that a channel and
        its fit on either side of the +/-pi boundary are not seen as
        2 pi apart.
        """
        residuals = {}
        for key, fit in fit_components.items():
            diff = data_components[key] - fit
            if key in self.ANGULAR_COMPONENTS:
                diff = _wrap(diff)
            residuals[key] = diff
        return residuals

    def flag_dimension(
        self,
        gains: np.ndarray,
        weights: np.ndarray,
        antenna_name: str,
        receptor1_name: str,
        receptor2_name: str,
    ) -> tuple[np.ndarray, dict]:
        """
        Applies flagging to chunk of gaintable with detrending/fitting
        algorithm for the given gain and weight chunk.

        Parameters
        ----------
        gains
            Gain solutions. Shape: (freq,). Not modified.
        weights
            Weight of gains. Shape: (freq,)
        antenna_name
            Antenna name
        receptor1_name
            Receptor1 name. e.g. 'X'
        receptor2_name
            Receptor2 name. e.g. 'Y'

        Returns
        -------
            A tuple of the flags, and final fits of soltype.
        """
        # Zero weights and non-finite values can't be fitted: flag them
        flags = (weights == 0) | ~np.isfinite(weights) | ~np.isfinite(gains)

        freq_guess = None
        # Placeholder (all NaN) fits, returned if no fit is ever made
        last_fit_components = self.soltype(
            np.full_like(gains, NAN_COMPLEX, dtype=complex)
        )

        data_components = self.soltype(gains)

        if self.soltype_name in self.PRE_FLAG_ON_AMPLITUDE:
            pre_flag_components = {"amp_fit": np.abs(gains)}
        else:
            pre_flag_components = data_components

        for key, arr in pre_flag_components.items():
            flags |= self.preflagger.pre_flag(
                arr, flags, angular=key in self.ANGULAR_COMPONENTS
            )

        for cycle in range(self.max_ncycles):

            # Exit if everything is flagged
            if np.all(flags):
                break

            cycle_flags = np.zeros_like(flags, dtype=bool)
            cycle_sigma = None

            fit, freq_guess = self.fitter.fit(gains, flags, freq_guess)
            fit_components = self.soltype(fit)
            residuals = self._residuals(data_components, fit_components)
            last_fit_components = fit_components

            for arr in residuals.values():
                for flagger in self.flaggers:
                    temp_flags, sigma = flagger.flag(arr, flags)
                    cycle_flags |= temp_flags
                    if sigma is not None and not np.isnan(sigma):
                        cycle_sigma = sigma

            flags |= cycle_flags

            percent_flagged = 100.0 * np.count_nonzero(flags) / flags.size

            if not np.any(cycle_flags):
                logger.info(
                    "Converged at cycle %d: antenna=%s receptors=[%s,%s] "
                    "MAD=%.5f flagged=%.2f%% soltype=%s",
                    cycle + 1,
                    antenna_name,
                    receptor1_name,
                    receptor2_name,
                    cycle_sigma if cycle_sigma is not None else float("nan"),
                    percent_flagged,
                    self.soltype_name,
                )
                break

            logger.info(
                "Gain flagging cycle %d: antenna=%s receptors=[%s,%s] "
                "MAD=%.5f flagged=%.2f%% soltype=%s",
                cycle + 1,
                antenna_name,
                receptor1_name,
                receptor2_name,
                cycle_sigma if cycle_sigma is not None else float("nan"),
                percent_flagged,
                self.soltype_name,
            )

        return flags, last_fit_components


def _flag_wrapper_ufunc_(
    gains: np.ndarray,
    weights: np.ndarray,
    antenna_name: str,
    freq: np.ndarray,
    cfg: dict,
    receptor1_name: str,
    receptor2_name: str,
) -> tuple[np.ndarray, ...]:
    """
    This function acts as the bridge between the flag_on_gains which calls
    apply_ufunc, and the actual flaggers.

    Parameters
    ----------
    gains
        Gain solutions. Shape: (freq,).
    weights
        Weight of gains. Shape: (freq,).
    antenna_name
        Antenna name
    freq
        Frequency axis values. Shape: (freq,).
    cfg
        Named parameters passed to GainFlagger constructor
    receptor1_name
        Name of the first receptor
    receptor2_name
        Name of the second receptor

    Returns
    -------
        A variable length tuple of numpy arrays, containing:

        - New flags. Shape: (freq,). Dtype: bool
        - Curve fits corresponding to each solution (amp / phase / real / imag)
          Size of the tuple depends on how many type of fits were applied.
    """
    flagger = GainFlagger(freq=freq, **cfg)
    new_flags, fits = flagger.flag_dimension(
        gains,
        weights,
        antenna_name=antenna_name,
        receptor1_name=receptor1_name,
        receptor2_name=receptor2_name,
    )

    outputs = [new_flags]
    for key in fits:
        outputs.append(fits[key])

    return tuple(outputs)


def _fit_names(soltype: str):
    return {
        "amplitude": ["amp_fit"],
        "phase": ["phase_fit"],
        "amp-phase": ["amp_fit", "phase_fit"],
        "real-imag": ["real_fit", "imag_fit"],
    }[soltype]


def flag_on_gains(
    gaintable: GainCalibrationSetXds,
    soltype: str,
    order: int,
    max_ncycles: int,
    n_sigma: float,
    n_sigma_rolling: float,
    window_size: int,
    skip_cross_pol: bool,
    apply_flag: bool,
) -> tuple[GainCalibrationSetXds, dict[str, xr.DataArray]]:
    """
    Solves for gain flagging on gaintable for every receptor combination.
    Optionally applies the weights to the gains.

    Parameters
    ----------
        gaintable: GainCalibrationSetXds
            Gaintable from previous solution.
        soltype: str
            Solution type to flag.
            Can be "real-imag", "phase", "amplitude" or "amp-phase".
        order : int
            Order of the complex polynomial envelope of the phasor
            model fitted during detrending.
        max_ncycles: int
            Max number of independent flagging cycles, by default 5.
        n_sigma: float
            Flag values greater than n_sigma * sigma_hat.
            Where sigma_hat is 1.4826 * MedianAbsoluteDeviation
        n_sigma_rolling: float, optional
            Do a running rms and then flag those regions that have a rms
            higher than n_sigma_rolling * 1.4826 * median(rmses).
            Disabled when 0.
        window_size: int
            Window size for the running rms, by default 11.
        skip_cross_pol: bool
            Cross polarizations is skipped when flagging.
        apply_flag: bool
            Set flagged gains to 0. Their weights are always set to 0.

    Returns
    -------
        gaintable
            Updated gaintable. Weights are updated as per the flags
            and optionally gains are flagged.
        fits
            A mapping from fitting type (name) to the dataarray containing
            the fits value
    """
    original_chunks = gaintable.chunksizes
    gaintable = gaintable.chunk(time=1, antenna_name=1, frequency=-1)
    antenna_names_xdr = gaintable["antenna_name"]
    fit_names = _fit_names(soltype)

    cfg = dict(
        soltype=soltype,
        order=order,
        max_ncycles=max_ncycles,
        n_sigma=n_sigma,
        n_sigma_rolling=n_sigma_rolling,
        window_size=window_size,
    )

    output_core_dims = [["frequency"]] * (1 + len(fit_names))
    output_dtypes = [bool] + [np.float64] * len(fit_names)

    # Dictionaries to collect computed blocks
    flag_da_per_pol = dict()
    fits_per_fitnames_per_pol = {name: dict() for name in fit_names}

    # Iterate over each pol in gaintable
    # gaintable is assumed be of shape [..., 4] i.e. flattened 2x2 polarization
    for rec1idx, rec2idx in np.ndindex(2, 2):
        if skip_cross_pol and rec1idx != rec2idx:
            continue

        polidx = pol_index(rec1idx, rec2idx)
        pol = gaintable["polarization"][polidx].item()

        with warnings.catch_warnings():
            # apply_ufunc throws a false warning, when it detects that
            # one of the inputs (gain) has complex dtype, but outputs
            # are all non-complex values
            warnings.simplefilter("ignore", ComplexWarning)

            results = xr.apply_ufunc(
                _flag_wrapper_ufunc_,
                gaintable["CALPARAM_GAIN"][..., polidx],
                gaintable["CALPARAM_WEIGHT"][..., polidx],
                antenna_names_xdr,
                input_core_dims=[["frequency"], ["frequency"], []],
                output_core_dims=output_core_dims,
                output_dtypes=output_dtypes,
                vectorize=True,
                dask="parallelized",
                kwargs=dict(
                    freq=gaintable["frequency"].values,
                    cfg=cfg,
                    receptor1_name=pol[0],
                    receptor2_name=pol[1],
                ),
            )

        key = (rec1idx, rec2idx)
        flag_da_per_pol[key] = results[0].data
        for i, name in enumerate(fit_names, start=1):
            fits_per_fitnames_per_pol[name][key] = results[i].data

    # Assemble flags DataArray
    flags_da = jones_to_pol(
        stack_2x2(
            xx=flag_da_per_pol.get((0, 0)),
            xy=flag_da_per_pol.get((0, 1)),
            yx=flag_da_per_pol.get((1, 0)),
            yy=flag_da_per_pol.get((1, 1)),
        )
    )
    flags_xdr = xr.DataArray(
        flags_da,
        dims=gaintable["CALPARAM_WEIGHT"].dims,
        coords=gaintable["CALPARAM_WEIGHT"].coords,
    )
    gaintable = gaintable.assign(
        CALPARAM_WEIGHT=xr.where(flags_xdr, 0.0, gaintable["CALPARAM_WEIGHT"])
    )

    if apply_flag:
        gaintable = gaintable.assign(
            CALPARAM_GAIN=xr.where(flags_xdr, 0.0j, gaintable["CALPARAM_GAIN"])
        )

    # Assemble fits DataArrays
    fits: dict[str, xr.DataArray] = dict()
    for name in fit_names:
        fit_da = jones_to_pol(
            stack_2x2(
                xx=fits_per_fitnames_per_pol[name].get((0, 0)),
                xy=fits_per_fitnames_per_pol[name].get((0, 1)),
                yx=fits_per_fitnames_per_pol[name].get((1, 0)),
                yy=fits_per_fitnames_per_pol[name].get((1, 1)),
            )
        )
        fits[name] = xr.DataArray(
            fit_da,
            dims=gaintable["CALPARAM_WEIGHT"].dims,
            coords=gaintable["CALPARAM_WEIGHT"].coords,
        )

    return (
        with_chunks(gaintable, original_chunks),
        fits,
    )
