import numpy as np
import pytest
import xarray as xr
from mock import patch

from ska_sdp_instrumental_calibration.xarray_processors.gain_flagging import (
    GainFlagger,
    MADFlagger,
    PhasorPolyFit,
    RollingRMSFlagger,
    _fit_names,
    _flag_wrapper_ufunc_,
    flag_on_gains,
    log_flaging_statistics,
)

SOLTYPES = ["amplitude", "phase", "amp-phase", "real-imag"]
FREQ = np.linspace(100e6, 150e6, 256)


def _bandpass_gains(delay, noise=0.01, seed=0):
    """Smooth bandpass with a delay, plus complex gaussian noise."""
    rng = np.random.default_rng(seed)
    amplitude = 1 + 0.3 * (FREQ - 125e6) / 25e6
    gains = amplitude * np.exp(1j * (2 * np.pi * delay * FREQ + 0.3))
    return gains + noise * (
        rng.standard_normal(FREQ.size) + 1j * rng.standard_normal(FREQ.size)
    )


def _flagger(soltype, **kwargs):
    cfg = dict(
        soltype=soltype,
        order=3,
        max_ncycles=5,
        n_sigma=12.0,
        n_sigma_rolling=0.0,
        window_size=11,
        freq=FREQ,
    )
    cfg.update(kwargs)
    return GainFlagger(**cfg)


def _stack_pols(per_pol, pols=("XX", "XY", "YX", "YY")):
    """
    Stack per-pol (time, antenna_name, frequency) arrays the way
    apply_ufunc returns them: core dims (polarization, frequency) last.
    """
    return (
        xr.concat(per_pol, dim="polarization")
        .assign_coords(polarization=list(pols))
        .transpose("time", "antenna_name", "polarization", "frequency")
    )


def test_should_flag_gains_for_amplitude():
    soltype = "amplitude"
    order = 2
    n_sigma = 3.0
    max_ncycles = 1
    n_sigma_rolling = 0.0
    window_size = 3

    frequencies = np.arange(0, 1, 0.1)
    gains = np.arange(1, 2, 0.1) + 1j * np.arange(2, 1, -0.1)
    init_gains = gains.copy()
    gains[5] = 0 + 100j
    weights = np.ones(10)

    expected_weights = weights.copy()
    expected_weights[5] = 0
    expected_amp_fit = np.abs(init_gains)

    flagger_obj = GainFlagger(
        soltype=soltype,
        order=order,
        max_ncycles=max_ncycles,
        n_sigma=n_sigma,
        n_sigma_rolling=n_sigma_rolling,
        window_size=window_size,
        freq=frequencies,
    )

    flags, fits = flagger_obj.flag_dimension(gains, weights, None, None)

    updated_weights = weights.copy()
    updated_weights[flags] = 0

    np.testing.assert_allclose(
        fits["amp_fit"], expected_amp_fit, rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(updated_weights, expected_weights)


def test_should_flag_gains_for_both_phase_and_amplitude():
    soltype = "amp-phase"
    order = 2
    n_sigma = 4
    max_ncycles = 1
    n_sigma_rolling = 0.0
    window_size = 3

    frequencies = np.arange(0, 1, 0.1)

    gains = np.arange(1, 2, 0.1) + 1j * np.arange(2, 1, -0.1)
    init_gains = gains.copy()
    gains[5] = -200  # Outlier in both amp and phase
    gains[4] = -500j
    weights = np.ones(10)

    expected_weights = weights.copy()
    expected_weights[4] = 0
    expected_weights[5] = 0

    flagger_obj = GainFlagger(
        soltype=soltype,
        order=order,
        max_ncycles=max_ncycles,
        n_sigma=n_sigma,
        n_sigma_rolling=n_sigma_rolling,
        window_size=window_size,
        freq=frequencies,
    )

    flags, fits = flagger_obj.flag_dimension(gains, weights, None, None)

    updated_weights = weights.copy()
    updated_weights[flags] = 0

    expected_amp_fit = np.abs(init_gains)

    expected_phase_fit = np.angle(init_gains)

    np.testing.assert_allclose(updated_weights, expected_weights)
    np.testing.assert_allclose(
        fits["amp_fit"], expected_amp_fit, rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        fits["phase_fit"], expected_phase_fit, rtol=1e-5, atol=1e-6
    )


def test_should_flag_gains_for_real_imag():

    soltype = "real-imag"
    order = 2
    n_sigma = 4.0
    max_ncycles = 1
    n_sigma_rolling = 0.0
    window_size = 3
    frequencies = np.arange(0, 1, 0.1)
    gains = np.arange(1, 2, 0.1) + 1j * np.arange(2, 1, -0.1)
    init_gains = gains.copy()
    gains[5] = 100 + 100j

    weights = np.ones(10)

    expected_weights = weights.copy()
    expected_weights[5] = 0

    flagger_obj = GainFlagger(
        soltype,
        order,
        max_ncycles,
        n_sigma,
        n_sigma_rolling,
        window_size,
        frequencies,
    )

    flags, fits = flagger_obj.flag_dimension(
        gains,
        weights,
        antenna_name="a1",
        polarization="XY",
    )

    updated_weights = weights.copy()
    updated_weights[flags] = 0

    np.testing.assert_allclose(updated_weights, expected_weights)

    assert "real_fit" in fits
    assert "imag_fit" in fits
    assert "amp_fit" not in fits
    assert "phase_fit" not in fits

    real_fit = fits["real_fit"]
    imag_fit = fits["imag_fit"]

    assert real_fit.shape == gains.shape
    assert imag_fit.shape == gains.shape

    np.testing.assert_allclose(real_fit, init_gains.real, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(imag_fit, init_gains.imag, rtol=1e-5, atol=1e-6)


def test_should_throw_exception_if_nsigma_is_less_than_or_equal_to_zero():
    soltype = "real-imag"
    order = 1
    n_sigma = 0.0
    max_ncycles = 1
    n_sigma_rolling = 0.0
    window_size = 2
    frequencies = np.arange(0, 1, 0.1)
    with pytest.raises(ValueError, match="n_sigma must be greater than zero"):
        GainFlagger(
            soltype,
            order,
            max_ncycles,
            n_sigma,
            n_sigma_rolling,
            window_size,
            frequencies,
        )


def test_should_throw_exception_if_window_size_is_even():
    soltype = "real-imag"
    order = 1
    n_sigma = 3.0
    max_ncycles = 1
    n_sigma_rolling = 15.0
    window_size = 2
    frequencies = np.arange(0, 1, 0.1)
    with pytest.raises(ValueError, match="window_size must be odd"):
        GainFlagger(
            soltype,
            order,
            max_ncycles,
            n_sigma,
            n_sigma_rolling,
            window_size,
            frequencies,
        )


@patch(
    "ska_sdp_instrumental_calibration.xarray_processors."
    "gain_flagging.xr.apply_ufunc"
)
def test_should_perform_gain_flagging(apply_ufunc_mock):

    soltype = "amplitude"

    order = 1
    n_sigma = 3.0
    max_ncycles = 1
    n_sigma_rolling = 15.0
    window_size = 3

    nstations = 2
    nfreq = 5

    gain_data = np.ones((1, nstations, nfreq, 4)) + 1j
    antenna_coords = [f"{i}" for i in range(nstations)]
    freq_coords = np.linspace(1e8, 2e8, nfreq)

    dims = (
        "time",
        "antenna_name",
        "frequency",
        "polarization",
    )
    coords = {
        "time": [0],
        "antenna_name": antenna_coords,
        "frequency": freq_coords,
        "polarization": ["XX", "XY", "YX", "YY"],
    }

    gaintable = xr.Dataset(
        {
            "CALPARAM_GAIN": xr.DataArray(gain_data, coords=coords, dims=dims),
            "CALPARAM_WEIGHT": xr.DataArray(
                np.ones((1, nstations, nfreq, 4)),
                coords=coords,
                dims=dims,
            ),
            "configuration": xr.DataArray(
                np.arange(nstations),
                dims=("id",),
                coords={"names": ("id", antenna_coords)},
            ),
        }
    ).chunk({"frequency": 2})

    dims2 = ("time", "antenna_name", "frequency")
    coords2 = {
        "time": [0],
        "antenna_name": antenna_coords,
        "frequency": freq_coords,
    }

    weight_flag_1 = xr.DataArray(
        [
            [
                [False, False, False, True, False],
                [False, False, False, True, False],
            ]
        ],
        dims=dims2,
        coords=coords2,
    )

    amp_fit_1 = xr.DataArray(
        [[[0.1, 0.1, 0.1, 0.0, 0.1], [0.1, 0.1, 0.1, 0.0, 0.1]]],
        dims=dims2,
        coords=coords2,
    )

    weight_flag_2 = xr.DataArray(
        [
            [
                [False, True, False, False, False],
                [False, True, False, False, False],
            ]
        ],
        dims=dims2,
        coords=coords2,
    )

    amp_fit_2 = xr.DataArray(
        [[[0.3, 0.0, 0.3, 0.3, 0.3], [0.3, 0.0, 0.3, 0.3, 0.3]]],
        dims=dims2,
        coords=coords2,
    )

    # One call for all pols. Cross pols are skipped by the ufunc, which
    # returns False flags and zero fits for them.
    no_flag = xr.zeros_like(weight_flag_1)
    no_fit = xr.zeros_like(amp_fit_1)
    apply_ufunc_mock.return_value = (
        _stack_pols([weight_flag_1, no_flag, no_flag, weight_flag_2]),
        _stack_pols([amp_fit_1, no_fit, no_fit, amp_fit_2]),
    )

    result_gaintable, fits = flag_on_gains(
        gaintable,
        soltype,
        order,
        max_ncycles,
        n_sigma,
        n_sigma_rolling,
        window_size,
        skip_cross_pol=True,
        apply_flag=True,
    )

    apply_ufunc_mock.assert_called_once()
    call_kwargs = apply_ufunc_mock.call_args.kwargs
    assert call_kwargs["input_core_dims"] == [
        ["polarization", "frequency"],
        ["polarization", "frequency"],
        [],
    ]
    assert call_kwargs["kwargs"]["polarizations"] == ["XX", "XY", "YX", "YY"]
    assert call_kwargs["kwargs"]["skip_cross_pol"] is True

    assert "amp_fit" in fits
    assert "phase_fit" not in fits
    assert "real_fit" not in fits
    assert "imag_fit" not in fits

    assert fits["amp_fit"].shape == (1, nstations, nfreq, 4)

    np.testing.assert_allclose(
        fits["amp_fit"][0, :, :, 0].data,
        amp_fit_1.data[0],
    )
    np.testing.assert_allclose(
        fits["amp_fit"][0, :, :, 3].data,
        amp_fit_2.data[0],
    )
    np.testing.assert_allclose(fits["amp_fit"][..., 1].data, 0.0)
    np.testing.assert_allclose(fits["amp_fit"][..., 2].data, 0.0)

    expected_weight = np.ones((1, nstations, nfreq, 4), dtype=np.float64)
    expected_weight[:, :, 3, 0] = 0.0
    expected_weight[:, :, 1, 3] = 0.0
    np.testing.assert_allclose(
        result_gaintable.CALPARAM_WEIGHT.data, expected_weight
    )

    expected_gain = np.ones((1, nstations, nfreq, 4), dtype=np.complex128) + 1j
    expected_gain[:, :, 3, 0] = 0.0j
    expected_gain[:, :, 1, 3] = 0.0j
    np.testing.assert_allclose(
        result_gaintable.CALPARAM_GAIN.data, expected_gain
    )


@patch(
    "ska_sdp_instrumental_calibration.xarray_processors.gain_flagging"
    ".xr.apply_ufunc"
)
def test_should_perform_gain_flagging_without_apply(
    apply_ufunc_mock,
):
    soltype = "real-imag"
    order = 1
    n_sigma = 3.0
    max_ncycles = 1
    n_sigma_rolling = 15.0
    window_size = 3

    nstations = 2
    nfreq = 5

    gain_data = np.ones((1, nstations, nfreq, 4)) + 1j
    antenna_coords = [f"{i}" for i in range(nstations)]
    freq_coords = np.linspace(1e8, 2e8, nfreq)

    dims = (
        "time",
        "antenna_name",
        "frequency",
        "polarization",
    )
    coords = {
        "time": [0],
        "antenna_name": antenna_coords,
        "frequency": freq_coords,
        "polarization": ["XX", "XY", "YX", "YY"],
    }

    gaintable = xr.Dataset(
        {
            "CALPARAM_GAIN": xr.DataArray(gain_data, coords=coords, dims=dims),
            "CALPARAM_WEIGHT": xr.DataArray(
                np.ones((1, nstations, nfreq, 4)),
                coords=coords,
                dims=dims,
            ),
            "configuration": xr.DataArray(
                np.arange(nstations),
                dims=("id",),
                coords={"names": ("id", antenna_coords)},
            ),
        }
    ).chunk({"frequency": 2})
    original_chunks = gaintable.chunksizes

    dims_flag = ("time", "antenna_name", "frequency")
    coords_flag = {
        "time": [0],
        "antenna_name": antenna_coords,
        "frequency": freq_coords,
    }

    # Flags per pol, for both stations: one channel unflagged per pol
    flags_per_pol = [
        xr.DataArray(
            np.array([row, row], dtype=bool).reshape(1, nstations, nfreq),
            dims=dims_flag,
            coords=coords_flag,
        )
        for row in (
            [0, 1, 1, 1, 1],
            [1, 0, 1, 1, 1],
            [1, 1, 0, 1, 1],
            [1, 1, 1, 0, 1],
        )
    ]
    zero_fit = xr.DataArray(
        np.zeros((1, nstations, nfreq)), dims=dims_flag, coords=coords_flag
    )
    apply_ufunc_mock.return_value = (
        _stack_pols(flags_per_pol),
        _stack_pols([zero_fit] * 4),
        _stack_pols([zero_fit] * 4),
    )

    gaintable, fits = flag_on_gains(
        gaintable,
        soltype,
        order,
        max_ncycles,
        n_sigma,
        n_sigma_rolling,
        window_size,
        skip_cross_pol=False,
        apply_flag=False,
    )

    apply_ufunc_mock.assert_called_once()
    assert (
        apply_ufunc_mock.call_args.kwargs["kwargs"]["skip_cross_pol"] is False
    )

    expected_weights = np.array(
        [
            [
                [
                    [[1, 0], [0, 0]],
                    [[0, 1], [0, 0]],
                    [[0, 0], [1, 0]],
                    [[0, 0], [0, 1]],
                    [[0, 0], [0, 0]],
                ],
                [
                    [[1, 0], [0, 0]],
                    [[0, 1], [0, 0]],
                    [[0, 0], [1, 0]],
                    [[0, 0], [0, 1]],
                    [[0, 0], [0, 0]],
                ],
            ]
        ]
    ).reshape(1, nstations, nfreq, 4)

    np.testing.assert_array_equal(
        gaintable.CALPARAM_WEIGHT.data, expected_weights
    )
    np.testing.assert_allclose(gaintable.CALPARAM_GAIN.data, gain_data)

    assert "real_fit" in fits
    assert "imag_fit" in fits
    assert "amp_fit" not in fits
    assert "phase_fit" not in fits

    assert fits["real_fit"].shape == gaintable.CALPARAM_GAIN.shape
    assert fits["imag_fit"].shape == gaintable.CALPARAM_GAIN.shape
    assert gaintable.chunksizes == original_chunks


def test_phasor_polyfit_computes_freq_guess_when_none():

    freq = np.linspace(0, 1, 50)
    true_freq = 5.0
    gains = np.exp(1j * 2 * np.pi * true_freq * freq)
    flags = np.zeros_like(freq, dtype=bool)
    fitter = PhasorPolyFit(order=1, freq=freq)
    model, estimated_freq = fitter.fit(
        gains,
        flags,
        freq_guess=None,
    )

    assert estimated_freq is not None
    assert np.isclose(estimated_freq, true_freq, atol=1.0)
    assert np.all(np.isfinite(model))


@patch(
    "ska_sdp_instrumental_calibration.xarray_processors."
    "gain_flagging.logger"
)
@patch(
    "ska_sdp_instrumental_calibration.xarray_processors."
    "gain_flagging.curve_fit"
)
def test_phasor_polyfit_runtime_error_logged(curve_fit_mock, logger_mock):

    curve_fit_mock.side_effect = RuntimeError("fit failed")

    freq = np.linspace(0, 1, 20)
    gains = np.ones_like(freq, dtype=complex)
    flags = np.zeros_like(freq, dtype=bool)

    fitter = PhasorPolyFit(order=1, freq=freq)

    model, freq_guess = fitter.fit(gains, flags, freq_guess=None)

    curve_fit_mock.assert_called_once()

    logger_mock.warning.assert_called_once_with(
        "Phasor fit failed, returning NaNs"
    )
    assert np.all(np.isnan(model))


def test_real_imag_fit_is_finite_on_every_channel():
    gains = _bandpass_gains(20e-9)

    _, fits = _flagger("real-imag").flag_dimension(
        gains, np.ones(FREQ.size), "a1", "XY"
    )

    assert set(fits) == {"real_fit", "imag_fit"}
    assert np.all(np.isfinite(fits["real_fit"]))
    assert np.all(np.isfinite(fits["imag_fit"]))


@pytest.mark.parametrize("soltype", SOLTYPES)
def test_should_return_nan_fits_when_all_channels_are_flagged(soltype):
    flags, fits = _flagger(soltype).flag_dimension(
        np.ones(FREQ.size, dtype=complex), np.zeros(FREQ.size), "a1", "XX"
    )

    assert flags.all()
    assert list(fits) == _fit_names(soltype)
    for fit in fits.values():
        assert np.isnan(fit).all()


def test_flag_wrapper_handles_fully_flagged_antenna():
    cfg = dict(
        soltype="amp-phase",
        order=3,
        max_ncycles=5,
        n_sigma=12.0,
        n_sigma_rolling=0.0,
        window_size=11,
    )

    outputs = _flag_wrapper_ufunc_(
        np.ones((1, FREQ.size), dtype=complex),
        np.zeros((1, FREQ.size)),
        "a1",
        FREQ,
        cfg,
        polarizations=["XX"],
        skip_cross_pol=False,
    )

    # flags, then one array per fit (amp_fit, phase_fit)
    assert len(outputs) == 3
    assert all(output.shape == (1, FREQ.size) for output in outputs)
    assert outputs[0].all()


@pytest.mark.parametrize("soltype", SOLTYPES)
def test_should_not_modify_input_gains(soltype):
    gains = _bandpass_gains(20e-9)
    expected = gains.copy()
    # apply_ufunc(vectorize=True) passes read-only views
    gains.setflags(write=False)
    weights = np.ones(FREQ.size)
    weights[5] = 0

    flags, _ = _flagger(soltype).flag_dimension(gains, weights, "a1", "XX")

    np.testing.assert_array_equal(gains, expected)
    assert flags[5]


def test_should_flag_non_finite_gains():
    gains = _bandpass_gains(20e-9)
    gains[10] = np.nan
    gains[20] = np.inf

    flags, _ = _flagger("amplitude").flag_dimension(
        gains, np.ones(FREQ.size), "a1", "XX"
    )

    np.testing.assert_array_equal(np.where(flags)[0], [10, 20])


@pytest.mark.parametrize("delay", [100e-9, -100e-9])
def test_should_catch_outliers_for_positive_and_negative_delays(delay):
    gains = _bandpass_gains(delay)
    outliers = [40, 90, 130, 170, 220]
    # Too small to be pre-flagged: only a good fit catches these
    gains[outliers] *= 1.4

    flags, _ = _flagger("amplitude").flag_dimension(
        gains, np.ones(FREQ.size), "a1", "XX"
    )

    np.testing.assert_array_equal(np.where(flags)[0], outliers)


def test_phasor_polyfit_freq_guess_keeps_the_delay_sign():
    gains = np.exp(-1j * 2 * np.pi * 100e-9 * FREQ)

    _, freq_guess = PhasorPolyFit(order=1, freq=FREQ).fit(
        gains, np.zeros(FREQ.size, dtype=bool), freq_guess=None
    )

    assert freq_guess == pytest.approx(-100e-9, rel=0.01)


@pytest.mark.parametrize("seed", range(5))
def test_should_not_flag_clean_phases_wrapping_across_pi(seed):
    gains = _bandpass_gains(100e-9, noise=0.05, seed=seed)

    flags, _ = _flagger("phase").flag_dimension(
        gains, np.ones(FREQ.size), "a1", "XX"
    )

    assert not flags.any()


@pytest.mark.parametrize("soltype", ["phase", "amp-phase"])
@pytest.mark.parametrize("centre", [np.pi, np.pi - 0.05, -np.pi + 0.05])
@pytest.mark.parametrize("seed", range(3))
def test_should_not_flag_clean_phases_centred_on_pi(soltype, centre, seed):
    # Phase near +/-pi with no delay: about half the channels sit on each
    # side of the wrap. A linear median put the pre-flag centre on one side
    # and flagged most of the other (about 50%).
    rng = np.random.default_rng(seed)
    gains = np.exp(1j * (centre + 0.05 * rng.standard_normal(FREQ.size)))

    flags, _ = _flagger(soltype).flag_dimension(
        gains, np.ones(FREQ.size), "a1", "XX"
    )

    assert not flags.any()


def test_pre_flag_should_wrap_angles_about_circular_median():
    rng = np.random.default_rng(0)
    phase = np.angle(np.exp(1j * (np.pi + 0.05 * rng.standard_normal(256))))
    outliers = [10, 200]
    phase[outliers] = 0.0  # pi away from the centre
    flags = np.zeros(256, dtype=bool)
    flagger = MADFlagger(12.0)

    new_flags = flagger.pre_flag(phase, flags, angular=True)

    np.testing.assert_array_equal(np.where(new_flags)[0], outliers)
    # Treated as plain numbers, the wrapped half looks 2 pi away
    assert flagger.pre_flag(phase, flags).sum() > 50


def test_phase_residuals_are_wrapped():
    residuals = _flagger("phase")._residuals(
        {"phase_fit": np.array([3.1])}, {"phase_fit": np.array([-3.1])}
    )

    np.testing.assert_allclose(residuals["phase_fit"], 6.2 - 2 * np.pi)


@pytest.mark.parametrize("delay", [0.0, 100e-9])
@pytest.mark.parametrize("noise", [1e-4, 1e-2])
def test_should_flag_only_the_outlier_for_real_imag(delay, noise):
    gains = _bandpass_gains(delay, noise=noise)
    gains[100] += 30 * noise

    flags, _ = _flagger("real-imag").flag_dimension(
        gains, np.ones(FREQ.size), "a1", "XX"
    )

    np.testing.assert_array_equal(np.where(flags)[0], [100])


def test_should_pre_flag_real_imag_on_amplitude_only():
    gains = _bandpass_gains(0.0)
    flagger = _flagger("real-imag")

    with patch.object(
        flagger.preflagger,
        "pre_flag",
        wraps=flagger.preflagger.pre_flag,
    ) as pre_flag_mock:
        flagger.flag_dimension(gains, np.ones(FREQ.size), "a1", "XX")

    pre_flag_mock.assert_called_once()
    np.testing.assert_allclose(pre_flag_mock.call_args.args[0], np.abs(gains))


@pytest.mark.parametrize("seed", range(5))
def test_should_not_flag_clean_near_constant_gains_for_real_imag(seed):
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(FREQ.size) + 1j * rng.standard_normal(
        FREQ.size
    )
    gains = np.exp(0.3j) * (1 + 0.01 * noise)

    flags, _ = _flagger("real-imag").flag_dimension(
        gains, np.ones(FREQ.size), "a1", "XX"
    )

    assert not flags.any()


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("size", [1e2, 1e4])
def test_should_flag_only_a_gross_outlier_for_real_imag(seed, size):
    # Without a pre-flag the outlier drags the first fit, and the clean
    # channels it pulls away are flagged for good
    gains = _bandpass_gains(100e-9, seed=seed)
    outlier = np.random.default_rng(seed).integers(FREQ.size)
    gains[outlier] = size * (1 + 1j)

    flags, _ = _flagger("real-imag").flag_dimension(
        gains, np.ones(FREQ.size), "a1", "XX"
    )

    np.testing.assert_array_equal(np.where(flags)[0], [outlier])


def test_mad_flagger_does_not_flag_when_sigma_is_zero():
    arr = np.zeros(10)
    arr[3] = 1e-3
    flags = np.zeros(10, dtype=bool)

    new_flags, sigma = MADFlagger(3.0).flag(arr, flags)

    assert sigma == 0
    assert not new_flags.any()
    assert not MADFlagger(3.0).pre_flag(arr, flags).any()


def test_rolling_rms_flagger_catches_region_next_to_existing_flags():
    rng = np.random.default_rng(0)
    arr = 0.01 * rng.standard_normal(256)
    arr[100:110] = 0.5
    expected_arr = arr.copy()
    flags = np.zeros(256, dtype=bool)
    flags[[98, 112]] = True

    new_flags, _ = RollingRMSFlagger(3.0, 11).flag(arr, flags)

    np.testing.assert_array_equal(arr, expected_arr)
    assert new_flags[100:110].all()
    # Already flagged channels are not reported as new flags
    assert not new_flags[flags].any()


@pytest.mark.parametrize("soltype", SOLTYPES)
def test_flag_on_gains_runs_end_to_end_on_dask_data(soltype):
    nfreq = 64
    freq = np.linspace(100e6, 110e6, nfreq)
    rng = np.random.default_rng(0)
    gains = np.exp(1j * 2 * np.pi * 50e-9 * freq) + 0.01 * (
        rng.standard_normal((2, nfreq)) + 1j * rng.standard_normal((2, nfreq))
    )

    gain_data = np.zeros((1, 2, nfreq, 4), dtype=complex)
    gain_data[0, :, :, 0] = gains
    gain_data[0, :, :, 3] = gains
    # Outlier in amplitude and phase on antenna 1, XX
    gain_data[0, 1, 20, 0] *= 3 * np.exp(1j)

    weight_data = np.ones((1, 2, nfreq, 4))
    # Antenna 0 is fully flagged
    weight_data[0, 0] = 0

    dims = ("time", "antenna_name", "frequency", "polarization")
    coords = {
        "time": [0.0],
        "antenna_name": ["a0", "a1"],
        "frequency": freq,
        "polarization": ["XX", "XY", "YX", "YY"],
    }
    gaintable = xr.Dataset(
        {
            "CALPARAM_GAIN": xr.DataArray(gain_data, dims=dims, coords=coords),
            "CALPARAM_WEIGHT": xr.DataArray(
                weight_data, dims=dims, coords=coords
            ),
        }
    ).chunk(frequency=16)

    result, fits = flag_on_gains(
        gaintable,
        soltype,
        order=3,
        max_ncycles=5,
        n_sigma=12.0,
        n_sigma_rolling=0.0,
        window_size=11,
        skip_cross_pol=True,
        apply_flag=True,
    )

    expected_weight = weight_data.copy()
    expected_weight[0, 1, 20, 0] = 0
    np.testing.assert_array_equal(
        result.CALPARAM_WEIGHT.values, expected_weight
    )
    assert result.CALPARAM_GAIN.values[0, 1, 20, 0] == 0

    assert list(fits) == _fit_names(soltype)
    for fit in fits.values():
        assert fit.shape == gaintable.CALPARAM_GAIN.shape
        # The fully flagged antenna has no fit
        assert np.isnan(fit.values[0, 0, :, 0]).all()
        assert np.isfinite(fit.values[0, 1, :, 0]).all()


@pytest.mark.parametrize("skip_cross_pol", [True, False])
def test_flag_on_gains_should_skip_cross_pols_only_when_asked(skip_cross_pol):
    gains = _bandpass_gains(20e-9)
    gain_data = np.tile(gains[np.newaxis, np.newaxis, :, np.newaxis], 4)
    gain_data = gain_data.reshape(1, 1, FREQ.size, 4)
    # Outlier in the cross pol XY only
    gain_data[0, 0, 50, 1] *= 10
    weight_data = np.ones(gain_data.shape)

    dims = ("time", "antenna_name", "frequency", "polarization")
    coords = {
        "time": [0.0],
        "antenna_name": ["a0"],
        "frequency": FREQ,
        "polarization": ["XX", "XY", "YX", "YY"],
    }
    gaintable = xr.Dataset(
        {
            "CALPARAM_GAIN": xr.DataArray(gain_data, dims=dims, coords=coords),
            "CALPARAM_WEIGHT": xr.DataArray(
                weight_data, dims=dims, coords=coords
            ),
        }
    ).chunk(frequency=64)

    result, fits = flag_on_gains(
        gaintable,
        "amplitude",
        order=3,
        max_ncycles=5,
        n_sigma=12.0,
        n_sigma_rolling=0.0,
        window_size=11,
        skip_cross_pol=skip_cross_pol,
        apply_flag=True,
    )

    expected_weight = weight_data.copy()
    if skip_cross_pol:
        # Cross pols are not flagged and have zero fits
        np.testing.assert_array_equal(fits["amp_fit"].values[..., 1:3], 0.0)
    else:
        expected_weight[0, 0, 50, 1] = 0
        assert np.isfinite(fits["amp_fit"].values).all()
    np.testing.assert_array_equal(
        result.CALPARAM_WEIGHT.values, expected_weight
    )


@patch(
    "ska_sdp_instrumental_calibration.xarray_processors."
    "gain_flagging.logger"
)
def test_log_flaging_statistics_counts_flags_in_every_polarization(
    logger_mock,
):
    dims = ("time", "antenna_name", "frequency", "polarization")
    initial_weights = xr.DataArray(np.ones((1, 2, 4, 4)), dims=dims)
    weights = initial_weights.copy()
    # Antenna 0: one sample flagged in YY only
    weights[0, 0, 1, 3] = 0
    # Antenna 1: two samples flagged in XX
    weights[0, 1, :2, 0] = 0

    log_flaging_statistics(weights, initial_weights)()

    logger_mock.info.assert_called_once_with(
        "Gain flagging: Statistics "
        " min: 25.00%, median: 37.50%, max: 50.00%."
    )
