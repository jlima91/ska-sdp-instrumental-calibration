from typing import Annotated, Literal

from pydantic import Field
from ska_sdp_piper.piper import CLIArgument, ConfigurableStage

from ..data_managers.data_export import export_gaintable_to_h5parm
from ..plot import plot_curve_fit, plot_flag_gain
from ..qa_metrics.repository.gain_fits import export_gain_fits_to_zarr
from ..qa_metrics.repository.manifest_schema import ManifestSchema
from ..scheduler import delayed
from ..xarray_processors.gain_flagging import (
    flag_on_gains,
    log_flaging_statistics,
)
from ._utils import get_derived_path, get_gaintables_path, get_plots_path
from .configuration_models import PlotFlagGainConfig


@ConfigurableStage(name="flag_gain", optional=True)
def flag_gain_stage(
    _upstream_output_,
    _qa_dir_,
    export_qa_data: Annotated[bool, CLIArgument],
    plot_config: Annotated[
        PlotFlagGainConfig,
        Field(description="Plot options", default_factory=PlotFlagGainConfig),
    ],
    soltype: Annotated[
        Literal["phase", "amplitude", "amp-phase", "real-imag"],
        Field(description="Solution type."),
    ] = "amplitude",
    order: Annotated[
        int,
        Field(
            description=(
                "Order of the complex polynomial envelope of the phasor "
                "model fitted during detrending."
            )
        ),
    ] = 3,
    apply_flag: Annotated[
        bool,
        Field(
            description=(
                "Set flagged gains to 0. Their weights are always set to 0."
            )
        ),
    ] = True,
    skip_cross_pol: Annotated[
        bool,
        Field(description="Cross polarizations is skipped when flagging"),
    ] = True,
    max_ncycles: Annotated[
        int,
        Field(description="Max number of independent flagging cycles"),
    ] = 5,
    n_sigma: Annotated[
        float,
        Field(
            description="""Flag values greater than n_sigma * sigma_hat.
            Where sigma_hat is 1.4826 * MedianAbsoluteDeviation."""
        ),
    ] = 12.0,
    n_sigma_rolling: Annotated[
        float,
        Field(
            description="""Do a running rms and then flag those regions
            that have a rms higher than
            n_sigma_rolling * 1.4826 * median(rmses). Disabled when 0."""
        ),
    ] = 0.0,
    window_size: Annotated[
        int,
        Field(description="Window size for running rms"),
    ] = 11,
    normalize_gains: Annotated[
        bool,
        Field(
            description=(
                "Normalize the amplitudes in the curve fit plot. "
                "Does not affect flagging."
            )
        ),
    ] = False,
):
    """
    Performs flagging on gains and updates the weight.

    Parameters
    ----------
         _upstream_output_: dict
            Output from the upstream stage
        _qa_dir_ : str
            Directory path where the diagnostic QA outputs will be written.
        plot_config: PlotConfig
            Plotting options.
        soltype: str
            Solution type to flag.
            Can be "real-imag", "phase", "amplitude" or "amp-phase".
        order : int
            Order of the complex polynomial envelope of the phasor
            model fitted during detrending.
        apply_flag: bool
            Set flagged gains to 0. Their weights are always set to 0.
        skip_cross_pol: bool
            Cross polarizations is skipped when flagging.
        max_ncycles: int, optional
            Max number of independent flagging cycles, by default 5.
        n_sigma: float, optional
            Flag values greater than n_sigma * sigma_hat.
            Where sigma_hat is 1.4826 * MedianAbsoluteDeviation
            Defaulted to 12
        n_sigma_rolling: float, optional
            Do a running rms and then flag those regions that have a rms
            higher than n_sigma_rolling * 1.4826 * median(rmses).
            Defaulted to 0 (disabled)
        window_size: int, optional
            Window size for the running rms, by default 11.
        normalize_gains: bool
            Normalize the amplitudes in the curve fit plot.
            Does not affect flagging.
        export_qa_data: bool
            Export intermediate gain solution.

    Returns
    -------
        dict
            Updated upstream_output with gaintable
    """

    initialtable = _upstream_output_.gaintable
    prefix = _upstream_output_.ms_prefix

    call_counter_suffix = ""
    if call_count := _upstream_output_.get_call_count("gain_flag"):
        call_counter_suffix = f"_{call_count}"

    gaintable, fits = flag_on_gains(
        initialtable,
        soltype,
        order,
        max_ncycles,
        n_sigma,
        n_sigma_rolling,
        window_size,
        skip_cross_pol,
        apply_flag,
    )

    log_flaging_statistics(
        gaintable.CALPARAM_WEIGHT,
        initialtable.CALPARAM_WEIGHT,
    )

    if plot_config.gain_flag_plot:
        path_prefix = get_plots_path(
            _qa_dir_, f"{prefix}/gain_flagging{call_counter_suffix}"
        )

        plot_flag_gain(
            gaintable,
            path_prefix,
            figure_title="Gain Flagging",
        )

    if plot_config.curve_fit_plot:
        path_prefix = get_plots_path(
            _qa_dir_, f"{prefix}/curve_fit_gain{call_counter_suffix}"
        )

        plot_curve_fit(
            gaintable,
            fits,
            soltype,
            path_prefix,
            normalize_gains,
            figure_title="Curve fit of Gain Flagging",
        )

    if export_qa_data:
        gaintable_file_path = get_gaintables_path(
            _qa_dir_,
            f"{prefix}/gain_flag{call_counter_suffix}.gaintable.h5parm",
        )

        delayed(export_gaintable_to_h5parm)(gaintable, gaintable_file_path)

        fits_file_path = get_derived_path(
            _qa_dir_,
            f"{prefix}/gain_fit_flag{call_counter_suffix}.zarr",
        )

        # Fit config is stored as attrs so the diagnostic process can
        # interpret the fits; values must be JSON-serialisable for zarr.
        delayed(export_gain_fits_to_zarr)(
            fits,
            gaintable,
            fits_file_path,
            attrs={
                "soltype": soltype,
                "normalize_gains": int(normalize_gains),
            },
        )

        _upstream_output_.run_metadata.add_for_field(
            _upstream_output_.field_id,
            ManifestSchema.FLAGGING.GAIN_FITS,
            fits_file_path,
            prefix=prefix,
        )

        _upstream_output_.run_metadata.add_for_field(
            _upstream_output_.field_id,
            ManifestSchema.FLAGGING.GAINTABLE,
            gaintable_file_path,
            prefix=prefix,
        )

    _upstream_output_["gaintable"] = gaintable
    _upstream_output_.increment_call_count("gain_flag")

    return _upstream_output_
