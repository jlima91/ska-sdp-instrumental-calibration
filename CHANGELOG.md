# Changelog

## main

1. Use uv instead of Poetry to manage dependencies and build the package, and Ruff instead of black, isort, flake8 and pylint for formatting and linting. See the [Developer Guide](DEVELOPMENT.md) to set up the environment.
2. Restructure the documentation navigation into Cookbook, Pipeline Overview, Changelog, Installation, Tutorial, How-to Guides and Reference sections. The installation and CLI usage sections of the README move to the new Installation (`installation.html`) and Quickstart (`cli_usage.html`) pages, and the development environment setup instructions move to How-to Guides. The pages under How-to Guides now have "How to ..." titles.
3. Add the `qa-metric` subcommand, which writes the bandpass QA metric HTML report of an INST run: `ska-sdp-instrumental-calibration qa-metric --output <output-dir>`, or `--sdm-path <sdm>` for the latest INST run in the SDM. One report is written per measurement set of each field, as `<qa-dir>/qa-reports/<ms-prefix>/index.html`, with these sections:
    - Metadata summary: the input measurement sets, output folder, observation parameters, the stations, and the UV coverage plot of the field.
    - Flagging statistics: per station, the gain solutions that cannot be solved before calibration (from the initial bandpass gaintable) and those flagged by `flag_gain`, with the totals.
    - Bandpass fit: per station, the phase and gain amplitude fit quality in X and Y; stations below the acceptable thresholds are highlighted.
    - Cable delays: per station, the median X and Y delay of the delay tables, in nanoseconds.

    The table sections link to a plots page: the gain flagging, delay and bandpass plots are drawn by the report, in parallel, one process per CPU available to the run. A section whose products are missing or unreadable shows its error instead of its content, and the other sections are still reported.
4. `qa-metric` options:
    - `--acceptable-phase-fit-threshold` and `--acceptable-gain-fit-threshold` set the fit quality below which a station fails the bandpass fit. Both default to 0.75.
    - `--fail-on-error` exits with a non-zero status, listing each failed report, if a section cannot be built, a station fails the fit thresholds, a report cannot be written, or the plots cannot be drawn. By default these are only logged.
5. The pipeline records the products the QA report needs in `run_metadata.json` in its QA directory, and writes the gain fits of `flag_gain` to `derived/` next to the intermediate gaintables. Adds the `jinja2` dependency.
6. **Breaking:** the `export_gaintable` option of the `bandpass_initialisation`, `bandpass_calibration`, `delay_calibration`, `flag_gain`, `generate_channel_rm` and `smooth_gain_solution` stages is removed. The intermediate data products, needed by the QA report, are exported with the new `--export-intermediate-data` run option, on by default; `--no-export-intermediate-data` turns them off, and no QA report can then be built for the run. Remove `export_gaintable` from existing configs.
7. **Changed:** the stage plots are off by default; the QA report draws the gain flagging, delay and bandpass plots instead: `plot_table` of `plot_config` (including `smooth_gain_solution`), `plot_rm` of `plot_rm_config`, and `curve_fit_plot` and `gain_flag_plot` of `flag_gain` now default to `false`. Set them to `true` for the old behaviour.
8. **Breaking:** the `load_data` stage of the calibrator pipeline reads MSv2 inputs in place, as MSv4, and also accepts Processing Sets. It no longer writes a zarr copy to `.cache`. Its `cache_directory`, `ntimes_per_ms_chunk`, `ack` and `weightcolumn` parameters are removed, `data_desc_id` is renamed to `ddi_id`, and `datacolumn` is replaced by `data_group` (`DATA`, `CORRECTED_DATA` and `MODEL_DATA` are now `base`, `corrected` and `model`). `field_name`, `spw_name` and `scan_intents` are added. Weights are read from `WEIGHT_SPECTRUM` when the MSv2 has this column, else from `WEIGHT`; a `WEIGHT_SPECTRUM` column without data is an error. The `target_load_data` stage is unchanged.
9. **Breaking:** the `export_visibilities` stage of the calibrator pipeline writes Processing Sets (`<name>.ps.zarr`) by default, instead of MSv2. Set its new `export_format` parameter to `ms` or `both` to export MSv2.
10. The `external_tec_fits` option of `generate_channel_rm` needs an MSv2 input with the array centre (`OBSERVATION::ARRAY_CENTER`). Processing Sets do not have it.


## 2.1.0

1. `clean-with-gains` also accepts `--help`, like the other utility tools.
2. Fix the `flag_gain` stage:
    - A fully flagged antenna no longer crashes the stage.
    - `soltype: real-imag` no longer fails with "assignment destination is read-only". It now uses the same phasor fit as the other soltypes instead of a 3-channel running median, which flagged most channels of clean gains with a delay.
    - `soltype: real-imag` is pre-flagged on the gain amplitude instead of the real and imag parts separately, which doubled the false flags on clean, near-constant gains.
    - NaN or infinite gains are flagged instead of crashing the fit.
    - Negative delays are fitted correctly; the initial guess used to drop their sign.
    - Phases either side of ±180° are no longer flagged as outliers. Residuals are wrapped, and the pre-flag measures phases about their circular median with wrapped deviations; its linear median flagged about half of the clean channels of a phase centred on ±180°.
    - The phasor model is fitted on a centred, scaled frequency axis, so the fit no longer runs out of function evaluations.
    - The rolling RMS ignores flagged channels instead of blanking out their neighbours.
    - The flagging statistics count flags in every polarization, not only XX.
    - With `normalize_gains`, the curve fit plot scales the fit like the data.
3. `normalize_gains` in `flag_gain` only affects the curve fit plot, and is removed from `flag_on_gains`.
4. `generate_channel_rm` keeps the flags of its input gaintable. It re-solves from a reset table, which used to drop every flag set by the bandpass solver and `flag_gain`, so the exported gaintable had none. Flags are applied per Jones matrix: if any polarization is flagged, all four get zero weight and keep their input gains, so no partly flagged Jones (e.g. flagged diagonals with unflagged cross-pols carrying the rotation) is exported.
5. The `generate_channel_rm` bandpass stages plot is written again when the reference antenna has flagged (zeroed) gains. Those channels are left blank instead of failing the plot with "Singular matrix".
6. Add the `external_tec_fits` option to `ionospheric_delay`. When set to an OSKAR TEC-screen FITS file, the ionospheric gains are computed from the screen instead of being solved from the visibilities. It needs the array centre (`OBSERVATION::ARRAY_CENTER`) of the MS, so visibility caches (`cache_directory`) written by earlier versions must be regenerated to use it.
7. Add the `external_tec_fits` option to `generate_channel_rm`. When set, each station's rotation measure is computed from the OSKAR TEC screen and the IGRF-14 geomagnetic field instead of being estimated from the bandpass gains. The RM spectrum plot is skipped in this mode. Adds the `ppigrf` dependency.
8. Make the `generate_channel_rm` RM estimate robust:
    - The rotation angle per channel is taken from one circular-hand product instead of unwrapping each hand along frequency, so noisy or flagged channels no longer corrupt their neighbours.
    - The peak is refined with a bounded search instead of `curve_fit`, which could fail to converge.
    - Flagged and non-finite channels are left out of the fit, and NaN gains no longer crash the stage.
    - Stations with no peak above `peak_threshold`, the reference antenna and fully flagged stations get an RM of 0.
    - The RM search grid no longer depends on the channel order (descending frequencies gave an empty grid).
9. Add the `max_rm` option to `generate_channel_rm`, the upper limit on the absolute RM searched. It defaults to 50 rad/m^2; before, the limit followed from the channel spacing, which gave very large search grids for narrow channels. Set it to `null` for the old behaviour.
10. `plot_rm_config.station` in `generate_channel_rm` defaults to `null`, which plots the station with the largest absolute RM relative to the reference antenna. It used to default to station 0.
11. Fix the RM plots: a station name as `refant` no longer crashes the stage, and the imaginary parts in the bandpass stages and RM plots are taken from the right indices.
12. Log the time taken to build and compute the dask graph.
13. **Changed:** `scripts/user/inst.sh` keeps all files of a run in `--output-dir`, which is now the working directory of the pipeline:
    - `--output-dir` defaults to `$PWD/inst-run` instead of `$PWD/output`.
    - Pipeline outputs go to `<output-dir>/output/`, reports to `<output-dir>/reports/`.
    - `captured.log`, the slurm output file and the slurm job details go to `<output-dir>/logs/`.
    - `--memory-per-worker` defaults to `auto` instead of `16GB`.
    - Relative input paths are made absolute.
14. `scripts/dev/run.sh` is renamed `scripts/dev/run_inst.sh`.
15. Rework the documentation: the Calibration Flow page is now Pipeline Flow (`pipeline_flow.html`), with draw.io diagrams of every stage, and a new Running the Pipeline page describes the helper scripts and dask setups.

## 2.0.0

1. Add support `auto` for `nchannels_per_chunk` in `load_data` stage.
2. Update `ska-sdp-exec-piper` to 2.3.1. The dask report is now written as `dask_performance_report.html` in the QA directory, and new dask cluster options (`--[no-]create-dask-cluster`, `--workers-per-node`, `--threads-per-worker`) are available.
3. Require `ska-sdp-datamodels >= 3.1` and `ska-sdp-func-python >= 2`. The sky model is now held as a datamodels `SkyModel` of `SkyComponent`s.
4. **Breaking:** the LSM CSV sky model (`lsm_csv_path`, and `sky/<field_id>/sky_model.csv` in SDM mode) must start with a `CATALOGUE_METADATA_*` header (at least `VERSION`, `CATALOGUE_NAME` and `UPLOADED_AT`). Older CSVs without it fail to load; regenerate them with `oskar-to-ska-lsm` or `gleam-to-ska-lsm`.
5. **Breaking:** a missing `gleamfile` or `lsm_csv_path` now raises `FileNotFoundError`. A missing `gleamfile` no longer falls back to a unit point source at the phase centre, and a missing CSV no longer raises `ValueError`.
6. The exported sky model CSV now includes the catalogue metadata header, so it can be fed back to the pipeline as `lsm_csv_path`.
7. Add the `gleam-to-ska-lsm` script, which converts the GLEAM-EGC catalogue to an SKA LSM CSV. `oskar-to-ska-lsm` now writes the metadata header, with new `--catalogue-name`, `--catalogue-version`, `--description` and `--author` options.
8. Remove `Component`, `generate_lsm_from_csv`, `generate_lsm_from_gleamegc`, `export_lsm_to_csv` and `ComponentConverters` from `data_managers.sky_model`. `GlobalSkyModel.components` is replaced by `GlobalSkyModel.sky_model`, and GLEAM files are read with `read_gleamegc`, which returns a `SkyModel`.
9. **Breaking:** the sky model converter scripts moved to the new `inst_cli_tools` package, are installed as console scripts, and are named after what they convert: `oskar-csv-converter` is now `oskar-to-ska-lsm`, and `gleam-csv-converter` is now `gleam-to-ska-lsm`.
10. Add the `ska-lsm-to-sourcedb` script, which converts an SKA LSM CSV to a sourcedb (makesourcedb) sky model, as read by DP3. The semi-axes are doubled to the FWHM that sourcedb expects.
11. Require `everybeam >= 0.9.1` and remove the OSKAR zenith beam scaling, which is 1 to machine precision with this version. The `scale` parameter of `Telescope.station_response` is removed.
12. Normalisation at the beam centre (`normalise_at_beam_centre` in `predict_vis`) now applies only to the initial gain solutions, `delay_calibration` and `bandpass_initialisation`, as in RCAL. The other bandpass calibration stages solve on the un-normalised vis and model vis, so the exported bandpass is the physical gain. The target calibration stages, `complex_gain_calibration` and `ionospheric_delay`, still solve on the normalised vis and model vis.
13. `normalise_at_beam_centre` in `predict_vis` also accepts `"vis"` or `"modelvis"`, to normalise only the vis or only the model vis. `true` (the default) still normalises both and `false` neither.
14. Remove the unused `ska-sdp-func` optional dependency and its `ska-sdp-func` extra.
15. **Breaking:** remove the `visibility_key` parameter of `complex_gain_calibration`. It always solves on `vis`, normalised at the beam centre when `predict_vis` provides it, so the vis and model vis stay on the same scale. Remove `visibility_key` from existing `complex_gain_calibration` configs.

## 1.5.0

1. Use `create_telescope` for beam modeling.
2. Vectorise station response across frequency, time and stations
3. Explicit dependency on everybeam >= v0.8.4

## 1.4.2

1. Update benchmarking script to align with latest pipeline.
2. Update development instructions.

## 1.4.1

1. Update all main dependencies. Added limits for breaking dependencies.

## 1.4.0

### Features

1. Delay Calibration with delays derived from visibilities.
2. Remove `ionospheric-delay-calibration` from default Instrumental Calibration workflow
2. Plot gains and leakages separately for gaintables.

### Performance Fixes

1. Fix duplicate HGL computes introduced due to dask workflow changes
2. Fix predict visibility redundant computation on time axis introduced due to chunking on time.
3. Migrate all `map_block` calls to `apply_ufunc`.

### Bug fixes

1.  Fix cross-pol export in export gaintable
2.  Fix issue with flag-gains where the weights became exponentialy large due to recursive weight updates.

## 1.3.0

### Features

1. Improve styling of the QA plots

### Bug fixes

1. Fix padding indices in delay calibration
2. Ensure that delay_calibration stage does not apply the delay twice to the gaintable
3. Fix export h5param function to make it more compatible with DP3
4. Simplify ionospheric solver to only solve XX and YY polarisations
5. SKB-1313: INST gain phase plots are not corrected for a reference antenna

## 1.2.1

1. Update piper, sdp-func-python and sdp-datamodels dependencies	
	
## 1.2.0

### New Features & Enhancements

1. Add SDM support for inst. This introduces the concept of _qa_dir_ in stages planning on exporting diagnostic QA products. Field ID is used to differentiate MS files, and the same is used for obtaining sky model, and for exporting gaintables.
2. Update skymodel reader with datamodels 1.3.0.
3. Disable export visibilities stage by default.

### Bug Fixes

1. SKB-1311: Export crosspols if gain data is present.
2. SKB-1312: Disable delay stage by default.

## 1.1.0

### New Features & Enhancements

1. Multiple-MS Support: INST can accept multiple measurement sets (multiple scans for the same field) as input. This is available for both calibrator INST and target INST pipelines.

2. Updated the zernike_limit parameter to accept a list of integers instead of a single value.

### Bug Fixes

1. In `flag_gain` stage, resolve issues preventing the convergence of flagging cycle

1. Fixed a bug in the `load_data` stage to handle antenna baseline order in correct way

## 1.0.0

### Features

1. Update ionospheric solver functions to solve based on solution intervals

### Breaking

1. The `predict_visibility` stage accepts config `use_everybeam` as boolean instead
 of `beam_type` as string.
1. Use new LSM CSV Schema, adhereing to the data models from `ska-sdp-datamodels`.

### General

1. The modules which were deprecated in v0.8.0 are now removed. This includes some unused code, pipelines from PI25 (and corresponding notebooks).

## 0.8.0

### Breaking

1. Pass input visibilities (MSv2) as positional argument to the CLI instead of `--input` flag. Multiple inputs
 can be passed but only first one is used in pipelines. This change is made in all of the CLI pipelines.
2. Use SKA LSM CSV format instead of OSKAR csv format as input sky model.
3. Remove `mode` config parameter from `flag_gain` stage. Fix the mode basis of soltype.
4. Remove `solver` config parameter from complex_gain_calibration stage used for instrumental target calibration.
 Use `gain_substitution` as default solver. 

### General

1. Use AA0.5 strategy for benchmarking configuration.
2. Move processing and solver functions to ska-sdp-func-python library.
3. Add end-to-end integration test for INST CLI application

### Fixes

1. Fix issue with delay values being misinterpreted as RGB
2. Fix phase wrapping in gain flagging stage. Solution type is internally mapped with mode.

## 0.7.1

1. Remove `normalise_gains` option from solver configuration

2. Add support for numpy 2+

3. Fix optional stages being disabled issue, for experimental subcommand

## 0.7.0

### New features

1. Filtering of the visibility data based on baselines and uv distance values, before bandpass calibration starts

2. Flagging based on real and imaginary parts of the gaintable

3. Option to export the filtered sky model used for the prediction of visibilities, in a CSV file format.

### Configuration Changes

#### Stages

1. INST pipeline's default stage order is updated as per the AA0.5 strategy. Some of the stages are turned off by default.

2. A new `bandpass_initialisation` stage is added to initialize the gaintable before bandpass calibration.

#### Additions

1. `export_sky_model` in `predict_vis` : Option to export the filtered sky model

2. `element_response_model` in `predict_vis` : An option from everybeam to select the desired element response model.

3. `visibility_filters` in `bandpass_calibration` : Options to filter visibilities before bandpass calibration starts

#### Removals

1. `eb_coeffs` from `predict_vis`: It was used to pass path to [everybeam coefficients](https://git.astron.nl/RD/EveryBeam/-/tree/master/coeffs) to `everybeam` library. If coefficients must be passed, then the user must set `EVERYBEAM_DATADIR` environment variable before running the INST pipeline. If using spack package of `everybeam`, then `EVERYBEAM_DATADIR` is automatically set by spack after loading.

2. `soltype` in `flag_gain` : Value "both" is removed from allowed values. New allowed values are: "phase", "amplitude", "amp-phase", "real-imag"

3. `timeslice` from `run_solver_config` : For instrumental calibration, this parameters was unused. For complex gain calibration, the `timeslice` is passed via the `target_load_data` stage.


### Refactoring / Improvements

1. All functions have been re-organised into following packages:
   1. "numpy_processors": Work on numpy arrays and return numpy arrays
   2. "xarray_processors": Work on xarray dataarray/dataset instances (based on ska-sdp-datamodels).

2. Made `predict_vis` stage parallelizable across both time and frequency chunks

3. Distribute the rotation measure calculation across multiple dask tasks

## 0.6.0

### Added

- Ionospheric Delay calibration for calibrator.
- DI calibration for target:
  - Complex Gain Calibration
  - Ionospheric Delay Calibration

### Improved

- Dask computation for compute and checkpoint tasks.
- Refactored plot gaintable.

## 0.5.0

### Minor

- Include script to apply gains and generate fits image using `wsclean`
  and `dp3`
- Use XX = YY = 2I convention for predicting visibility from
  skycomponents
- Flagging based on the gain values
- Fix bug with plot labeling.
- Include pipeline validation notebooks for stage combinations

## 0.4.1

### Patch

- Fixed bug with incorrect beams computation

## 0.4.0

### Breaking

- The configuration schema (YAML) has changed for many stages. Some
  notable changes:

  - `load_data` stage now has parameters corresponding to the conversion
    from MSv2 to Zarr, like `nchannels_per_chunk`,
    `ntimes_per_ms_chunk`, `cache_directory`.
  - Ineffective parameters like `reset_vis`, `jones_type`,
    `export_model_vis`, `flagging` are removed.
  - `fchunk` parameter is removed, as we expect the entire pipeline to
    work with consistent chunksizes for all dimensions, from start till
    finish.

  Please refer to the `stage_config` page.

- For distributed run using dask workers, the workers must have a
  resource called `process`. Please refer to the
  [How to run the pipeline](https://developer.skao.int/projects/ska-sdp-instrumental-calibration/en/latest/running_pipeline.html)
  page to understand the usage.

### Added

- Support providing antenna names (along with indices) for config
  parameters which refer to a antenna, like `refant` or `station`

### Improvements

#### Reducing memory footprint by using zarr as input

- The pipeline will first convert the input MSv2 into a zarr file, which
  represents the `Visibility` data model.
- The zarr file will be chunked across frequency and time dimensions
  based on the parameters to `load_data` stage.
- Xarray operations like `map_blocks` work well with zarr format,
  minimising data which is loaded at a time to memory.
- The intermediate zarr files will be cached based on the name of MSv2,
  field id and data description id; and stored in user provided
  `cache_directory`. This will ensure that cached zarr files are re-used
  between multiple runs on the same input MSv2.

## 0.3.4

### Fixed

- Fixed issue with dask.array.float32 targeted at spack builds.

## 0.3.3

### Added

- Apply gaintable on visibility.
- Export corrected visibility and model visibility.

## 0.3.0

### Added

- Added Faraday Rotation into modular INST Pipeline.
- Introduced export_visibility stage which currently supports applying
  gaintable on visibilities.
- Added smooth gain solutions stage.
- Allow exporting intermediate gain solutions as h5parm file.

### Changed

- Improved differential Faraday rotation fits in model_rotations and
  associated updates to bandpass_polarisation.
- Made load_data stage as reorderable.
- Made model rotation dask compatible.
- Input configuration file schema is changed slightly for
  generate_channel_rm stage.

### Fixed

- Logging issue in LSM generation.

## 0.2.2

### Added

- Make metadata generation optional.

## 0.2.1

### Added

- Changed the way everybeam is called and added normalisation for OSKAR
  datasets.
- Functionality to use a csv file to generate the sky model.
- CLI installable using Piper.
- Instrument calibration pipeline as a collection of stages.
- Delay calibration stage.
- Ability to reorder stages.
- Generation of calibration plots.
- Generation of metadata file along with data products.
- Allow configuring csv based custom components.
- The way everybeam models are initialised for Low datasets has been
  updated.
- Normalisation has been simplified and updated for OSKAR simulations.

### Fixed

- Bug in pipeline_config for parameter fov.
- Bug in deconvolve_gaussian for circular Gaussian components.

## 0.1.6

### Added

- Discard unused polarisation dimensions before writing H5Parm file.
- H5Parm calibration solution output.

## 0.1.5

### Fixed

- After gaintable creation, run_solver resets the gaintable interval to
  include all times. This avoids a bug in
  create_gaintable_from_visibility.

### Changed

- Forced a single polarisation chunk during load_ms, to be consistent
  with other dimensions.

## 0.1.4

### Changed

- Forced a single time chunk during load_ms.

## 0.1.3

### Fixed

- Documentation badge.

## 0.1.2

### Changed

- LSM Component elliptical Gaussian parameter names have been updated.
- LSM Component parameter Fint200 has been replaced with flux and
  ref_freq.
- Pipeline argument "dask_cluster" replaced with
  "dask_scheduler_address", which accepts the cluster IP rather the the
  object.
- Station-dependent beam models are extracted from EveryBeam.
- Simulations and tests have been reduced to AA1 (from AA2).

## 0.1.1

### Added

- PipelineConfig class for pipelines.
- Pipelines can accept a user defined-dask cluster.
- Default values for a number of lsm Component variables.
- More options in create_demo_ms.
- .readthedocs.yaml file.

### Changed

- Pipelines can be called with a user-defined local sky model and the
  option of not using a beam model.
- Pipeline parameter eb_ms defaults to the input measurement set.
- A single baseline chunk is set in load_ms. This dimension requires
  modification and auto chunking can cause confusion.
- Pre-define work array in predict_from_components to avoid memory leak
  build up.
- Improvements to dask handling in dask_wrappers.

## 0.1.0

### Added

- Demo pipelines and notebooks. Documentation and unit tests.
- Functions to handle data-model confusion during xarray dask
  operations.
- Support for elliptical Gaussian sky components during predict.
- General calibration tasks with ask-enabled ingest, predict, solve and
  apply options.
- Pulled in content from ska-python-skeleton.
- Empty Python project directory structure.
