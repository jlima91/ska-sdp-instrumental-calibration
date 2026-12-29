# Quickstart

This tutorial shows how to use the pipelines from the command line: check that the CLI is available, generate a YAML config, and run the pipeline on a measurement set.

It starts with the instrumental calibration pipeline, then covers the target calibration pipelines and the utility tools installed with the package.

Before you start, install the pipeline using the steps in the [Installation Guide](installation.md).

To try the pipeline without your own data, go to the [`test.ms` example](#test-ms-example), which includes its own installation steps.

## Using the CLI for Instrumental Calibration pipeline

Once the pipeline is installed, you should be able to access its CLI with the `ska-sdp-instrumental-calibration` command.

Running `ska-sdp-instrumental-calibration --help` should show following output:

```text
usage: ska-sdp-instrumental-calibration [-h] [-V]
                                        {install-config,run,experimental,qa-metric}
                                        ...

options:
  -h, --help            show this help message and exit
  -V, --version         show program's version number and exit

subcommands:
  {install-config,run,experimental,qa-metric}
    install-config      Installs the default config at --config-install-path
    run                 Run the pipeline
    experimental        Allows reordering of stages via additional config section
    qa-metric           Generate the QA metric HTML report of INST run
```

### Generating YAML config of the pipeline

The INST pipeline expects a YAML config file as one of the inputs, which defines the stages and their parameters.
See [How to configure the stages](stage_config.rst) for the available stages and their parameters.

Create the directory to store the config in, if it doesn't exist already. The `install-config` subcommand does not create it.

```bash
mkdir -p path/to/dir
```

Install the default config YAML of the pipeline to that directory using the `install-config` subcommand.

```bash
ska-sdp-instrumental-calibration install-config --config-install-path path/to/dir
```

Parameters of the default configurations can be overridden

```bash
ska-sdp-instrumental-calibration install-config --config-install-path path/to/dir \
                    --set parameters.bandpass_calibration.run_solver_config.solver normal_equations \
                    --set parameters.load_data.nchannels_per_chunk 64
```

### Running the pipeline

Run the instrumental calibration pipeline using `run` subcommand.

Example:

```bash
ska-sdp-instrumental-calibration run \
--config /path/to/config \
--output /path/to/output/dir \
/path/to/ms
```

Please run `ska-sdp-instrumental-calibration run --help` to see  all supported options of the `run` subcommand.

The pipeline can run with local threads, on a dask cluster it creates itself (locally or inside a SLURM allocation), or on an existing dask cluster. See [How to run the pipeline](running_pipeline.rst) for the details of each.

(test-ms-example)=
### Example: run the pipeline on `test.ms`

This example uses the small measurement set and sky model from the pipeline repository. Run all the commands in the same terminal, starting in an empty directory.

1. Create and activate a Python environment. Skip the first command if `.venv` already exists:

    ```bash
    uv venv --python 3.10
    source .venv/bin/activate
    ```

1. Install the pipeline:

    ```bash
    uv pip install --extra-index-url https://artefact.skao.int/repository/pypi-internal/simple \
        "ska-sdp-instrumental-calibration[python-casacore,ska-sdp-func,ska-sdp-dataproduct-metadata]==1.5.0" \
        "ska-sdp-exec-piper>=2.1.0,<2.3"
    ```

    > **Note:** Keep the `<2.3` limit: `ska-sdp-exec-piper` 2.3 moved the `log_config` module, which breaks version 1.5.0 of the pipeline. The `python-casacore` extra is required.

1. Check the installation. This should print the usage message:

    ```bash
    ska-sdp-instrumental-calibration --help
    ```

1. Clone the repository to get the example data, then extract the measurement set:

    ```bash
    git clone https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration.git
    tar -xzf ska-sdp-instrumental-calibration/tests/e2e/resources/test.ms.tgz
    ```

1. Generate the default config file:

    ```bash
    mkdir -p config
    ska-sdp-instrumental-calibration install-config --config-install-path config
    ```

1. Run the pipeline. The `--set` option gives it the example sky model:

    ```bash
    ska-sdp-instrumental-calibration run \
        --config config/ska_sdp_instrumental_calibration.yaml \
        --set parameters.predict_vis.lsm_csv_path ska-sdp-instrumental-calibration/tests/e2e/resources/sky_model.csv \
        --output output \
        test.ms
    ```

    The run is complete when the log shows `FINISH`.

1. List the outputs:

    ```bash
    ls output/ska_sdp_instrumental_calibration_*/
    ```

See [How to inspect pipeline outputs](how_to/verify_pipeline_outputs.rst) to check the results, [Pipeline output files](reference/pipeline_outputs.rst) for what each file contains, and [How to open H5parm files](how_to/open_h5parm_files.rst) to look inside the solutions.

### Reordering stages in pipeline

The `experimental` subcommand runs the stages in an order given in the config, and can run a stage more than once. See [How to reorder the stages (experimental)](experimental_pipeline.rst) for the config format and how the stages are named and configured.

### Generating the QA report

The `qa-metric` subcommand writes the bandpass QA report of a finished run. It reads the intermediate data products the run wrote with `--export-intermediate-data`, which `run` and `experimental` do by default. With `--no-export-intermediate-data`, no QA report can be built for the run.

Pass the output directory of the run:

```bash
ska-sdp-instrumental-calibration qa-metric --output /path/to/output/dir
```

or, for a run in [SDM mode](sdm_mode.rst), the SDM, from which the report reads the latest INST run (`<sdm>/logs/NN-inst/`):

```bash
ska-sdp-instrumental-calibration qa-metric --sdm-path /path/to/sdm
```

One report is written per measurement set of each field, as `<qa-dir>/qa-reports/<ms-prefix>/index.html`, where `<qa-dir>` is the output directory or the logs directory of the latest run. Open it in a browser. It has a metadata summary, flagging statistics, bandpass fit quality and cable delay sections, with links to plots pages. See {ref}`QA report <qa-report>` for what each section shows.

| Option | Default | Description |
| --- | --- | --- |
| `--output` | `./output` | Output directory of the run. Ignored if `--sdm-path` is given. |
| `--sdm-path` | | SDM of the run; the report is built for its latest INST run. |
| `--acceptable-phase-fit-threshold` | `0.75` | Phase fit quality below which a station fails the bandpass fit. |
| `--acceptable-gain-fit-threshold` | `0.75` | Gain amplitude fit quality below which a station fails the bandpass fit. |
| `--[no-]fail-on-error` | off | Exit with a non-zero status, listing each failed report, if the QA directory is not found, a section cannot be built, a station fails the fit thresholds, a report cannot be written, or the plots cannot be drawn. Without it, these errors are only logged. |

## Using the CLI for Target Calibration pipeline

Instrumental Calibration Pipeline for Target has two CLIs `ska-sdp-instrumental-target-calibration` and `ska-sdp-instrumental-target-ionospheric` commands which performs complex gain and ionospheric delay correction on Target respectively.

Running `ska-sdp-instrumental-target-calibration --help` should show following output:

```bash
usage: ska-sdp-instrumental-target-calibration [-h] {run,install-config} ...

positional arguments:
  {run,install-config}
    run                 Run the pipeline
    install-config      Installs the default config at --config-install-path

options:
  -h, --help            show this help message and exit
```

Running `ska-sdp-instrumental-target-ionospheric --help` should show following output:

```bash
usage: ska-sdp-instrumental-target-ionospheric [-h] {run,install-config} ...

positional arguments:
  {run,install-config}
    run                 Run the pipeline
    install-config      Installs the default config at --config-install-path

options:
  -h, --help            show this help message and exit
```

> Generating YAML config of the pipeline and running the pipeline is same as instrumental calibration pipeline. Target calibration pipeline doesn't provide experimental configuration.

## Utility tools

Installing the package also installs these command line tools:

| Command | Source | Description |
| --- | --- | --- |
| `oskar-to-ska-lsm` | `src/inst_cli_tools/oskar_to_ska_lsm.py` | Convert an OSKAR sky model file to an SKA LSM CSV. |
| `gleam-to-ska-lsm` | `src/inst_cli_tools/gleam_to_ska_lsm.py` | Convert the GLEAM-EGC catalogue to an SKA LSM CSV. |
| `ska-lsm-to-sourcedb` | `src/inst_cli_tools/ska_lsm_to_sourcedb.py` | Convert an SKA LSM CSV to a sourcedb sky model, as read by DP3. |
| `clean-with-gains` | `src/inst_cli_tools/clean-with-gains` | Apply a gain table (h5parm) to a measurement set with DP3, and image it with WSClean. Requires `DP3` and `wsclean`. |

Run any of them with `--help` to see its options.
