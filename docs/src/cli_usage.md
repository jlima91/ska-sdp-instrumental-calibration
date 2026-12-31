# Quickstart

This tutorial introduces the subcommands of the pipelines, and runs the instrumental calibration pipeline on a small example dataset. It then lists the utility tools installed with the package.

## Subcommands

The package installs three pipelines, each with its own command:

- `ska-sdp-instrumental-calibration` solves for the bandpass of a calibrator
- `ska-sdp-instrumental-target-calibration` solves for complex gains on the target
- `ska-sdp-instrumental-target-ionospheric` solves for an ionospheric phase screen on the target

See [Pipeline flow](pipeline_flow.rst) for the stages of each pipeline. The subcommands work the same way in every pipeline that has them:

| Subcommand | Calibrator pipeline | Target pipelines |
| --- | --- | --- |
| [`install-config`](#install-config) | Yes | Yes |
| [`run`](#run) | Yes | Yes |
| [`experimental`](#experimental) | Yes | No |
| [`qa-metric`](#qa-metric) | Yes | No |

The examples below use `ska-sdp-instrumental-calibration`. For a target pipeline, replace the command. For all the options of a subcommand, run it with `--help`.

(install-config)=
### install-config

Writes the default config file of the pipeline to a directory, which must already exist:

```bash
ska-sdp-instrumental-calibration install-config --config-install-path config
```

To edit the file, see [How to configure the stages](how_to/stage_config.rst).

(run-subcommand)=
### run

Runs the pipeline on one or more measurement sets:

```bash
ska-sdp-instrumental-calibration run \
    --config config/ska_sdp_instrumental_calibration.yaml \
    --output output \
    /path/to/data.ms
```

To run it on a dask cluster or with SLURM, see [How to run the pipeline locally or on a cluster](how_to/running_pipeline.rst).

### experimental

Runs the stages in an order given in the config, and can run a stage more than once. See [How to reorder the stages (experimental)](how_to/experimental_pipeline.rst).

### qa-metric

Creates an HTML report to check the bandpass solutions of a finished run. See [How to create the QA report](how_to/create_qa_report.rst).

(change-settings-command-line)=
### Change a setting with `--set`

`--set <path> <value>` changes one setting without editing the config file, and takes priority over it. The path is made of the names in the config file, joined with dots. Repeat the option to change more settings. For example, add this to a `run` command:

```bash
--set parameters.predict_vis.fov 10 --set pipeline.flag_gain true
```

`experimental` accepts it too. With `install-config`, the changed settings are written to the config file.

(test-ms-example)=
## Run the pipeline on `test.ms`

This example uses the small measurement set and sky model from the pipeline repository. To run the pipeline on your own data, see [How to configure the stages](how_to/stage_config.rst) and [How to run the pipeline locally or on a cluster](how_to/running_pipeline.rst). To see the options of any command or subcommand, run it with `--help`.

Before you start:

- Install the pipeline using the steps in the [Installation Guide](installation.md).
- Activate the Python environment of the pipeline.
- Open a terminal in an empty directory, and run all the commands there.

1. Clone the repository to get the example data, then extract the measurement set:

    ```bash
    git clone https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration.git
    tar -xzf ska-sdp-instrumental-calibration/tests/e2e/resources/test.ms.tgz
    ```

1. Generate the default config file:

    ```bash
    ska-sdp-instrumental-calibration install-config
    ```

1. Run the pipeline. The `--set` option gives it the example sky model:

    ```bash
    ska-sdp-instrumental-calibration run \
        --config ska_sdp_instrumental_calibration.yaml \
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

## Utility tools

Installing the package also installs these command line tools:

| Command | Source | Description |
| --- | --- | --- |
| `oskar-to-ska-lsm` | `src/inst_cli_tools/oskar_to_ska_lsm.py` | Convert an OSKAR sky model file to an SKA LSM CSV. |
| `gleam-to-ska-lsm` | `src/inst_cli_tools/gleam_to_ska_lsm.py` | Convert the GLEAM-EGC catalogue to an SKA LSM CSV. |
| `ska-lsm-to-sourcedb` | `src/inst_cli_tools/ska_lsm_to_sourcedb.py` | Convert an SKA LSM CSV to a sourcedb sky model, as read by DP3. |
| `clean-with-gains` | `src/inst_cli_tools/clean-with-gains` | Apply a gain table (h5parm) to a measurement set with DP3, and image it with WSClean. Requires `DP3` and `wsclean`. |

Run any of them with `--help` to see its options.
