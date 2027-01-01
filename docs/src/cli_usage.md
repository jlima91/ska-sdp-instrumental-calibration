# Quickstart

The instrumental calibration (INST) pipeline solves for the gains of a telescope's stations.

## What you will do

By the end of this page, you will have installed it, run it on a small example dataset, and created your first calibration solutions.

## What you need

- A machine that meets the [requirements](installation.md#requirements) to install the pipeline with pip.
- [git](https://git-scm.com/downloads), to download the example data.

You do not need an account, or data of your own.

## Preparation

1. Create a folder for this tutorial, and go to it:

    ```bash
    mkdir inst-quickstart
    cd inst-quickstart
    ```

1. In this folder, [install the pipeline with pip](installation.md#install-with-pip-recommended), then [verify the installation](installation.md#verify-the-installation).

Run the rest of the commands in the same folder and terminal.

## Steps

(test-ms-example)=
### Configure

1. Get the example data, a small measurement set and its sky model, from the pipeline repository:

    ```bash
    git clone --depth 1 https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration.git
    tar -xzf ska-sdp-instrumental-calibration/tests/e2e/resources/test.ms.tgz
    ```

1. Create the config file. The sky model is the only setting that you have to give, the others have defaults:

    ```bash
    ska-sdp-instrumental-calibration install-config \
        --set parameters.predict_vis.lsm_csv_path ska-sdp-instrumental-calibration/tests/e2e/resources/sky_model.csv
    ```

    This writes `ska_sdp_instrumental_calibration.yaml` to the current folder.

### Run the pipeline

```bash
ska-sdp-instrumental-calibration run \
    --config ska_sdp_instrumental_calibration.yaml \
    --output output \
    test.ms
```

This usually takes less than a minute.

## Check your progress

The last line of the log ends with `FINISH`, and the calibration solutions are in `CAL_FIELD_gaintable.h5parm`:

```bash
ls output/ska_sdp_instrumental_calibration_*/CAL_FIELD_gaintable.h5parm
```

For the other files that a run creates, see [Pipeline output files](reference/pipeline_outputs.rst).

## Next steps

- [How to inspect pipeline outputs](how_to/verify_pipeline_outputs.rst): check the results of a run.
- [How to open H5parm files](how_to/open_h5parm_files.rst): look inside the solutions.
- [How to configure the stages](how_to/stage_config.rst), then [How to run the pipeline locally or on a cluster](how_to/running_pipeline.rst): use your own data.
- [Pipeline flow](pipeline_flow.rst): what each stage does, and the pipelines for target calibration.
- [Command line reference](reference/cli_reference.rst): all the subcommands and options.

## If you get stuck

- **`ska-sdp-instrumental-calibration: command not found`**: The Python environment is not active in this terminal. Go to the `inst-quickstart` folder, and run `source .venv/bin/activate`.
- **`No such file or directory: 'ska_sdp_instrumental_calibration.yaml'`**: The config file is not in the current folder. Go to the `inst-quickstart` folder, and check that you created the file in [Configure](#configure).
- **`Cannot open csv file ...`**: The path of the sky model is wrong. It is relative to the folder where you run the pipeline, so run it in the `inst-quickstart` folder.
- **`No GSM components provided`**: The config file has no sky model. Create it again with the `--set` option, as in [Configure](#configure).
- **`Extra inputs are not permitted`**: The config file is from another version of the pipeline. Create it again with the installed version.
- To get help, or to report a problem, contact Team DHRUVA, who develop the pipeline.
