# Using the Pipeline CLIs

## Using the CLI for Instrumental Calibration pipeline

Once you install the pipeline, you should be able to access the pipeline cli with `ska-sdp-instrumental-calibration` command.

Running `ska-sdp-instrumental-calibration --help` should show following output:

```bash
usage: ska-sdp-instrumental-calibration [-h] {run,install-config,experimental} ...

positional arguments:
  {run,install-config,experimental}
    run                 Run the pipeline
    install-config      Installs the default config at --config-install-path
    experimental        Allows reordering of stages via additional config section

options:
  -h, --help            show this help message and exit
```

### Generating YAML config of the pipeline

The INST pipeline expects a YAML config file as one of the inputs, which defines the stages and their parameters.
The information about stages is present in the documentation

Install the default config YAML of the pipeline to a specific directory using the `install-config` subcommand.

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

The pipeline can run with local threads, on a dask cluster it creates itself (locally or inside a SLURM allocation), or on an existing dask cluster. Please refer to the ["Running the Pipeline"](https://developer.skao.int/projects/ska-sdp-instrumental-calibration/en/latest/running_pipeline.html) section of the documentation.

### Reordering stages in pipeline

The `experimental` subcommand runs the stages in an order given in the config, and can run a stage more than once. See [Reordering Stages (Experimental)](https://developer.skao.int/projects/ska-sdp-instrumental-calibration/en/latest/experimental_pipeline.html) for the config format and how the stages are named and configured.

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
