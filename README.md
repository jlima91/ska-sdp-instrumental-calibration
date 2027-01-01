# SKA SDP Instrumental Calibration Pipeline

[![Documentation Status](https://readthedocs.org/projects/ska-telescope-ska-sdp-instrumental-calibration/badge/?version=latest)](https://ska-telescope-ska-sdp-instrumental-calibration.readthedocs.io/en/latest/?badge=latest)

The **Instrumental Calibration Pipeline (INST)** is a CLI application which generates the initial calibration solutions during standard SKA batch processing. It predicts model visibilities from a sky model (the GLEAM catalogue or an SKA LSM CSV file), and solves for gains by comparing them with the observed visibilities. It provides three pipelines: the instrumental calibration pipeline, `ska-sdp-instrumental-calibration`, which solves for the station delays and the bandpass on a calibrator, and two target calibration pipelines, `ska-sdp-instrumental-target-calibration` and `ska-sdp-instrumental-target-ionospheric`, which solve for phase-only complex gains and for an ionospheric phase screen on the target. The solutions are exported as h5parm files. It is built on the [piper](https://gitlab.com/ska-telescope/sdp/ska-sdp-exec-piper) framework, runs with local threads or on a dask cluster, and is developed by Team DHRUVA for SKAO.

Refer to the [Pipeline Flow](https://developer.skao.int/projects/ska-sdp-instrumental-calibration/en/latest/pipeline_flow.html) page for the stages of each pipeline, and the data they solve on. Refer to [How to configure the stages](https://developer.skao.int/projects/ska-sdp-instrumental-calibration/en/latest/how_to/stage_config.html) for the config file and example configs.

The repository is [hosted on gitlab](https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration).
The documentation is available [at this page](https://developer.skao.int/projects/ska-sdp-instrumental-calibration/en/latest/).

If you wish to contribute to this repository, please refer [Developer Guide](DEVELOPMENT.md)

## Installing the pipeline

Refer to the [Installation](https://developer.skao.int/projects/ska-sdp-instrumental-calibration/en/latest/installation.html) page for the requirements of the pipeline, and how to install it in a python environment, as a spack package or as an OCI container.

## Using the pipeline

Refer to the [Quickstart](https://developer.skao.int/projects/ska-sdp-instrumental-calibration/en/latest/cli_usage.html) page to install the pipeline and run it on a small example dataset. For all the subcommands, and the utility tools installed with the package, refer to the [Command line reference](https://developer.skao.int/projects/ska-sdp-instrumental-calibration/en/latest/reference/cli_reference.html). To run it on your own data, refer to [How to run the pipeline locally or on a cluster](https://developer.skao.int/projects/ska-sdp-instrumental-calibration/en/latest/how_to/running_pipeline.html).
