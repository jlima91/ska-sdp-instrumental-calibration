# SKA SDP Instrumental Calibration Pipeline

[![Documentation Status](https://readthedocs.org/projects/ska-telescope-ska-sdp-instrumental-calibration/badge/?version=latest)](https://ska-telescope-ska-sdp-instrumental-calibration.readthedocs.io/en/latest/?badge=latest)

The **Instrumental Calibration Pipeline (INST)** is a CLI application which generates the initial calibration solutions during standard SKA batch processing. It predicts model visibilities from a sky model (the GLEAM catalogue or an SKA LSM CSV file), and solves for gains by comparing them with the observed visibilities. It provides three pipelines: the instrumental calibration pipeline, `ska-sdp-instrumental-calibration`, which solves for the station delays and the bandpass on a calibrator, and two target calibration pipelines, `ska-sdp-instrumental-target-calibration` and `ska-sdp-instrumental-target-ionospheric`, which solve for phase-only complex gains and for an ionospheric phase screen on the target. The solutions are exported as h5parm files. It is built on the [piper](https://gitlab.com/ska-telescope/sdp/ska-sdp-exec-piper) framework, runs with local threads or on a dask cluster, and is developed by Team DHRUVA for SKAO.

Refer to the [Pipeline Flow](https://developer.skao.int/projects/ska-sdp-instrumental-calibration/en/latest/pipeline_flow.html) page for the stages of each pipeline, the data they solve on, and example configs.

The repository is [hosted on gitlab](https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration).
The documentation is available [at this page](https://developer.skao.int/projects/ska-sdp-instrumental-calibration/en/latest/).

If you wish to contribute to this repository, please refer [Developer Guide](DEVELOPMENT.md)

## Requirements for running the pipeline

The INST pipeline depends on these astronomy libraries:

| Library | Used for |
| --- | --- |
| [python-casacore](https://github.com/casacore/python-casacore) | Reading Measurement Set tables and metadata. |
| [EveryBeam](https://git.astron.nl/RD/EveryBeam) | Station beam responses, used to predict model visibilities and to normalise at the beam centre. |
| [DP3](https://git.astron.nl/RD/DP3) (optional) | The `dp3_gaincal` solver, which runs the DP3 `gaincal` step. Installed with the `dp3` extra. |
| [ska-sdp-func-python](https://developer.skao.int/projects/ska-sdp-func-python/en/) | SKA processing functions: gain and ionospheric solvers, and applying gains to visibilities. |
| [ska-sdp-datamodels](https://developer.skao.int/projects/ska-sdp-datamodels/en/) | SKA standard data models for visibilities, gain tables and sky models. |

All of these except DP3 are installed with the pipeline using the [standard installation steps](#installing-the-pipeline). DP3 needs the `dp3` extra, see below.

For prediction of model visibilities, here are the pre-requisites:

 * The GLEAM extragalactic catalogue or a sky model CSV file in the
   [SKA LSM format](https://developer.skao.int/projects/ska-sdp-global-sky-model/en/latest/design/lsm-file-structure.html).
   This and other catalogues will
   soon be available via
   [global-sky-model](https://developer.skao.int/projects/ska-sdp-global-sky-model/en/),
   but at present a hard copy is needed for prediction of model visibilities. The
   gleamegc catalogue can be downloaded via FTP from
   [VizieR](https://cdsarc.cds.unistra.fr/viz-bin/cat/VIII/100).
   The LSM CSV must start with a `CATALOGUE_METADATA_*` header (at least
   `VERSION`, `CATALOGUE_NAME` and `UPLOADED_AT`), otherwise it fails to load.
   Use the `oskar-to-ska-lsm` or `gleam-to-ska-lsm` scripts to convert an
   [OSKAR](https://ska-telescope.gitlab.io/sim/oskar/sky_model/sky_model.html#sky-model-file-fixed-format)
   sky model or the GLEAM-EGC catalogue into this format.
 * A measurement set with appropriate metadata to initialise the everybeam beam models.
   An appropriate measurement set for basic tests can be downloaded using the
   [everybeam package](https://gitlab.com/ska-telescope/sdp/ska-sdp-func-everybeam/)
   script `download_ms.sh`, but one will also be made available in this package.

## Installing the pipeline

### In python environments

The latest release is available in SKA's pip repository. You can install this package using following command:

```bash
pip install --extra-index-url https://artefact.skao.int/repository/pypi-internal/simple ska-sdp-instrumental-calibration
```

To also install the optional `dp3` extra:

```bash
pip install --extra-index-url https://artefact.skao.int/repository/pypi-internal/simple "ska-sdp-instrumental-calibration[dp3]"
```

### As spack package

The instrumental calibration pipeline is available as the `py-ska-sdp-instrumental-calibration` [spack](https://spack.readthedocs.io/) package, in the [ska-sdp-spack](https://gitlab.com/ska-telescope/sdp/ska-sdp-spack) repository. Follow its [README](https://gitlab.com/ska-telescope/sdp/ska-sdp-spack/-/blob/main/README.md) to set up spack, then install and load the pipeline:

```bash
spack install py-ska-sdp-instrumental-calibration
spack load py-ska-sdp-instrumental-calibration
```

### As OCI container

The pipeline can also be deployed inside an OCI container.

1. Run following command to pull the OCI image.

    ```bash
    docker pull artefact.skao.int/ska-sdp-instrumental-calibration:2.1.0
    ```

    The entrypoint of above image is set to the executable `ska-sdp-instrumental-calibration`.

1. Run image with volume mounts to enable read write to storage.

    ```bash
    docker run [-v local:container] <image-name> [run | install-config | experimental] ...
    ```

## Using the pipeline

Refer to the [Using the Pipeline CLIs](https://developer.skao.int/projects/ska-sdp-instrumental-calibration/en/latest/cli_usage.html) page for how to generate the config and run the instrumental and target calibration pipelines, and for the utility tools installed with the package.
