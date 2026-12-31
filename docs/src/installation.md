# Installation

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

The latest release is available in SKA's pip repository. It needs Python 3.11 to 3.13. Create an environment with a supported Python version using [uv](https://docs.astral.sh/uv/getting-started/installation/), then install the package:

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install --extra-index-url https://artefact.skao.int/repository/pypi-internal/simple "ska-sdp-instrumental-calibration>=2.1.0"
```

> **Note:** Keep the `>=2.1.0`. Without it, an environment with Python 3.10 gets an old version of the pipeline, instead of an error.

Check the installed version:

```bash
ska-sdp-instrumental-calibration --version
```

To also install the optional `dp3` extra:

```bash
uv pip install --extra-index-url https://artefact.skao.int/repository/pypi-internal/simple "ska-sdp-instrumental-calibration[dp3]>=2.1.0"
```

### As spack package

The instrumental calibration pipeline is available as the `py-ska-sdp-instrumental-calibration` [spack](https://spack.readthedocs.io/) package, in the [ska-sdp-spack](https://gitlab.com/ska-telescope/sdp/ska-sdp-spack) repository. Follow its [README](https://gitlab.com/ska-telescope/sdp/ska-sdp-spack/-/blob/main/README.md) to set up spack, then install and load the pipeline:

```bash
spack install py-ska-sdp-instrumental-calibration
spack load py-ska-sdp-instrumental-calibration
```

### As OCI container

The pipeline can also be deployed inside an OCI container.

1. Run following command to pull the OCI image. Replace `<version>` with a [released version](CHANGELOG.md).

    ```bash
    docker pull artefact.skao.int/ska-sdp-instrumental-calibration:<version>
    ```

    The entrypoint of above image is set to the executable `ska-sdp-instrumental-calibration`.

1. Run image with volume mounts to enable read write to storage.

    ```bash
    docker run [-v local:container] <image-name> [run | install-config | experimental] ...
    ```

## Next steps

Once the pipeline is installed, follow the [Quickstart](cli_usage.md) tutorial to run the pipeline on a small example dataset.
