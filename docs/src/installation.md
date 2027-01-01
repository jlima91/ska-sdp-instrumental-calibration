# Installation

This page shows how to install the instrumental calibration (INST) pipeline, and check that it works. For a first run on a small example dataset, follow the [Quickstart](cli_usage.md).

## Requirements

What you need depends on how you install the pipeline:

- **pip**: Linux on an x86-64 machine, Python 3.11 to 3.13, and [uv](https://docs.astral.sh/uv/getting-started/installation/).
- **Spack**: a Spack setup with the [ska-sdp-spack](https://gitlab.com/ska-telescope/sdp/ska-sdp-spack) repository.
- **Container**: Docker, or another tool that runs OCI images.

For the data that a run needs, see [How to configure the stages](how_to/stage_config.rst).

## Choose an installation method

| Method | When to use |
| --- | --- |
| [pip](#install-with-pip-recommended) (recommended) | You want to run the pipeline on a Linux machine. |
| [Spack](#install-with-spack) | You already use Spack for the SKA software, for example on a cluster. |
| [Container](#run-as-a-container) | You cannot install the pipeline on your system, or you want an isolated environment. |

## Install with pip (recommended)

Create a Python environment, and install the latest release from the SKA package repository:

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install --extra-index-url https://artefact.skao.int/repository/pypi-internal/simple "ska-sdp-instrumental-calibration>=2.1.0"
```

Keep the `>=2.1.0`. Without it, an environment with Python 3.10 gets an old version of the pipeline, instead of an error.

Activate the environment again in every new terminal, with `source .venv/bin/activate`.

### Optional: DP3 support

You only need DP3 for the `dp3_gaincal` solver. To install it with the pipeline, add the `dp3` extra:

```bash
uv pip install --extra-index-url https://artefact.skao.int/repository/pypi-internal/simple "ska-sdp-instrumental-calibration[dp3]>=2.1.0"
```

## Install with Spack

The [ska-sdp-spack](https://gitlab.com/ska-telescope/sdp/ska-sdp-spack) repository has the pipeline as the `py-ska-sdp-instrumental-calibration` package.

1. Set up Spack, as described in the [ska-sdp-spack README](https://gitlab.com/ska-telescope/sdp/ska-sdp-spack/-/blob/main/README.md).

1. Install and load the pipeline:

    ```bash
    spack install py-ska-sdp-instrumental-calibration
    spack load py-ska-sdp-instrumental-calibration
    ```

## Run as a container

1. Pull the image. Replace `<version>` with a [released version](CHANGELOG.md), for example `2.1.0`:

    ```bash
    docker pull artefact.skao.int/ska-sdp-instrumental-calibration:<version>
    ```

1. Run the pipeline. The image starts `ska-sdp-instrumental-calibration`, so give only the subcommand and its options. Use `-v` to give the container access to your data:

    ```bash
    docker run -v <local-folder>:<container-folder> artefact.skao.int/ska-sdp-instrumental-calibration:<version> <subcommand> ...
    ```

    In the options of the subcommand, use the paths inside the container.

## Verify the installation

Print the version of the pipeline:

```bash
ska-sdp-instrumental-calibration --version
```

For version 2.1.0, this prints:

```text
ska-sdp-instrumental-calibration 2.1.0
```

In the container, use `--version` as the subcommand.

To check a complete run, follow the [Quickstart](cli_usage.md).

## Upgrade or uninstall

Before you upgrade, read the [Changelog](CHANGELOG.md) for breaking changes. A config file from an older version may not work with the new one.

| Method | Upgrade | Uninstall |
| --- | --- | --- |
| pip | Run the install command again, with `--upgrade` after `uv pip install`. | `uv pip uninstall ska-sdp-instrumental-calibration`, or delete the `.venv` folder. |
| Spack | Update your copy of `ska-sdp-spack`, then install and load the pipeline again. | `spack uninstall py-ska-sdp-instrumental-calibration` |
| Container | Pull the image of the new version. | `docker rmi artefact.skao.int/ska-sdp-instrumental-calibration:<version>` |

## Troubleshooting

- **`ska-sdp-instrumental-calibration: command not found`**: The environment is not active in this terminal. Run `source .venv/bin/activate`, or `spack load py-ska-sdp-instrumental-calibration` for Spack.
- **The installation cannot find a package, or a matching version**: Check that the command has the `--extra-index-url` option, and that the environment has Python 3.11 to 3.13.
- **The installation fails while building `everybeam` or `python-casacore`**: There is no ready-made package for your system, so pip tries to build it from source. Use Linux on x86-64, or the [container](#run-as-a-container).
- **`... requires the optional 'dp3' package`**: The config uses the `dp3_gaincal` solver, but DP3 is not installed. See [DP3 support](#optional-dp3-support).
- **The container cannot find your files**: The folder is not mounted, or the path is the one on your machine. Check the `-v` option, and use the path inside the container.

## Dependencies

These are the main astronomy libraries that the pipeline uses. All of them except DP3 are installed with the pipeline.

| Library | Used for |
| --- | --- |
| [python-casacore](https://github.com/casacore/python-casacore) | Reading measurement set tables and metadata. |
| [EveryBeam](https://git.astron.nl/RD/EveryBeam) | Station beam responses, used to predict model visibilities and to normalise at the beam centre. |
| [ska-sdp-func-python](https://developer.skao.int/projects/ska-sdp-func-python/en/) | SKA processing functions: gain and ionospheric solvers, and applying gains to visibilities. |
| [ska-sdp-datamodels](https://developer.skao.int/projects/ska-sdp-datamodels/en/) | SKA standard data models for visibilities, gain tables and sky models. |
| [DP3](https://git.astron.nl/RD/DP3) (optional) | The `dp3_gaincal` solver, which runs the DP3 `gaincal` step. |

For the full list, see [pyproject.toml](https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration/-/blob/main/pyproject.toml).

## Next steps

- [Quickstart](cli_usage.md): run the pipeline on a small example dataset.
- [How to configure the stages](how_to/stage_config.rst): set the sky model and the other settings for your own data.
- [How to run the pipeline locally or on a cluster](how_to/running_pipeline.rst): run it on your own data.
- [How to set up the development environment](how_to/setup_dev_environment.md): change the code of the pipeline.
