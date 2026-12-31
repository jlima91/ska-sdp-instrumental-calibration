# Developer Guide

## Setting up the development environment

Refer to the [How to set up a development environment](https://developer.skao.int/projects/ska-sdp-instrumental-calibration/en/latest/how_to/setup_dev_environment.html) page for cloning the repository, setting up the virtual environment with uv, enabling the git hooks, ignoring formatting commits in git blame, and signing the commits.

## Useful commands for developers

This repo contains [SKA ci-cd makefile](https://gitlab.com/ska-telescope/sdi/ska-cicd-makefile) repository as a submodule, which provides us with some standard commands out of the box.

It is **recommended** to use these instead of their simpler counterparts. For example, use `make python-test` instead of `pytest`.

Run `make help` to get a list of all supported commands. Some of the most commonly used commands are listed below:

``` bash
# Formatting the code
make python-format

# Linting checks
make python-lint

# Running tests
make python-test

# Generating source files for docs
make -C docs/ create-doc

# Building html documentation
make docs-build html

# Building oci images
make oci-build-all
```

## Links in shared markdown files

`DEVELOPMENT.md` and `CHANGELOG.md` are symlinked into `docs/src/`, so they are rendered both on GitLab and on Read the Docs.

- To link to another of these shared files, use a relative path with the file extension, e.g. `[Developer Guide](DEVELOPMENT.md)`.
- To link to a docs-only page (one that exists only in `docs/src/`), use its absolute URL, e.g. `https://developer.skao.int/projects/ska-sdp-instrumental-calibration/en/latest/how_to/running_pipeline.html`, or the docs home URL ending in `/en/latest/` for the index page. This works on GitLab.

During the docs build, `docs/src/conf.py` rewrites both kinds of links into links to the local pages, so they point to the docs version being built. Links with an anchor (`#section`) become plain HTML links, which Sphinx does not validate, so double-check those anchors.

## Where to document a change

Explain each topic on one page only, and link to it from the others. Do not copy what the code already provides, such as the `--help` output or default values.

- **New subcommand:** add a row to the table and a short section in `docs/src/cli_usage.md`. Add a guide in `docs/src/how_to/` only if the task needs several steps.
- **New option:** describe it in the `--help` text. Change the docs only if it changes the steps of a guide.
- **New pipeline:** add it to `docs/src/cli_usage.md`, `docs/src/pipeline_flow.rst` and `docs/src/reference/stage_parameters.rst`.

## Making a release

### Pre-requisites

#### Update dependencies

We should ensure that the pipeline can always run with the latest version of its dependencies, unless explicitly limited due to any constraint. For this:

1. Run the `uv lock --upgrade` command to update the dependencies to their latest versions, then `uv sync --all-extras --all-groups` to install them.

   To minimize effort, you may try to only update some of the dependencies by explicitly passing their names, e.g. `uv lock --upgrade-package dask --upgrade-package xarray ...`
2. With these updated dependencies, ensure that the pipeline runs end-to-end, with all stages and export tasks enabled.
3. If a version upgrade causes any failure, add necessary upper limits in `pyproject.toml` with appropriate comments, and also add a backlog item to support the latest version.

#### Update make submodule

1. Run `make make` to update the `.make` submodule to the latest master commit.
2. Ensure that the `.githooks/pre-commit` hook runs successfully.

#### Update benchmarking scripts

The SKA benchmarking machinery will use the scripts and config required for benchmarking from the released version of the pipeline.
We should ensure that these are aligned with the latest changes/improvements in the pipeline. Therefore:

1. Make necessary changes to the scripts and config in `scripts/benchmark`.
2. Ensure that the scripts can run successfully with the latest version of the pipeline.

### Release guidelines

We follow the guidelines for a release given [on this page](https://developer.skao.int/en/latest/tools/release-management/tutorial-release-management.html).

The following steps are simplified and specific to this repository:

1. Make sure that all the changes are committed, and the local git working area is clean. Since we follow [trunk based development](https://developer.skao.int/en/latest/explanation/branching-policy.html#trunk-based-development), the active branch should be the `main` branch.

2. Check the current version using `make show-version`.

3. To bump up the release, run either one of the following commands

    ```bash
    make bump-patch-release
    make bump-minor-release
    make bump-major-release
    ```

    These commands should automatically update the version information in the following files:

    - .release
    - pyproject.toml
    - uv.lock
    - docs/src/conf.py ('release' and 'version' variable)

    If it doesn't happen automatically, please make manual changes.

    The `make show-version` command should now show the next version. Use this version for all the later changes.

4. In addition to the above files, update the `__version__` variable in the following module:

    - `src/ska_sdp_instrumental_calibration/__init__.py`

5. Add a new `H2` (`##`) heading in [CHANGELOG](CHANGELOG.md), and add release notes under that heading. The heading should be the new version number.

6. Update the `docker pull` command in the "As OCI container" section of `docs/src/installation.md` to the new version.

7. Using the new version, create a new issue on the [Release Management](https://jira.skatelescope.org/projects/REL/summary) Jira Project with a summary of your release, and set the issue status to "IN PROGRESS".

8. Stage all the changes, create a new commit with:

    1. The JIRA Ticket ID = ID of the release issue created in previous step.

    2. The commit message title = "Bump version to V.V.V"

9. Push the changes to the `main` branch. **Make sure that the pipeline is green.**

10. Create a git-tag for the new version using `make create-git-tag` command.

11. Run `make push-git-tag` to push the tag to the main branch.

### Post-release

The SKA software is deployed using [spack](https://spack.io/). We maintain spack packages for all of our repositories in the [ska-sdp-spack](https://gitlab.com/ska-telescope/sdp/ska-sdp-spack) repository. After each release, ensure these packages are updated so that the latest version of the pipeline can be deployed to production. General instructions:

1. Add the new version in the [corresponding package](https://gitlab.com/ska-telescope/sdp/ska-sdp-spack/-/tree/main/packages/py-ska-sdp-instrumental-calibration/package.py?ref_type=heads).
2. Update the spack environment (whichever is latest) with the new version, and update the lock files.
3. Raise an MR with the above changes.

Refer to the [ska-sdp-spack documentation](https://developer.skao.int/projects/ska-sdp-spack/en/latest/PACKAGING.html#) for up-to-date instructions on updating the package.
