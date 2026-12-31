# How to set up a development environment

This guide shows how to get a local copy of the repository, with the Python environment, git hooks and commit signing that you need to work on the pipeline. Do this once, before your first change.

If you only want to run the pipeline, follow the [Installation Guide](../installation.md) instead.

## Related

- {doc}`Developer Guide <../DEVELOPMENT>`: the `make` commands for daily work, and how to make a release
- [Installation Guide](../installation.md)
- [How to run the pipeline locally or on a cluster](running_pipeline.rst), including how to run a branch on the SKA DP HPC cluster

## Prerequisites

- `git`, `make` and `curl` are installed.
- You have a GitLab account, with an [SSH key](https://docs.gitlab.com/user/ssh/) added to it.
- For the `pre-push` git hook: `jq` is installed, and you have a [GitLab access token](https://docs.gitlab.com/user/profile/personal_access_tokens/) with the `read_api` scope.

## Steps

### Clone the repository

1. Clone the repository with its submodules:

    ```bash
    git clone --recurse-submodules git@gitlab.com:ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration.git
    cd ska-sdp-instrumental-calibration
    ```

1. Update the submodules after every pull:

    ```bash
    git submodule update --init
    ```

Run all the commands below from the root of the repository.

### Create the Python environment

The project uses [uv](https://docs.astral.sh/uv/) to manage its Python environment.

1. [Install uv](https://docs.astral.sh/uv/getting-started/installation/), if you do not have it. This installs it to `$HOME/.local/bin`:

    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

1. Create the environment. This makes a `.venv` directory, and installs the versions locked in `uv.lock`. You can use Python 3.11, 3.12 or 3.13:

    ```bash
    uv sync --python 3.11 --all-extras --all-groups
    ```

    - `--all-extras` installs the optional `dp3` and `ska-sdp-dataproduct-metadata` extras, which some solvers, export tasks and tests need.
    - `--all-groups` installs the `dev` and `docs` dependency groups.

1. Run commands in the environment, in one of these ways:

    - Put `uv run` before the command:

        ```bash
        uv run ska-sdp-instrumental-calibration --help
        ```

    - Or activate the environment first:

        ```bash
        source .venv/bin/activate
        ```

### Enable the git hooks

1. Enable the hooks of the `.githooks` folder:

    ```bash
    make dev-git-hooks
    ```

1. Set your GitLab access token in the terminal that you push from. The `pre-push` hook uses it to read the CI status. Do not commit the token:

    ```bash
    read -rs GITLAB_TOKEN && export GITLAB_TOKEN
    ```

    Paste the token and press Enter. It is not shown on the screen.

The hooks check your work before each commit and push, and help you write the commit message. The `pre-commit` hook also runs the tests and builds the docs, so it is slow. For the details, see the scripts in [`.githooks`](https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration/-/tree/main/.githooks).

### Set up commit signing

1. Set your name and email for this repository. The email must match the one of your GitLab account:

    ```bash
    git config user.name "username"
    git config user.email "email address"
    ```

1. Turn on signing:

    ```bash
    git config commit.gpgsign true
    ```

1. Choose the key to sign with.

    **SSH key:** set the path of your public key:

    ```bash
    PUB_KEY="$HOME/.ssh/id_ed25519.pub" # set appropriate path

    git config gpg.format ssh
    git config user.signingkey "$PUB_KEY"
    ```

    Optionally, add the key to the allowed signers, so that git on your machine can verify your signatures. This changes your global git config:

    ```bash
    mkdir -p ~/.config/git
    EMAIL=$(git config --get user.email)
    echo "$EMAIL $(cat "$PUB_KEY")" >> ~/.config/git/allowed-signers
    git config --global gpg.ssh.allowedSignersFile ~/.config/git/allowed-signers
    ```

    **GPG key:** set the ID of your key:

    ```bash
    git config gpg.format openpgp
    git config user.signingkey "GPG KEY" # set GPG key value
    ```

### Optional: ignore formatting commits in git blame

The `.git-blame-ignore-revs` file lists the commits which only change the formatting of the code. To make `git blame` skip them:

```bash
git config blame.ignoreRevsFile .git-blame-ignore-revs
```

After reformatting a large part of the code, commit the formatting changes separately, and add the full hash of that commit to this file in a later commit. Add the hash as it is on the `main` branch, because rebasing or squashing changes it.

## Verification

Check that the pipeline is installed, and that the linting and the tests pass:

```bash
uv run ska-sdp-instrumental-calibration --help
make python-lint
make python-test
```

After your first commit, check that it is signed:

```bash
git log --show-signature -1
```

## FAQ

**When do I need to update the environment?**

When `pyproject.toml` or `uv.lock` changes, for example after a pull. Run `uv sync --all-extras --all-groups` again.

## Troubleshooting

**`make` says "No rule to make target"**

The `.make` submodule is probably missing. Run `git submodule update --init`.
