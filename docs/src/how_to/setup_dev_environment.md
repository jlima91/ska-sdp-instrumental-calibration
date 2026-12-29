# How to set up a development environment

This guide shows how to get a local copy of the repository, with the Python environment, git hooks and commit signing that you need to work on the pipeline. Do this once, before your first change.

If you only want to run the pipeline, follow the [Installation Guide](../installation.md) instead.

## Related

- {doc}`Developer Guide <../DEVELOPMENT>`: the `make` commands for daily work, and how to make a release
- [Installation Guide](../installation.md)
- [How to run the pipeline](../running_pipeline.rst), including how to run a branch on the SKA DP HPC cluster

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

1. Create the environment. This makes a `.venv` directory, and installs the versions locked in `uv.lock`:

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

The hooks do the following:

| Hook | What it does |
| --- | --- |
| `pre-commit` | Asks you to confirm that your environment is up to date, if `pyproject.toml` or `uv.lock` changed, and that you have linted the `Dockerfile`, if it changed. Then checks the linting and formatting, runs the tests (coverage must be at least 85%), and builds the package and the documentation. |
| `prepare-commit-msg` | Asks for the Jira ticket and the title, and writes the commit message in the agreed format. It is skipped if you give the message with `git commit -m`. |
| `pre-push` | Checks the status of the latest GitLab CI pipeline of the branch, and asks whether to push if it is not `success`. |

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

1. Check that the pipeline is installed. This prints the usage message:

    ```bash
    uv run ska-sdp-instrumental-calibration --help
    ```

1. Check that the linting and the tests pass:

    ```bash
    make python-lint
    make python-test
    ```

1. Check that the git hooks are enabled. This prints `.githooks/`:

    ```bash
    git config core.hooksPath
    ```

1. After your first commit, check that it is signed:

    ```bash
    git log --show-signature -1
    ```

## FAQ

**Which Python versions can I use?**

Python 3.11, 3.12 or 3.13. Change the version in the `uv sync` command.

**When do I need to update the environment?**

When `pyproject.toml` or `uv.lock` changes, for example after a pull. Run `uv sync --all-extras --all-groups` again.

**Can I use a graphical git client?**

It may not work correctly, because the hooks ask questions in the terminal. Without a terminal, the `pre-commit` hook skips its questions but still runs the checks, and the `pre-push` hook stops the push unless the CI status is `success`.

## Troubleshooting

**`uv` is not found after installing it**

Restart your shell, or add `$HOME/.local/bin` to the `PATH` environment variable.

**`make` says "No rule to make target"**

The `.make` submodule is probably missing. Run `git submodule update --init`.

**"GITLAB_TOKEN is not set; cannot check the pipeline status"**

The `pre-push` hook has no token. Set it as described in [Enable the git hooks](#enable-the-git-hooks), or answer `y` to push without the check.

**`git blame` fails on some branches**

The branch does not have the `.git-blame-ignore-revs` file. Remove the setting with `git config --unset blame.ignoreRevsFile`.
