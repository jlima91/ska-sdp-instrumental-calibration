# How to set up a development environment

## Cloning the repository

Clone the submodules with:

```bash
git clone --recurse-submodules git@gitlab.com:ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration.git
```

Update submodules after every pull with:

```bash
git submodule update --init
```

## Setting up virtual environment using uv

Use [uv](https://docs.astral.sh/uv/) to manage the Python virtual environment for development.
If uv is not installed, run the following command to [install it](https://docs.astral.sh/uv/getting-started/installation/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

This installs uv to `$HOME/.local/bin`. If `uv` is not found afterwards, restart your shell, or add this path to the `PATH` environment variable.

Once uv is in `PATH`, run the following command from the repository root:

```bash
uv sync --python 3.11 --all-extras --all-groups
```

This will create a new virtual environment in `.venv` and install all the dependencies required for development, at the versions locked in `uv.lock`.
The `--all-extras` flag installs the optional `dp3` and `ska-sdp-dataproduct-metadata` extras, which some solvers, export tasks and tests depend on.
The `--all-groups` flag installs the `dev` and `docs` dependency groups.
For detailed package requirements, see `pyproject.toml` file.

Prefix a command with `uv run` to run it in this environment, for example:

```bash
uv run ska-sdp-instrumental-calibration --help
```

Or activate the environment:

```bash
source .venv/bin/activate
```

## Git hooks

To enable `git-hooks` for the current repository, run

```bash
make dev-git-hooks
```

The `pre-commit` hook is defined for the main branch and located in the `.githooks` folder. It runs the following:

1. If there is a change in `pyproject.toml` or `uv.lock`, prompt you to confirm whether the local environment has been updated.
2. Run `ruff`, which checks the linting rules and the formatting.
3. Run `pytest`, with coverage not to fall below 80%.
4. Build documentation

A `prepare-commit-msg` hook runs after the `pre-commit` hook and formats the commit message according to the agreed convention.

A `pre-push` hook checks the GitLab CI pipeline status and warns you if the status is not "success".

> **Note:** Due to the interactive nature of these git hooks, run all git commands from a terminal. GUI-based git clients may not work correctly.

## Ignoring formatting commits in git blame

The `.git-blame-ignore-revs` file lists the commits which only change the formatting of the code. To make `git blame` skip them, run

```bash
git config blame.ignoreRevsFile .git-blame-ignore-revs
```

> **Note:** With this setting, `git blame` fails on branches which do not have this file. To remove it, run `git config --unset blame.ignoreRevsFile`.

After reformatting a large part of the code, commit the formatting changes separately, and add the full hash of that commit to this file in a later commit. Add the hash as it is on the `main` branch, because rebasing or squashing changes it.

## GPG signing the commits

First, set the git username and email for your local repository.

```bash
git config user.name "username"
git config user.email "email address"
```

> The git `user.email` must match your gitlab account's email address.

Now, enable signing for commits by setting the `commit.gpgsign` config variable to `true`

```bash
git config commit.gpgsign true
```

### Signing with SSH key

To use an SSH key to sign commits, set `gpg.format` to `ssh` and `user.signingkey` to the path of your SSH public key.

```bash
PUB_KEY="path to ssh public key" # set appropriate path

git config gpg.format ssh
git config user.signingkey $PUB_KEY

# Optionally, add your ssh key added into the "allowedSignersFile"
# globally in your home/.config, so that git can trust your ssh key
mkdir -p ~/.config/git
EMAIL=$(git config --get user.email)
echo "$EMAIL $(cat $PUB_KEY)" >> ~/.config/git/allowed-signers
git config --global gpg.ssh.allowedSignersFile ~/.config/git/allowed-signers
```

### Signing with GPG key

To use GPG keys to sign commits:

```bash
git config gpg.format openpgp
git config user.signingkey "GPG KEY" #set GPG key value
```
