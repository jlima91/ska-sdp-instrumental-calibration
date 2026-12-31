# Instructions for agents

## Skills

The skills for this repository are in `.agents/skills/<name>/SKILL.md`. Before starting a task, check the `description` at the top of each one, and read and follow the skills that match, as if they were your agent's own built-in skills. Keep them agent agnostic: do not name the tools or paths of one specific agent.

## Where to look

- `DEVELOPMENT.md`: make targets, links in shared markdown files, release steps.
- `docs/src/how_to/setup_dev_environment.md`: uv environment, git hooks, commit signing.
- `docs/src/pipeline_flow.rst`: what each stage does, and how the lazy execution works.
- `docs/src/how_to/running_pipeline.rst`: the helper scripts. Load the `inst-helper-scripts` skill before changing them.

## Working on the code

- Stages must stay lazy: they only add to the dask graph, and the runner computes it at the end. Do not compute visibility or gain table data while the graph is built, for example with `.compute()`, `.load()`, `.values` or `np.asarray()`. Reading coordinates and small metadata is fine, and so is using NumPy inside functions that run as dask tasks. The one exception is the MSv2 to Zarr cache conversion in the `load_data` stages, which is computed straight away.
- Do not run the full pipeline unless asked: it takes minutes and most of the machine's CPU and memory.
- To run some of the tests, use `uv run pytest --no-cov <path>`. Without `--no-cov` the command fails even if the tests pass, because the total coverage is below the 85% limit.
- Add type hints to the signatures of new functions and classes, and numpy-style docstrings. Leave the types out of the docstrings: `sphinx-autodoc-typehints` takes them from the signatures.
- After changing the dependencies in `pyproject.toml`, run `uv lock` to update `uv.lock`.
- Do not change the version number or `.release` unless the task is a release. The release steps are in `DEVELOPMENT.md`.
- Ruff checks only `src` and `tests`. Do not reformat `scripts`, `notebooks` or `docs`.
- `.make` is a git submodule shared by the SKA repositories. Do not edit it.

## Commits

- Message format: `<JIRA ticket>: <imperative summary>`. For examples, look at the git log history. Ask for the ticket if you do not know it.
- Add user-visible changes to `CHANGELOG.md`, under `## main`.
- The `pre-commit` hook runs lint, all the tests, the package build and the docs build, so it is slow.
- Commit or push only when asked.

## Setup for Claude Code

If you are Claude Code and `CLAUDE.md` or a skill link is missing, create `CLAUDE.md` in the repository root with the single line `@AGENTS.md`, and link each folder in `.agents/skills/` into `.claude/skills/` with a relative symlink. Do not overwrite existing files. Add `/CLAUDE.md` and `/.claude` to the local `.git/info/exclude`, if they are not there yet. Then ask the user to start a new session.
