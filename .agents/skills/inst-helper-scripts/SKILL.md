---
name: inst-helper-scripts
description: Rules and checks for changing the INST helper scripts that run the pipeline - scripts/user/inst.sh, scripts/dev/run_inst.sh, scripts/dev/_utils.sh, setup_testdir.sh, ipy_cluster.py and scripts/bin/*. Use whenever editing, adding, renaming or removing any of these scripts or their options, changing the output layout of a run, or touching the bash helper functions, even for a one-line fix. Not for scripts/benchmark/ or scripts/ska_low_sim/, which are separate tools.
---

# Maintaining the INST helper scripts

The helper scripts are documented for users in `docs/src/how_to/running_pipeline.rst`: `ipy_cluster.py` in Method 3, `inst.sh` in Method 4, and `run_inst.sh` and `setup_testdir.sh` in Method 5. Read it before changing or adding a script.

| Script | Role |
| --- | --- |
| `scripts/user/inst.sh` | Self-contained runner for any INST pipeline, locally or via `sbatch`: runs the pipeline through `batchlet`, starts a dask cluster, captures logs, sets the output layout, and optionally monitors resources. Users may download and run it on its own. |
| `scripts/dev/run_inst.sh` | Developer wrapper for the SKA DP HPC cluster. Loads the metamodules, puts the checkout first on `PYTHONPATH`/`PATH`, and starts `inst.sh` in a clean environment (`env -i`), via `sbatch` by default. |
| `scripts/dev/_utils.sh` | Shared bash functions sourced by the dev scripts. Not run directly. |
| `scripts/dev/setup_testdir.sh` | Clones the repo into a test directory and installs extra packages on top of the metamodules. Prints the lines to add to `run_inst.sh`. |
| `scripts/dev/ipy_cluster.py` | Starts a dask `LocalCluster` and keeps it running, for use with `--dask-scheduler`. |
| `scripts/bin/*` | Run the pipeline CLIs from the checkout without installing them. |

`scripts/benchmark/` (which has its own `inst.sh`) and `scripts/ska_low_sim/` are separate tools and are not covered by these rules.

## Rules

- **`inst.sh` stays self-contained.** It keeps copies of the functions it needs from `_utils.sh`, under `Helper functions`, because users may download it on its own. Change both copies together, and diff the function bodies, for example:

  ```bash
  diff <(sed -n '/^log() {/,/^}/p' scripts/dev/_utils.sh) \
       <(sed -n '/^log() {/,/^}/p' scripts/user/inst.sh)
  ```

  Blank lines may differ; the code must not.
- **`inst.sh --help` is the CLI reference.** It prints the comment block between the two `#####...` lines at the top of the file. Keep both marker lines. Document new options and output-layout changes in that block.
- **`run_inst.sh` has a configuration section.** Users edit only the part above `NO NEED TO EDIT BELOW THIS`; keep the logic below it. Developers may also keep their own local copies of the script, so tell the user what changed below that line.
- **Keep the `inst-branch-comparison` skill in step.** Its section 2 lists the edits that turn `run_inst.sh` into a local run script, and it relies on the variables of that script, the options and output layout of `inst.sh`, and functions from `_utils.sh`. When you change any of these, check `.agents/skills/inst-branch-comparison/SKILL.md` and update it in the same change.
- **Clean environment.** `run_inst.sh` starts `inst.sh` under `env -i`. Any environment variable the run needs must be added with `append_env_var` or set in `ENV_SETUP_SCRIPT`.
- **Keep the docs in step.** When adding, renaming or removing a script or option, update the table above, and the matching method in `docs/src/how_to/running_pipeline.rst`. Then search for the old name with `git grep` (ignore `docs/build`, which is generated). The docs link to `blob/main/...`, so a renamed script's link resolves only after the change reaches `main`.

## Checks

Run for every changed script:

```bash
bash -n <script>
shellcheck <script>
bash scripts/user/inst.sh --help
```

and `make docs-build html` if the docs changed.

`shellcheck` and `shfmt` must be installed (for example with mise or the system package manager). Indentation is set in `.editorconfig`. The scripts already have some shellcheck findings (mostly namerefs and traps), and `inst.sh` is not fully `shfmt`-clean: add no new findings, and don't reformat unrelated lines.
