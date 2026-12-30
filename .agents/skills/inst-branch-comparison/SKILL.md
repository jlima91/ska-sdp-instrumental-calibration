---
name: inst-branch-comparison
description: Compare the INST (instrumental calibration) pipeline output and performance of two branches or commits, for example a feature branch against main. Covers setting up a worktree, running both versions with the same input, config and venv, checking the scientific results (h5parm, plots, logs, metadata), telling real changes from run-to-run noise, measuring time, CPU and memory, and writing up the result. Use when asked to check that a branch gives the same results as main, to find what a branch changes in the pipeline output, or to compare the speed or memory use of two versions.
---

# Comparing two INST pipeline versions

This skill compares two versions of the pipeline, called **base** (usually
`main`) and **branch** below. It answers two questions:

1. **Scientific:** for the same input and config, does the branch produce
   the same calibration results? If not, what differs, and is the
   difference caused by the branch or is it run-to-run noise?
2. **Performance:** does the branch change the run time, CPU time or
   memory use, and why?

## Ground rules

- Run the pipeline only when the user asks. Each run takes minutes and
  uses most of the machine's CPU and memory. Agree on the dataset and the
  number of runs first.
- Change only one thing between base and branch: the source code. Use the
  same input data, sky model, dask layout and Python environment.
- Do at least **two runs of each version**. Without repeats you cannot
  tell a branch change from run-to-run noise, and one slow run can look
  like a regression.
- Run the versions one at a time, never at the same time, and keep other
  heavy work off the machine while they run.
- Do not edit or delete the user's existing files. Keep everything for one
  comparison in one new directory, for example
  `compare-<branch>-vs-<base>/`.

## 1. Plan and check parity

Before running anything:

1. Note both commits (`git rev-parse --short HEAD`, and the base commit).
   Note any uncommitted changes in the branch run, because they are part of
   what is tested.
2. Diff the source between the versions:
   `git diff <base>...<branch> --stat -- src/` and read the stages you
   expect to matter. This tells you which outputs should change and which
   should not.
3. Check that **both versions accept the same config keys and CLI
   flags**. If a flag or key exists on only one side, find the equivalent
   on the other side and write it down. For example, a new CLI flag on
   the branch may do what a config key set in every stage does on the
   base.
4. Make one config per version (`config_base.yaml`, `config_branch.yaml`)
   in the comparison directory. Keep them as close as possible, and diff
   them to confirm the only differences are the ones from step 3.
5. Check for default changes on the branch (for example plot settings
   that changed from `True` to `False`). Set such options explicitly in
   both configs, so that the defaults do not affect the comparison.
6. Note dependency changes (`git diff <base>...<branch> -- uv.lock`).
   Both runs share one venv, so these are **not** tested. Say so in the
   write-up.

## 2. Set up the run scripts

Check out the base version in a worktree:
`git worktree add ../inst-cal-<base>-wt <base>`.

Always create two new run scripts in the comparison directory,
`run_base.sh` and `run_branch.sh`, so that the comparison can be
reproduced from that directory alone. Do not use or edit the user's own
run scripts. Start each one from the **committed** `run_inst.sh` of the
version it runs, so its logic matches that version's `_utils.sh` and
`inst.sh`:

```bash
git show <commit>:scripts/dev/run_inst.sh > compare-<branch>-vs-<base>/run_<side>.sh
```

`run_inst.sh` targets the DP HPC cluster. Make these changes in both
scripts to run them on the local machine.

**Above `NO NEED TO EDIT BELOW THIS`** (the configuration section):

- Set `REPOROOT` to the absolute path of the worktree (base) or of this
  repo (branch). The script derives it from its own location, which is
  wrong in the comparison directory.
- Set `ENTRYEXEC=('bash')` instead of the `sbatch` array, and drop `JIRA`,
  `NODES` and `PARTITION`.
- In `ENV_SETUP_SCRIPT`, replace the module lines with the venv of
  **this** repo, so the two runs share one environment. `PYTHONPATH` makes
  each run import its own version's code instead of the code installed in
  the venv:

  ```bash
  VENVPATH="/absolute/path/to/this/repo/.venv"
  activate_python_environment "$VENVPATH"
  export EVERYBEAM_DATADIR="${VENVPATH}/share/everybeam"
  export PYTHONPATH="${REPOROOT}/src"
  ```

  If the venv is missing, create it with
  `uv sync --python 3.11 --all-extras --all-groups`.
- Set `ASSUME_YES=true`, because agents run non-interactively.
- Set `COMMAND` to the pipeline to compare, and `CONFIG` to the absolute
  path of `config_base.yaml` or `config_branch.yaml`.
- Set `SCENARIO`, the name of the output directory: `run_base` or
  `run_branch`. If it already exists, a numeric suffix is added.
- Set `INPUT_MSES` and the sky model (`GLEAM_SKYMODEL` or `SKA_SKYMODEL`)
  to absolute paths, because the job runs inside `<SCENARIO>/`. Ask the
  user for these paths; do not guess them or search the disk for data.
- Add `THREADS_PER_WORKER`, `MEMORY_PER_WORKER` and `EXTRA_CLI_ARGS` if
  the runs need them.

**Below that line:**

- Pass the added variables on, next to the existing `--config` line:

  ```bash
  append_cli_opt_from_var opt_cli_opt THREADS_PER_WORKER --threads-per-worker
  append_cli_opt_from_var opt_cli_opt MEMORY_PER_WORKER --memory-per-worker
  append_cli_opt_from_var opt_cli_opt EXTRA_CLI_ARGS --extra-cli-args
  ```

- Remove `--disable-stdout-logs`, so the logs also reach the console log.

Diff the two scripts: only `REPOROOT`, `CONFIG` and `SCENARIO` may differ.
The logic below `NO NEED TO EDIT BELOW THIS` may also differ if the branch
changed the helper scripts; note it if so.

After the first base run, check the log to confirm the code was loaded
from the worktree (the traceback paths or module paths name
`inst-cal-<base>-wt/src`). If it was loaded from the main repo, the
comparison is invalid.

## 3. Run

Start each run from the comparison directory, so that `SCENARIO` is
created there, and wrap it in `time` to get wall and CPU time:

```bash
cd compare-<branch>-vs-<base>
{ time bash run_base.sh ; } > run_base.console.log 2>&1
{ time bash run_branch.sh ; } > run_branch.console.log 2>&1
```

Each run can outlast a command timeout, so start it in the background and
wait for it to finish before starting the next one. Name the repeats
`run_base_repeat`, `run_branch_repeat`, and so on. Alternate the versions
(base, branch, base, branch) so that a change in machine load does not hit
only one side.

Each run directory has `output/`, `reports/` and `logs/captured.log`.
The layout is documented in the header of `scripts/user/inst.sh`.

After each run, check `logs/captured.log` and the console log for
`Application finished successfully` and for errors. A
`CommClosedError` traceback logged **after** `FINISH`, during dask
shutdown, is harmless; note it but do not treat it as a failure.

## 4. Scientific comparison

Work through the outputs from the most to the least important. Save every
diff report under `comparison/` so the write-up can link to it.

### 4.1 h5parm gain tables (the main result)

```bash
for f in $(cd run_base/output && find . -name '*.h5parm'); do
  name=$(basename "$f" .h5parm)
  h5diff -r "run_base/output/$f" "run_branch/output/$f" \
    > "comparison/h5diff_${name}.txt" 2>&1
  echo "$f: exit $?"
done
```

Exit code 0 and `0 differences found` for every dataset (`val`,
`weight`, `ant`, `freq`, `pol`, `time`) and attribute means
bit-identical. If they differ, use `h5diff -r -d <delta>` or
`-p <relative>` to see the size of the difference, and check the dtype
(float32 or float64) before judging it.

If a table exists on only one side, find out which config key or flag
controls its export (step 1.3).

### 4.2 Output file lists

```bash
diff <(cd run_base/output && find . -type f | sort) \
     <(cd run_branch/output && find . -type f | sort)
```

Every file that exists on only one side must be explained by the code
diff. Timestamped file names (`*_<date>.cli.yaml`, `.config.yaml`,
`.log`) differ in every run; match them by suffix.

### 4.3 YAML and JSON files

Diff `*.config.yaml`, `*.cli.yaml`, `ska-data-product.yaml`,
`.temp/batchlet_config_inst.json` and `.temp/dask_custom_config.yaml`.
Expected differences: paths, the dask scheduler port, timestamps (for
example `CATALOGUE_METADATA_UPLOADED_AT` in `sky/.../sky_model.csv`), and
the config keys and flags from step 1.3. Anything else needs an
explanation.

### 4.4 Plots

Compare PNGs pixel by pixel, not by file hash (PNG metadata can differ):

```python
import numpy as np
from PIL import Image

a = np.asarray(Image.open(path_base).convert("RGB"))
b = np.asarray(Image.open(path_branch).convert("RGB"))
n_diff = int(np.any(a != b, axis=-1).sum()) if a.shape == b.shape else -1
```

Report the number of identical plots and the range of differing pixels.
For a differing plot, find where the differences are (panel area, axis
labels, legend) by plotting the difference mask or an overlay, and look
at both images.

### 4.5 Logs

Compare the application log (`output/*.log`) as message content. Its
lines look like
`1|<timestamp>|INFO|<host>|<thread>|<func>|<file>#<line>||<message>`.
Drop the timestamp, host, thread and line number, mask paths and
durations, and sort:

```bash
norm() {
  awk -F'|' '{msg=$0; sub(/^([^|]*\|){8}/, "", msg);
              f=$7; sub(/#.*/, "", f); print $3"|"$6"|"f"|"msg}' "$1" \
  | sed -E 's#/[^ ,:'"'"'"]+/#<PATH>/#g; s/[0-9]+\.[0-9]+ ?s\b/<DUR>/g' \
  | sort
}
diff <(norm run_base/output/*.log) <(norm run_branch/output/*.log) \
  > comparison/diff_app_log_messages.txt
```

Line numbers differ whenever a file changed, which is why they are
dropped. Multi-line messages need a check by hand.

In the diff, look for:

- new or missing messages, explained by the code diff;
- changed numbers in the same message (for example `flag_dimension` MAD
  values and `flagged=` counts in `flag_gain`);
- the count of warnings such as `Phasor fit failed, returning NaNs`;
- any `ERROR` or traceback.

### 4.6 New outputs on one side

For outputs only one side writes (for example QA exports under
`derived/`), check them against their source. Also compare them between
the two branch runs, to learn whether they are reproducible.

## 5. Branch change or run-to-run noise?

For every difference found in step 4:

1. **Compare the repeats.** Diff `run_branch` against `run_branch_repeat`
   (and base against its repeat) in the same way. If two runs of the same
   version differ as much as base and branch do, the difference is noise.
2. **Check the input of the stage.** If the stage that writes the
   differing output gets bit-identical input on both sides (for example
   the h5parm of the stage before it), the cause is inside that stage.
3. **Check the code of the stage.** `git diff <base>...<branch> --` the
   stage module, the processors it calls and the plot code. If the
   computing code is the same on both sides, the branch did not change the
   result directly.
4. **Reproduce offline** if the cause is still unclear: load the stage
   input from the h5parm, call the processor function in a loop, serially
   and in a thread pool, and count the differing results. Keep the test
   script in the comparison directory.

Known noise in this pipeline:

- **`flag_gain` curve fits** (`PhasorPolyFit`, `mode=poly`) were not
  deterministic, even for bit-identical input, before POL-65 (on `main`
  since 2026-12-03). The polynomial used raw frequency in Hz, so the fit
  was badly conditioned, and last-bit
  differences from NumPy SIMD loops on differently aligned temporary
  arrays grow to the 5th significant digit. It shows mostly on the
  cross-pol (XY/YX) series: different MAD values, curve-fit plots and
  `gain_fit_flag.zarr` values, and a `Phasor fit failed` count that
  changes by about 1. The flags themselves do not change.
  POL-65 fits on a frequency axis scaled to [-1, 1]. Whether this noise is
  gone was not checked: compare the repeats before relying on it.

Add any new source of noise you find to this list.

## 6. Performance comparison

### 6.1 Overall numbers per run

| Metric | Source |
| --- | --- |
| Pipeline time | `START` to `FINISH` lines of the application log |
| Wall, user and system CPU | `time` output at the end of `run_*.console.log` |
| Peak memory | `reports/benchmon_traces_<host>/mem_report.csv`: max of `MemTotal - MemAvailable` (kB) minus its first value. This is the whole machine, so other processes count too. |

Pipeline time excludes dask startup and benchmon post-processing, so it is
better than wall time for comparing versions.

Put all runs in one table. Judge a difference against the spread between
repeats of the same version. If the spread is as large as the
difference, say there is no measurable change.

### 6.2 Graph generation and compute

The pipeline first runs through all stages to build one dask graph, then
computes it in one step (`task_manager.compute()` in
`InstrumentalDaskRunner.execute`). Only the MSv2 to Zarr cache conversion
is computed while the graph is built: in `target_load_data`, and in
`load_data` of versions up to 2.1.0 (newer calibrator pipelines read their
inputs in place, so skip the conversion step). Split the run into:

- `START` to the end of cache conversion (log line `MSv2->Zarr Visibility
  cache conversion: finished`);
- graph generation: from there to the last stage log line before compute
  (newer code logs `Dask graph generation finished, starting compute`);
- submission: until the first task starts;
- compute: first task start to last task end.

Get task data from `reports/dask_performance_report.html`. It is a Bokeh
document; the Task Stream data source has `start`, `duration`, `name`,
`key` and `worker` columns (some may be base64-encoded arrays). Note:

- **Dask stores the middle of each task bar in `start`.** The real start
  is `start - duration / 2`. Check: the last task should end just before
  the `FINISH` log line.
- Count only compute tasks. Leave out transfers and disk reads and
  writes, and the cache-conversion tasks that run before graph
  generation.
- Report per run: number of tasks, task time summed over threads, thread
  use (`task time / (threads × compute time)`) and the transfer time from
  the report summary.

The same task time in a shorter compute phase means better scheduling,
not less work.

### 6.3 Where the time goes

If compute times differ, find the stage where the runs diverge. Take
milestones from the task stream: end of calibration (first h5parm export),
end of gain flagging, end of the last plot task. Then look at the
longest tasks and **which worker ran them**.

Known effect: the plot tasks (`plot_bandpass_terms`, `plot_curve_fit`)
are mostly Python and hold the GIL. Two or three of them on one dask
worker run about two or three times slower than one alone. A different
graph size can change where dask places them, which shifts the run time
by about 30 s on either version without any code change. Check the
placement before calling a time difference a speed-up or a regression.

## 7. Write-up

Write `COMPARISON.md` in the comparison directory with these sections:

1. **Verdict** — a few bullets: are the results identical, what is new,
   what differs and why, and the performance result.
2. **Setup** — table of commits, environment, config, extra CLI args, run
   directories and wall times; the settings common to both; what is not
   tested (for example dependency bumps).
3. **Results** — h5parm, output files, YAML/JSON, plots, logs, each with
   links to the reports in `comparison/`.
4. **Why X differs** — the evidence from step 5.
5. **Reproducibility check** — base against repeat and branch against
   repeat.
6. **Performance** — the tables from step 6 and the explanation.
7. **Possible follow-up** — issues found that are out of scope.
8. **Files** — what each file and directory is, and what was deleted.

State measured facts plainly, and mark anything not checked as such (for
example "most likely ... This was not checked task by task").

## 8. Clean up

- Remove the worktree: `git worktree remove ../inst-cal-<base>-wt`. The
  run scripts stay in the comparison directory.
- Ask before deleting large run outputs. If the user agrees, delete
  `output/.cache/` (the visibility cache) and other bulky intermediates
  after their diff reports are saved, and list what was deleted in the
  write-up.
