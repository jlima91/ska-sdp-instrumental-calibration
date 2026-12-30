# Spike plan: fit rotation measures for all antennas in one block

## Context

`model_rotations` in `src/ska_sdp_instrumental_calibration/xarray_processors/rotation_measures.py` creates one Dask fit task per antenna and solution interval. The spike asks whether one task per solution interval, covering all antennas, makes the channel RM stage faster without changing results or using too much memory.

The outcome is a branch with prototype code, and a Confluence page with the numbers and a recommendation. Production changes are a follow-up story.

## What we already know

Quick probe on the workstation (24 threads, 62 GB), synthetic gains, `max_rm=50`, one BLAS thread. The single-block column is the sum of separately timed steps (spectrum and fit). No single-block prototype exists yet, and nothing was run on a distributed cluster.

| Antennas x channels | Current fit, serial | Single block, shared matrix, serial | Tasks now (for `rm_est`) |
|---|---|---|---|
| 40 x 432 | 0.26 s | about 0.02 s | 891 |
| 512 x 432 | 2.9 s | about 0.12 s | 11,275 |
| 512 x 3456 | about 123 s (from 12 antennas) | about 1.1 s (from 12 antennas) | 9,259 |

What this means for the spike:

1. **Rebuilding the `exp(-2i * lambda^2 * RM)` matrix is most of the cost.** At 3456 channels it takes about 235 ms of the 240 ms spent per antenna. Sharing it should matter more than threads.
2. **Dask overhead is visible.** 512 x 432 took 4.8 s with Dask's 16-thread scheduler, against 2.9 s in a plain serial loop.
3. **The refinement fit is cheap.** `fit_curve` takes 0.2 to 0.8 ms per antenna, so it can stay a loop.
4. **Small data will not show a stage-level gain.** For 40 x 432 the fit is about 0.3 s of CPU, while the existing run in `output_rm/o_only_rm` took 49 s to compute. Fit time and stage time must be reported separately.
5. **That existing run is not a valid baseline for results.** Bandpass calibration was off, so every antenna had identity gains, no RM was detected and the refinement never ran.

## Variants

| Name | Dask layout | Inside the task |
|---|---|---|
| Baseline | one task per antenna | current code, untouched |
| NumPy | one task per solution interval | antenna axis added, matrix built once, `fit_curve` looped over detected antennas |
| Threads, unshared | one task per solution interval | current `model_rotations_ufunc` per antenna in a `ThreadPoolExecutor` |
| Threads, shared | one task per solution interval | as above, with the matrix built once |

The threaded variants run with 1, 4 and 8 threads. The 1-thread runs separate the effect of the single block from the effect of threads, and the shared/unshared pair isolates the effect of the matrix.

## Steps

### 1. Set up
- Copy this plan to `RM_SINGLE_BLOCK_SPIKE_PLAN.md` in the repo root and leave it untracked.
- Branch from `main` as `dhr-694-spike-rm-single-block`. Leave the existing local changes (`.make`, tests, `output_rm/`, config files) out of every commit.

### 2. Write the equivalence test first
New file `tests/unit/ska_sdp_instrumental_calibration/xarray_processors/test_rotation_measures_block.py`. It compares each variant with the baseline on one synthetic gaintable that contains:
- known RMs plus noise, with a reference antenna other than 0
- flagged channels, a fully flagged antenna, and a NaN gain in an unflagged channel
- a noise-only antenna with no detection
- two solution intervals, and more than 4096 RM grid points (the `get_rm_spec` chunk size)

| Output | Tolerance (absolute) |
|---|---|
| `rm_est`, `const_rot` | 1e-6 |
| `rm_peak` | same grid point |
| `rm_spec`, `J` | 1e-5 |
| Flagged, reference and undetected antennas | exactly zero RM |

The probe already showed `rm_spec` differences up to 7e-6 at 3456 channels, from single-precision rounding. If a larger size exceeds 1e-5, report it and agree a new limit; do not loosen it silently.

### 3. Build the prototype
New module `src/ska_sdp_instrumental_calibration/xarray_processors/rotation_measures_block.py`, so the baseline code stays unchanged.
- Chunk with `time=1, antenna_name=-1, frequency=-1`, and select the reference antenna inside the block.
- Reuse `compute_rm_parameters`, `RotationMeasureData.constructor`, `calculate_phi_raw`, `fit_curve`, `pol_to_jones` and `jones_to_pol`. `calculate_phi_raw` indexes a single antenna, so the NumPy variant needs an antenna-axis version of it, and of the mask, normalisation and spectrum functions.
- Keep building the matrix in slices of 4096 RM values, so memory stays bounded when `max_rm` is `None`.
- Keep the current data types. The matrix and phasors are `complex64`, and promoting them would change both speed and results.

**How the variants share one branch.** They differ only in the function that runs inside the Dask task, so everything around it is written once:

```python
# rotation_measures_block.py (new)
def fit_block_numpy(gain, weight, refant, rm_vals, lambda_sq, ...): ...
def fit_block_threads(gain, weight, refant, rm_vals, lambda_sq, ...,
                      n_threads=4, share_matrix=True): ...

BLOCK_FITS = {"numpy": fit_block_numpy, "threads": fit_block_threads}

def model_rotations_block(gaintable, ..., variant, **fit_options):
    # shared: rechunk, build template, map_blocks, wrap the outputs
    # the block function calls BLOCK_FITS[variant](...)

# rotation_measures.py (only change: a check at the top of model_rotations)
variant = os.environ.get("INST_RM_VARIANT", "baseline")
if variant != "baseline":
    from .rotation_measures_block import model_rotations_block  # avoids a circular import
    return model_rotations_block(..., variant=variant)
# existing code continues unchanged
```

- Both fit functions take and return the same arrays, so one parametrised test and one benchmark script cover them.
- The benchmark and tests call `model_rotations_block` directly. Only full pipeline runs use the environment variable, so no config schema change is needed.
- The variable is read once, when the graph is built, and passed on as an argument. Workers do not need it set.
- Commit in order: tests and shared wrapper, NumPy variant, threaded variant, switch, benchmark. Each variant can then be reviewed or dropped alone.
- The spike branch is not merged. The follow-up story puts the chosen variant into `rotation_measures.py` and leaves out the switch and the other variant.

### 4. Build the benchmark
New folder `scripts/benchmark/rm_single_block/` with a sweep script, a SLURM wrapper modelled on `scripts/benchmark/inst.sh`, and a summary script that writes CSV and plots.

| Metric | How it is measured |
|---|---|
| Fit run time | wall time to compute `rm_est`, with the input gaintable already persisted on the workers |
| Graph build time | time in `model_rotations` plus `dask.optimize` |
| Task count | size of the optimised graph |
| Peak worker memory | highest `ru_maxrss` of any worker, using a fresh cluster per variant, reported with its value before the fit |

Use a `LocalCluster` with 4 workers of 4 threads, matching `output_rm/run.sh`. Do one warm-up and at least 5 timed repeats, and report median and spread. Never run two benchmarks at once. Record the BLAS thread count seen inside the workers.

### 5. Run the sweep
- **Main grid:** 40, 128, 256 and 512 antennas x 432, 1728 and 3456 channels, with one solution interval.
- **One change at a time from 512 x 432:** 4 solution intervals (nested threads may oversubscribe the CPU), 3-channel chunks instead of 216, and `max_rm=None`.
- **Workstation:** the full sweep.
- **HPC node:** the corner sizes of the grid and the 4-interval case. The branch must be installed there, because the existing script loads a released module.

### 6. Run the full stage
Run the pipeline with `load_data`, `predict_vis`, `bandpass_calibration` and `generate_channel_rm` enabled and plots off, using a copy of the config.
- `cal_bpp_vis-lg3-rotated.small.ms` (40 antennas, 432 channels) on the workstation
- `cal_bpp_vis-lg3-rotated.ms` (40 antennas, 3456 channels) on the HPC node

Compare stage time, the Dask performance report and the final gain solutions against the baseline. Real data covers 40 antennas only, so stage-level results for larger arrays will be an estimate and labelled as one.

### 7. Decide and write up
- **Are threads needed?** Not if NumPy is within 10% of the best threaded variant, or faster, at every workstation size. In that case skip the threaded variants on HPC and in step 6, and record the workstation numbers as the reason.
- **Adopt a single block?** Yes if results are within tolerance, it is not slower at any size beyond the measured spread, and peak worker memory stays within the 16 GB per worker used today.
- Draft the Confluence page as Markdown: question, method, results tables, where each option is faster or slower, recommendation, and follow-up story. There is no Confluence connection here, so someone needs to paste it in.

## Risks to watch

- **Lost parallelism:** with one solution interval, the whole fit runs as one task on one worker.
- **Memory on one worker:** `rm_spec` for all antennas now sits on a single worker. This is small at `max_rm=50` (about 16 MB for 512 x 3456) but grows with the RM grid when `max_rm` is `None`.
- **Hidden threads:** Dask cannot see threads started inside a task, so they compete with other tasks on that worker.
- **Plots:** `get_plot_params_for_station` picks one antenna lazily. Check that it still works when all antennas share a chunk.

## Verification

- `uv run pytest tests/unit/ska_sdp_instrumental_calibration/xarray_processors` passes, including the unchanged `test_rotation_measures.py`.
- `make python-lint` passes on the branch.
- The sweep script reproduces the results table from one command, and the CSV files behind the page are kept.
- One full pipeline run per compared variant finishes with plots on, to cover the plotting path.

| Acceptance criterion | Covered by |
|---|---|
| Run time, task count, graph build time and memory for all three options | steps 4 and 5 |
| Reason recorded if threads are unnecessary | step 7 |
| Output matches baseline, including flagged channels | steps 2 and 6 |
| Sizes where each option is faster or slower | steps 5 and 7 |
| Confluence page and prototype branch | steps 3 and 7 |

## Needed from the team

- (Done) The Jira ticket number: DHR-694.
- Someone with HPC access to submit the SLURM jobs.
- Agreement on the tolerances in step 2 and the 10% rule in step 7.
