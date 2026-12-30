# DHR-694 spike: fitting rotation measures for all antennas in one block

**Status:** workstation results complete. HPC runs are still to do.

## Answer

**Yes, use a single block.** One Dask task per solution interval, with the phasor matrix built once, fits rotation measures (RMs) 3 to 26 times faster than one task per antenna, for one solution interval. It uses less memory, and the RM estimates are identical.

- **Most of the gain comes from sharing the matrix**, not from threads.
- **NumPy or threads depends on the array size.** NumPy is simpler and costs at most about 0.5 s more at up to 68 antennas. At 512 antennas and 13,824 channels, 8 threads take 4.4 s against 7.9 s for NumPy.
- **The pipeline is not noticeably faster at 40 antennas.** The fit is under 1 s of a 50 s run at 432 channels.

## Decisions needed

1. **Which array size do we design for?** For up to 68 antennas we recommend NumPy. For 512 antennas with 1728 channels or more, we recommend threads with a shared matrix.
2. **Should the RM spectrum be checked against double precision instead of the current code?** NumPy misses the 1e-5 limit against the current code at 13,824 channels, but it is the more accurate of the two (see [Accuracy](#accuracy)).

## What was compared

`model_rotations` creates one Dask task per antenna and solution interval. Each task rebuilds the same `exp(-2i * lambda^2 * RM)` matrix.

| Option | Dask tasks for the fit | Inside the task |
|---|---|---|
| Baseline | one per antenna and solution interval | current code |
| NumPy | one per solution interval | antenna axis added, matrix built once |
| Threads | one per solution interval | loop over antennas in a `ThreadPoolExecutor`, matrix built once |

**Setup:** one 24-thread, 62 GB workstation, with 4 Dask workers of 4 threads. Gains are synthetic, with noise, flagged channels and one flagged antenna. Unless stated, there is one solution interval, 216 channels per chunk and `max_rm=50`. Times are medians of 5 repeats, or 2 to 3 for slow cases, and cover only the fit.

## Results

### Run time

![Fit run time against antennas for each channel count](scripts/benchmark/rm_single_block/results/workstation/run_time.png)

| Antennas | Channels | Baseline (s) | NumPy (s) | Threads, 4 (s) | Threads, 8 (s) |
|---|---|---|---|---|---|
| 40 | 432 | 0.60 | **0.09** | 0.11 | 0.10 |
| 68 | 432 | 0.92 | **0.11** | 0.13 | 0.13 |
| 512 | 432 | 7.14 | **0.28** | 0.48 | 0.52 |
| 68 | 1728 | 1.33 | **0.27** | 0.28 | 0.27 |
| 512 | 1728 | 9.60 | 0.79 | **0.63** | 0.76 |
| 40 | 3456 | 1.59 | 0.49 | 0.49 | **0.46** |
| 68 | 3456 | 2.55 | 0.58 | 0.54 | **0.51** |
| 512 | 3456 | 17.6 | 1.67 | 1.56 | **1.29** |
| 40 | 13,824 | 5.49 | 1.87 | 1.70 | **1.57** |
| 68 | 13,824 | 8.58 | 2.23 | 1.99 | **1.71** |
| 512 | 13,824 | 55.2 | 7.93 | 6.25 | **4.43** |

### Where each option is faster or slower

| Option | Faster | Slower |
|---|---|---|
| Baseline | nowhere tested | every size |
| NumPy | 432 channels at almost every array size, and with 4 solution intervals | 128 or more antennas with 1728 or more channels |
| Threads | 128 or more antennas with 1728 or more channels, and every array size at 13,824 channels | 432 channels, where starting threads costs more than it saves |

The plan called threads unnecessary if NumPy was within 10% of the best threaded time at every size. **That condition is not met**, so both options are reported.

### Tasks, graph build time and memory

| Antennas x channels | Tasks, baseline | Tasks, single block | Build, baseline | Build, single block | Peak worker memory, baseline | Peak, NumPy | Peak, threads (8) |
|---|---|---|---|---|---|---|---|
| 68 x 432 | 1,503 | 21 | 0.16 s | 0.03 s | 221 MB | 208 MB | 202 MB |
| 512 x 432 | 11,271 | 21 | 0.94 s | 0.03 s | 294 MB | 239 MB | 236 MB |
| 68 x 13,824 | 1,237 | 21 | 0.09 s | 0.02 s | 2,411 MB | 873 MB | 864 MB |
| 512 x 13,824 | 9,231 | 21 | 0.93 s | 0.04 s | 2,530 MB | 1,634 MB | 1,561 MB |

Peak memory includes about 200 to 300 MB in use before the fit. The baseline needs more because every running task holds its own matrix, which is about 290 MB at 13,824 channels.

### Other settings, at 512 antennas x 432 channels

| Change | Baseline | NumPy | Threads (8) |
|---|---|---|---|
| 4 solution intervals | 26.0 s (43,536 tasks) | **0.31 s** (69 tasks) | 0.55 s |
| 3 channels per chunk | 6.50 s | **0.30 s** | 0.50 s |
| No RM limit (`max_rm=None`) | 9.25 s | **0.44 s** | 0.70 s |

The number of baseline tasks grows with antennas and solution intervals. It did not grow with the number of frequency chunks, which the ticket had suggested.

### Why sharing the matrix matters

Threads that rebuild the matrix for each antenna lose most of the gain. At 40 x 3456 they are slower than the baseline, and 8 threads use 1.3 GB.

| Antennas x channels | Baseline | 8 threads, matrix rebuilt | NumPy, matrix shared |
|---|---|---|---|
| 40 x 3456 | 1.65 s | 1.90 s | **0.50 s** |
| 512 x 432 | 7.21 s | 1.09 s | **0.28 s** |

This comparison was stopped before the 512 x 3456 case, to save time.

## Accuracy

**Synthetic gains.** RM estimates, RM peaks, constant rotations and `J` are identical to the baseline in every case. Unit tests also cover flagged channels, a NaN gain, a fully flagged antenna, an antenna with no detection and the reference antenna.

**RM spectrum.** Threads match the baseline exactly. NumPy differs by up to 2e-6 at 3456 channels or fewer, and by up to 2.3e-5 at 13,824, above the planned 1e-5 limit. A double-precision calculation for 16 antennas shows the error is in the current code:

| Channels | Largest error, baseline and threads | Largest error, NumPy |
|---|---|---|
| 3456 | 9.4e-7 | 6.4e-7 |
| 13,824 | 2.3e-5 | 9.2e-7 |

The peak of the spectrum is close to 1, so neither error is significant for the fit.

**Plots.** On the rotated dataset, the pipeline also runs with plots on, and NumPy and threads give pixel-identical plots.

**Full pipeline.** Load, predict, bandpass and channel RM stages were run once per option on two simulated 40-antenna datasets. Threads used 4 threads.

| Dataset | Fitted RMs (rad/m^2) | Final gains compared with baseline | Compute time: baseline, NumPy, threads |
|---|---|---|---|
| 432 channels | about 1e-4 or less, so almost no rotation | identical | 49.2 s, 48.2 s, 47.8 s |
| 1382 channels, ionospheric TEC screen | -0.032 to 0.009 | identical | 94.7 s, 95.3 s, 96.3 s |

These time differences are too small to rank the options from single runs.

## Limits of these results

- No HPC results yet.
- Arrays larger than 40 antennas, and 13,824 channels, were tested with synthetic gains and only for the fit. The effect on total pipeline time at those sizes is not known.
- The rotated dataset was cut to its first 10 time steps. With all 176, workers ran out of memory in `predict_vis`, using the baseline code and a larger sky model. That is separate from this spike.
- Dask does not know about threads started inside a task, so they may compete with other work on the same worker.

## Next steps

1. Run `scripts/benchmark/rm_single_block/run_hpc.sh` on an HPC node. It has been tested locally, but not yet through SLURM.
2. Make the two decisions above.
3. Create a story to move the chosen option into `rotation_measures.py`, without the spike's `INST_RM_VARIANT` switch and the other option.

## Where to find it

- **Branch:** `dhr-694-spike-rm-single-block` (local, not pushed yet)
- **Prototype:** `src/ska_sdp_instrumental_calibration/xarray_processors/rotation_measures_block.py`
- **Benchmark scripts and raw results:** `scripts/benchmark/rm_single_block/`
