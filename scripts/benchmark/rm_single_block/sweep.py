#!/usr/bin/env python3
"""
Benchmark the RM fit variants on synthetic gaintables.

Every variant of every case runs on its own local dask cluster, one at a
time, and adds one row to the CSV file as soon as it finishes. Do not run
anything else on the machine meanwhile.

Usage
-----
>>> python sweep.py --output results.csv
>>> python sweep.py --output results.csv --cases corners --variants baseline numpy
"""

import argparse
import csv
import itertools
import os
import tempfile
import time
from pathlib import Path

import dask
import numpy as np
import xarray as xr
from distributed import Client, LocalCluster, wait

from ska_sdp_instrumental_calibration.xarray_processors.rotation_measures import (
    model_rotations,
)
from ska_sdp_instrumental_calibration.xarray_processors.rotation_measures_block import (
    model_rotations_block,
)

# Name -> options of model_rotations_block. None is the current code.
VARIANTS = {"baseline": None, "numpy": dict(variant="numpy")} | {
    f"threads-{n}{'' if share else '-unshared'}": dict(
        variant="threads", n_threads=n, share_matrix=share
    )
    for share, n in itertools.product((True, False), (1, 4, 8))
}

# 3456 channels of this width cover 75 MHz, as in the local dataset
CHANNEL_WIDTH = 21.7e3
# 13824 fine channels cover the same 75 MHz
FINE_CHANNEL_WIDTH = CHANNEL_WIDTH / 4
START_FREQUENCY = 106e6


def make_case(nant, nchan, ntime=1, chunk=216, max_rm=50.0):
    return dict(
        nant=nant, nchan=nchan, ntime=ntime, chunk=chunk, max_rm=max_rm
    )


CASES = {
    "grid": [
        make_case(nant, nchan)
        for nchan in (432, 1728, 3456)
        for nant in (40, 68, 128, 256, 512)
    ],
    "corners": [
        make_case(nant, nchan) for nchan in (432, 3456) for nant in (40, 512)
    ],
    # The smallest and largest arrays go first, as these are slow
    "fine": [make_case(nant, 13824) for nant in (40, 68, 512, 128, 256)],
    # Part of the grid
    "68-stations": [make_case(68, nchan) for nchan in (432, 1728, 3456)],
    "extras": [
        make_case(512, 432, ntime=4),
        make_case(512, 432, chunk=3),
        make_case(512, 432, max_rm=None),
    ],
    "smoke": [make_case(8, 64, chunk=32)],
}


def make_gaintable(nant, nchan, ntime, chunk):
    """Rotations with noise, flagged channels and a flagged antenna."""
    rng = np.random.default_rng(1)
    width = FINE_CHANNEL_WIDTH if nchan > 3456 else CHANNEL_WIDTH
    frequency = START_FREQUENCY + width * np.arange(nchan)
    phi = rng.uniform(-10, 10, (ntime, nant, 1)) * (
        (299792458.0 / frequency) ** 2
    )
    gain = np.stack(
        [np.cos(phi), -np.sin(phi), np.sin(phi), np.cos(phi)], axis=-1
    ).astype(np.complex64)
    gain.real += 0.05 * rng.standard_normal(gain.shape, dtype=np.float32)
    gain.imag += 0.05 * rng.standard_normal(gain.shape, dtype=np.float32)

    weight = np.ones(gain.shape, dtype=np.float32)
    weight[:, :, ::10] = 0
    weight[:, nant // 2] = 0

    dims = ("time", "antenna_name", "frequency", "polarization")
    return xr.Dataset(
        {"CALPARAM_GAIN": (dims, gain), "CALPARAM_WEIGHT": (dims, weight)},
        coords={
            "time": np.arange(ntime, dtype=float),
            "antenna_name": [f"ant{idx}" for idx in range(nant)],
            "frequency": frequency,
            "polarization": ["XX", "XY", "YX", "YY"],
        },
    ).chunk(time=1, frequency=chunk)


def reset_peak_memory():
    """Reset the peak memory (VmHWM) of this process to its current one."""
    Path("/proc/self/clear_refs").write_text("5")


def read_worker():
    """Peak memory in MB, and BLAS threads, of this process."""
    # VmHWM and not ru_maxrss, as the latter includes the parent process
    status = Path("/proc/self/status").read_text()
    peak = int(status.split("VmHWM:")[1].split()[0]) / 1024
    return peak, os.environ.get("OPENBLAS_NUM_THREADS", "unset")


def fit(gaintable, options, max_rm):
    if options is None:
        return model_rotations(gaintable, max_rm=max_rm)
    return model_rotations_block(gaintable, max_rm=max_rm, **options)


def timed_fit(gaintable, options, max_rm):
    """Returns graph build time, task count and compute time."""
    start = time.perf_counter()
    (rm_est,) = dask.optimize(fit(gaintable, options, max_rm)["rm_est"])
    built = time.perf_counter()
    dask.compute(rm_est, optimize_graph=False)
    done = time.perf_counter()
    return built - start, len(rm_est.__dask_graph__()), done - built


def run(case, options, args, baseline):
    """Benchmark one variant. Returns the CSV fields and the results."""
    sizes = {key: value for key, value in case.items() if key != "max_rm"}
    with (
        tempfile.TemporaryDirectory(dir=args.scratch) as scratch,
        LocalCluster(
            n_workers=args.workers,
            threads_per_worker=args.threads,
            memory_limit=args.memory,
            dashboard_address=None,
            local_directory=scratch,
        ) as cluster,
        Client(cluster) as client,
    ):
        # Warm up imports and thread pools of all workers on a small case
        small = make_gaintable(4 * args.workers, 64, 4, 32).persist()
        fit(small, options, 50.0).compute()

        gaintable = make_gaintable(**sizes).persist()
        wait(gaintable)
        client.run(reset_peak_memory)
        before = [mem for mem, _ in client.run(read_worker).values()]

        samples = []
        start = time.perf_counter()
        while len(samples) < args.repeats:
            samples.append(timed_fit(gaintable, options, case["max_rm"]))
            # Slow cases get fewer repeats, but never less than two
            if len(samples) > 1 and time.perf_counter() - start > args.budget:
                break

        workers = list(client.run(read_worker).values())
        # Not timed: all outputs, to compare them with the baseline
        result = fit(gaintable, options, case["max_rm"]).compute()

    build, tasks, compute = map(np.array, zip(*samples))
    peak = [mem for mem, _ in workers]
    row = dict(
        repeats=len(samples),
        build_s=np.median(build),
        tasks=int(tasks[0]),
        compute_s=np.median(compute),
        compute_min_s=compute.min(),
        compute_max_s=compute.max(),
        memory_before_mb=max(before),
        memory_peak_mb=max(peak),
        resolution=result.sizes["resolution"],
        blas_threads=workers[0][1],
    )
    reference = result if baseline is None else baseline
    for name in ("rm_est", "rm_peak", "const_rot", "rm_spec", "J"):
        row[f"diff_{name}"] = float(
            np.abs(result[name].values - reference[name].values).max()
        )
    return row, result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cases", nargs="+", choices=CASES, default=["grid", "extras"]
    )
    parser.add_argument(
        "--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS)
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--budget", type=float, default=30, help="seconds, see run()"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--memory", default="15GB", help="per worker")
    parser.add_argument("--scratch", help="dask worker scratch directory")
    return parser.parse_args()


def main():
    args = parse_args()
    # The baseline goes first, as the others are compared with it
    variants = sorted(args.variants, key=lambda name: name != "baseline")
    if variants[0] != "baseline":
        raise SystemExit("The baseline variant is needed for comparison.")

    for case in itertools.chain.from_iterable(map(CASES.get, args.cases)):
        baseline = None
        for name in variants:
            fields, result = run(case, VARIANTS[name], args, baseline)
            baseline = result if baseline is None else baseline
            row = dict(
                host_cpus=os.cpu_count(),
                workers=args.workers,
                threads=args.threads,
                variant=name,
                **case,
                **fields,
            )
            is_new = not args.output.exists()
            with args.output.open("a", newline="") as file:
                writer = csv.DictWriter(file, row)
                if is_new:
                    writer.writeheader()
                writer.writerow(row)
            print(
                f"{case} {name}: compute {row['compute_s']:.3f} s, "
                f"build {row['build_s']:.3f} s, tasks {row['tasks']}, "
                f"peak {row['memory_peak_mb']:.0f} MB",
                flush=True,
            )


if __name__ == "__main__":
    main()
