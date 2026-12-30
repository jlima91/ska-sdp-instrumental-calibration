#!/usr/bin/env python3
"""
Compare the pipeline runs of run_hpc.sh, as markdown.

Reports compute time and task count per variant, and the difference between
the gains of every run and those of the first baseline run. Also fits the RMs
of the bandpass solutions, as equal gains prove little for data without
rotation.
"""

import argparse
import html
import re
from pathlib import Path

import h5py
import numpy as np

from ska_sdp_instrumental_calibration.xarray_processors.rotation_measures import (
    compute_rm_parameters,
)
from ska_sdp_instrumental_calibration.xarray_processors.rotation_measures_block import (
    fit_block_numpy,
)


def read_gains(path):
    with h5py.File(path) as file:
        amplitude = file["sol000/amplitude000"]
        gain = amplitude["val"][:] * np.exp(
            1j * file["sol000/phase000/val"][:]
        )
        return amplitude["freq"][:], gain, amplitude["weight"][:]


def has_gains(path):
    with h5py.File(path) as file:
        return "sol000/amplitude000" in file


def tables(run):
    """Gain tables of a run. Others, like the clock table, are left out."""
    root = run / "output"
    return {
        path.relative_to(root): path
        for path in root.rglob("*.h5parm")
        if has_gains(path)
    }


def compute_seconds(run):
    logs = "".join(p.read_text() for p in (run / "output").glob("*.log"))
    return float(re.search(r"Dask compute finished in ([\d.]+)", logs)[1])


def task_count(run):
    report = run / "reports" / "dask_performance_report.html"
    if not report.exists():
        return "unknown"
    found = re.search(
        r"number of tasks: (\d+)", html.unescape(report.read_text())
    )
    return found[1] if found else "unknown"


def largest_difference(run, reference):
    """Largest gain difference over all tables. inf if they do not match."""
    ours, theirs = tables(run), tables(reference)
    if not theirs or ours.keys() != theirs.keys():
        return np.inf
    largest = 0.0
    for name, path in theirs.items():
        _, expected, expected_weight = read_gains(path)
        _, actual, weight = read_gains(ours[name])
        if not np.array_equal(weight, expected_weight) or not np.array_equal(
            np.isnan(actual), np.isnan(expected)
        ):
            return np.inf
        largest = max(largest, np.nanmax(np.abs(actual - expected)))
    return largest


def fitted_rms(run):
    (path,) = (run / "output").rglob("bandpass.gaintable.h5parm")
    frequency, gain, weight = read_gains(path)
    shape = (gain.shape[1], frequency.size, 2, 2)
    lambda_sq, rm_vals = compute_rm_parameters(frequency, 5, 50.0)
    return fit_block_numpy(
        gain[0].astype(np.complex64).reshape(shape),
        weight[0].astype(np.float32).reshape(shape),
        0,
        rm_vals,
        lambda_sq,
    )[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory

    runs = {}
    for path in sorted(directory.glob("*-[0-9]*")):
        runs.setdefault(path.name.rsplit("-", 1)[0], []).append(path)
    reference = runs.get("baseline", [directory / "warmup"])[0]

    print(
        "| Variant | Runs | Compute, median (s) | Range (s) | Tasks "
        "| Largest gain difference |\n|---|---|---|---|---|---|"
    )
    for variant, paths in runs.items():
        seconds = [compute_seconds(path) for path in paths]
        difference = max(largest_difference(p, reference) for p in paths)
        print(
            f"| {variant} | {len(paths)} | {np.median(seconds):.1f} "
            f"| {min(seconds):.1f} to {max(seconds):.1f} "
            f"| {task_count(paths[0])} | {difference:.1e} |"
        )

    rms = fitted_rms(reference)
    print(
        f"\nFitted RMs of the bandpass solutions: {np.count_nonzero(rms)} of "
        f"{rms.size} antennas, {rms.min():.4f} to {rms.max():.4f} rad/m^2."
    )


if __name__ == "__main__":
    main()
