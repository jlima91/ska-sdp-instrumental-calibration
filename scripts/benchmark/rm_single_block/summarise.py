#!/usr/bin/env python3
"""
Summarise CSV files of sweep.py as markdown tables and a plot.

Usage
-----
>>> python summarise.py grid.csv fine.csv --plot speedup.png
"""

import argparse

import pandas as pd

CASE = ["nant", "nchan", "ntime", "chunk", "max_rm"]


def table(data, value, fmt):
    """Markdown table of one value, with a column per variant."""
    order = list(dict.fromkeys(data["variant"]))
    wide = data.pivot(index=CASE, columns="variant", values=value)[order]
    wide = wide.sort_index(level=["nchan", "nant"])
    lines = [
        "| " + " | ".join(CASE + order) + " |",
        "|---" * (len(CASE) + len(order)) + "|",
    ]
    for case, row in wide.iterrows():
        cells = [f"{part:g}" for part in case]
        cells += ["" if pd.isna(x) else fmt.format(x) for x in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot(data, path):
    """Fit run time against antennas, with a panel per channel count."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Colour and marker both identify a variant
    styles = {
        "baseline": ("Baseline", "#257de0", "o"),
        "numpy": ("NumPy", "#f47230", "s"),
        "threads-8": ("Threads (8)", "#00b894", "^"),
    }
    grid = data[(data.ntime == 1) & (data.chunk == 216) & (data.max_rm == 50)]
    channels = sorted(grid.nchan.unique())
    fig, axes = plt.subplots(
        1,
        len(channels),
        figsize=(3.1 * len(channels), 3.8),
        sharey=True,
        squeeze=False,
    )
    for ax, nchan in zip(axes[0], channels):
        for name, (label, colour, marker) in styles.items():
            rows = grid[(grid.nchan == nchan) & (grid.variant == name)]
            rows = rows.sort_values("nant")
            ax.plot(
                rows.nant,
                rows.compute_s,
                color=colour,
                marker=marker,
                markersize=7,
                markeredgecolor="white",
                linewidth=2,
                label=label,
            )
        ax.set_title(f"{nchan:,} channels", fontsize=10)
        ax.set(xlabel="Antennas", xscale="log", yscale="log")
        ax.set_xticks([40, 68, 128, 256, 512], [40, 68, 128, 256, 512])
        ax.minorticks_off()
        ax.yaxis.set_major_formatter("{x:g}")
        ax.grid(axis="y", color="#e5e5e2", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Median fit run time (s, log scale)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncols=len(styles), frameon=False
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("csv", nargs="+")
    parser.add_argument("--plot")
    args = parser.parse_args()

    data = pd.concat(map(pd.read_csv, args.csv), ignore_index=True)
    # No limit on the RM is shown as inf, as NaN can not be an index
    data["max_rm"] = data["max_rm"].fillna(float("inf"))
    data["spread"] = data.compute_max_s - data.compute_min_s
    data["memory_added_mb"] = data.memory_peak_mb - data.memory_before_mb

    for title, value, fmt in (
        ("Fit run time, median (s)", "compute_s", "{:.3f}"),
        ("Fit run time, max - min (s)", "spread", "{:.3f}"),
        ("Repeats", "repeats", "{:.0f}"),
        ("Graph build time, median (s)", "build_s", "{:.3f}"),
        ("Tasks", "tasks", "{:.0f}"),
        ("Peak worker memory (MB)", "memory_peak_mb", "{:.0f}"),
        ("Peak above the start (MB)", "memory_added_mb", "{:.0f}"),
        ("Largest rm_est difference", "diff_rm_est", "{:.1e}"),
        ("Largest rm_peak difference", "diff_rm_peak", "{:.1e}"),
        ("Largest const_rot difference", "diff_const_rot", "{:.1e}"),
        ("Largest rm_spec difference", "diff_rm_spec", "{:.1e}"),
        ("Largest J difference", "diff_J", "{:.1e}"),
    ):
        print(f"### {title}\n\n{table(data, value, fmt)}\n")

    if args.plot:
        plot(data, args.plot)


if __name__ == "__main__":
    main()
