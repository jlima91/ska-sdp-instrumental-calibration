"""
UV coverage of a field for the QA report: v against u of each baseline at
each timestamp, with their conjugates, as a baseline measures both.
"""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from ...domain.metadata import UVCoverage

matplotlib.use("Agg")


def plot_uv_coverage(uv_coverage: UVCoverage, path_prefix: str) -> str:
    """
    Plot the UV coverage of a field.

    Parameters
    ----------
    uv_coverage : UVCoverage
        u and v of each baseline at each timestamp, in metres.
    path_prefix : str
        Path prefix to save the plot.

    Returns
    -------
    str
        Path of the saved plot.
    """
    u = uv_coverage.u.ravel() / 1e3
    v = uv_coverage.v.ravel() / 1e3

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(np.concatenate([u, -u]), np.concatenate([v, -v]), ".", ms=1)
    ax.set_xlabel("u (km)")
    ax.set_ylabel("v (km)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid()

    path = f"{path_prefix}_uv_coverage.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
