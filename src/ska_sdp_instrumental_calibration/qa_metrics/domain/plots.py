"""
Plots of the QA report: what a plot is and where it is saved, rather than
a metric of a field.

A Plot is built by the section builders of :mod:`..controller.sections`,
shown on its plots page by :mod:`..view`, and drawn by
:func:`..service.plots.draw_plots`. It holds only strings and its drawing,
bound to its field, so it is shared by the view and the service without
either depending on the other, and sent as is to the process that draws
it.
"""

import os
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Plot:
    """
    One plot of a plots page, complete enough to be drawn in a process.

    Parameters
    ----------
    report_folder : str
        Report folder of the measurement set: the folder ``src`` is
        relative to.
    src : str
        Path of the plot relative to ``report_folder``, as shown on its
        plots page, e.g. ``plots/field_a/delay-gain-amp-freq.png``.
    draw : Callable[[str], None]
        Drawing of the plot, bound to its field, e.g.
        ``functools.partial(delay_gain_amp_plot, field_metadata)``: called
        with the path to save the plot to. A partial of a module level
        function, so it can be pickled.
    """

    report_folder: str
    src: str
    draw: Callable[[str], None]

    @property
    def path(self) -> str:
        """
        Absolute path the plot is saved to.

        Returns
        -------
        str
            ``src`` in ``report_folder``.
        """
        return os.path.join(self.report_folder, self.src)
