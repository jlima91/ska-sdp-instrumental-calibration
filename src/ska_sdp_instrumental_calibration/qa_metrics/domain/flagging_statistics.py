"""
Flagging of a field for the QA report: its flagging statistics, before
and after calibration, from its gaintables.
"""

from dataclasses import dataclass


@dataclass
class FlaggingStatistics:
    """
    Flagged gain solutions of a field, in percentage per station, before
    and after calibration.

    Parameters
    ----------
    flagged_before : float or None
        Average over the stations of the percentage of gains flagged in
        the gaintable before calibration: those that cannot be solved
        because all their visibilities are flagged. None if no station
        has one.
    flagged_after : float or None
        Average over the stations of the percentage of gains flagged in
        the gaintable after calibration. None if no station has one.
    stats_per_station : dict[str, dict[str, float | None]] or None
        ``flagged_before``, ``flagged_after`` and ``flagged_additional``
        percentage, keyed by MS station name.
    """

    flagged_before: dict[str, float]
    flagged_after: dict[str, float]
    stats_per_station: dict[str, dict[str, float]] | None

    @property
    def values_per_station(self) -> dict[str, dict[str, float | None]]:
        """
        Flagged percentage before, after and additional (after - before)
        per station.

        Returns
        -------
        dict[str, dict[str, float | None]]
            ``flagged_before``, ``flagged_after`` and ``flagged_additional``
            keyed by MS station name. A percentage is None where it is not
            available.
        """

        return self.stats_per_station

    @property
    def totals(self) -> dict[str, float | None]:
        """
        Flagged percentage over all stations, before and after calibration.

        Returns
        -------
        dict[str, float | None]
            ``flagged_before`` and ``flagged_after`` average percentage,
            None where no station has the percentage.
        """
        return {
            "flagged_before": self.flagged_before,
            "flagged_after": self.flagged_after,
        }
