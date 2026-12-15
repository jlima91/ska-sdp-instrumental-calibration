"""
Flagging statistics of a field: the flagged percentage of each station
before calibration, from its initial bandpass gaintable, and after gain
flagging, from its gain flagging gaintable.
"""

from ...data_managers.schema.calibration_set import GainCalibrationSetXds
from ..domain.flagging_statistics import FlaggingStatistics


def get_flagged_from_gaintable(
    gaintable_before: GainCalibrationSetXds,
    gaintable_after: GainCalibrationSetXds,
) -> FlaggingStatistics:
    """
    Get the flagging statistics of a field by comparing the flags of a
    gaintable before calibration with those of a gaintable after it.

    A gain is flagged where its weight is 0. Only the parallel hand
    gains (XX, YY) solved by bandpass are counted. The gains flagged in
    ``gaintable_before`` are those that cannot be solved before
    calibration, as all their visibilities are flagged; the difference
    with ``gaintable_after`` is what calibration flagged in addition.

    Parameters
    ----------
    gaintable_before : GainCalibrationSetXds
        Gaintable of the field before calibration, solved before any
        gain flagging, e.g. the initial bandpass gaintable, with
        ``CALPARAM_WEIGHT`` of dimensions (time, antenna_name, frequency,
        polarization).
    gaintable_after : GainCalibrationSetXds
        Gaintable of the field after calibration, e.g. its final
        gaintable, with the same dimensions as ``gaintable_before``.

    Returns
    -------
    FlaggingStatistics
        Flagging statistics of the field.
    """
    flagged_before = _flagged_percentage_per_station(gaintable_before)
    flagged_after = _flagged_percentage_per_station(gaintable_after)

    return FlaggingStatistics(
        flagged_before=_average(flagged_before.values()),
        flagged_after=_average(flagged_after.values()),
        stats_per_station=compute_flags_per_station(
            flagged_before, flagged_after
        ),
    )


def _flagged_percentage_per_station(
    gaintable: GainCalibrationSetXds,
) -> dict[str, float]:
    """
    Percentage of the flagged parallel hand gains of each station.

    Parameters
    ----------
    gaintable : GainCalibrationSetXds
        Gaintable, with ``CALPARAM_WEIGHT`` of dimensions (time,
        antenna_name, frequency, polarization).

    Returns
    -------
    dict[str, float]
        Flagged percentage keyed by MS station name.
    """
    is_flagged = gaintable.CALPARAM_WEIGHT.sel(polarization=["XX", "YY"]) == 0
    # Percentage of the gains of each station: all its times,
    # channels and parallel hands
    flagged_percentage = (
        is_flagged.mean(dim=("time", "frequency", "polarization")) * 100
    )
    return {
        str(name): float(percentage)
        for name, percentage in zip(
            gaintable.antenna_name.values, flagged_percentage.values
        )
    }


def compute_flags_per_station(
    flagged_before, flagged_after
) -> dict[str, dict[str, float | None]]:
    """
    Flagged percentage before, after and additional (after - before)
    per station.

    Parameters
    ----------
    flagged_before : dict[str, float]
        Percentage of gains flagged in the initial gaintable, keyed by MS
        station name.
    flagged_after : dict[str, float]
        Percentage of gains flagged in the gaintable after calibration,
        keyed by MS station name.

    Returns
    -------
    dict[str, dict[str, float | None]]
        ``flagged_before``, ``flagged_after`` and ``flagged_additional``
        keyed by MS station name. A percentage is None where it is not
        available.
    """
    values = {}
    for station_name in flagged_before.keys() | flagged_after:
        before = flagged_before.get(station_name)
        after = flagged_after.get(station_name)
        values[station_name] = {
            "flagged_before": before,
            "flagged_after": after,
            "flagged_additional": (
                after - before
                if before is not None and after is not None
                else None
            ),
        }

    return values


def _average(percentages) -> float | None:
    """
    Compute the average of percentages.

    Parameters
    ----------
    percentages : Iterable[float]
        Percentages to average.

    Returns
    -------
    float or None
        Average percentage, or None if there are no percentages.
    """
    percentages = list(percentages)
    return sum(percentages) / len(percentages) if percentages else None
