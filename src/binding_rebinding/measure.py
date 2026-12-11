from enum import Enum
from typing import cast

from kymotools.kymo import Peak, Track


class CustomMeasures(Enum):
    TIME = "Time"
    POSITION_CAL = "Position"
    SIGMA_CAL = "Sigma"
    D_STATE = "Diffusive state"


# Defining custom functions
def get_state(d: float | None, d_thresh: float) -> int:
    if d is None:
        return 0
    elif d < d_thresh:
        return 1
    else:
        return 2


def measure_lifetime(track: Track, target_state:int) -> tuple[list[int],list[float],list[tuple[int,int]]]:
    lifetimes:list[int] = []
    positions:list[float] = []
    events:list[tuple[int,int]] = []

    event_start = None
    position_sum:float = 0
    position_count:int = 0

    final_peak:Peak|None = None
    peak: Peak
    for peak in track.peaks.values():
        final_peak = peak

        state:int = int(cast(int,peak.measures[CustomMeasures.D_STATE]))
        position_cal:float = float(cast(float,peak.measures[CustomMeasures.POSITION_CAL]))

        # If the track isn't in the target state (event_start is None), the only way it can
        # start is with state == target_state.  Conversely, if it is already in this state, it
        # can only stop with state != 2 (and != 0).
        if event_start is None and state == target_state:
            position_sum = position_cal
            position_count = 1
            event_start = peak.t

        elif event_start is not None:
            if state != target_state and state != 0:
                lifetimes.append(peak.t - event_start)
                positions.append(position_sum / position_count)
                events.append((event_start, peak.t))
                event_start = None
            else:
                position_sum = position_sum + position_cal
                position_count = position_count + 1

    # Terminating any existing tracks
    if event_start is not None and final_peak is not None:
        lifetimes.append(final_peak.t - event_start)
        positions.append(position_sum / position_count)
        events.append((event_start, final_peak.t))

    return (lifetimes, positions, events)
