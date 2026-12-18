from enum import Enum
from typing import cast

import numpy as np
from kymotools.kymo import Peak, Track
from kymotools.msd import MSDPeakMeasures


class CustomMeasures(Enum):
    FILENAME = "Filename"
    IMAGE_DURATION = "Image duration"
    TIME_SCALE = "Time scale"
    SIZE_UM = "Size (um)"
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


def measure_all_lifetimes(tracks: dict[int, Track], target_state: int, d_thresh: float) -> tuple[list[str], list[float], list[float], list[float], list[tuple[int, int]], list[float], list[float]]:
    filenames: list[str] = []
    lifetimes: list[float] = []
    positions: list[float] = []
    positions_pc: list[float] = []
    events: list[tuple[int, int]] = []
    kymo_durations: list[float] = []
    kymo_calibrations: list[float] = []

    for track in tracks.values():
        for peak in track.peaks.values():
            peak.measures[CustomMeasures.D_STATE] = get_state(cast(float,peak.measures[MSDPeakMeasures.INST_D_COEFF]), d_thresh)
        (curr_lifetimes, curr_positions, curr_events) = measure_lifetime(
            track, target_state=target_state
        )

        curr_filename: str = str(track.measures[CustomMeasures.FILENAME])
        image_duration: int = cast(int, track.measures[CustomMeasures.IMAGE_DURATION])
        time_scale: float = cast(float, track.measures[CustomMeasures.TIME_SCALE])
        size_um: float = cast(float, track.measures[CustomMeasures.SIZE_UM])

        filenames.extend([curr_filename] * len(curr_lifetimes))
        curr_kymo_durations = np.zeros(len(curr_lifetimes))
        curr_kymo_durations.fill(image_duration)
        curr_kymo_calibrations = np.zeros(len(curr_lifetimes))
        curr_kymo_calibrations.fill(time_scale)

        cal_lifetimes = [lifetime * time_scale for lifetime in curr_lifetimes]
        lifetimes.extend(cal_lifetimes)
        positions.extend(curr_positions)
        positions_pc.extend([100*x/size_um for x in curr_positions])
        events.extend(curr_events)
        kymo_durations.extend(curr_kymo_durations)
        kymo_calibrations.extend(curr_kymo_calibrations)

    return (filenames, lifetimes, positions, positions_pc, events, kymo_durations, kymo_calibrations)


def measure_lifetime(
    track: Track, target_state: int
) -> tuple[list[int], list[float], list[tuple[int, int]]]:
    lifetimes: list[int] = []
    positions: list[float] = []
    events: list[tuple[int, int]] = []

    event_start = None
    position_sum: float = 0
    position_count: int = 0

    final_peak: Peak | None = None
    peak: Peak
    for peak in track.peaks.values():
        final_peak = peak

        state: int = cast(int, peak.measures[CustomMeasures.D_STATE])
        position_cal: float = cast(float, peak.measures[CustomMeasures.POSITION_CAL])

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
