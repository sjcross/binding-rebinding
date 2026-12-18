import csv
import os
import re
from collections import OrderedDict

import kymotools.io as kio
from kymotools.io import read_track_data
from kymotools.kymo import Peak, Track
from kymotools.msd import MSDPeakMeasures

from binding_rebinding.measure import CustomMeasures


def load_calibration(path: str) -> tuple[float, str, float, str, int, float]:
    with open(path, "r") as csvfile:
        reader = csv.reader(csvfile)
        raw_calibration = [row for row in reader]

    calibration = dict(zip(raw_calibration[0], raw_calibration[1]))

    spatial_scale = float(
        calibration["pixelsize_um"].removeprefix("[").removesuffix("]")
    )
    spatial_units = "μm"
    time_scale = float(calibration["line_time_seconds"])
    time_units = "s"

    n_timepoints: int = eval(calibration["shape"])[1]
    size_um: float = eval(calibration["size_um"])[0]

    return (spatial_scale, spatial_units, time_scale, time_units, n_timepoints, size_um)


def load_diffusion_data(data_path: str) -> list[float]:
    # Loading instantaneous diffusion data
    inst_d: list[float] = []
    with open(data_path) as file:
        reader = csv.reader(file)
        for row in reader:
            # Skipping header
            try:
                int(row[0])
            except IndexError, TypeError, ValueError:
                continue

            # Appending data
            inst_d.append(float(row[5]))

    return inst_d


def load_all_tracks(tracks_path: str, images_path: str):
    track_pattern = re.compile(r"(.+)_C[0-9]+_ID[0-9]+.csv")

    max_id: int = 0
    image_metadata: dict[str, tuple[int, float, float, float]] = {}
    tracks: dict[int, Track] = {}

    for f in os.listdir(tracks_path):
        if "_ID" not in f:
            continue

        try:
            track: Track | None = kio.read_track_data(
                f"{tracks_path}/{f}", extra_peak_columns={MSDPeakMeasures.INST_D_COEFF: 5}
            )
        except IndexError:
            print(f"Failed to load track for {tracks_path}{f}")
            continue

        if track is None:
            continue

        # If we've not done this image before, getting total duration and time scale
        if f not in image_metadata:
            track_match = track_pattern.search(f)
            if track_match is None:
                continue
            image_name = track_match.group(1)

            calibration = load_calibration(
                f"{images_path}/{image_name}_parameters.csv"
            )

            image_metadata[f] = (calibration[4], calibration[0], calibration[2], calibration[5])

        image_duration, spatial_scale, time_scale, size_um = image_metadata[f]

        track.measures[CustomMeasures.FILENAME] = f
        track.measures[CustomMeasures.IMAGE_DURATION] = image_duration
        track.measures[CustomMeasures.TIME_SCALE] = time_scale
        track.measures[CustomMeasures.SIZE_UM] = size_um

        for peak in track.peaks.values():
            peak.measures[CustomMeasures.TIME] = peak.t * time_scale
            peak.measures[CustomMeasures.POSITION_CAL] = peak.b * spatial_scale
            peak.measures[CustomMeasures.SIGMA_CAL] = peak.c * spatial_scale

        track.ID = max_id + 1
        max_id = max_id + 1

        tracks[track.ID] = track

    return tracks


def load_merged_kymo_track(
    path: str, image_name: str, calibration: tuple[float, str, float, str, int, float]
) -> Track:
    # Getting tracks
    track: Track = Track(0)
    tracks: dict[int, Track] = {}
    tracks[0] = track
    track_pattern = re.compile(r".+_ID[0-9]+.csv")
    for f in os.listdir(path):
        if not image_name in f:
            continue

        track_match = track_pattern.search(f)
        if track_match is None:
            continue

        curr_track: Track | None = read_track_data(
            f"{path}{f}", extra_peak_columns={MSDPeakMeasures.INST_D_COEFF: 5}
        )

        if curr_track is None:
            continue

        # Removing "None" values, adding extra measurements and calculating diffusive state
        peak: Peak
        for peak in curr_track.peaks.values():
            peak.measures[MSDPeakMeasures.INST_D_COEFF] = peak.measures.get(
                MSDPeakMeasures.INST_D_COEFF, 0
            )

            peak.measures[CustomMeasures.TIME] = peak.t * calibration[2]
            peak.measures[CustomMeasures.POSITION_CAL] = peak.b * calibration[0]
            peak.measures[CustomMeasures.SIGMA_CAL] = peak.c * calibration[0]

            track.add_peak(peak)

    # Ordering peaks by timepoint
    track.peaks = OrderedDict(sorted(track.peaks.items()))

    return track

def save_lifetimes(
    path: str,
    target_state: int,
    filenames: list[str],
    lifetimes: list[float],
    positions: list[float],
    positions_pc: list[float],
    events: list[tuple[int, int]],
    kymo_durations: list[float],
    kymo_calibrations: list[float],
) -> None:
    target_state_str = ""
    if target_state == 1:
        target_state_str = "static"
    else:
        target_state_str = "sliding"

    with open(f"{path}_{target_state_str}_events.csv", "w", newline="") as csvfile:
        writer = csv.writer(csvfile, delimiter=",")
        writer.writerow(
            [
                "Filename",
                "Lifetime (s)",
                "Position (µm)",
                "Position (%)",
                "Kymo duration (frames)",
                "Event start (frame)",
                "Event end (frame)",
                "Kymo calibration (s/frame)",
            ]
        )
        for row in zip(
            filenames, lifetimes, positions, positions_pc, kymo_durations, events, kymo_calibrations
        ):
            writer.writerow(
                [row[0], row[1], row[2], row[3], row[4], row[5][0], row[5][1], row[6]]
            )
