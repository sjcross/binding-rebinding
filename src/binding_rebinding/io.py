import csv
import os
import re
from collections import OrderedDict

from kymotools.io import read_track_data
from kymotools.kymo import Peak, Track
from kymotools.msd import MSDPeakMeasures

from binding_rebinding.measure import CustomMeasures


def load_calibration(path: str) -> tuple[float, str, float, str]:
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

    return (spatial_scale, spatial_units, time_scale, time_units)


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


def load_merged_kymo_track(path: str, image_name: str, calibration: tuple[float, str, float, str]) -> Track:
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
