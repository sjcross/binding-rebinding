import os
from enum import Enum

import kymotools.io as kio
import numpy as np
from kymotools.detect import Detector
from kymotools.interactive import retain_tracks_by_id
from kymotools.kymo import Track
from kymotools.msd import MSDPeakMeasures, calculate_instantaneous_msd

from binding_rebinding.io import load_calibration
from binding_rebinding.visualise import show_track_overlay


class TrackFilter(Enum):
    APPLY_EXISTING = "Apply existing"
    INTERACTIVE = "Interactive"
    NONE = "None"


def process(
    path: str,
    channel: int,
    detector: Detector,
    x_range: tuple[int, int] | None = None,
    norm_low: float = 0.5,
    norm_high: float = 98,
    track_filter: TrackFilter = TrackFilter.NONE,
) -> dict[int, Track]:
    root_path = os.path.dirname(path) + "/"
    root_name = os.path.basename(os.path.splitext(path)[0])

    if not os.path.exists(f"{root_path}Overlays/"):
        os.makedirs(f"{root_path}Overlays/")

    if not os.path.exists(f"{root_path}Tracks/"):
        os.makedirs(f"{root_path}Tracks/")

    # Loading calibration information
    calibration_path = (
        f"{root_path}{root_name}_parameters.csv"
    )
    (spatial_scale, spatial_units, time_scale, time_units) = load_calibration(
        calibration_path
    )

    # Getting image
    image: np.ndarray = kio.read_image(path, channel, x_range=x_range)

    # Applying intensity normalisation
    range_low, range_high = np.percentile(image, (norm_low, norm_high))
    image = 255 * (image - range_low) / (range_high - range_low)

    # Detect peaks and track
    tracks: dict[int, Track] = detector.detect(image)

    # Removing tracks
    match track_filter:
        case TrackFilter.APPLY_EXISTING:
            # If this has run before, we can filter based on the presence of a track file
            ids_to_remove: list[int] = []
            for track in tracks.values():
                if not os.path.exists(
                    f"{root_path}Tracks/{root_name}_C{channel}_ID{track.ID}.csv"
                ):
                    ids_to_remove.append(track.ID)

            id_to_remove: int
            for id_to_remove in ids_to_remove:
                tracks.pop(id_to_remove)
        case TrackFilter.INTERACTIVE:
            show_track_overlay(tracks, image)
            retain_tracks_by_id(tracks)
            show_track_overlay(tracks, image)

        case TrackFilter.NONE:
            pass

    # Adding measure for calibrated distance
    for track in tracks.values():
        for peak in track.peaks.values():
            peak.measures[f"Position ({spatial_units})"] = peak.b * spatial_scale

    # Measure MSD
    for track in tracks.values():
        # Calculating instantaneous MSD with zero intercept
        calculate_instantaneous_msd(
            track,
            half_w=20,
            spatial_scale=spatial_scale,
            spatial_units="μm",
            time_scale=time_scale,
            time_units=time_units,
            calculate_D=True,
            max_dt=0.5,
            nonzero_intercept=False,
        )

        y = track.get_instantaneous_measure(MSDPeakMeasures.INST_D_COEFF)
        y = np.asarray([0 if v is None else v for v in y])

    # Saving files
    image = np.clip(image, 0, 255)
    kio.save_overlay(tracks, image, f"{root_path}Overlays/{root_name}_C{channel}")
    kio.write_track_data(
        tracks,
        f"{root_path}Tracks/{root_name}_C{channel}",
        extra_columns=[MSDPeakMeasures.INST_D_COEFF],
    )

    return tracks
