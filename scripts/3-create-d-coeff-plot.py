import os
import re
from collections import OrderedDict

import kymotools.io as kio
import numpy as np
from kymotools.kymo import Track
from kymotools.msd import MSDPeakMeasures

from binding_rebinding.io import load_calibration
from binding_rebinding.util import merge_tracks
from binding_rebinding.visualise import save_state_plot

path: str = "/Users/sc13967/Library/CloudStorage/OneDrive-UniversityofBristol/People/Alex Hughes-Games/2023-12-11 Binding rebinding/Images/2026-02-05 Diffusion coefficient violin plots/EcoP15I kymo data/ATP + AdoMet/"
image_name: str = (
    "20230815-153017 Kymograph 7 ATP SAM slow slide after short deviations full red"
)
extension: str = "tiff"
channel: int = 0

# Instantaneous diffusion coefficient analysis parameters
d_thresh: float = 0.008578097

# Instantaneous diffusion state parameters
y_label_increment: int = 2
t_label_increment: int = 20

# Getting kymograph
image: np.ndarray = kio.read_image(
    f"{path}{image_name}.{extension}", channel, x_range=None
)
image = 3 * 255 * (image - np.min(image)) / (np.max(image) - np.min(image))
image = image.astype(np.uint8).astype(np.float64)
calibration: tuple[float, str, float, str] = load_calibration(
    f"{path}{image_name.removesuffix('full red')}kymo dimension parameters.csv"
)

# Getting tracks
track = Track(0)
tracks: dict[int, Track] = {}
tracks[0] = track
track_pattern = re.compile(r".+tracks+.+_ID[0-9]+.csv")
for f in os.listdir(path):
    if not image_name in f:
        continue

    track_match = track_pattern.search(f)
    if track_match is None:
        continue

    print(f"Loading track {f}")

    curr_track: Track | None = kio.read_track_data(
        f"{path}{f}", extra_peak_columns={MSDPeakMeasures.INST_D_COEFF: 5}
    )

    if curr_track is None:
        continue

    merge_tracks(
        main_track=track,
        new_track=curr_track,
        calibration=calibration,
        d_thresh=d_thresh,
    )


# Ordering peaks by timepoint
track.peaks = OrderedDict(sorted(track.peaks.items()))

# Saving diffusion state plot
save_state_plot(
    path + image_name + "_C" + str(channel) + "_states",
    image,
    track,
    calibration,
    y_label_increment=y_label_increment,
    t_label_increment=t_label_increment,
)
