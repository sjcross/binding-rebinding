import os
from typing import cast

import kymotools.io as kio
import matplotlib.pyplot as plt
import numpy as np
from kymotools.kymo import Track
from kymotools.msd import MSDPeakMeasures
from matplotlib.colors import ListedColormap
from PIL.Image import Image

from binding_rebinding.io import load_calibration, load_merged_kymo_track
from binding_rebinding.measure import CustomMeasures, get_state


def show_track_overlay(tracks: dict[int, Track], image: np.ndarray):
    img: Image = kio.create_track_overlay(tracks, image)
    plt.imshow(img)  # pyright: ignore[reportUnknownMemberType]
    plt.axis("off")  # pyright: ignore[reportUnknownMemberType]
    plt.gcf().set_size_inches(4 * img.size[0] / img.size[1], 4)  # size in inches
    plt.show()  # pyright: ignore[reportUnknownMemberType]


def create_violin_plot(
    path: str,
    violin_data: list[np.ndarray],
    interval_w: float,
    d_thresh: float,
    data_labels: list[str],
):
    if not os.path.exists(f"{path}/Plots/"):
        os.makedirs(f"{path}/Plots/")

    # Creating violin plot
    fig = plt.figure(figsize=(8, 8))  # pyright: ignore[reportUnknownMemberType]
    ax = plt.gca()
    ax.violinplot(violin_data, showextrema=False, points=1000)
    for i in range(len(violin_data)):
        x: int = i + 1
        ax.plot(  # pyright: ignore[reportUnknownMemberType]
            [x - interval_w, x + interval_w],
            [np.log10(d_thresh), np.log10(d_thresh)],
            "r-",
        )

    ax.set_xticks(  # pyright: ignore[reportUnknownMemberType]
        [y + 1 for y in range(len(violin_data))],
        labels=data_labels,
    )
    ax.set_ylabel("log10(Instantaneous diffusion coefficient)")  # pyright: ignore[reportUnknownMemberType]
    fig.savefig(  # pyright: ignore[reportUnknownMemberType]
        f"{path}/Plots/ViolinPlot_log.png",
        bbox_inches="tight",
    )
    fig.savefig(  # pyright: ignore[reportUnknownMemberType]
        f"{path}/Plots/ViolinPlot_log.svg",
        bbox_inches="tight",
    )

    plt.show()  # pyright: ignore[reportUnknownMemberType]


def create_state_plot(
    path: str,
    channel: int,
    d_thresh: float,
    y_label_increment: int = 2,
    t_label_increment: int = 5,
):
    cmap: ListedColormap = ListedColormap([(1, 1, 0, 1), (1, 0, 0, 1)])

    root_path: str = os.path.dirname(path) + "/"
    root_path_noextension, _ = os.path.splitext(path)
    image_name: str = os.path.basename(root_path_noextension)

    if not os.path.exists(f"{root_path}States/"):
        os.makedirs(f"{root_path}States/")

    # Getting kymograph
    image: np.ndarray = kio.read_image(path, channel)
    image = 3 * 255 * (image - np.min(image)) / (np.max(image) - np.min(image))
    image = image.astype(np.uint8).astype(np.float64)
    calibration: tuple[float, str, float, str, int, float] = load_calibration(
        f"{root_path}{image_name}_parameters.csv"
    )

    track: Track = load_merged_kymo_track(
        f"{root_path}/Tracks/", image_name, calibration
    )
    for peak in track.peaks.values():
        peak.measures[CustomMeasures.D_STATE] = get_state(
            cast(float, peak.measures[MSDPeakMeasures.INST_D_COEFF]), d_thresh
        )

    im_w = image.shape[1]
    x = range(im_w)
    d_coeff: np.ndarray = np.empty(im_w)
    d_coeff[:] = np.nan
    d_state: np.ndarray = np.empty(im_w)
    d_state[:] = np.nan

    for peak in track.peaks.values():
        d_coeff[peak.t] = peak.measures[MSDPeakMeasures.INST_D_COEFF]
        d_state[peak.t] = peak.measures[CustomMeasures.D_STATE]

    # Create axes
    fig = plt.figure()  # pyright: ignore[reportUnknownMemberType]
    fig.set_figwidth(12)
    fig.set_figheight(13)

    # Panel (1,1) shows trace
    tracks: dict[int, Track] = {1: track}
    overlay_img = kio.create_track_overlay(tracks, image, show_labels=False)
    aspect = 1.75 * 0.18 * overlay_img.width / overlay_img.height
    ax1 = plt.subplot2grid((3, 1), (0, 0))  # pyright: ignore[reportUnknownMemberType]
    ax1.imshow(overlay_img, zorder=0, aspect=aspect)  # pyright: ignore[reportUnknownMemberType]
    (plot_0_min, plot_0_max) = ax1.get_ylim()
    ax1.imshow(  # pyright: ignore[reportUnknownMemberType]
        [d_state, d_state],
        alpha=0.25,
        zorder=1,
        extent=(0, im_w, plot_0_min, plot_0_max),
        aspect=aspect,
        cmap=cmap,
    )
    ax1.set_xticks([])  # pyright: ignore[reportUnknownMemberType]
    ax1.set_ylabel("Position (µm)")  # pyright: ignore[reportUnknownMemberType]
    max_y_um: int = round(
        int(1 + (overlay_img.height * calibration[0]) / y_label_increment)
        * y_label_increment
    )

    labels_um = np.array(range(0, max_y_um, y_label_increment))
    ticks_px = labels_um / calibration[0]
    ax1.set_yticks(ticks_px)  # pyright: ignore[reportUnknownMemberType]
    ax1.set_yticklabels(labels_um)  # pyright: ignore[reportUnknownMemberType]

    # Panel (2,1) shows diffusion coefficient with colour-coded background for stationary vs diffusive
    ax2 = plt.subplot2grid((3, 1), (1, 0))  # pyright: ignore[reportUnknownMemberType]
    ax2.plot(x, d_coeff, "black", zorder=1)  # pyright: ignore[reportUnknownMemberType]
    (plot_min, plot_max) = ax2.get_ylim()
    ax2.imshow(  # pyright: ignore[reportUnknownMemberType]
        [d_state, d_state],
        alpha=0.25,
        zorder=0,
        extent=(0, max(x), plot_min, plot_max),
        cmap=cmap,
    )
    ax2.set_xlim(0, max(x))
    ax2.set_xticks([])  # pyright: ignore[reportUnknownMemberType]
    ax2.set_aspect(1.75 * 0.18 * im_w / (plot_max - plot_min))
    ax2.set_ylabel("Diff. coeff. (µm²/s)")  # pyright: ignore[reportUnknownMemberType]

    # Panel (3,1) is a colour-coded bar for when stationary and when diffusing
    ax3 = plt.subplot2grid((3, 1), (2, 0))  # pyright: ignore[reportUnknownMemberType]
    ax3.imshow([d_state, d_state], cmap=cmap)  # pyright: ignore[reportUnknownMemberType]
    ax3.set_xlim(0, max(x))
    ax3.set_yticks([])  # pyright: ignore[reportUnknownMemberType]
    ax3.set_aspect(0.2 * 0.18 * max(x) / 2)
    ax3.set_xlabel("Time (s)")  # pyright: ignore[reportUnknownMemberType]
    max_t_s = int(1 + (max(x) * calibration[2]) / t_label_increment) * t_label_increment
    labels_s = np.array(range(0, max_t_s, t_label_increment))
    ticks_f = labels_s / calibration[2]
    ax3.set_xticks(ticks_f)  # pyright: ignore[reportUnknownMemberType]
    ax3.set_xticklabels(labels_s)  # pyright: ignore[reportUnknownMemberType]
    p3 = ax1.get_position()
    ax3.set_position((p3.x0, 0.2, p3.width, p3.height))

    plt.savefig(f"{root_path}States/{image_name}.png", dpi=600)  # pyright: ignore[reportUnknownMemberType]
    plt.savefig(f"{root_path}States/{image_name}.svg", dpi=600)  # pyright: ignore[reportUnknownMemberType]


def create_lifetimes_plot(
    path: str, positions_pc: list[float], lifetimes: list[float], target_state: int
):
    plt.figure()  # pyright: ignore[reportUnknownMemberType]
    plt.plot(positions_pc, lifetimes, ".")  # pyright: ignore[reportUnknownMemberType]
    ax = plt.gca()
    ax.set_xlabel("Position (%)")  # pyright: ignore[reportUnknownMemberType]
    ax.set_ylabel("Lifetime (s)")  # pyright: ignore[reportUnknownMemberType]
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 120)

    target_state_str = ""
    if target_state == 1:
        target_state_str = "static"
    else:
        target_state_str = "sliding"

    ax.set_title(f"{os.path.split(path)[1]} {target_state_str}")  # pyright: ignore[reportUnknownMemberType]
    plt.savefig(f"{path}/{target_state_str}_lifetimes.png", dpi=600)  # pyright: ignore[reportUnknownMemberType]
