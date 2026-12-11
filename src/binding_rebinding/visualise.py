import os

import kymotools.io as kio
import matplotlib.pyplot as plt
import numpy as np
from kymotools.kymo import Track
from PIL.Image import Image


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
    data_interval: float,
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
            [np.log10(data_interval), np.log10(data_interval)],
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
