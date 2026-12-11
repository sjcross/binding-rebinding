import csv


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
