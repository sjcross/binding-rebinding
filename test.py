import os

from binding_rebinding.visualise import create_state_plot

path: str = "/Users/sc13967/Library/CloudStorage/OneDrive-UniversityofBristol/People/Alex Hughes-Games/2023-12-11 Binding rebinding/Images/2026-12-09 Final results/StatePlots/ATP-only"
channel: int = 0
d_thresh: float = 0.008578097
y_label_increment: int = 2
t_label_increment: int = 20

for f in os.listdir(path):
    name = os.path.basename(os.path.splitext(f)[0])
    if os.path.splitext(f)[1] == ".tiff" or os.path.splitext(f)[1] == ".tif":
        print("Processing: ", name)

    # Saving diffusion state plot
    create_state_plot(
        f"{path}/{f}", channel, d_thresh, y_label_increment, t_label_increment
    )
