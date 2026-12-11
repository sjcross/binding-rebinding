from typing import cast

from kymotools.kymo import Peak, Track
from kymotools.msd import MSDPeakMeasures

from binding_rebinding.measure import CustomMeasures, get_state


def merge_tracks(
    main_track: Track,
    new_track: Track,
    calibration: tuple[float, str, float, str],
    d_thresh: float,
):
    # Removing "None" values, adding extra measurements and calculating diffusive state
    peak: Peak
    for peak in new_track.peaks.values():
        peak.measures[MSDPeakMeasures.INST_D_COEFF] = peak.measures.get(
            MSDPeakMeasures.INST_D_COEFF, 0
        )

        peak.measures[CustomMeasures.TIME] = peak.t * calibration[2]
        peak.measures[CustomMeasures.POSITION_CAL] = peak.b * calibration[0]
        peak.measures[CustomMeasures.SIGMA_CAL] = peak.c * calibration[0]
        peak.measures[CustomMeasures.D_STATE] = get_state(
            cast(float,peak.measures[MSDPeakMeasures.INST_D_COEFF]), d_thresh
        )

        main_track.add_peak(peak)
