"""SD-188: is the paper speed given right? A wrong speed (25 for 50 mm/s or the reverse) stretches the time axis by exactly 2, so
our heart rate comes out half (or double) of the one the recorder printed in its header. Only a ratio is computed here; what
to do with it (a warning, never a rescale: the speed is set by the header or the doctor, SD-011) is the pipeline's matter."""

from __future__ import annotations

import numpy as np

from ecgscan.contract.models import Trace
from ecgscan.validate.coherence import beat_times


def our_hr(traces: list[Trace], fs: float, *, min_beats: int = 5) -> float | None:
    """The heart rate (bpm) from the median beat interval of all traces together, None when fewer than ``min_beats`` beats."""
    beats = beat_times(traces, fs)
    if beats.size < min_beats:
        return None
    rr = float(np.median(np.diff(beats)))
    return 60.0 / rr if rr > 0 else None


def speed_hr_ratio(traces: list[Trace], fs: float, device_hr: float | None, *, min_beats: int = 5) -> float | None:
    """Our heart rate over the recorder's printed one; None when either is unknown."""
    if not device_hr or device_hr <= 0:
        return None
    ours = our_hr(traces, fs, min_beats=min_beats)
    return None if ours is None else ours / float(device_hr)


def speed_suspect(ratio: float | None, bands: tuple[tuple[float, float], ...] = ((0.45, 0.55), (1.8, 2.2))) -> bool:
    """The ratio is where a wrong speed (a factor of 2 either way) would put it."""
    return ratio is not None and any(lo <= ratio <= hi for lo, hi in bands)
