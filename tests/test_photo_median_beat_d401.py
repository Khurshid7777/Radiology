"""D401: a short lead of a 3x4 sheet is medianed over its own column, so its Q wave survives."""
import numpy as np

from cardiolens.layer3_measure.global_beat import global_q_waves, median_beats

FS = 500.0


def _beat(q: bool) -> np.ndarray:
    """One 1-s beat, R at 0.35 s: an optional 40 ms, 300 µV Q, then a 1 mV R."""
    t = np.arange(int(FS)) / FS
    x = 1000.0 * np.exp(-(((t - 0.35) / 0.012) ** 2))
    if q:
        x -= 300.0 * np.exp(-(((t - 0.315) / 0.010) ** 2))
    return x


def _record(q_lead: str) -> tuple[np.ndarray, list[int], dict, list[str]]:
    """10 s, 2 leads: II over all 10 s (rhythm strip), aVF only in 2.5-5 s (zeros elsewhere)."""
    names = ["II", "aVF"]
    sig = np.zeros((2, int(10 * FS)))
    rp = [int((0.35 + k) * FS) for k in range(9)]
    for k in range(9):
        s = int(k * FS)
        sig[0, s:s + int(FS)] = _beat(q_lead == "II")
        sig[1, s:s + int(FS)] = _beat(q_lead == "aVF")
    sig[1, :int(2.5 * FS)] = 0.0
    sig[1, int(5.0 * FS):] = 0.0
    return sig, rp, {"II": (0.0, 10.0), "aVF": (2.5, 5.0)}, names


def test_short_lead_q_lost_without_windows_and_found_with_them():
    sig, rp, win, names = _record("aVF")
    assert global_q_waves(sig, rp, FS, names)["aVF"][0] == 0.0          # the old median: mostly zeros
    q_ms, q_depth, r_amp, _ = global_q_waves(sig, rp, FS, names, windows=win)["aVF"]
    assert q_ms >= 30.0 and q_depth >= 200.0 and r_amp >= 800.0


def test_without_windows_unchanged():
    sig, rp, win, names = _record("II")
    a, _ = median_beats(sig, rp, FS)
    b, _ = median_beats(sig, rp, FS, None, names)
    assert np.array_equal(a, b)
    # the full-length lead gets the same median with or without its (whole-record) window
    c, _ = median_beats(sig, rp, FS, win, names)
    assert np.allclose(a[0], c[0])


def test_lead_without_own_beat_keeps_plain_median():
    sig, rp, _, names = _record("aVF")
    a, _ = median_beats(sig, rp, FS)
    c, _ = median_beats(sig, rp, FS, {"II": (0.0, 10.0), "aVF": (9.9, 10.0)}, names)
    assert np.array_equal(a[1], c[1])
