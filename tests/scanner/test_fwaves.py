"""SD-199: the fidelity of the f-wave band and the inserted f waves."""

import numpy as np

from ecgscan.bench.cases import add_fwaves, bench_config
from ecgscan.bench.sources import SourceSignal
from ecgscan.validate.fwaves import band, fwave_fidelity

FS = 500.0


def _af(seconds: float = 10.0, seed: int = 0) -> np.ndarray:
    """An atrial fibrillation-like record: irregular narrow R waves on a flat baseline."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * FS)) / FS
    x = np.zeros_like(t)
    t0 = 0.6
    while t0 < seconds - 0.5:
        x += 1.1 * np.exp(-0.5 * ((t - t0) / 0.010) ** 2)
        t0 += rng.uniform(0.4, 0.9)
    return x


def _with(x: np.ndarray, uv: float, seed: int = 1) -> np.ndarray:
    return add_fwaves(SourceSignal("t", FS, {"V1": x}, {}), uv, np.random.default_rng(seed)).leads_mv["V1"]


def test_the_inserted_f_waves_live_in_the_band_and_have_the_asked_size():
    base = _af()
    f = _with(base, 100.0) - base
    rms_band = float(np.sqrt(np.mean(band(f, FS) ** 2))) * 1000
    rms_all = float(np.sqrt(np.mean(f ** 2))) * 1000
    assert 30 < rms_band < 100 and rms_band > 0.9 * rms_all          # most of the energy in 4-9 Hz, 100 uV peak ~ 55-70 uV RMS


def test_a_faithful_copy_scores_one_a_smoothed_one_loses_amplitude_and_a_flat_one_loses_the_band():
    g = _with(_af(), 100.0)
    same = fwave_fidelity(g, g, FS)
    assert same["r_f"] > 0.99 and abs(same["slope"] - 1.0) < 0.01
    from scipy.ndimage import uniform_filter1d
    smooth = fwave_fidelity(g, uniform_filter1d(g, 60), FS)            # a 120 ms moving average takes the band away
    assert smooth["slope"] < 0.5
    flat = fwave_fidelity(g, _af(), FS)                                  # the same beats without the f waves
    assert flat["r_f"] < 0.8 and flat["rms_out_uv"] < 0.5 * flat["rms_truth_uv"]      # the QRS ringing outside the mask is shared by both
    nan = g.copy()
    nan[2000:2100] = np.nan
    assert fwave_fidelity(g, nan, FS)["r_f"] > 0.95
    assert fwave_fidelity(g[:200], g[:200], FS) is None
    base = fwave_fidelity(_af(), _af(), FS)                              # no f waves, no T waves: nothing in the TP band
    assert base is None or base["rms_truth_uv"] < 5


def test_the_stand_suite_has_the_levels_and_the_conditions():
    cfg = bench_config()
    assert cfg["metrics"]["fwave"] is True
    s = cfg["suites"]["fwaves"]["slices"]
    assert len(s) == 15 and all(x in cfg["slices"] for x in s)
    assert cfg["slices"]["fw150_scan"]["fwave_uv"] == 150 and "fwave_uv" not in cfg["slices"]["fw0_scan"]
