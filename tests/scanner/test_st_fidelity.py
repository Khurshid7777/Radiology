"""SD-195: the SNR the open papers report and the error of the ST level the digitisation makes."""

import numpy as np

from ecgscan.bench.cases import bench_config
from ecgscan.bench.metrics import compare_trace, snr_shifted, st_error_uv

FS = 500.0


def _beats(seconds: float = 10.0, rr_s: float = 0.8) -> np.ndarray:
    """A narrow R spike per beat on a flat baseline (mV)."""
    x = np.zeros(int(seconds * FS))
    for t in np.arange(0.5, seconds - 0.4, rr_s):
        i = int(t * FS)
        x[i - 4:i + 1] = np.linspace(0, 1.2, 5)
        x[i + 1:i + 6] = np.linspace(-0.2, 0, 5)
    return x


def test_the_snr_of_the_papers_forgives_a_shift_up_to_100_ms_and_no_further():
    x = _beats() + 0.05 * np.sin(2 * np.pi * 1.1 * np.arange(5000) / FS)
    same = snr_shifted(x, 0.0, x, 0.0, FS, max_shift_s=0.1, min_overlap=0.5)
    assert same is not None and same > 80
    late_80 = snr_shifted(x, 0.0, x[40:], 0.0, FS, max_shift_s=0.1, min_overlap=0.5)       # 80 ms
    assert late_80 is not None and late_80 > 60
    late_300 = snr_shifted(x, 0.0, x[150:], 0.0, FS, max_shift_s=0.1, min_overlap=0.5)     # 300 ms: out of reach
    assert late_300 is not None and late_300 < 10
    noisy = x + np.random.default_rng(0).normal(0, 0.05, x.size)
    got = snr_shifted(x, 0.0, noisy, 0.0, FS, max_shift_s=0.1, min_overlap=0.5)
    assert got is not None and 5 < got < 25


def test_unresolved_samples_are_left_out_and_a_flat_truth_has_no_snr():
    x = _beats()
    y = x.copy()
    y[1000:1100] = np.nan
    got = snr_shifted(x, 0.0, y, 0.0, FS, max_shift_s=0.1, min_overlap=0.5)
    assert got is not None and got > 80
    assert snr_shifted(np.zeros(5000), 0.0, x, 0.0, FS, max_shift_s=0.1, min_overlap=0.5) is None


def test_the_st_error_is_the_error_of_the_st_level_against_the_isoline_only():
    g = _beats()
    peaks = [int(t * FS) for t in np.arange(0.5, 9.6, 0.8)]
    shifted = g.copy()
    for p in peaks:
        shifted[p + 40:p + 60] += 0.1                       # R + 80..120 ms: ST shown 100 uV too high
    err, n = st_error_uv(g, shifted, FS)
    assert n >= 8 and abs(err - 100.0) < 5
    err0, _ = st_error_uv(g, g + 0.3, FS)                    # the whole trace moved: the isoline moved with it
    assert abs(err0) < 1e-6
    low = g.copy()
    for p in peaks:
        low[p + 40:p + 60] -= 0.05
    err_low, _ = st_error_uv(g, low, FS)
    assert abs(err_low + 50.0) < 5
    assert st_error_uv(np.zeros(5000), np.zeros(5000), FS) == (None, 0)


def test_compare_trace_reports_both_when_asked_and_neither_when_not():
    g = _beats()
    base = compare_trace(g, 0.0, g, 0.0, FS, max_lag_s=0.25, min_overlap=0.5, snr_cap_db=60)
    assert "snr100_db" not in base and "st_err_uv" not in base
    full = compare_trace(g, 0.0, g, 0.0, FS, max_lag_s=0.25, min_overlap=0.5, snr_cap_db=60, snr100_shift_s=0.1,
                         st_cfg={"st_window_ms": [80, 120], "st_base_ms": [-70, -45]})
    assert full["snr100_db"] > 80 and abs(full["st_err_uv"]) < 1e-6 and full["st_beats"] >= 8


def test_the_stand_has_the_st_shifts_and_the_suite_is_complete():
    cfg = bench_config()
    assert cfg["metrics"]["snr100_shift_s"] == 0.1 and cfg["metrics"]["st"]["st_window_ms"] == [80, 120]
    shifts = {n: p["st_elevation_uv"] for n, (p,) in ((k, v) for k, v in cfg["sources"]["synthetic"].items() if k.startswith("st_"))}
    assert sorted(shifts.values()) == [-200, -100, -50, 0, 50, 100, 200]
    suite = cfg["suites"]["stfid"]
    assert len(suite["slices"]) == 28 and all(s in cfg["slices"] for s in suite["slices"])
