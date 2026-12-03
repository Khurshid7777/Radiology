"""SD-198: the four artefact measures of the ECG itself, on signals with a known artefact."""

import numpy as np

from conftest import make_result
from ecgscan.bench.cases import add_mains, add_noise, add_steps
from ecgscan.bench.sources import SourceSignal
from ecgscan.config import load_yaml
from ecgscan.contract import Trace
from ecgscan.contract.models import WARNING_CODES
from ecgscan.i18n import strings
from ecgscan.validate.artifacts import assess, mains_uv, noise_rms_uv, step_mv, wander_ptp_mv

FS = 500.0


def _ecg(seconds: float = 10.0, rr_s: float = 0.8) -> np.ndarray:
    """Smooth beats: an R wave (Gaussian, 10 ms) and a T wave (Gaussian, 40 ms) per beat."""
    t = np.arange(int(seconds * FS)) / FS
    x = np.zeros_like(t)
    for t0 in np.arange(0.5, seconds - 0.4, rr_s):
        x += 1.2 * np.exp(-0.5 * ((t - t0) / 0.010) ** 2) + 0.3 * np.exp(-0.5 * ((t - t0 - 0.28) / 0.040) ** 2)
    return x


def _src(x: np.ndarray) -> SourceSignal:
    return SourceSignal("t", FS, {"II": x}, {})


def _trace(x: np.ndarray) -> Trace:
    return Trace(lead="II", samples_mv=x.tolist(), start_s=0.0, duration_s=len(x) / FS, quality=1.0, coverage=1.0)


def test_a_clean_record_shows_none_of_the_four():
    x = _ecg()
    assert wander_ptp_mv(x, FS) < 0.05
    assert noise_rms_uv(x, FS) < 5
    assert mains_uv(x, FS)[0] < 10
    assert step_mv(x, FS) < 0.1


def test_each_artefact_is_found_at_its_size_and_not_much_below():
    rng = np.random.default_rng(1)
    t = np.arange(5000) / FS
    assert 0.5 < wander_ptp_mv(_ecg() + 0.3 * np.sin(2 * np.pi * 0.2 * t), FS) < 0.7     # 0.6 mV peak to peak
    for uv, lo, hi in ((20, 12, 30), (60, 45, 80)):
        got = noise_rms_uv(add_noise(_src(_ecg()), uv, rng).leads_mv["II"], FS)
        assert lo < got < hi, (uv, got)
    amp, ratio, hz = mains_uv(add_mains(_src(_ecg()), 60, rng).leads_mv["II"], FS)
    assert 45 < amp < 75 and ratio > 20 and hz == 50.0
    assert mains_uv(_ecg(), FS)[1] < 20
    jump = step_mv(add_steps(_src(_ecg()), 0.5, rng, n=1).leads_mv["II"], FS)
    assert 0.25 < jump < 0.7


def test_the_page_verdict_uses_the_thresholds_and_a_rejected_scan_shows_nothing():
    cfg = {"wander_mv": 0.3, "noise_uv": 40.0, "mains_uv": 30.0, "mains_ratio": 20.0, "step_mv": 0.3}
    rng = np.random.default_rng(2)
    clean = make_result(leads={}, rhythm=[_trace(_ecg())])
    assert assess(clean, cfg)["codes"] == []
    noisy = make_result(leads={}, rhythm=[_trace(add_noise(_src(_ecg()), 80, rng).leads_mv["II"])])
    assert assess(noisy, cfg)["codes"] == ["ECG_NOISE"]
    refused = make_result(status="rejected", reject_reasons=["GRID_NOT_FOUND"], leads={}, rhythm=[])
    assert assess(refused, cfg) == {"values": {}, "codes": []}


def test_off_by_default_known_and_translated():
    assert load_yaml("pipeline")["validate"]["artifacts"]["enabled"] is False
    for code in ("ECG_WANDER", "ECG_NOISE", "ECG_MAINS", "ECG_STEP"):
        assert code in WARNING_CODES
        for lang in ("ru", "uz"):
            assert strings(lang)[f"warning.{code}"].strip()
