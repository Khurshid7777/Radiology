"""SD-196: the scanner's own verdict on the ST level (from its output only)."""

import numpy as np

from conftest import make_result
from ecgscan.config import load_yaml
from ecgscan.contract import Trace
from ecgscan.contract.models import WARNING_CODES
from ecgscan.i18n import strings
from ecgscan.validate.st_reliability import assess, st_scatter_uv

FS = 500.0


def _beats(seconds: float = 10.0, rr_s: float = 0.8, st_jitter_mv: float = 0.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.zeros(int(seconds * FS))
    for t in np.arange(0.5, seconds - 0.4, rr_s):
        i = int(t * FS)
        x[i - 4:i + 1] = np.linspace(0, 1.2, 5)
        x[i + 1:i + 6] = np.linspace(-0.2, 0, 5)
        x[i + 40:i + 60] += rng.normal(0, st_jitter_mv)           # the ST level of this beat
    return x


def _trace(x: np.ndarray, lead: str = "II", coverage: float = 1.0) -> Trace:
    return Trace(lead=lead, samples_mv=x.tolist(), start_s=0.0, duration_s=len(x) / FS, quality=1.0, coverage=coverage)


def test_a_steady_st_has_no_scatter_and_a_wandering_one_has_it():
    steady, n = st_scatter_uv(_beats(), FS)
    assert n >= 8 and steady is not None and steady < 1.0
    wobbly, _ = st_scatter_uv(_beats(st_jitter_mv=0.1), FS)               # 100 uV beat to beat
    assert wobbly is not None and wobbly > 40
    assert st_scatter_uv(np.zeros(5000), FS) == (None, 0)
    assert st_scatter_uv(_beats(seconds=2.0), FS)[0] is None                # too few beats: unknown, not "good"


def test_the_verdict_follows_scatter_coverage_and_the_consistency_warnings():
    good = make_result(leads={"II": _trace(_beats())}, rhythm=[_trace(_beats(), "II")])
    assert assess(good)["reliable"] is True
    jitter = make_result(leads={"II": _trace(_beats(st_jitter_mv=0.1))}, rhythm=[])
    v = assess(jitter)
    assert v["reliable"] is False and "scatter" in v["reasons"]
    thin = make_result(leads={"II": _trace(_beats(), coverage=0.8)}, rhythm=[])
    assert "coverage" in assess(thin)["reasons"]
    warned = make_result(leads={"II": _trace(_beats())}, rhythm=[], warnings=["LEAD_INCOHERENT"])
    assert assess(warned)["reasons"] == ["LEAD_INCOHERENT"]
    limb = make_result(leads={"II": _trace(_beats())}, rhythm=[], warnings=["LIMB_LEADS_INCONSISTENT"])
    assert assess(limb)["reliable"] is True                    # version 2: limb-lead consistency does not say the ST level wanders
    refused = make_result(status="rejected", reject_reasons=["GRID_NOT_FOUND"], leads={}, rhythm=[])
    assert assess(refused)["reliable"] is None


def test_off_by_default_and_the_warning_is_known_and_translated():
    cfg = load_yaml("pipeline")["validate"]["st_reliability"]
    assert cfg["enabled"] is False and cfg["max_scatter_uv"] == 25.0 and cfg["min_coverage"] == 0.9
    assert "ST_UNRELIABLE" in WARNING_CODES
    for lang in ("ru", "uz"):
        assert strings(lang)["warning.ST_UNRELIABLE"].strip()
