"""D391 / D392: complete AV block when the P train runs on its own and the blocked P pass through the whole R-R cycle;
D392 — confirmed by a second lead at the same P rate, ventricular rate below 60/min."""
from types import SimpleNamespace

import numpy as np
import pytest

import cardiolens.pipeline as P
from cardiolens.contracts.features import Measurements
from cardiolens.contracts.findings import Finding, FindingSet
from cardiolens.layer3_measure import p_resid

FS = 500


def _rp(rr_s=1.5, n=7, start=0.6):
    return (np.arange(n) * rr_s * FS + start * FS).astype(int)


def _dissociated():
    """Ventricles at 40/min, atria at 75/min with no link: the P land everywhere in the cycle."""
    rp = _rp()
    p = (np.arange(13) * 0.8 * FS + 0.25 * FS).astype(int)
    return {"II": p, "V1": p + 10}, rp


def _fixed_hump():
    """Sinus bradycardia 40/min with a conducted P 160 ms before each R and a T/U hump read as "P" 600 ms after it."""
    rp = _rp()
    p = np.sort(np.concatenate([rp - int(0.16 * FS), rp[:-1] + int(0.6 * FS)]))
    return {"II": p, "V1": p}, rp


BASE = {"ratio": 2.0, "blocked": 5, "pr_share": 0.3, "pr_iqr": 0.15, "n_span": 10, "blocked_span": 5, "spread": 0.4}


def test_rule_on_after_d392():
    """D391 alone failed acceptance (new false complete blocks); D392 (second lead, HR < 60) passed — the flag is on."""
    assert P.COMPLETE_BLOCK_P is True


def test_second_lead_needed(monkeypatch):
    trains, rp = _dissociated()
    fs, audit = _run(monkeypatch, ["sinus_bradycardia"], train=({"II": trains["II"]}, rp))
    assert "complete_av_block" not in fs.codes() and not audit


def test_second_lead_at_another_rate_does_not_confirm(monkeypatch):
    trains, rp = _dissociated()
    other = (np.arange(10) * 1.0 * FS + 0.3 * FS).astype(int)       # 60/min against 75/min
    fs, _ = _run(monkeypatch, ["sinus_bradycardia"], train=({"II": trains["II"], "V1": other}, rp))
    assert "complete_av_block" not in fs.codes()


def test_ventricular_rate_60_or_more_not_named(monkeypatch):
    fs, _ = _run(monkeypatch, ["sinus_rhythm"], hr=60.0)
    assert "complete_av_block" not in fs.codes()
    assert P.complete_block_p_confirmed(*_dissociated(), 59.0) is not None


def test_thresholds_frozen():
    assert P.complete_block_p_fires(BASE)
    for k, v in (("n_span", 5), ("blocked_span", 2), ("spread", 0.19), ("spread", None), ("ratio", 1.05),
                 ("blocked", 1)):
        assert not P.complete_block_p_fires({**BASE, k: v}), (k, v)
    # A constant PR at most beats is the D368 "second-degree" branch, not a complete block.
    assert not P.complete_block_p_fires({**BASE, "pr_iqr": 0.02, "pr_share": 0.9})
    assert not P.complete_block_p_fires(None)


def test_dissociated_p_fire():
    trains, rp = _dissociated()
    f = P.complete_block_p_features(trains, rp)
    assert f["ratio"] > 1.8 and f["blocked_span"] >= 3 and f["spread"] >= 0.2
    assert P.complete_block_p_fires(f)


def test_hump_at_one_place_does_not_fire():
    trains, rp = _fixed_hump()
    f = P.complete_block_p_features(trains, rp)
    assert f["blocked_span"] >= 3 and f["spread"] < 0.05
    assert not P.complete_block_p_fires(f)


def test_longest_train_is_used():
    trains, rp = _dissociated()
    f = P.complete_block_p_features({"V1": trains["II"][:5], **trains}, rp)
    assert f["lead"] == "II"


LEADS = ["II", "V1", "III", "aVF"]


def _sig(digitized=False):
    """Each lead's samples carry its index, so the patched detector can return that lead's train."""
    return SimpleNamespace(sampling_rate_hz=FS, lead_names=LEADS, lead=lambda ln: np.full(5000, float(LEADS.index(ln))),
                           provenance=SimpleNamespace(digitized=digitized))


def _run(monkeypatch, codes, hr=40.0, train=None, age_group="adult", digitized=False):
    trains, rp = train or _dissociated()
    monkeypatch.setattr(p_resid, "available", lambda: True)
    monkeypatch.setattr(p_resid, "p_train", lambda x, fs, rp500: trains.get(LEADS[int(x[0])]))
    fs = FindingSet(findings=[Finding(code=c, group="rhythm", label_ru=c, label_uz=c, confidence=0.7) for c in codes])
    m = Measurements(heart_rate_bpm=hr, r_peaks_samples=rp.tolist())
    audit: list[str] = []
    P._complete_block_by_p(_sig(digitized), m, {"age_group": age_group}, fs, audit)
    return fs, audit


def test_names_block_and_replaces_sinus_names(monkeypatch):
    fs, audit = _run(monkeypatch, ["sinus_bradycardia", "first_degree_av_block", "slow_wide_escape_rhythm", "lvh",
                                   "sinus_arrhythmia", "irregular_rhythm"])
    assert fs.codes() == {"complete_av_block", "lvh"}
    f = fs.by_code("complete_av_block")
    assert "Полная АВ-блокада" in f.label_ru and "To'liq AV blokada" in f.label_uz
    assert {e.feature: e.value for e in f.evidence}["p_dissociation"] == "D392"
    assert any("(D391/D392)" in a and "(and V1)" in a for a in audit)


def test_slow_af_withdrawn(monkeypatch):
    fs, _ = _run(monkeypatch, ["atrial_fibrillation", "irregular_rhythm"], hr=40.0)
    assert "complete_av_block" in fs.codes() and "atrial_fibrillation" not in fs.codes()


@pytest.mark.parametrize("codes,hr,age,dig", [
    (["atrial_fibrillation"], 60.0, "adult", False),       # AF at >= 50/min stays AF
    (["paced_rhythm"], 40.0, "adult", False),
    (["atrial_flutter"], 40.0, "adult", False),
    (["possible_atrial_fibrillation"], 40.0, "adult", False),
    (["sinus_bradycardia"], 40.0, "pediatric", False),
])
def test_not_applied(monkeypatch, codes, hr, age, dig):
    fs, audit = _run(monkeypatch, codes, hr=hr, age_group=age, digitized=dig)
    assert "complete_av_block" not in fs.codes() and not audit


def test_existing_block_untouched(monkeypatch):
    fs, audit = _run(monkeypatch, ["complete_av_block", "sinus_bradycardia"])
    assert [f.code for f in fs.findings] == ["complete_av_block", "sinus_bradycardia"] and not audit


def test_hump_record_not_named(monkeypatch):
    fs, audit = _run(monkeypatch, ["sinus_bradycardia"], train=_fixed_hump())
    assert fs.codes() == {"sinus_bradycardia"} and not audit


def test_photo_switch(monkeypatch):
    monkeypatch.setattr(P, "COMPLETE_BLOCK_P_PHOTO", False)
    fs, _ = _run(monkeypatch, ["sinus_bradycardia"], digitized=True)
    assert "complete_av_block" not in fs.codes()


def test_model_in_repo_and_runs():
    assert p_resid.MODEL.exists() and p_resid.MODEL.stat().st_size < 200_000
    if not p_resid.available():
        pytest.skip("onnxruntime not installed")
    t = np.arange(5000) / FS
    x = np.sin(2 * np.pi * 1.2 * t) * 100.0
    out = p_resid.p_train(x, FS, _rp())
    assert out is not None and out.ndim == 1


def test_broken_model_never_fails_the_analysis(monkeypatch):
    class Bad:
        def run(self, *a, **k):
            raise RuntimeError("model does not suit this onnxruntime")
    monkeypatch.setattr(p_resid, "_session", lambda: Bad())
    assert p_resid.p_train(np.zeros(5000), FS, _rp()) is None
