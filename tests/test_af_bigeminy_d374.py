"""D374: AF / possible AF is withdrawn beside a ventricular bigeminy whose cycle and coupling interval are regular."""

import numpy as np
import pytest

import cardiolens.pipeline as P
from cardiolens.contracts.findings import Finding, FindingSet
from cardiolens.layer1_ingestion import generate_synthetic_ecg


def _bigeminy(n_pairs=6, coupl=0.45, ret=0.95, jitter=0.0, seed=0):
    """R peaks (samples at 500 Hz) of N-V pairs and the PVC indices."""
    rng = np.random.default_rng(seed)
    t, r, pv = 0.2, [], []
    for _ in range(n_pairs):
        r.append(t)
        t += coupl * (1 + jitter * rng.standard_normal())
        r.append(t)
        pv.append(len(r) - 1)
        t += ret * (1 + jitter * rng.standard_normal())
    r.append(t)
    return [int(x * 500) for x in r], pv


def test_cycles_are_regular_in_a_bigeminy_and_not_in_af():
    r, pv = _bigeminy()
    n, cyc, cpl = P.bigeminy_cycles(r, pv)
    assert n == 6 and cyc < 0.01 and cpl < 0.01
    r, pv = _bigeminy(jitter=0.3, seed=1)
    _, cyc, cpl = P.bigeminy_cycles(r, pv)
    assert max(cyc, cpl) > 0.10
    assert P.bigeminy_cycles(*_bigeminy(n_pairs=3)) == (3, None, None)     # too few pairs: no verdict


def test_neighbouring_pvcs_are_not_counted_as_pairs():
    r, pv = _bigeminy()
    assert P.bigeminy_cycles(r, [*pv, pv[-1] + 1])[0] == 5                  # a couplet breaks the last triple


@pytest.fixture(scope="module")
def m():
    return P.run_pipeline(generate_synthetic_ecg(heart_rate_bpm=70, seed=3), mode="A").measurements


def _fs(*codes):
    return FindingSet(findings=[Finding(code=c, group="rhythm", label_ru=c, label_uz=c, confidence=0.7) for c in codes])


def test_the_af_goes_only_beside_a_regular_bigeminy(m, monkeypatch):
    monkeypatch.setattr(P, "AF_BIGEMINY_WITHDRAW", True)
    mm = m.model_copy(update={"atrial_rate_bpm": None, "fwave_index": None})
    regular, chaotic, few = (6, 0.03, 0.04), (6, 0.15, 0.04), (3, None, None)
    for code in ("atrial_fibrillation", "possible_atrial_fibrillation"):
        fs, audit = _fs(code, "ventricular_bigeminy"), []
        assert P._withdraw_af_on_bigeminy(mm, fs, audit, regular)
        assert fs.codes() == {"ventricular_bigeminy"} and "D374" in audit[0]
    for cyc in (chaotic, few):
        fs = _fs("atrial_fibrillation", "ventricular_bigeminy")
        assert not P._withdraw_af_on_bigeminy(mm, fs, [], cyc) and "atrial_fibrillation" in fs.codes()
    fs = _fs("atrial_fibrillation", "ventricular_ectopy")                       # no bigeminy named
    assert not P._withdraw_af_on_bigeminy(mm, fs, [], regular)
    fwave = mm.model_copy(update={"fwave_index": P.AF_SAME_P_FWAVE_MAX})        # f-waves seen: D359's guard
    assert not P._withdraw_af_on_bigeminy(fwave, _fs("atrial_fibrillation", "ventricular_bigeminy"), [], regular)
    flutter = mm.model_copy(update={"atrial_rate_bpm": 280.0})                  # flutter-range atrial rate: kept
    assert not P._withdraw_af_on_bigeminy(flutter, _fs("atrial_fibrillation", "ventricular_bigeminy"), [], regular)
    sinus_p = mm.model_copy(update={"atrial_rate_bpm": 45.0})                   # the halved sinus P rate: no guard
    assert P._withdraw_af_on_bigeminy(sinus_p, _fs("atrial_fibrillation", "ventricular_bigeminy"), [], regular)
    monkeypatch.setattr(P, "AF_BIGEMINY_WITHDRAW", False)
    assert not P._withdraw_af_on_bigeminy(mm, _fs("atrial_fibrillation", "ventricular_bigeminy"), [], regular)


def test_in_the_pipeline_the_af_goes_and_the_second_path_stays_closed(monkeypatch):
    """End to end: AF named, the PVC rule finds a regular bigeminy -> AF withdrawn (D374), the second path not run."""
    sig = generate_synthetic_ecg(heart_rate_bpm=70, seed=3)
    real_find = P.detect_findings

    def with_af(*a, **k):
        fs = real_find(*a, **k)
        fs.findings.append(_fs("atrial_fibrillation").findings[0])
        return fs
    called = []
    monkeypatch.setattr(P, "AF_BIGEMINY_WITHDRAW", True)
    monkeypatch.setattr(P, "detect_findings", with_af)
    monkeypatch.setattr(P, "detect_pvc_beats", lambda sig, r, fs, *_: list(range(1, len(r) - 1, 2)))
    monkeypatch.setattr(P, "bigeminy_cycles", lambda r, pv: (6, 0.02, 0.03))
    monkeypatch.setattr(P, "_af_second_path", lambda *a, **k: called.append(1))
    res = P.run_pipeline(sig, mode="A")
    codes = res.findings.codes()
    assert "ventricular_bigeminy" in codes and not codes & {"atrial_fibrillation", "possible_atrial_fibrillation"}
    assert any("D374" in x for x in res.audit_log) and not called
