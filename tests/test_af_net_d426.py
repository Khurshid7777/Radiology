"""D426: a named AF is withdrawn when the network over the 12 leads sees neither AF nor flutter; it never names anything."""
from types import SimpleNamespace

import numpy as np
import pytest

import cardiolens.ml.af_check as A
import cardiolens.pipeline as P
from cardiolens.contracts.features import Measurements
from cardiolens.contracts.findings import Evidence, Finding, FindingSet

FS = 500
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


def _run(monkeypatch, codes, p, hr=80.0, age_group="adult"):
    monkeypatch.setattr(A, "af_net_probability", lambda sig: p)
    monkeypatch.setattr(P, "_pr_after_af_withdrawn", lambda *a, **k: None)
    fs = FindingSet(findings=[Finding(code=c, group="rhythm", label_ru=c, label_uz=c, confidence=0.7) for c in codes])
    audit: list[str] = []
    P._af_withdrawn_by_net(None, Measurements(heart_rate_bpm=hr), {"age_group": age_group}, fs, audit)
    return fs, audit


@pytest.mark.parametrize("name", ["atrial_fibrillation", "possible_atrial_fibrillation"])
def test_a_named_af_the_network_does_not_see_is_withdrawn(monkeypatch, name):
    fs, audit = _run(monkeypatch, [name, "irregular_rhythm", "rbbb"], P.AF_NET_MIN_P / 2)
    assert fs.codes() == {"irregular_rhythm", "rbbb"}
    f = fs.by_code("irregular_rhythm")
    assert "не подтверждается" in f.label_ru and "tasdiqlanmaydi" in f.label_uz
    assert "АВ-блокаду" not in f.label_ru
    assert "D426" in audit[-1]


def test_the_rhythm_stays_irregular_when_only_the_af_said_so(monkeypatch):
    fs, _ = _run(monkeypatch, ["atrial_fibrillation"], 0.0, hr=45.0)
    assert fs.codes() == {"irregular_rhythm"}
    assert "исключите АВ-блокаду II степени" in fs.by_code("irregular_rhythm").label_ru
    assert "AV blokadani" in fs.by_code("irregular_rhythm").label_uz


@pytest.mark.parametrize("p", [None, P.AF_NET_MIN_P, 0.99])
def test_an_af_the_network_sees_or_cannot_read_stays(monkeypatch, p):
    fs, audit = _run(monkeypatch, ["atrial_fibrillation", "irregular_rhythm"], p)
    assert fs.codes() == {"atrial_fibrillation", "irregular_rhythm"} and not audit


@pytest.mark.parametrize("other", ["paced_rhythm", "atrial_flutter", "ventricular_tachycardia", "wide_complex_tachycardia",
                                   "wide_qrs_tachycardia", "ventricular_fibrillation"])
def test_beside_these_names_the_af_stays(monkeypatch, other):
    assert "atrial_fibrillation" in _run(monkeypatch, ["atrial_fibrillation", other], 0.0)[0].codes()


def test_children_and_the_switch(monkeypatch):
    assert "atrial_fibrillation" in _run(monkeypatch, ["atrial_fibrillation"], 0.0, age_group="pediatric")[0].codes()
    monkeypatch.setattr(P, "AF_NET_WITHDRAW", False)
    assert "atrial_fibrillation" in _run(monkeypatch, ["atrial_fibrillation"], 0.0)[0].codes()


def test_no_af_named_nothing_is_added_and_the_network_is_not_run(monkeypatch):
    fs, audit = _run(monkeypatch, ["sinus_rhythm"], 0.0)
    assert fs.codes() == {"sinus_rhythm"} and not audit
    monkeypatch.setattr(A, "af_net_probability", lambda sig: pytest.fail("not asked"))
    P._af_withdrawn_by_net(None, Measurements(), {}, fs, audit)


def test_the_qtc_withheld_under_af_is_given_back(monkeypatch):
    monkeypatch.setattr(A, "af_net_probability", lambda sig: 0.0)
    monkeypatch.setattr(P, "_pr_after_af_withdrawn", lambda *a, **k: None)
    fs = FindingSet(findings=[
        Finding(code="atrial_fibrillation", group="rhythm", label_ru="ФП", label_uz="BF", confidence=0.7),
        Finding(code="qtc_unreliable_af", group="interval", label_ru="-", label_uz="-", confidence=0.5,
                evidence=[Evidence(feature="qtc_ms", value="490"), Evidence(feature="formula", value="Fridericia")])])
    P._af_withdrawn_by_net(None, Measurements(heart_rate_bpm=70.0), {}, fs, [])
    assert "long_qt" in fs.codes() and "qtc_unreliable_af" not in fs.codes()


def _record(seconds=10.0, windows=None, lead=None, fs=FS):
    t = np.arange(int(seconds * fs)) / fs
    x = np.sin(2 * np.pi * 5 * t) * 100 if lead is None else lead
    return SimpleNamespace(sampling_rate_hz=fs, lead_names=LEADS, duration_s=seconds, lead=lambda ln: x.copy(),
                           provenance=SimpleNamespace(lead_windows=windows))


def test_the_input_is_scaled_masked_and_in_the_trained_lead_order():
    x = A.network_input(_record())
    assert x.shape == (1, 24, 1000) and x.dtype == np.float32
    assert np.all(x[0, 12:] == 1) and np.abs(x[0, :12, 200:800]).max() == pytest.approx(100 / A.SCALE_UV, rel=0.1)
    seen = []
    sig = _record()
    sig.lead = lambda ln: seen.append(ln) or np.sin(np.arange(5000) / 9.0)
    A.network_input(sig)
    assert tuple(seen) == LEADS


def test_a_page_masks_what_is_not_printed():
    win = {ln: (2.5 * (i // 3), 2.5 * (i // 3) + 2.5) for i, ln in enumerate(LEADS)} | {"II": (0.0, 10.0)}
    x = A.network_input(_record(windows=win))[0]
    assert x[12 + 1].sum() == 1000 and x[12 + 6].sum() == 250
    assert np.all(x[12 + 6, 500:750] == 1) and not np.any(x[6, :500]) and not np.any(x[6, 750:])


def test_a_page_without_a_five_second_lead_is_not_read():
    win = {ln: (2.5 * (i // 3), 2.5 * (i // 3) + 2.5) for i, ln in enumerate(LEADS)}
    assert A.network_input(_record(windows=win)) is None


def test_a_long_record_is_read_whole_and_a_short_one_padded():
    assert A.network_input(_record(24.0)).shape[0] == 3
    x = A.network_input(_record(6.0))
    assert x.shape[0] == 1 and x[0, 12].sum() == 600
    assert A.network_input(_record(4.0)) is None


def test_a_page_read_at_a_low_rate_does_not_break_the_analysis():
    x = A.network_input(_record(fs=75.0))
    assert x.shape == (1, 24, 1000) and x[0, 12].sum() >= 990
    assert np.abs(x[0, 1, 200:800]).max() == pytest.approx(100 / A.SCALE_UV, rel=0.1)
    assert A.network_input(_record(fs=40.0)) is None


def test_without_the_model_file_nothing_is_read(monkeypatch, tmp_path):
    monkeypatch.setattr(A, "MODEL", tmp_path / "none.onnx")
    A._session.cache_clear()
    try:
        assert not A.available() and A.af_net_probability(_record()) is None
        (tmp_path / "none.onnx").write_bytes(b"broken")
        A._session.cache_clear()
        assert A.af_net_probability(_record()) is None
    finally:
        A._session.cache_clear()


def _twelve(p_waves: bool, seed=3):
    """Twelve leads with an uneven rhythm: the same P before each QRS, or f-waves and no P."""
    r = np.random.default_rng(seed)
    t = np.arange(10 * FS) / FS
    beats = np.cumsum(r.uniform(0.55, 1.15, 14)) - 0.2
    base = np.zeros_like(t)
    for b in beats[beats < 9.8]:
        base += 900 * np.exp(-((t - b) / 0.012) ** 2) - 200 * np.exp(-((t - b - 0.03) / 0.012) ** 2)
        base += 220 * np.exp(-((t - b - 0.28) / 0.05) ** 2)
        if p_waves:
            base += 160 * np.exp(-((t - b + 0.16) / 0.025) ** 2)
    if not p_waves:
        base += 60 * np.sin(2 * np.pi * 6.3 * t + 2 * np.sin(2 * np.pi * 0.7 * t))
    k = dict(zip(LEADS, (0.7, 1, 0.5, -0.8, 0.3, 0.8, -0.6, 0.4, 0.8, 1.1, 1, 0.8), strict=True))
    return SimpleNamespace(sampling_rate_hz=FS, lead_names=LEADS, duration_s=10.0,
                           lead=lambda ln: k[ln] * base + r.normal(0, 5, t.size), provenance=SimpleNamespace(lead_windows=None))


def test_the_shipped_model_tells_p_waves_from_f_waves():
    assert A.MODEL.exists() and A.MODEL.stat().st_size <= 2_000_000
    assert A.af_net_probability(_twelve(True)) < P.AF_NET_MIN_P < 0.5 < A.af_net_probability(_twelve(False))
