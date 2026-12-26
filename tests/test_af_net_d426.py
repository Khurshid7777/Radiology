"""D426: a named AF is withdrawn when the network over the 12 leads sees neither AF nor flutter; it never names anything."""
from types import SimpleNamespace

import numpy as np
import pytest

import cardiolens.ml.af_check as A
import cardiolens.pipeline as P
from cardiolens.contracts.features import Measurements
from cardiolens.contracts.findings import Evidence, Finding, FindingSet
from cardiolens.pipeline import norms_for_patient

FS = 500
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


@pytest.fixture(autouse=True)
def _rule_on(monkeypatch):
    """The rule was not accepted and is off by default; its behaviour is still tested."""
    monkeypatch.setattr(P, "AF_NET_WITHDRAW", True)


def test_the_site_runs_without_the_rule():
    import ast
    from pathlib import Path

    tree = ast.parse(Path(P.__file__).read_text(encoding="utf-8"))
    got = [n.value.value for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "AF_NET_WITHDRAW"]
    assert got == [False]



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
    assert "не подтверждена" in f.label_ru and "tasdiqlanmadi" in f.label_uz
    assert "вероятны ФП или трепетание" in f.label_ru and "BF yoki" in f.label_uz       # a wrong withdrawal still names them
    assert "исключите АВ-блокаду II–III степени" in f.label_ru and "II–III darajali AV blokadani" in f.label_uz
    assert [e.feature for e in f.evidence] == [P.AF_NET_EVIDENCE]
    assert "D426" in audit[-1]


def test_the_rhythm_stays_irregular_when_only_the_af_said_so(monkeypatch):
    fs, _ = _run(monkeypatch, ["atrial_fibrillation"], 0.0)
    assert fs.codes() == {"irregular_rhythm"}


@pytest.mark.parametrize("p", [None, P.AF_NET_MIN_P, 0.99, float("nan")])
def test_an_af_the_network_sees_or_cannot_read_stays(monkeypatch, p):
    fs, audit = _run(monkeypatch, ["atrial_fibrillation", "irregular_rhythm"], p)
    assert fs.codes() == {"atrial_fibrillation", "irregular_rhythm"} and not audit


@pytest.mark.parametrize("other", ["paced_rhythm", "atrial_flutter", "ventricular_tachycardia", "wide_complex_tachycardia",
                                   "wide_qrs_tachycardia", "ventricular_fibrillation"])
def test_beside_these_names_the_af_stays(monkeypatch, other):
    assert "atrial_fibrillation" in _run(monkeypatch, ["atrial_fibrillation", other], 0.0)[0].codes()


def test_the_threshold_is_the_one_accepted():
    assert P.AF_NET_MIN_P == 0.08


def _after(monkeypatch, m, codes=("atrial_fibrillation",)):
    monkeypatch.setattr(A, "af_net_probability", lambda sig: 0.0)
    monkeypatch.setattr(P, "_pr_after_af_withdrawn", lambda *a, **k: None)
    fs = FindingSet(findings=[Finding(code=c, group="rhythm", label_ru=c, label_uz=c, confidence=0.7) for c in codes])
    P._af_withdrawn_by_net(None, m, norms_for_patient(60.0, None), fs, [])
    return fs


def test_a_dissociation_kept_back_by_the_af_is_named_once_it_is_gone(monkeypatch):
    """JS12500: a labelled complete block, named AF, with P waves at 122 and QRS at 60/min."""
    m = Measurements(heart_rate_bpm=60.0, av_dissociation=True, atrial_rate_bpm=122.0)
    got = _after(monkeypatch, m)
    assert "complete_av_block" in got.codes()
    assert got.by_code("irregular_rhythm").label_ru == "Нерегулярный ритм"      # no "exclude a block" beside the block
    assert [e.feature for e in got.by_code("irregular_rhythm").evidence] == [P.AF_NET_EVIDENCE]
    assert "complete_av_block" not in _after(monkeypatch, Measurements(heart_rate_bpm=60.0)).codes()
    twice = _after(monkeypatch, m, ("atrial_fibrillation", "complete_av_block"))
    assert [f.code for f in twice.findings].count("complete_av_block") == 1


def test_a_slow_wide_escape_rhythm_is_named_once_the_af_is_gone(monkeypatch):
    m = Measurements(heart_rate_bpm=36.0, pr_std_ms=5.0)
    m.intervals.qrs_ms = 150.0
    assert "slow_wide_escape_rhythm" in _after(monkeypatch, m).codes()


def test_the_pr_rule_is_run_again(monkeypatch):
    seen = []
    monkeypatch.setattr(A, "af_net_probability", lambda sig: 0.0)
    monkeypatch.setattr(P, "_pr_after_af_withdrawn", lambda *a, **k: seen.append(1))
    fs = FindingSet(findings=[Finding(code="atrial_fibrillation", group="rhythm", label_ru="-", label_uz="-", confidence=0.7)])
    P._af_withdrawn_by_net(None, Measurements(heart_rate_bpm=70.0), {}, fs, [])
    assert seen == [1]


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


def test_neither_ii_nor_v1_nothing_is_read():
    sig = _record()
    sig.lead = lambda ln: np.zeros(5000) if ln in ("II", "V1") else np.sin(np.arange(5000) / 9.0) * 100
    assert A.network_input(sig) is None
    sig.lead = lambda ln: np.zeros(5000) if ln == "II" else np.sin(np.arange(5000) / 9.0) * 100
    x = A.network_input(sig)[0]
    assert not np.any(x[12 + 1]) and np.all(x[12 + 6] == 1)


def test_the_band_and_the_clip():
    t = np.arange(5000) / FS
    x = A.network_input(_record(lead=3000 * np.sin(2 * np.pi * 5 * t)))[0]
    assert x[1].max() == A.CLIP
    slow = A.network_input(_record(lead=300 * np.sin(2 * np.pi * 0.1 * t) + 40 * np.sin(2 * np.pi * 5 * t)))[0]
    assert np.abs(slow[1, 300:700]).max() < 0.35


class _Session:
    def __init__(self, z):
        self.z = z

    def run(self, _, feed):
        if self.z is None:
            raise RuntimeError("does not suit")
        return [np.asarray(self.z, float)]


def test_the_most_af_like_window_decides_and_a_failing_run_keeps_the_af(monkeypatch):
    monkeypatch.setattr(A, "_session", lambda: _Session([-5.0, 3.0, -5.0]))
    assert A.af_net_probability(_record(24.0)) == pytest.approx(1 / (1 + np.exp(-3.0)))
    monkeypatch.setattr(A, "_session", lambda: _Session(None))
    assert A.af_net_probability(_record()) is None


def test_a_long_record_is_read_whole_and_a_short_one_padded():
    assert A.network_input(_record(24.0)).shape[0] == 3
    x = A.network_input(_record(6.0))
    assert x.shape[0] == 1 and x[0, 12].sum() == 600
    assert A.network_input(_record(4.8)) is None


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


def _uneven_record(rr):
    """A SignalRepresentation whose rhythm the RR rule names AF."""
    from cardiolens.contracts.signal import SignalRepresentation

    r = np.random.default_rng(0)
    t = np.arange(10 * FS) / FS
    x = np.zeros_like(t)
    for b in np.cumsum([0.4, *rr]):
        x += 900 * np.exp(-((t - b) / 0.012) ** 2) + 220 * np.exp(-((t - b - 0.28) / 0.05) ** 2)
    x += 40 * np.sin(2 * np.pi * 6.3 * t + 2 * np.sin(2 * np.pi * 0.7 * t))
    k = (0.7, 1, 0.5, -0.8, 0.3, 0.8, -0.6, 0.4, 0.8, 1.1, 1, 0.8)
    sig = SignalRepresentation(signal=np.stack([v * x + r.normal(0, 4, t.size) for v in k]).astype(np.float32),
                               sampling_rate_hz=FS, lead_names=list(LEADS), duration_s=10.0, source="wfdb")
    sig.patient.age_years = 60.0
    return sig


RR = (0.62, 0.7, 0.55, 1.05, 2.3, 0.66, 0.9, 0.58, 1.1, 0.6)


def test_in_the_pipeline_the_af_goes_before_the_pause_is_named(monkeypatch):
    monkeypatch.setattr(A, "af_net_probability", lambda sig: 0.99)
    kept = P.run_pipeline(_uneven_record(RR), mode="A").findings
    assert kept.codes() & {"atrial_fibrillation", "possible_atrial_fibrillation"} and "rr_pause_af" in kept.codes()
    monkeypatch.setattr(A, "af_net_probability", lambda sig: 0.0)
    got = P.run_pipeline(_uneven_record(RR), mode="A").findings
    assert not got.codes() & {"atrial_fibrillation", "possible_atrial_fibrillation", "rr_pause_af"}
    assert "sinus_pause" in got.codes()          # 2.3 s: a pause of its own, no longer "in AF"
    assert "не подтверждена" in got.by_code("irregular_rhythm").label_ru


def test_the_ratio_alone_makes_no_pause_in_an_uneven_rhythm():
    rr = [500, 520, 480, 1300, 510, 490, 1250, 500]
    m = Measurements(max_rr_ms=1300.0, pause_ratio=2.6, r_peaks_samples=np.cumsum([100, *(v // 2 for v in rr)]).tolist())
    pc = SimpleNamespace(finding_ms=2000.0, critical_ms=3000.0, ratio=1.8)
    assert P._pause_finding(m, pc, {"irregular_rhythm"}, set()).code == "sinus_pause"
    assert P._pause_finding(m, pc, {"irregular_rhythm"}, set(), uneven=True) is None
    m.max_rr_ms = 3200.0
    assert P._pause_finding(m, pc, {"irregular_rhythm"}, set(), uneven=True).critical


def test_the_pipeline_tells_the_pause_rule_of_the_withdrawal(monkeypatch):
    seen = {}
    rule = P._pause_finding
    monkeypatch.setattr(P, "_pause_finding", lambda *a, uneven=False: (seen.update(uneven=uneven), rule(*a, uneven=uneven))[1])
    for p, uneven in ((0.99, False), (0.0, True)):
        monkeypatch.setattr(A, "af_net_probability", lambda sig, p=p: p)
        P.run_pipeline(_uneven_record(RR), mode="A")
        assert seen["uneven"] is uneven


def test_a_flat_lead_with_a_trace_of_noise_is_no_lead():
    sig = _record()
    t = np.arange(5000) / FS
    sig.lead = lambda ln: 6.0 * np.sin(2 * np.pi * 7 * t) if ln == "V6" else 300.0 * np.sin(2 * np.pi * 7 * t)
    x = A.network_input(sig)[0]
    assert not np.any(x[11]) and not np.any(x[23]) and np.all(x[12 + 1] == 1)
