"""D454: ventricular rhythms that went by without an alert: runs small in II or no faster than the rhythm beside them, VF for a part
of the record, a fast wide rhythm behind the quality gate. Synthetic records only."""
from __future__ import annotations

import numpy as np
import pytest

import cardiolens.arrhythmia.wide_runs as W
import cardiolens.pipeline as P
from cardiolens.arrhythmia.vf import even_beats, same_beats, vf_window
from cardiolens.arrhythmia.wide_runs import wide_run_finding, wide_runs
from cardiolens.contracts.features import Intervals, Measurements
from cardiolens.contracts.findings import Evidence, Finding, FindingSet
from cardiolens.layer1_ingestion.synthetic import generate_synthetic_ecg

FS = 500.0
AXIS = np.array([-0.25, 0.15, 0.4, 0.05, -0.3, 0.3, 1.5, 1.6, 1.4, -1.2, -1.1, -0.9])     # of a wide beat, mV: small in II, tall in V1


def _record(strange=(), *, rr=0.60, n=16, leads=slice(None), wide=True):
    """Narrow beats every ``rr`` s; those numbered in ``strange`` are wide ones of another axis."""
    sig = generate_synthetic_ecg(heart_rate_bpm=60.0, noise_uv=5.0)
    t = np.arange(sig.signal.shape[1]) / FS
    x = np.random.default_rng(1).normal(0, 4.0, sig.signal.shape)
    own = np.array([0.6, 1.0, 0.5, -0.8, 0.2, 0.7, -0.8, -1.0, 0.5, 1.2, 1.2, 1.0])
    at, r = [], 0.45
    for k in range(n):
        at.append(r)
        r += rr
    at = [a for a in at if a < 9.6]
    for k, a in enumerate(at):
        odd = k in strange
        h = AXIS if odd else own
        rows = h.copy()
        if odd and leads != slice(None):                            # the other leads show the usual beat
            rows[:] = own
            rows[leads] = h[leads]
        for q in range(12):
            strange_here = odd and wide and (leads == slice(None) or q in range(12)[leads])
            late = (q % 4 - 1.5) * (0.018 if strange_here else 0.002)      # the leads do not peak at once, least of all in a wide beat

            away = np.abs(t - a - late)
            x[q] += rows[q] * 1000 * (np.clip(1 - away / 0.085, 0, None) if strange_here else np.exp(-0.5 * (away / 0.018) ** 2))
        x += (own * 0.2)[:, None] * 1000 * np.exp(-0.5 * ((t - a - 0.25) / 0.045) ** 2) * (not odd)
    sig.signal = x.astype("float32")
    return sig, [int(a * FS) for a in at]


def test_a_run_no_faster_than_the_rhythm_is_seen():
    sig, rp = _record({6, 7, 8, 9, 10}, rr=0.58)
    (start, n, rate), = wide_runs(sig.signal, rp, FS, 84.0)
    assert n == 5 and 100 <= rate <= 107 and start == pytest.approx(rp[6] / FS, abs=0.06)


def test_beats_the_detector_lost_are_found_in_the_other_leads():
    sig, rp = _record({6, 7, 8, 9}, rr=0.55)
    (_, n, _), = wide_runs(sig.signal, [r for i, r in enumerate(rp) if i not in {7, 8}], FS, 84.0)
    assert n == 4


@pytest.mark.parametrize("case", ["two", "slow", "narrow", "one lead", "three leads", "none", "every other"])
def test_what_is_no_run(case):
    sig, rp = {"two": lambda: _record({6, 7}), "slow": lambda: _record({5, 6, 7, 8}, rr=0.66),
               "narrow": lambda: _record({6, 7, 8, 9}, wide=False), "one lead": lambda: _record({6, 7, 8, 9}, leads=slice(6, 7)),
               "three leads": lambda: _record({6, 7, 8, 9}, leads=slice(6, 9)), "none": lambda: _record(),
               "every other": lambda: _record({3, 5, 7, 9, 11})}[case]()
    assert wide_runs(sig.signal, rp, FS, 84.0) == []


def test_records_it_cannot_judge():
    sig, rp = _record({6, 7, 8, 9, 10}, rr=0.58)
    assert wide_runs(sig.signal[:5], rp, FS, 84.0) == [] and wide_runs(sig.signal, rp[:3], FS, 84.0) == []
    assert wide_runs(sig.signal, [], FS) == [] and wide_runs(np.zeros((12, 5000)), rp, FS) == []
    half = sig.signal.copy()
    half[:7] = 0.0                                                  # five living leads
    assert wide_runs(half, rp, FS, 84.0) == []


def test_a_mostly_wide_strip_is_judged_by_its_narrowest_beats():
    sig, rp = _record(set(range(3, 14)), rr=0.58)
    assert max(n for _, n, _ in wide_runs(sig.signal, rp, FS, 140.0)) >= 9


def test_the_words_follow_the_rate():
    slow, fast = wide_run_finding([(5.7, 5, 105)]), wide_run_finding([(1.0, 3, 130), (7.5, 5, 168)])
    assert "ускоренный желудочковый ритм" in slow.label_ru and "неустойчивая ЖТ" in fast.label_ru and "5 подряд, ~168/мин" in fast.label_ru
    assert slow.critical and "tezlashgan" in slow.label_uz and "beqaror" in fast.label_uz


# ---- the pipeline -------------------------------------------------------------------------------------------------

def test_the_run_raises_the_alert():
    sig, _ = _record({6, 7, 8, 9, 10}, rr=0.58)
    r = P.run_pipeline(sig, mode="A")
    assert "ventricular_tachycardia" in r.findings.codes() and "ventricular_tachycardia" in {a.code for a in r.safety.alerts}


@pytest.mark.parametrize("how", ["child", "pacemaker", "digitized", "off"])
def test_where_the_run_rule_keeps_silent(monkeypatch, how):
    sig, rp = _record({6, 7, 8, 9, 10}, rr=0.58)
    if how == "child":
        sig.patient.age_years = 14.0
    elif how == "pacemaker":
        sig.context.pacemaker = True
    elif how == "digitized":
        sig.provenance.digitized = True
    else:
        monkeypatch.setattr(P, "WIDE_RUNS", False)
    fs, m = FindingSet(findings=[]), Measurements(r_peaks_samples=rp, intervals=Intervals(qrs_ms=84.0))
    P._wide_runs(sig, FS, m, fs, [])
    assert not fs.findings


@pytest.mark.parametrize("code", sorted(P._D454_SILENT))
def test_a_rhythm_already_named_is_left_alone(code):
    sig, rp = _record({6, 7, 8, 9, 10}, rr=0.58)
    fs = FindingSet(findings=[Finding(code=code, group="rhythm", label_ru="", label_uz="", confidence=0.5)])
    P._wide_runs(sig, FS, Measurements(r_peaks_samples=rp, intervals=Intervals(qrs_ms=84.0)), fs, [])
    assert [f.code for f in fs.findings] == [code]


def test_beats_are_counted_at_the_rate_they_were_found_at():
    sig, rp = _record({6, 7, 8, 9, 10}, rr=0.58)
    fs = FindingSet(findings=[])
    P._wide_runs(sig, 250.0, Measurements(r_peaks_samples=[r // 2 for r in rp], intervals=Intervals(qrs_ms=84.0)), fs, [])
    assert fs.by_code("ventricular_tachycardia").evidence_map()["run_beats"] == "5"


def _into_vf(from_s=5.0, until_s=10.0, rr=0.9, share=12, height=320.0):
    sig, rp = _record(rr=rr, n=24)
    t = np.arange(sig.signal.shape[1]) / FS
    on = (t >= from_s) & (t < until_s)
    f = 4.2 + 0.5 * np.sin(2 * np.pi * 0.35 * t)
    wave = np.sin(2 * np.pi * np.cumsum(f) / FS)
    for k in range(12):
        sig.signal[k, on] = ((height + 0.1 * height * k) * wave[on] * (1 if k % 2 else -1) if k < share
                             else np.random.default_rng(k).normal(0, 4.0, on.sum()))
    return sig, [v for v in rp if v < from_s * FS or v >= until_s * FS]


@pytest.mark.parametrize("rr", [0.9, 0.75, 0.6])
def test_a_rhythm_of_any_rate_that_falls_into_vf_raises_the_alert(rr):
    """Many even beats before it do not make it a rhythm (the review of D454: a sinus rhythm of 80-100 silenced it)."""
    sig, _ = _into_vf(rr=rr, height=160.0)
    r = P.run_pipeline(sig, mode="A")
    assert "ventricular_fibrillation" in {a.code for a in r.safety.alerts}


@pytest.mark.parametrize(("share", "seen"), [(12, True), (7, True), (6, True), (5, False), (4, False)])
def test_half_of_the_leads_must_show_it(share, seen):
    sig, rp = _into_vf(share=share)
    assert (vf_window(sig.signal.astype(float), [v / FS for v in rp], FS) is not None) is seen


def test_the_words_say_where():
    sig, rp = _into_vf(6.5)
    assert vf_window(sig.signal.astype(float), [v / FS for v in rp], FS) == 5.0
    f = P._possible_vf("x", 5.0)
    assert "на отрезке 5–10 с" in f.label_ru and "5–10 s" in f.label_uz and "polimorf JT" in f.label_uz
    assert "в части отведений" in P._possible_vf("x").label_ru


@pytest.mark.parametrize(("rr", "even"), [([0.4] * 10, True), ([0.4, 0.6, 0.35, 0.7, 0.5, 0.4, 0.8], False), ([0.9] * 3, True), ([0.9] * 2, False)])
def test_an_even_row_of_beats(rr, even):
    assert even_beats(np.cumsum([0.2, *rr])) is even


def test_an_even_row_inside_the_waves_is_a_rhythm():
    sig, _ = _into_vf(6.5)
    x = sig.signal.astype(float)
    assert vf_window(x, np.arange(5.1, 10.0, 0.4), FS) is None and vf_window(x, [], FS) == 5.0


def test_a_complex_that_comes_back_is_no_fibrillation(monkeypatch):
    """Atrial fibrillation with a wide QRS: slow waves between the beats, uneven beats, every beat like the other."""
    sig, rp = _into_vf()
    at = [5.3, 5.9, 6.25, 6.95, 7.3, 8.05, 8.5, 9.2]
    wild = sig.signal.astype(float)
    t = np.arange(wild.shape[1]) / FS
    beat = wild + sum(3000.0 * AXIS[:, None] * np.exp(-0.5 * ((t - a) / 0.02) ** 2) for a in at)
    assert same_beats(beat, at, FS) and not same_beats(wild, at, FS) and not same_beats(beat, at[:5], FS) and rp
    monkeypatch.setattr("cardiolens.arrhythmia.vf.vf_soft_share", lambda mts: 1.0)
    late = beat[:, 2500:]
    assert vf_window(late, [a - 5.0 for a in at], FS) is None and vf_window(wild[:, 2500:], [a - 5.0 for a in at], FS) == 0.0


def test_muscle_noise_is_no_fibrillation():
    sig, _ = _record(rr=0.9)
    sig.signal = (sig.signal + np.random.default_rng(3).normal(0, 250.0, sig.signal.shape)).astype("float32")
    assert P._vf_in_a_window(sig, FS, Measurements(r_peaks_samples=[]), FindingSet(findings=[])) is None


def test_beside_vf_the_run_has_no_name_of_its_own(monkeypatch):
    sig, _ = _record({6, 7, 8, 9, 10}, rr=0.58)
    monkeypatch.setattr(P, "vf_window", lambda *a: 2.5)
    codes = P.run_pipeline(sig, mode="A").findings.codes()
    assert "ventricular_fibrillation" in codes and "ventricular_tachycardia" not in codes


@pytest.mark.parametrize(("hr", "qrs", "beats", "said"), [(129.0, 142.0, 22, "urgent"), (100.0, 120.0, 8, "urgent"), (139.9, 142.0, 22, "urgent"),
                                                          (140.0, 142.0, 22, "red"), (99.0, 142.0, 22, False),
                                                          (129.0, 118.0, 22, False), (129.0, 142.0, 7, False), (None, 142.0, 22, False),
                                                          (129.0, None, 22, False)])
def test_fast_and_wide_behind_the_quality_gate(hr, qrs, beats, said):
    sig = generate_synthetic_ecg()
    m = Measurements(r_peaks_samples=list(range(0, beats * 200, 200)), heart_rate_bpm=hr, intervals=Intervals(qrs_ms=qrs))
    f = P._wide_and_fast_behind_the_gate(sig, m, set())
    assert (f is not None) is bool(said)
    if said:                                # D252, D364: red from 140 a minute
        assert (f.code, f.critical) == (("wide_complex_tachycardia", True) if said == "red" else ("wide_qrs_tachycardia", False))
        assert "исключите желудочковую тахикардию" in f.label_ru
        assert P._wide_and_fast_behind_the_gate(sig, m, {"paced_rhythm"}) is None


def _shut_gate(monkeypatch):
    cfg = P.load_app_config().model_copy(deep=True)
    cfg.quality.beat_consistency_min = cfg.quality.beat_partner_min = 2.0           # no record passes
    monkeypatch.setattr(P, "load_app_config", lambda *a, **k: cfg)


def test_the_gate_keeps_the_alert(monkeypatch):
    """The gate drops every finding; this one comes back with it, and the alert with it."""
    _shut_gate(monkeypatch)
    monkeypatch.setattr(P, "_wide_and_fast_behind_the_gate", lambda *a: Finding(
        code="wide_complex_tachycardia", group="rhythm", label_ru="x", label_uz="x", confidence=0.5, critical=True,
        evidence=[Evidence(feature="behind_quality_gate", value="1")]))
    r = P.run_pipeline(generate_synthetic_ecg(heart_rate_bpm=80.0), mode="A")
    assert r.findings.codes() == {"poor_quality_signal", "wide_complex_tachycardia"}
    assert "wide_complex_tachycardia" in {a.code for a in r.safety.alerts}


def test_a_run_named_before_the_gate_outlives_it(monkeypatch):
    """The review of D454: the run silenced the alert behind the gate, and the gate then dropped the run."""
    _shut_gate(monkeypatch)
    sig, _ = _record({6, 7, 8, 9, 10}, rr=0.58)
    r = P.run_pipeline(sig, mode="A")
    assert r.findings.codes() == {"poor_quality_signal", "ventricular_tachycardia"}
    assert "ventricular_tachycardia" in {a.code for a in r.safety.alerts}


@pytest.mark.parametrize("how", ["photo", "child", "pacemaker"])
def test_the_gate_drops_the_run_of_a_photo_or_a_child_as_before(monkeypatch, how):
    _shut_gate(monkeypatch)
    old = Finding(code="ventricular_tachycardia", group="rhythm", label_ru="", label_uz="", confidence=0.7, critical=True)
    monkeypatch.setattr(P, "detect_ventricular_runs", lambda *a, **k: [(2, 4, 150.0)])
    monkeypatch.setattr(P, "vt_run_finding", lambda runs: old)
    sig = generate_synthetic_ecg(heart_rate_bpm=80.0)
    if how == "photo":
        sig.provenance.digitized = True
    elif how == "child":
        sig.patient.age_years = 8.0
    else:
        sig.context.pacemaker = True
    assert "ventricular_tachycardia" not in P.run_pipeline(sig, mode="A").findings.codes()
    monkeypatch.undo()
    _shut_gate(monkeypatch)
    monkeypatch.setattr(P, "detect_ventricular_runs", lambda *a, **k: [(2, 4, 150.0)])
    assert "ventricular_tachycardia" in P.run_pipeline(generate_synthetic_ecg(heart_rate_bpm=80.0), mode="A").findings.codes()


# ---- what the run rule must not be fooled by (the review of D454) --------------------------------------------------

def _rows(beats, *, n=12):
    """``beats``: (second, axis, half-width s, height); triangles, the leads a little apart."""
    t = np.arange(5000) / FS
    x = np.random.default_rng(2).normal(0, 4.0, (n, 5000))
    for a, axis, w, h in beats:
        for q in range(n):
            x[q] += 1000 * h * axis[q] * np.clip(1 - np.abs(t - a - (q % 4 - 1.5) * (0.018 if w > 0.05 else 0.002)) / w, 0, None)
    return x


OWN = np.array([0.6, 1.0, 0.5, -0.8, 0.2, 0.7, -0.8, -1.0, 0.5, 1.2, 1.2, 1.0])


def test_the_t_wave_of_a_wide_beat_is_no_beat(monkeypatch):
    """Three wide beats at 61 a minute, each with a tall T 0.38 s behind: "3 in a row, 120 a minute"."""
    narrow = [(0.5 + 0.98 * k, OWN, 0.03, 1.0) for k in (0, 1, 2, 3, 7, 8, 9)]
    wide = [(0.5 + 0.98 * k, AXIS, 0.085, 1.6) for k in (4, 5, 6)]
    t_waves = [(a + 0.38, -AXIS, 0.085, 1.0) for a, *_ in wide]
    beats = [int(a * FS) for a, *_ in sorted(narrow + wide)]
    monkeypatch.setattr(W, "_T_WAVE_S", 0.0)
    assert wide_runs(_rows(narrow + wide + t_waves), beats, FS, 84.0), "the case does not test the rule"
    monkeypatch.undo()
    assert wide_runs(_rows(narrow + wide + t_waves), beats, FS, 84.0) == []


def test_the_count_and_the_rate_are_of_the_beats_alone():
    narrow = [(0.5 + 0.6 * k, OWN, 0.03, 1.0) for k in (0, 1, 2, 3, 4, 10, 11, 12, 13, 14)]
    wide = [(0.5 + 0.56 * k + 0.2, AXIS, 0.085, 1.0) for k in (5, 6, 7, 8, 9)]
    t_waves = [(a + 0.30, -AXIS, 0.12, 0.55) for a, *_ in wide]
    rp = [int(a * FS) for a, *_ in sorted(narrow + wide)]
    (_, n, rate), = wide_runs(_rows(narrow + wide + t_waves), rp, FS, 84.0)
    assert n == 5 and rate == pytest.approx(107, abs=2)


def test_two_other_beats_are_no_sample_of_a_wide_rhythm():
    """Atrial fibrillation with a bundle branch block and two ectopic beats: the whole rhythm was "9 in a row"."""
    conducted = [(0.5 + 0.5 * k, AXIS, 0.085, 1.0) for k in range(18) if k not in (6, 12)]
    other = [(0.5 + 0.5 * k, OWN, 0.045, 1.0) for k in (6, 12)]
    rp = [int(a * FS) for a, *_ in sorted(conducted + other)]
    assert wide_runs(_rows(conducted + other), rp, FS, 140.0) == []


@pytest.mark.parametrize("from_s", [0.0, 4.0, 6.0])
def test_shaking_makes_no_run(monkeypatch, from_s):
    """The whole strip, or a part of it: the quiet seconds before it do not vouch for the shaken ones (the second review of D454)."""
    from scipy.signal import butter, sosfiltfilt

    sos = butter(2, [3, 7], "band", fs=FS, output="sos")
    strips = []
    for seed in range(14):
        sig, rp = _record(rr=0.7)
        noise = sosfiltfilt(sos, np.random.default_rng(seed).normal(size=sig.signal.shape), axis=1)
        noise[:, :int(from_s * FS)] = 0.0
        strips.append((sig.signal + 420.0 * noise / noise[:, -500:].std(axis=1, keepdims=True), rp))
    assert not any(wide_runs(x, rp, FS, 84.0) for x, rp in strips)
    monkeypatch.setattr(W, "QUIET_MAX", 9.0)
    assert any(wide_runs(x, rp, FS, 84.0) for x, rp in strips), "the case does not test the limit"


@pytest.mark.parametrize(("leads", "seen"), [(slice(4, 12), True), (slice(5, 12), False)])
def test_most_of_the_leads_must_call_the_beat_strange(monkeypatch, leads, seen):
    sig, rp = _record({6, 7, 8, 9, 10}, rr=0.58, leads=leads)
    assert bool(wide_runs(sig.signal, rp, FS, 84.0)) is seen
    if not seen:
        monkeypatch.setattr(W, "VOTE_MIN", 0.3)
        assert wide_runs(sig.signal, rp, FS, 84.0), "the case does not test the vote"


def test_the_pipeline_gives_the_rule_the_record_as_it_came(monkeypatch):
    """The measuring band rounds wide and narrow beats alike."""
    got = []
    monkeypatch.setattr(P, "wide_runs", lambda x, *a: got.append(np.array(x)) or [])
    monkeypatch.setattr(P, "vf_window", lambda x, *a: got.append(np.array(x)))
    sig, _ = _record({6, 7}, rr=0.58)
    sig.signal = sig.signal + 500.0                             # an offset no band-pass leaves
    P.run_pipeline(sig, mode="A")
    assert len(got) == 2 and all(abs(np.median(x) - 500.0) < 60 for x in got)


# ---- the words beside the alert ------------------------------------------------------------------------------------

@pytest.mark.parametrize("code", ["ventricular_tachycardia", "ventricular_fibrillation"])
def test_symptoms_are_answered_by_the_rhythm(code):
    """A red alert of VT stood beside "palpitations, but no arrhythmia on the ECG"."""
    from cardiolens.clinical_context import advise

    texts = " ".join(a.ru for a in advise(["palpitations", "syncope"], None, {code, "long_qt", "sinus_rhythm"}, {code: "ЭТОТ РИТМ", "long_qt": "QT"}))
    assert "ЭТОТ РИТМ" in texts and "аритмии нет" not in texts


def test_the_run_is_not_called_an_artefact():
    from cardiolens.layer5_causal.engine import _standalone_codes

    assert {"ventricular_tachycardia", "ventricular_fibrillation", "wide_complex_tachycardia"} <= _standalone_codes()
