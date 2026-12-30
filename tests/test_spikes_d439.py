"""D439: pacing spikes without an answer of the heart are no beats."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

import cardiolens.pipeline as P
from cardiolens.contracts.signal import SignalRepresentation

M = sys.modules["cardiolens.layer3_measure.measure"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
QRS = np.array([700, 1100, 500, -900, 200, 800, -600, -900, 500, 900, 1100, 900.0])
WIDE = np.array([500, -900, -1200, 300, 800, -1000, -900, -1300, -1100, -700, -500, -300.0])
SPIKE = np.array([600, 1500, 900, -1000, 200, 1200, -500, -700, -600, 500, 700, 600.0])
P_WAVE = np.array([80, 130, 60, -100, 30, 90, 60, 50, 50, 60, 60, 60.0])


def _record(spikes=(), answered=(), narrow=(), p=(), fs=500, seconds=10.0, width=0.003, noise=4.0, t_wave=0.35, leads=None, digitized=False):
    """answered: a broad QRS 60 ms after these times and its T; narrow: beats of the heart's own."""
    t = np.arange(int(seconds * fs)) / fs
    v = np.random.default_rng(1).normal(0, noise, (12, len(t)))

    def g(at, s):
        return np.exp(-0.5 * ((t - at) / s) ** 2)
    for at in spikes:
        v += np.outer(SPIKE, (t >= at) & (t < at + max(width, 1 / fs)))
    for at in answered:
        v += np.outer(WIDE, g(at + 0.09, 0.03)) - np.outer(WIDE * t_wave, g(at + 0.36, 0.05))
    for at in narrow:
        v += np.outer(QRS, g(at, 0.012)) + np.outer(QRS * 0.25, g(at + 0.3, 0.045))
    for at in p:
        v += np.outer(P_WAVE, g(at, 0.025))
    keep = [LEADS.index(ln) for ln in leads or LEADS]
    sig = SignalRepresentation(signal=v[keep].astype(np.float32), sampling_rate_hz=float(fs), lead_names=[LEADS[i] for i in keep],
                               duration_s=seconds, source="wfdb")
    sig.patient.age_years, sig.provenance.digitized = 60, digitized
    return sig


def _said(sig):
    r = P.run_pipeline(sig, mode="A")
    return r, [a.code for a in r.safety.alerts]


def _stretches(sig):
    return M.unanswered_spikes(sig.signal, sig.sampling_rate_hz, sig.lead_names)


AT = [0.5 + 0.85 * k for k in range(11)]
BY_INTERVALS = {"sinus_rhythm", "sinus_bradycardia", "atrial_fibrillation", "possible_atrial_fibrillation", "irregular_rhythm", "rr_pause_af"}


@pytest.mark.parametrize("fs, width", [(250, 0.004), (500, 0.002), (500, 0.006), (1000, 0.008)])
def test_spikes_alone_are_a_standstill(fs, width):
    r, alerts = _said(_record(spikes=AT, fs=fs, width=width))
    assert {"pacing_without_answer", "rhythm_unread"} == set(alerts) and "пульс" in r.safety.alerts[0].label_ru
    assert r.measurements.heart_rate_bpm is None and r.measurements.unanswered_spikes_s >= 8
    assert not r.findings.codes() & BY_INTERVALS


def test_four_spikes_without_an_answer_among_answered_ones():
    """As a670s of the Challenge 2015: "sinus rhythm 70/min" over a pause of four seconds."""
    r, alerts = _said(_record(spikes=AT, answered=[*AT[:4], *AT[9:]]))
    assert {"pacing_without_answer", "ventricular_pause"} <= set(alerts)
    assert 3.5 <= r.measurements.unanswered_spikes_s <= 5 and r.measurements.max_rr_ms >= 4000
    assert not r.findings.codes() & BY_INTERVALS
    marks = np.array(r.measurements.r_peaks_samples) / 500
    assert not any(AT[4] - 0.05 < m < AT[8] + 0.05 for m in marks) and len(marks) >= 4          # the answered ones stay


@pytest.mark.parametrize("kw", [{"answered": AT}, {"answered": AT, "t_wave": 0.12}, {"answered": AT, "leads": ["II", "V1"]},
                                {"narrow": [a + 0.2 for a in AT]}])
def test_a_pacemaker_that_works_is_left_alone(kw, monkeypatch):
    on = _said(_record(spikes=AT, **kw))[0]
    monkeypatch.setattr(M, "UNANSWERED", False), monkeypatch.setattr(P, "UNANSWERED", False)
    off = _said(_record(spikes=AT, **kw))[0]
    assert on.measurements.unanswered_spikes_s is None and on.measurements.model_dump_json() == off.measurements.model_dump_json()
    assert [f.model_dump_json() for f in on.findings.findings] == [f.model_dump_json() for f in off.findings.findings]


@pytest.mark.parametrize("leads, asked", [(["II", "V1"], False), (LEADS[:6], False), ([*LEADS[:6], "V1", "V2"], False),
                                          ([*LEADS[:6], "V1", "V2", "V3"], True)])
def test_without_three_chest_leads_nothing_is_said(leads, asked):
    """a429l of the Challenge 2015: two leads, the small QRS lies in the spikes, and the arterial pressure beats on."""
    assert bool(_stretches(_record(spikes=AT, leads=leads))) == asked


def test_chest_leads_that_are_off_do_not_count():
    sig = _record(spikes=AT)
    sig.signal[8:] = 0
    assert not _stretches(sig)


def test_p_waves_between_the_spikes_are_no_answer():
    assert _stretches(_record(spikes=AT, p=np.arange(0.3, 10, 0.72)))


def test_beats_of_the_hearts_own_between_the_spikes_are_beats():
    assert not _stretches(_record(spikes=AT, narrow=np.arange(0.9, 10, 0.95)))
    assert not _stretches(_record(narrow=AT))


def test_a_narrow_qrs_is_no_spike():
    sig = _record(narrow=AT)
    sig.signal = np.stack([np.convolve(row, np.ones(3) / 3, mode="same") for row in sig.signal])
    assert len(M._spikes(sig.signal.astype(float), 500.0)[1]) == 0
    t = np.arange(5000) / 500
    child = np.outer(QRS, sum(np.exp(-0.5 * ((t - a) / 0.007) ** 2) for a in AT)) + np.random.default_rng(0).normal(0, 4, (12, 5000))
    assert len(M._spikes(child, 500.0)[1]) == 0                         # 16 ms at half its height


def test_hum_is_no_spike():
    t = np.arange(5000) / 500
    hum = np.outer(QRS / 2, np.sign(np.sin(2 * np.pi * 50 * t)) * (np.sin(2 * np.pi * 50 * t) ** 4))
    assert len(M._spikes(hum, 500.0)[1]) == 0


def test_a_spike_with_the_ringing_of_a_monitor_filter():
    """1 mV, 8 ms at half its height, waves of 0.35 mV for 60 ms on both sides: as a670s."""
    fs, sig = 250, _record(fs=250)
    shape = np.array([0, -.1, .15, -.2, .3, -.35, -.05, .75, 1, .3, -.35, -.3, .25, -.2, .15, -.1, 0]) * 1000
    for a in AT:
        i = int(a * fs)
        sig.signal[:, i - 8:i + 9] += shape.astype(np.float32)
    assert _stretches(sig) and "pacing_without_answer" in _said(sig)[1]


@pytest.mark.parametrize("seconds, count", [(2.9, 3), (10.0, 1)])
def test_too_short_or_a_single_spike(seconds, count):
    assert not _stretches(_record(spikes=AT[:count], seconds=seconds))


def test_two_seconds_without_an_answer_are_no_standstill():
    assert not _stretches(_record(spikes=AT, answered=[*AT[:4], *AT[6:]]))


def test_a_photo_is_not_asked(monkeypatch):
    monkeypatch.setattr(P, "unanswered_spikes", lambda *a: pytest.fail("asked on a photo"))
    assert _said(_record(spikes=AT, digitized=True))[0].measurements.unanswered_spikes_s is None


@pytest.mark.parametrize("wander", [600, 1500])
def test_a_wandering_baseline_is_no_beat(wander):
    sig, t = _record(spikes=AT), np.arange(5000) / 500
    sig.signal += np.outer(np.linspace(0.5, 1, 12), wander / 2 * np.sin(2 * np.pi * 0.3 * t)).astype(np.float32)
    assert _stretches(sig)


def test_no_holter_and_no_doubt_beside_a_pacemaker_without_an_answer():
    r, alerts = _said(_record(spikes=AT, answered=[*AT[:4], *AT[9:]]))
    words = " ".join(a.label_ru for a in r.safety.alerts)
    assert "ventricular_pause" in alerts and "Холтер" not in words and "short_qt" not in r.findings.codes()
    two = _said(_record(spikes=AT, answered=AT[:2]))[0]
    label = next(a.label_ru for a in two.safety.alerts if a.code == "pacing_without_answer")
    assert "низкого качества" not in label


def test_a_spike_at_the_edge_of_what_is_cut():
    """The ringing of a filter lasts 50 ms: a cut of 30 ms would leave it."""
    sig, t = _record(spikes=AT), np.arange(5000) / 500
    for a in AT:
        late = (t > a + 0.045) & (t < a + 0.057)
        sig.signal += np.outer(np.sign(SPIKE) * 1500, late * np.sin(np.pi * (t - a - 0.045) / 0.012)).astype(np.float32)
    assert _stretches(sig)


def test_the_measurements_can_be_read_back():
    m = _said(_record(spikes=AT))[0].measurements
    assert type(m).model_validate_json(m.model_dump_json()) == m


def test_a_qrs_as_narrow_as_a_spike_in_one_lead_only():
    """Georgia E08668, sinus rhythm: a needle in one lead, and a broad part in the others."""
    t = np.arange(5000) / 500
    v = np.random.default_rng(0).normal(0, 4, (12, 5000))
    for a in AT:
        v[8] += 1900 * np.exp(-0.5 * ((t - a) / 0.0025) ** 2)
        v[6] += -1300 * np.exp(-0.5 * ((t - a - 0.01) / 0.012) ** 2)
    assert len(M._spikes(v, 500.0)[1]) == 0
    v[6] = v[7]
    assert len(M._spikes(v, 500.0)[1]) == len(AT)


def test_a_small_answer_inside_the_cut_is_seen_by_its_t_wave():
    """The QRS begins in the spike and is cut out with it (JS23168): only the T wave tells that the heart answered."""
    sig = _record(spikes=AT, noise=3.0)
    t = np.arange(5000) / 500
    sig.signal *= 5
    small = _record(spikes=AT, noise=3.0).signal * 5
    for a in AT:
        sig.signal += (np.outer(QRS * 0.3, np.exp(-0.5 * ((t - a - 0.03) / 0.008) ** 2)) + np.outer(np.sign(QRS) * 140, np.exp(-0.5 * ((t - a - 0.32) / 0.045) ** 2))).astype(np.float32)
    assert not _stretches(sig)
    assert M.unanswered_spikes(small, 500.0, LEADS)


def test_blunt_beats_of_the_ventricles_own_are_beats():
    sig, t = _record(spikes=AT), np.arange(5000) / 500
    for a in np.arange(0.9, 9.8, 1.7):
        sig.signal += np.outer(WIDE * 0.6, np.exp(-0.5 * ((t - a) / 0.15) ** 2)).astype(np.float32)
    assert not _stretches(sig)


def test_large_p_waves_that_meet_every_second_spike():
    assert _stretches(_record(spikes=AT, p=[*[a + 0.33 for a in AT[::2]], *[a + 0.33 for a in AT[::2]]]))


def test_a_silence_with_one_spike_is_left_to_the_rule_of_silence():
    assert not _stretches(_record(spikes=[*AT[:3], 5.5], answered=AT[:3], narrow=[8.9]))


def test_fast_spikes_are_no_wide_tachycardia():
    r, alerts = _said(_record(spikes=np.arange(0.4, 9.8, 0.5)))
    assert "pacing_without_answer" in alerts and "wide_complex_tachycardia" not in alerts and r.measurements.heart_rate_bpm is None


# --- the size of each value


def _unit(i, uv, n=5000):
    v = np.zeros((12, n))
    v[1, i:i + 2] = uv
    v[1, i + 1500:i + 1502] = uv
    return v


@pytest.mark.parametrize("uv, found", [(165, 2), (135, 0)])
def test_the_least_spike(uv, found):
    assert len(M._spikes(_unit(1000, uv), 500.0)[1]) == found


@pytest.mark.parametrize("samples, found", [(5, 2), (8, 0)])
def test_the_widest_spike(samples, found):
    """10 ms and 16 ms at 500 Hz; the running median would take both away."""
    v = np.zeros((12, 5000))
    for i in (1000, 2500):
        v[1, i:i + samples] = 1000
    assert len(M._spikes(v, 500.0)[1]) == found


@pytest.mark.parametrize("beside, found", [(500, 2), (700, 0)])
def test_what_stands_beside_a_spike(beside, found):
    v = _unit(1000, 1000.0)
    for i in (1000, 2500):
        v[1, i + 14:i + 16] = beside
    assert len(M._spikes(v, 500.0)[1]) == found


@pytest.mark.parametrize("uv, answered", [(105, True), (75, False)])
@pytest.mark.parametrize("rows, waves", [(12, 2), (2, 1)])
def test_the_least_answer(uv, answered, rows, waves):
    y, spikes, t = np.zeros((rows, 5000)), np.array([500, 1000, 1500, 2000]), np.arange(5000)
    for i in spikes:
        y[:waves] += uv * np.exp(-0.5 * ((t - i - 165) / 22) ** 2)
    scale = uv / np.ptp(y[0, 500 + 90:500 + 240] - np.polyval(np.polyfit(np.arange(150), y[0, 590:740], 1), np.arange(150)))
    assert M._answered(y * scale, spikes, 500.0).all() == answered and M._answered(y * scale, spikes, 500.0).any() == answered


def test_an_answer_in_one_lead_of_twelve_is_none():
    y, spikes, t = np.zeros((12, 5000)), np.array([500, 1000, 1500, 2000]), np.arange(5000)
    for i in spikes:
        y[3] += 400 * np.exp(-0.5 * ((t - i - 165) / 22) ** 2)
    assert not M._answered(y, spikes, 500.0).any()


def test_the_first_and_the_last_spike_without_an_answer():
    y, spikes, t = np.zeros((2, 6000)), np.arange(300, 5000, 425), np.arange(6000)
    for i in [*spikes[:4], *spikes[8:]]:
        y += 500 * np.exp(-0.5 * ((t - i - 165) / 22) ** 2)
    assert M._answered(y, spikes, 500.0).tolist() == [True] * 4 + [False] * 4 + [True] * (len(spikes) - 8)


# --- the tools of the acceptance


def _load(name):
    spec = importlib.util.spec_from_file_location(f"spike_{name}", Path(__file__).parents[1] / "tools" / "spike_check" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_erasing_keeps_the_spikes_and_takes_the_answers():
    c, sig = _load("check"), _record(spikes=AT, answered=AT)
    x = sig.signal.astype(float)
    spikes = M._spikes(x, 500.0)[1]
    y = c.unanswered(x, spikes, 500.0, np.random.default_rng(0))
    assert len(spikes) == len(AT) and len(M._spikes(y, 500.0)[1]) == len(AT)
    assert not M.unanswered_spikes(x, 500.0, LEADS) and M.unanswered_spikes(y, 500.0, LEADS)


def test_the_score():
    s = _load("score")
    rest = [{"db": "x", "name": str(i), "spoke": False, "dx": []} for i in range(15000)]
    hit = {"db": "x", "spoke": True, "old": {"al": []}, "new": {"al": ["pacing_without_answer"]}}
    three = [{**hit, "name": n, "dx": d} for n, d in (("a", []), ("b", []), ("c", ["PACE"]))]
    said = {f"x {n}": ["false"] for n in "abc"}
    assert s.score_real([*rest, *three], said)["accepted"]
    assert not s.score_real([*rest, *three, {**hit, "name": "d", "dx": []}], {**said, "x d": ["false"]})["accepted"]
    assert not s.score_real([*rest, {**three[2], "name": "a"}, three[2]], {"x a": ["false"], "x c": ["false"]})["accepted"]

    def rec(red, hr=None, codes=()):
        a = {"al": ["pacing_without_answer"] if red else [], "hr": hr, "codes": list(codes)}
        return {"db": "x", "name": "e", "old": a, "new": a}
    assert s.score_erased([rec(True)] * 9 + [rec(False)])["accepted"] and not s.score_erased([rec(True)] * 8 + [rec(False)] * 2)["accepted"]
    assert not s.score_erased([rec(True)] * 8 + [rec(True, 60.0)] * 2)["accepted"]
    assert not s.score_erased([rec(True)] * 8 + [rec(True, None, ["paced_rhythm"])] * 2)["accepted"] and not s.score_erased([])["accepted"]
    mon = [{"db": "c", "name": n, "windows": [{"at": 5, "spoke": True, "new": {"al": ["x"]}}]} for n in "abcde"]
    good = {f"c {n}@5": ["true"] for n in "abcde"}
    assert s.score_monitor(mon, good)["accepted"] and s.score_monitor(mon, {**good, "c a@5": ["false"]})["accepted"]
    assert not s.score_monitor(mon, {**good, "c a@5": ["false"], "c b@5": ["false"]})["accepted"]
    with pytest.raises(ValueError):
        s.score_monitor(mon, {})
    assert not s.score_monitor([*mon, {"db": "c", "name": "z", "error": "boom"}], good)["accepted"]
    assert s.score_monitor([{"db": "c", "name": "a", "windows": []}], {})["result"].startswith("not tested")
    one = {"at": 290, "spoke": True, "old": {"al": []}, "new": {"al": ["pacing_without_answer"]}}
    assert s.score_known([{"db": "ch15", "name": "a670s", "windows": [one]}])["accepted"]
    assert not s.score_known([{"db": "ch15", "name": "a670s", "windows": []}])["accepted"]
    assert not s.score_known([{"db": "ch15", "name": "a670s", "windows": [{**one, "new": {"al": ["rhythm_unread"]}}]}])["accepted"]


def test_a_failure_of_the_pipeline_is_told(monkeypatch):
    """It was swallowed as "no signal in this window", and the record counted as silent."""
    c = _load("check")
    monkeypatch.setattr(c.N, "strip", lambda q, at=290.0: _record(spikes=AT))
    monkeypatch.setattr(c.P, "run_pipeline", lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")))
    import wfdb
    monkeypatch.setattr(wfdb, "rdheader", lambda p: type("H", (), {"sig_len": 5000, "fs": 250})())
    with pytest.raises(ValueError):
        c.monitor(0, {"path": "x"})
