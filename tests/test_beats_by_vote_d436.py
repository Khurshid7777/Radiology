"""D436: beats the rhythm lead does not show are taken from the other leads, all of them or none."""
from __future__ import annotations

import sys

import neurokit2 as nk
import numpy as np
import pytest

import cardiolens.pipeline as P
from cardiolens.contracts.signal import SignalRepresentation

M = sys.modules["cardiolens.layer3_measure.measure"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
NARROW = np.array([700, 1100, 500, -900, 200, 800, -600, -900, 500, 900, 1100, 900.0])
WIDE = np.array([500, -900, -1200, 300, 800, -1000, -900, -1300, -1100, -700, -500, -300.0])


def _draw(beats, fs=500, seconds=10.0, extra=()):
    """beats: (time, 'n' or 'w'); a T wave follows each. extra: (time, height, width) of other waves in every lead."""
    t = np.arange(int(seconds * fs)) / fs
    v = np.random.default_rng(3).normal(0, 5, (12, len(t)))

    def g(at, s):
        return np.exp(-0.5 * ((t - at) / s) ** 2)
    for at, kind in beats:
        a, s = (NARROW, 0.012) if kind == "n" else (WIDE, 0.03)
        v += np.outer(a, g(at, s) - 0.15 * g(at + 0.035, s)) + np.outer(a * (0.25 if kind == "n" else -0.35), g(at + 0.3, 0.045))
    for at, height, s in extra:
        v += np.outer(np.sign(NARROW) * height, g(at, s))
    return v


def _record(v, fs=500.0, digitized=False):
    sig = SignalRepresentation(signal=v, sampling_rate_hz=fs, lead_names=list(LEADS), duration_s=v.shape[1] / fs, source="wfdb")
    sig.patient.age_years, sig.provenance.digitized = 60, digitized
    return sig


def _at(beats, fs=500):
    return np.array([round(t * fs) for t, _ in beats], dtype=int)


def _near(out, beats, fs=500):
    want = _at(beats, fs)
    return len(out) == len(want) and np.abs(np.sort(out) - want).max() <= 0.06 * fs


MIXED = [(0.5 + k, "w" if k in (3, 4, 7) else "n") for k in range(10)]


@pytest.mark.parametrize("fs", [250, 500, 1000])
def test_the_wide_beats_between_the_narrow_ones_are_found(fs):
    """Paced or ectopic beats that point down in II were a pause of three seconds."""
    v = _draw(MIXED, fs)
    out, n = M._beats_by_vote(v, _at([b for b in MIXED if b[1] == "n"], fs), float(fs), nk)
    assert n == 3 and _near(out, MIXED, fs)


def test_a_full_list_is_left_alone_without_asking_the_leads(monkeypatch):
    monkeypatch.setattr(nk, "ecg_peaks", lambda *a, **k: pytest.fail("asked for nothing"))
    rp = _at(MIXED)
    assert M._beats_by_vote(_draw(MIXED), rp, 500.0, nk) == (rp, 0) or M._beats_by_vote(_draw(MIXED), rp, 500.0, nk)[1] == 0


def test_a_true_pause_stays_a_pause():
    beats = [(t, "n") for t in (0.5, 1.4, 2.3, 3.2, 6.6, 7.5, 8.4, 9.3)]
    assert M._beats_by_vote(_draw(beats), _at(beats), 500.0, nk)[1] == 0


def test_the_p_waves_of_a_block_are_not_beats():
    beats = [(0.7 + 2.4 * k, "n") for k in range(4)]
    p = [(0.5 + 0.8 * k, 130.0, 0.025) for k in range(12)]
    assert M._beats_by_vote(_draw(beats, extra=p), _at(beats), 500.0, nk)[1] == 0


def test_spikes_that_make_an_even_rhythm_uneven_are_not_beats():
    beats = [(0.6 + k, "n") for k in range(9)]
    spikes = [(0.6 + k + 0.4, 900.0, 0.004) for k in range(9)]
    assert M._beats_by_vote(_draw(beats, extra=spikes), _at(beats), 500.0, nk)[1] == 0


def test_a_part_of_a_tachycardia_is_not_told_as_a_calm_rate(monkeypatch):
    """A ventricular tachycardia of 200/min became 80/min without an alert: most leads showed only some of its beats."""
    beats = [(0.3 + 0.3 * k, "w") for k in range(32)]
    v, every = _draw(beats), _at(beats)
    monkeypatch.setattr(nk, "ecg_peaks", lambda x, sampling_rate: (None, {"ECG_R_Peaks": every[[6, 15, 24]]}))
    some = every[[0, 3, 9, 12, 18, 21, 27, 30]]                          # with those three: an even 67/min
    out, n = M._beats_by_vote(v, some, 500.0, nk)
    assert n == 0 and len(out) == 8
    monkeypatch.setattr(M, "VOTE_LEFT", 9.0)
    assert M._beats_by_vote(v, some, 500.0, nk)[1] == 3                   # it is this rule that refuses


@pytest.mark.parametrize("v", [np.zeros((12, 5000)), np.random.default_rng(1).normal(0, 200, (12, 5000)), np.zeros((12, 500))])
def test_nothing_comes_from_nothing(v):
    for rp in (np.array([], dtype=int), np.array([900, 2400])):
        assert M._beats_by_vote(v, rp, 500.0, nk)[1] == 0


def _lead_ii_sees(monkeypatch, beats, v):
    """The detector on the rhythm lead finds only these; on the other leads, and on II inverted, it works as it does."""
    real = nk.ecg_peaks
    ii = v[1]

    def peaks(x, sampling_rate):
        x = np.asarray(x, float)
        if len(x) == len(ii) and np.corrcoef(x, ii)[0, 1] > 0.9:
            return None, {"ECG_R_Peaks": _at(beats)}
        return real(x, sampling_rate=sampling_rate)
    monkeypatch.setattr(nk, "ecg_peaks", peaks)
    monkeypatch.setattr(M, "_recover_missed_qrs", lambda s, r, f, n=None: (r, 0))


def test_the_false_pause_goes_and_a_photo_is_not_touched(monkeypatch):
    v = _draw(MIXED)
    _lead_ii_sees(monkeypatch, [b for b in MIXED if b[1] == "n"], v)
    on = P.run_pipeline(_record(v), mode="A")
    assert on.measurements.heart_rate_bpm == pytest.approx(60, abs=1) and not on.measurements.beats_by_repeat
    assert any("(D436)" in x for x in on.measurements.notes) and len(on.measurements.r_peaks_recovered) == 3
    assert "ventricular_pause" not in {a.code for a in on.safety.alerts}
    photo = P.run_pipeline(_record(v, digitized=True), mode="A")
    assert not any("(D436)" in x for x in photo.measurements.notes)
    monkeypatch.setattr(M, "VOTE_LEADS", False)
    off = P.run_pipeline(_record(v), mode="A")
    assert off.measurements.heart_rate_bpm < 55 and off.measurements.r_peaks_recovered in (None, [])


def test_with_hardly_a_beat_found_only_the_rate_is_stated(monkeypatch):
    beats = [(0.5 + k + (0.12 if k % 2 else 0), "w") for k in range(10)]
    v = _draw(beats)
    _lead_ii_sees(monkeypatch, beats[4:6], v)
    monkeypatch.setattr(M, "REPEAT_SEARCH", False)
    r = P.run_pipeline(_record(v), mode="A")
    assert r.measurements.beats_by_repeat and r.measurements.heart_rate_bpm == pytest.approx(60, abs=2)
    assert "limited_reading" in r.findings.codes() and r.measurements.intervals.qrs_ms is None


def _score():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("vote_score", Path(__file__).resolve().parents[1] / "tools/vote_check/score.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _row(name, old=60.0, new=None, n=10, more=0, al=(), al2=None, **kw):
    a = {"hr": old, "n": n, "codes": [], "al": list(al), "rp": []}
    b = {**a, "hr": old if new is None else new, "n": n + more, "al": list(al if al2 is None else al2)}
    return {"db": "x", "name": name, "dx": [], "sinus": False, "ge": None, "acted": more > 0, "old": a, "new": b, "same": more == 0, **kw}


def test_the_score_asks_what_was_agreed_and_fails_on_each_condition():
    s = _score()
    rows = [_row(f"r{k}") for k in range(6000)] + [_row("a", 40, 60, 5, 4, ["ventricular_pause"], []), _row("b", 60, 64, 10, 1),
                                                   _row("c", 70, 90, 10, 3, [], ["ventricular_tachycardia"])]
    assert s.questions(rows) == {"x a": ["rate", "lost"], "x c": ["rate", "alarm"]}
    fine = {"x a": ["ok", "false"], "x c": ["ok", "due"]}
    assert s.score(rows, fine)["accepted"]
    for bad in ({"x a": ["spoilt", "false"]}, {"x a": ["wrong", "false"]}, {"x a": ["ok", "true"]}):
        assert not s.score(rows, {**fine, **bad})["accepted"]
    with pytest.raises(ValueError):
        s.score(rows, {"x a": ["ok", "false"]})
    assert not s.score([*rows, _row("p", 60, 90, 10, 1, ge=61.0, dx=[])], {**fine, "x p": ["ok"]})["accepted"]
    assert s.score([*rows, _row("p", 60, 62, 10, 1, ge=120.0, dx=["PACE"])], fine)["accepted"]
    assert not s.score([*rows, _row("q", same=False)], fine)["accepted"]
    assert not s.score([*rows, _row("t", 60, 70, 10, 2, sinus=True)], {**fine, "x t": ["ok"]})["accepted"]
    many = [_row(f"m{k}", 40, 60, 5, 4) for k in range(200)]
    assert sum("rate" in q for q in s.questions([*rows, *many]).values()) in range(80, 83)
