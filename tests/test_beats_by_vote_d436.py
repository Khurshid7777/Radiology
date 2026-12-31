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


def _draw(beats, fs=500, seconds=10.0, extra=(), noise=5.0):
    """beats: (time, 'n' or 'w'); a T wave follows each. extra: (time, height, width) of other waves in every lead."""
    t = np.arange(int(seconds * fs)) / fs
    v = np.random.default_rng(3).normal(0, noise, (12, len(t)))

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
    for rp in (np.array([], dtype=int), np.array([900, 2400]), np.array([-3, 240, 5200])):    # and beyond the strip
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


@pytest.mark.parametrize("kept", [[1, 9], [1, 2], [2], [1, 2, 9]])
@pytest.mark.parametrize("spikes", [False, True])
def test_the_p_waves_of_a_standstill_are_not_read_as_a_calm_rate(kept, spikes):
    """Two beats 8 s apart, only P waves between: 7.7/min with two alerts became 76/min with none. A sharp QRS may be listed as
    a pacing spike as well: cut out with the spikes, it was no measure of a beat any more."""
    p = [(0.4 + 0.8 * k, 170.0, 0.022) for k in range(12)]
    beats = [(0.4 + 0.8 * k + 0.16, "n") for k in kept]
    v = _draw(beats, extra=p, noise=0.5)                                # the band-pass leaves little noise
    assert M._beats_by_vote(v, _at(beats), 500.0, nk, [t for t, _ in beats] if spikes else None)[1] == 0


def _paced(lost, spike=120.0):
    """A paced rhythm: a spike every second, a wide beat 60 ms after it but for those lost. The band-pass leaves a spike 0.05 to
    0.14 of the height of a QRS."""
    beats = [(0.56 + k, "w") for k in range(10) if k not in lost]
    return beats, _draw(beats, extra=[(0.5 + k, spike, 0.006) for k in range(10)]), [0.5 + k for k in range(10)]


@pytest.mark.parametrize("spike", [120.0, 900.0])
def test_spikes_without_capture_do_not_fill_a_true_pause(spike):
    beats, v, spikes = _paced({4, 5, 6}, spike)
    assert M._beats_by_vote(v, _at(beats), 500.0, nk, spikes)[1] == 0


@pytest.mark.parametrize("height", [150.0, 200.0, 250.0])
def test_nor_do_spikes_that_were_not_recognised(height):
    beats, v, _ = _paced({4, 5, 6}, height)
    assert M._beats_by_vote(v, _at(beats), 500.0, nk)[1] == 0


def test_paced_beats_are_still_found_with_their_spikes():
    beats, v, spikes = _paced(set())
    out, n = M._beats_by_vote(v, _at([b for k, b in enumerate(beats) if k not in (4, 5, 6)]), 500.0, nk, spikes)
    assert n == 3 and _near(out, beats)


def test_when_the_beats_found_are_but_specks_nothing_is_done():
    """Three spikes in a pause were the only beats found: they do not measure the seven true ones."""
    beats, specks = [(0.6 + k, "w") for k in range(7)], [(7.6 + k, 250.0, 0.004) for k in range(3)]
    assert M._beats_by_vote(_draw(beats, extra=specks), np.array([3800, 4300, 4800]), 500.0, nk)[1] == 0


def test_a_rhythm_slow_indeed_keeps_what_was_said_of_it():
    beats = [(0.6 + 2.7 * k, "n") for k in range(4)]
    v = _draw(beats)
    assert M._beats_by_vote(v, _at(beats)[:3], 500.0, nk)[1] == 0


@pytest.mark.parametrize("phase,seen", [(0.0, [2, 16]), (0.0, [7]), (0.3, [2, 11]), (0.3, [6])])
def test_a_torsade_is_not_told_as_a_calm_rate(phase, seen):
    """Its waves are not steep beside the sinus QRS: 35/min with two alerts became 72/min with none."""
    beats = [(0.4 + 0.8 * k, "n") for k in range(4)]
    v, t, at = _draw(beats, noise=0.5), np.arange(5000) / 500, np.arange(3.9, 9.8, 0.33)
    for k, a in enumerate(at):
        v += np.outer(WIDE * 0.8 * np.sin(2 * np.pi * k / 9 + phase),
                      np.exp(-0.5 * ((t - a) / 0.04) ** 2) - 0.6 * np.exp(-0.5 * ((t - a - 0.09) / 0.052) ** 2))
    rp = np.sort(np.r_[_at(beats), [round(at[k] * 500) for k in seen]])
    assert M._beats_by_vote(v, rp, 500.0, nk)[1] == 0


def test_a_short_run_is_not_hidden_in_a_calm_mean_rate():
    beats = [(0.4 + 0.8 * k, "n") for k in range(5)] + [(4.1 + 0.4 * k, "w") for k in range(5)] + [(6.7 + 0.8 * k, "n") for k in range(4)]
    v = _draw(beats)
    assert M._beats_by_vote(v, _at([b for b in beats if b[1] == "n"]), 500.0, nk)[1] == 0


@pytest.mark.parametrize("quiet", ["start", "end"])
def test_a_silence_at_the_edge_keeps_its_alert(quiet):
    """Five seconds without a QRS, then five beats: 59/min without an alert. No RR shows such a pause."""
    first = 5.2 if quiet == "start" else 0.6
    beats = [(first + k, "w") for k in range(5)]
    v = _draw(beats)
    assert M._beats_by_vote(v, _at(beats)[[0, 4]], 500.0, nk)[1] == 0
    whole = [(0.6 + k, "w") for k in range(10)]
    assert M._beats_by_vote(_draw(whole), _at(whole)[[0, 4]], 500.0, nk)[1] == 8


def test_a_silence_of_three_seconds_is_enough_in_a_slow_rhythm():
    beats = [(3.2 + 1.65 * k, "w") for k in range(5)]                    # 36/min: two cycles are 3.3 s
    assert M._beats_by_vote(_draw(beats), _at(beats)[[0, 3]], 500.0, nk)[1] == 0


@pytest.mark.parametrize("why", ["a page", "read by the repeat already"])
def test_it_is_not_asked(monkeypatch, why):
    sig = _record(_draw(MIXED))
    if why == "a page":
        sig.provenance.lead_windows = {name: (0.0, 10.0) for name in LEADS}
    else:
        monkeypatch.setattr(M, "_beats_by_repeat", lambda s, r, f: (_at(MIXED), 5))
    monkeypatch.setattr(M, "_beats_by_vote", lambda *a, **k: pytest.fail("asked"))
    M.measure(sig)


def test_a_record_named_twice_in_the_verdicts_stops_the_score(tmp_path):
    import json
    import subprocess
    from pathlib import Path
    row = _row("a", 40, 60, 5, 4)
    (tmp_path / "list.json").write_text(json.dumps([{"db": "x", "name": "a"}]))
    (tmp_path / "rows").write_text(json.dumps(row))
    tool = Path(__file__).resolve().parents[1] / "tools/vote_check/score.py"
    for text, code in (("x a ok\n", 0), ("x a spoilt\nx a ok\n", 1)):
        (tmp_path / "said").write_text(text)
        done = subprocess.run([sys.executable, str(tool), "score", *(str(tmp_path / n) for n in ("list.json", "said", "rows"))],
                              capture_output=True, text=True, check=False)
        assert done.returncode == code


def test_beats_listed_as_spikes_are_missed_all_the_same(monkeypatch):
    """Two of three beats of a tachycardia stood in the list of spikes, were cut out, and what was left was an even 67/min."""
    beats = [(0.3 + 0.3 * k, "n") for k in range(32)]
    v, every = _draw(beats, noise=0.5), _at(beats)
    listed = [t for k, (t, _) in enumerate(beats) if k % 3]
    monkeypatch.setattr(nk, "ecg_peaks", lambda x, sampling_rate: (None, {"ECG_R_Peaks": every[::3]}))
    some = every[[0, 3, 9, 12, 18, 21, 27, 30]]
    assert M._beats_by_vote(v, some, 500.0, nk, listed)[1] == 0


def test_with_no_beat_found_there_is_nothing_to_compare_with():
    p = [(0.4 + 0.8 * k, 170.0, 0.022) for k in range(12)]               # P waves of a standstill, no QRS at all
    assert M._beats_by_vote(_draw([], extra=p, noise=0.5), np.array([], dtype=int), 500.0, nk)[1] == 0


def drawn(seed):
    """A random rhythm of known beats, a part of them found: (signal, beats found, spikes listed, true beats)."""
    r, fs = np.random.default_rng(seed), 500
    rate, t = r.uniform(40, 190), np.arange(5000) / fs
    at = np.arange(r.uniform(0.15, 0.5), 9.85, 60 / rate)
    at = at + r.choice([0, 0.03, 0.12]) * r.normal(0, 1, len(at)) * 60 / rate
    at = np.sort(at[(at > 0.12) & (at < 9.88)])
    kind = np.where(r.random(len(at)) < r.choice([0, 0.4, 1]), "w", "n")
    keep = np.ones(len(at), bool)                                        # a pause: these did not come
    if r.random() < 0.5:
        a = int(r.integers(0, len(at)))
        keep[a:a + int(r.integers(2, max(3, len(at))))] = False
    v = np.random.default_rng(seed + 1).normal(0, r.choice([0.5, 4]), (12, 5000))
    axis = {k: a * r.uniform(0.5, 1.5, 12) * (r.random(12) > 0.15) for k, a in (("n", NARROW), ("w", WIDE))}
    height, late, broad = r.choice([0.05, 0.2, 0.45]), r.uniform(0.24, 0.42), r.uniform(0.03, 0.06)
    for a, k in zip(at[keep], kind[keep], strict=True):
        w = 0.012 if k == "n" else 0.03
        v += np.outer(axis[k], np.exp(-0.5 * ((t - a) / w) ** 2) - height * np.exp(-0.5 * ((t - a - late) / broad) ** 2))
    paced = r.random() < 0.4
    lead = np.sign(axis["n"]) * (r.uniform(50, 250) if paced or r.random() < 0.7 else 0)
    for a in at:                                                         # a spike or a P wave before each, come or not
        v += np.outer(lead, np.exp(-0.5 * ((t - a + (0.06 if paced else 0.16)) / (0.006 if paced else 0.022)) ** 2))
    true = np.round(at[keep] * fs).astype(int)
    found = np.sort(r.choice(true, min(len(true), int(r.integers(0, max(1, len(true)) + 1))), replace=False))
    listed = list(at - 0.06) if paced else []
    listed += [a for a in at[keep] if r.random() < r.choice([0, 0, 0.5])]
    return v, found, sorted(listed), true


def outcome(seed, ask=None):
    """What became of it. "danger": a pause of two seconds is covered, or more than 110/min told as 100 and less."""
    v, found, listed, true = drawn(seed)
    out, n = (ask or M._beats_by_vote)(v, found, 500.0, nk, listed)
    if not n:
        return "left alone"
    silence = [np.diff(np.r_[0, np.sort(b), 5000]).max() / 500 for b in (true, out)]
    rate = [30000 / np.mean(np.diff(np.sort(b))) for b in (true, out)]
    if (silence[0] >= 2 and silence[1] < silence[0] - 0.7) or (rate[0] > 110 and rate[1] <= 100):
        return "danger"
    if any(np.abs(true - b).min() > 40 for b in out):
        return "false beats"
    return "all found" if len(out) == len(true) else "incomplete"


@pytest.mark.parametrize("seed,what", [
    (102762, "left alone"), (100180, "left alone"),                      # none found: nothing to compare with
    (103963, "left alone"), (104710, "left alone"),                      # the steepness of the beats found, of the whole signal
    (103943, "left alone"),                                              # their height, of the whole signal
    (100495, "left alone"), (102319, "left alone"),                      # what is left on the signal without its spikes
    (100022, "left alone"), (103854, "left alone"),                      # ... and near a beat
    (100014, "all found"), (100385, "all found"),                        # a T is not left over
    (100108, "left alone"), (100234, "left alone"),                      # the rhythm must be more even
    (100562, "all found"), (104450, "all found"),                        # a T is not added
    (100019, "all found"), (100116, "all found"),                        # one lead or two are not enough
    (100259, "left alone"), (100763, "left alone")])                     # hardly any found, and what is shown is no rhythm
def test_a_rhythm_on_which_one_rule_decides(seed, what):
    """Found among 5,444 drawings: without the rule named a pause is covered, a wave added or a true beat refused."""
    assert outcome(seed) == what


def test_no_pause_is_covered_and_no_fast_rhythm_told_as_a_calm_one():
    got = [outcome(seed) for seed in range(300)]
    assert "danger" not in got and got.count("all found") >= 30 and got.count("false beats") <= 9


def test_the_spikes_are_handed_over(monkeypatch):
    got = {}

    def ask(signal, rpeaks, fs, nk, spikes_s=None):
        got["spikes"] = spikes_s
        return rpeaks, 0
    monkeypatch.setattr(M, "_beats_by_vote", ask)
    M.measure(_record(_draw(MIXED)), pacing_spikes_s=[1.25, 2.5])
    assert got["spikes"] == [1.25, 2.5]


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
    assert s.questions(rows) == {"x a": ["rate", "lost:ventricular_pause"], "x b": ["rate"], "x c": ["rate", "alarm:ventricular_tachycardia"]}
    fine = {"x a": ["ok", "false"], "x b": ["ok"], "x c": ["ok", "due"]}
    assert s.score(rows, fine)["accepted"]
    for bad in ({"x a": ["spoilt", "false"]}, {"x a": ["wrong", "false"]}, {"x a": ["ok", "true"]}):
        assert not s.score(rows, {**fine, **bad})["accepted"]
    with pytest.raises(ValueError):
        s.score(rows, {"x a": ["ok", "false"]})
    assert not s.score([*rows, _row("p", 60, 90, 10, 1, ge=61.0, dx=[])], {**fine, "x p": ["ok"]})["accepted"]
    paced = [*rows, _row("p", 60, 50, 10, 1, ge=120.0, dx=["PACE"])]     # GE counted the spikes - or we lost every second beat
    assert s.questions(paced)["x p"] == ["rate", "ge"]
    assert s.score(paced, {**fine, "x p": ["ok", "spikes"]})["accepted"]
    assert not s.score(paced, {**fine, "x p": ["ok", "beats"]})["accepted"]
    two = [*rows, _row("d", 20, 60, 3, 6, ["severe_bradycardia", "ventricular_pause"], [])]      # a word for each alert
    assert len(s.questions(two)["x d"]) == 3 and not s.score(two, {**fine, "x d": ["ok", "false", "true"]})["accepted"]
    assert s.score(two, {**fine, "x d": ["ok", "false", "false"]})["last alert gone"] == ["x a", "x d"]
    assert not s.score([*rows, _row("q", same=False)], fine)["accepted"]
    assert not s.score([*rows, _row("t", 60, 70, 10, 2, sinus=True)], {**fine, "x t": ["ok"]})["accepted"]
    many = [_row(f"m{k}", 40, 60, 5, 4) for k in range(200)]
    assert sum("rate" in q for q in s.questions([*rows, *many]).values()) == 203                 # every one, no sample
    said = {**fine, **{f"x m{k}": ["ok"] for k in range(200)}}
    assert s.score([*rows, *many], said)["accepted"] and s.score([*rows, *many], {**said, "x m1": ["wrong"]})["accepted"]
    assert not s.score([*rows, *many], {**said, "x m1": ["spoilt"]})["accepted"]               # one in two hundred, but was right
    none = _row("u", 60, 60, 10, 1, ge=120.0, dx=["PACE"])
    none["new"]["hr"] = None                                              # a rate that went is no matter of the spikes
    assert s.questions([*rows, none])["x u"] == ["rate"] and not s.score([*rows, none], {**fine, "x u": ["ok"]})["accepted"]
    new = [_row(f"n{k}", 60, 62, 10, 1, [], ["ventricular_pause"]) for k in range(2)]
    assert not s.score([*rows, *new], {**fine, "x n0": ["ok", "undue"], "x n1": ["ok", "undue"]})["accepted"]       # 2 of 6005
    assert s.score([*rows, new[0]], {**fine, "x n0": ["ok", "undue"]})["accepted"]
    calm = _row("s", 60, 62, 10, 1, [], ["ventricular_pause"], sinus=True)
    assert not s.score([*rows, calm], {**fine, "x s": ["ok", "due"]})["accepted"]                # labelled sinus only
    broken = [{"db": "x", "name": f"e{k}", "error": "ValueError: x", "only with the change": False} for k in range(40)]
    assert s.score([*rows, *broken[:20]], fine)["accepted"] and not s.score([*rows, *broken], fine)["accepted"]
    assert not s.score([*rows, {**broken[0], "only with the change": True}], fine)["accepted"]
