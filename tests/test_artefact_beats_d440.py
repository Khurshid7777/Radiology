"""D440: beats are settled by all leads when an artefact spoils the one the detector reads; broad beats, pacemakers and standstills stay."""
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
QRS = np.array([700, 1100, 400, -900, 150, 750, -600, -900, 500, 900, 1100, 900.0])
WIDE = np.array([600, -900, -1500, 150, 1050, -1200, -700, -1100, -900, 700, 500, 400.0])
P_WAVE = np.array([80, 130, 50, -105, 15, 90, 60, 50, 50, 60, 60, 60.0])
BEATS = [0.6 + 0.8 * k for k in range(12)]
AF_NAMES = {"atrial_fibrillation", "possible_atrial_fibrillation"}


def _load(name):
    spec = importlib.util.spec_from_file_location(f"artefact_{name}", Path(__file__).parents[1] / "tools" / "artefact_check" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _signal(beats=BEATS, wide=(), noise=6.0):
    t, v = np.arange(5000) / 500, np.random.default_rng(1).normal(0, noise, (12, 5000))

    def wave(at, s):
        return np.exp(-0.5 * ((t - at) / s) ** 2)
    for at in beats:
        v += np.outer(QRS, wave(at, 0.012)) + np.outer(QRS * 0.25, wave(at + 0.3, 0.045)) + np.outer(P_WAVE, wave(at - 0.16, 0.025))
    for at in wide:
        v += np.outer(WIDE, wave(at, 0.04)) - np.outer(WIDE * 0.35, wave(at + 0.32, 0.06))
    return v


def _tremble(where, uv, seed=0, bursts=False):
    """muscles: 10-40 Hz on one electrode, all along or in bursts"""
    from scipy.signal import butter, sosfiltfilt

    r = np.random.default_rng(seed)
    s = sosfiltfilt(butter(2, [10, 40], "band", fs=500, output="sos"), r.normal(0, 1, 5000))
    if bursts:
        t = np.arange(5000) / 500
        s *= sum(np.exp(-0.5 * ((t - a) / 0.05) ** 2) for a in np.arange(1.0, 10, 1.37))
    s = s / np.abs(s).max() * uv
    e = {"RA": 0.0, "LA": 0.0, "LL": 0.0, where: s}
    w = (e["RA"] + e["LA"] + e["LL"]) / 3
    ra, la, ll = e["RA"], e["LA"], e["LL"]
    limb = [la - ra, ll - ra, ll - la, ra - (la + ll) / 2, la - (ra + ll) / 2, ll - (ra + la) / 2]
    return np.stack([np.broadcast_to(v, 5000) for v in (*limb, *[-w] * 6)])


def _run(v, **kw):
    sig = SignalRepresentation(signal=v.astype(np.float32), sampling_rate_hz=500.0, lead_names=list(LEADS), duration_s=10.0, source="wfdb", **kw)
    sig.patient.age_years = 60
    return P.run_pipeline(sig, mode="A")


def _exact(found, true, tol=0.06):
    found, true = np.asarray(found) / 500, np.asarray(true)
    inside = [b for b in found if 0.35 < b < 9.65]
    return all(np.abs(found - b).min() < tol for b in true if 0.35 < b < 9.65) and all(np.abs(true - b).min() < tol for b in inside)


def _took_part(r):
    return any("(D440)" in t for t in r.measurements.notes)


@pytest.mark.parametrize("where", ["RA", "LL"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_muscles_of_a_limb_do_not_make_fibrillation(where, seed, monkeypatch):
    v = _signal() + _tremble(where, 1500, seed)
    r = _run(v)
    assert _exact(r.measurements.r_peaks_samples, BEATS, 0.08) and 73 <= r.measurements.heart_rate_bpm <= 81
    assert not AF_NAMES & r.findings.codes()


def test_without_it_the_marks_were_wrong(monkeypatch):
    monkeypatch.setattr(M, "NOISY_BEATS", False)
    bad = sum(not _exact(_run(_signal() + _tremble(w, 1500, s)).measurements.r_peaks_samples or [0], BEATS) for w in ("RA", "LL") for s in range(3))
    assert bad >= 4


def test_a_clean_record_is_not_touched(monkeypatch):
    on = _run(_signal())
    monkeypatch.setattr(M, "NOISY_BEATS", False)
    off = _run(_signal())
    assert not _took_part(on) and on.measurements.model_dump_json() == off.measurements.model_dump_json()


@pytest.mark.parametrize("uv", [0, 300, 700])
def test_a_broad_beat_is_a_beat(uv):
    """Three paced beats of a real record were taken out as artefacts: not steep. A pause of two seconds was said."""
    beats, wide = [b for i, b in enumerate(BEATS) if i not in (4, 8)], [BEATS[4] - 0.2, BEATS[8] - 0.2]
    v = _signal(beats, wide) + _tremble("LA", uv, 3, bursts=True)
    marks = _settle(v, sorted([*beats, *wide]))[0] / 500
    assert all(np.abs(marks - w).min() < 0.08 for w in wide)


def _settle(v, marks, spikes=None, names=LEADS):
    return M._beats_in_noise(v, np.array([int(m * 500) for m in marks]), 500.0, list(names), spikes)


def test_a_false_mark_goes_and_a_missed_beat_comes():
    marks = [b for i, b in enumerate(BEATS) if i != 5] + [3.35]
    new, out, put = _settle(_signal(), sorted(marks))
    assert (out, put) == (1, 1) and _exact(new, BEATS)


def test_a_broad_beat_the_level_does_not_show_stops_the_change():
    beats, wide = [b for i, b in enumerate(BEATS) if i != 4], [BEATS[4]]
    v = _signal(beats)
    t = np.arange(5000) / 500
    v += np.outer(WIDE, np.exp(-0.5 * ((t - wide[0]) / 0.075) ** 2))         # broad and blunt: nothing in 8-25 Hz
    new, out, put = _settle(v, BEATS)
    assert (out, put) == (0, 0) and len(new) == len(BEATS)


def test_an_arm_that_moves_is_no_broad_beat():
    """The same bump in every chest lead is an electrode of a limb."""
    t = np.arange(5000) / 500
    s = 1500 * np.exp(-0.5 * ((t - 4.2) / 0.075) ** 2)
    limb = np.outer([-1, -1, 0, 1, -0.5, -0.5] + [-1 / 3] * 6, s)
    new, out, put = _settle(_signal() + limb, sorted([*BEATS, 4.2]))
    assert (out, put) == (1, 0) and _exact(new, BEATS)


def test_marks_on_pacing_spikes_are_left():
    spikes = [b - 0.16 for b in BEATS]
    assert _settle(_signal(), spikes)[1:] != (0, 0)
    assert _settle(_signal(), spikes, spikes)[1:] == (0, 0)


def test_two_marks_of_one_broad_beat_are_the_same():
    v = _signal([], BEATS)
    _, out, put = _settle(v, [b + (0.07 if i % 2 else -0.05) for i, b in enumerate(BEATS)])
    assert (out, put) == (0, 0)


def test_no_second_mark_at_the_end():
    beats = [0.5 + 0.92 * k for k in range(11)]                              # the last at 9.7
    marks = [*beats[:5], *beats[6:-1], 9.72 + 0.09]
    new = _settle(_signal(beats), marks)[0]
    assert np.diff(np.sort(new)).min() > 0.4 * 500


def test_waves_that_do_not_look_alike_are_no_row():
    r = np.random.default_rng(4)
    t = np.arange(5000) / 500
    v = np.zeros((12, 5000))
    for at in np.cumsum(r.uniform(0.25, 0.45, 26)):
        v += np.outer(r.normal(0, 700, 12), np.exp(-0.5 * ((t - at) / 0.03) ** 2))
    assert _settle(v, np.arange(0.5, 9.5, 0.37))[1:] == (0, 0)


def test_a_standstill_keeps_its_evidence(monkeypatch):
    """The marks on P waves are what says that no QRS is there (D437): they are not tidied away."""
    v = _signal(BEATS[:5])
    t = np.arange(5000) / 500
    for at in BEATS[5:]:
        v += np.outer(P_WAVE, np.exp(-0.5 * ((t - at + 0.16) / 0.025) ** 2))
    on = _run(v)
    monkeypatch.setattr(M, "NOISY_BEATS", False)
    off = _run(v)
    assert not _took_part(on) and [repr(a) for a in on.safety.alerts] == [repr(a) for a in off.safety.alerts] and off.safety.alerts


def test_few_leads_few_beats_and_no_signal():
    v = _signal()
    assert _settle(np.zeros((12, 5000)), BEATS)[1:] == (0, 0)
    assert _settle(v, [])[1:] == (0, 0) and _settle(v, [1.0])[1:] == (0, 0)
    assert _settle(_signal(BEATS[:3]), BEATS[:3])[1:] == (0, 0)
    v[7] = np.nan
    assert _settle(v, [b for i, b in enumerate(BEATS) if i != 5])[1:] == (0, 1)


# --- the tools of the acceptance


def test_noise_of_an_electrode_obeys_the_leads():
    c = _load("check")
    rec = np.random.default_rng(0).normal(0, 1, (2, 20000)).cumsum(axis=1)
    for where in c.WHERE:
        x = c.on_electrodes(rec, where, 100.0, 5000, np.random.default_rng(3))
        assert np.allclose(x[0] + x[2], x[1]) and np.allclose(x[3] + x[4] + x[5], 0, atol=1e-6)
        assert (np.abs(x[:6]).max() < 1e-6) == (where == "chest")
    leg = c.on_electrodes(rec, "leg", 100.0, 5000, np.random.default_rng(3))
    assert np.allclose(leg[0], 0) and leg[1].std() == pytest.approx(100, rel=0.01) and np.allclose(leg[6], -leg[1] / 3)


def test_the_noise_file_is_read(tmp_path):
    c = _load("check")
    a, b = np.arange(-1500, 1500) % 2000 - 1000, np.full(3000, -300)
    ua, ub = a & 4095, b & 4095
    raw = np.stack([ua & 255, (ua >> 8) | (ub >> 8) << 4, ub & 255], axis=1).astype(np.uint8)
    for k in c.KINDS:
        (tmp_path / f"{k}.dat").write_bytes(raw.tobytes())
    first, last = c.recordings(tmp_path, "first")["em"], c.recordings(tmp_path, "last")["em"]
    assert abs(first.shape[1] - 2083) <= 1 and abs(last.shape[1] - 2083) <= 1
    assert np.median(first[1]) == pytest.approx(-1500, abs=5)


def _real(name, changed=False, al=((), ()), hr=(70, 70), **kw):
    return {"db": "x", "name": name, "changed": changed, "old": {"al": list(al[0]), "hr": hr[0]}, "new": {"al": list(al[1]), "hr": hr[1]}, **kw}


def test_the_score_of_the_records():
    s = _load("score")
    rest = [_real(f"r{i}", same=True) for i in range(5000)]
    few = [_real(f"c{i}", True, same=False) for i in range(40)]
    said = {f"x c{i}": ["right"] for i in range(40)}

    def ok(rows, verdicts):
        return s.score_real(rows, verdicts, len(rows))["accepted"]
    assert ok(rest + few, said)
    assert not s.score_real(rest + few, said)["accepted"]                      # not the 15,122 records of the list
    assert not ok(rest, {})                                                   # the change never took part
    assert ok(rest + few, {**said, "x c1": ["better"], "x c2": ["unclear"]})
    assert not ok(rest + few, {**said, **{f"x c{i}": ["better"] for i in range(3)}})
    assert not ok(rest + few, {**said, "x c1": ["wrong"]})
    assert not ok(rest + few, {**said, "x c1": ["right", "lost"]})
    assert ok(rest + few, {**said, "x c1": ["right", "alert"]})
    assert not ok(rest + few, {**said, "x c1": ["right", "alert"], "x c2": ["right", "alert"]})
    assert not ok([*rest, *few, _real("t", same=False)], said)
    assert not ok([*rest, *few, *({"db": "x", "name": f"e{i}", "error": "boom"} for i in range(30))], said)
    for bad in ({}, {**said, "x r1": ["right"]}, {**said, "x c1": ["fine"]}):
        with pytest.raises(SystemExit):
            s.score_real(rest + few, bad)
    halved = [*few[1:], _real("c0", True, hr=(70, 35), same=False)]
    assert ok(rest + halved, said) and not ok(rest + halved, {**said, "x c0": ["unclear"]})
    many = [_real(f"c{i:03d}", True, same=False) for i in range(300)]
    many += [_real("z", True, al=((), ("st_elevation",)), same=False), _real("y", True, hr=(70, 80), same=False), _real("w", True, hr=(70, None), same=False)]
    asked = s.questions(many)
    assert 100 <= len(asked) <= 103 and {"x z", "x y", "x w"} <= set(asked) and asked == s.questions(many[::-1])


def test_the_score_of_the_noise():
    s = _load("score")
    ok, af, off = {"codes": ["sinus_rhythm"], "hr": 70, "al": []}, {"codes": ["possible_atrial_fibrillation"], "hr": 70, "al": []}, {"codes": [], "hr": None, "al": []}

    def rows(old, new, what="sinus", base=ok):
        return [{"db": "x", "name": f"{what}{i}", "what": what, "base": base, "runs": [{"old": a, "new": b}]} for i, (a, b) in enumerate(zip(old, new, strict=True))]

    def accepted(x, least=10):
        return s.score_noise(x, least)["accepted"]
    true = rows([af] * 8 + [ok] * 2, [af] * 8 + [ok] * 2, "AF", af)
    good = rows([af] * 10 + [off] * 10 + [ok] * 80, [af] * 4 + [ok] * 6 + [off] * 4 + [ok] * 86)
    assert accepted(good + true) and not accepted(good + true, 11)
    assert not s.score_noise(good + true)["accepted"]                          # too few of each
    assert not accepted(rows([af] * 10 + [off] * 10 + [ok] * 80, [af] * 5 + [ok] * 5 + [off] * 4 + [ok] * 86) + true)
    assert not accepted(rows([af] * 10 + [off] * 10 + [ok] * 80, [af] * 4 + [ok] * 6 + [off] * 5 + [ok] * 85) + true)
    assert not accepted(good + rows([af] * 10, [af] * 9 + [ok], "AF", af))
    assert not accepted(good) and not accepted(true) and not accepted([])
    assert s.score_noise([*good, *true, {"db": "x", "name": "s", "skipped": True}], 10)["skipped"] == 1


# --- the guards, each by itself (review)


def _asked(monkeypatch, v, leads=LEADS, **prov):
    """The beats measure() keeps when the rule would add one at 5.0 s; None when it is not asked at all."""
    asked = []
    monkeypatch.setattr(M, "_beats_in_noise", lambda x, r, fs, names, sp=None: (asked.append(1), (np.unique([*r, 2555]), 0, 1))[1])
    sig = SignalRepresentation(signal=v.astype(np.float32), sampling_rate_hz=500.0, lead_names=list(leads), duration_s=10.0, source="wfdb")
    for k, a in prov.items():
        setattr(sig.provenance, k, a)
    m = M.measure(sig)
    return None if not asked else 2555 in (m.r_peaks_samples or [])


def test_only_a_digital_record_of_leads_is_asked(monkeypatch):
    v = _signal()
    assert _asked(monkeypatch, v) is True
    assert _asked(monkeypatch, v, digitized=True) is None
    assert _asked(monkeypatch, v, lead_windows={ln: (0.0, 10.0) for ln in LEADS}) is None
    assert _asked(monkeypatch, v[:2], leads=LEADS[:2]) is None


def test_beats_found_by_repeating_are_left(monkeypatch):
    asked = []
    monkeypatch.setattr(M, "_beats_in_noise", lambda x, r, fs, names, sp=None: (asked.append(1), (r, 0, 0))[1])
    real = M.Measurements

    def repeated(*a, **k):
        m = real(*a, **k)
        m.beats_by_repeat = True
        return m
    monkeypatch.setattr(M, "Measurements", repeated)
    M.measure(SignalRepresentation(signal=_signal().astype(np.float32), sampling_rate_hz=500.0, lead_names=list(LEADS), duration_s=10.0, source="wfdb"))
    assert not asked


def test_a_silence_and_an_unanswered_pacemaker_are_left_to_their_own_rules(monkeypatch):
    v = _signal()
    sig = SignalRepresentation(signal=v.astype(np.float32), sampling_rate_hz=500.0, lead_names=list(LEADS), duration_s=10.0, source="wfdb")
    with monkeypatch.context() as mp:
        mp.setattr(M, "_beats_in_noise", lambda x, r, fs, names, sp=None: (r, 1, 0))
        assert any("(D440)" in t for t in M.measure(sig).notes)
        assert not any("(D440)" in t for t in M.measure(sig, unanswered_s=[(3.0, 6.5)]).notes)
    monkeypatch.setattr(M, "_without_qrs", lambda *a, **k: (3.5, 0.0, np.zeros(5000, dtype=bool)))
    assert _asked(monkeypatch, v) is False


@pytest.mark.parametrize("off_at", [3.5, 5.0, 7.0])
def test_a_chest_plug_that_comes_off(off_at):
    """V1-V6 end half way: the beats after that show in the limb leads alone. 53 of 60 real records lost them, "a pause"."""
    v = _signal()
    v[6:, int(off_at * 500):] = 0
    assert _settle(v, BEATS)[1:] == (0, 0)


def test_the_last_beat_stays():
    """A mark late in the last QRS, whose own peak is too near the end to be put in."""
    beats = [0.5 + 0.77 * k for k in range(13)]                              # the last at 9.74
    v = _signal(beats)
    marks = [*beats[:4], *beats[5:-1], 9.74 + 0.075]
    new = _settle(v, marks)[0] / 500
    assert np.abs(new - 9.74).min() < 0.1 and np.abs(new - beats[4]).min() < 0.05


def test_a_premature_beat_alike_in_the_whole_chest():
    """The same height in V1 to V6 is a limb electrode only when the limb leads show three times as much."""
    t = np.arange(5000) / 500
    flat = np.array([200, 900, 700, -550, -250, 800, 760, 760, 760, 760, 760, 760.0])
    beats = [b for i, b in enumerate(BEATS) if i != 6]
    v = _signal(beats) + np.outer(flat, np.exp(-0.5 * ((t - 5.0) / 0.075) ** 2))
    assert _settle(v, sorted([*beats, 5.0]))[1:] == (0, 0)


def test_beats_too_fast_for_the_level_are_left():
    beats = np.arange(0.4, 9.7, 0.19)
    assert _settle(_signal(beats), beats)[1:] == (0, 0)


def test_a_beat_unlike_the_others_is_not_put_in():
    beats = [b for i, b in enumerate(BEATS) if i != 6]
    t = np.arange(5000) / 500
    burst = np.outer(-QRS, np.exp(-0.5 * ((t - 5.1) / 0.012) ** 2))
    assert _settle(_signal(beats) + burst, beats)[1:] == (0, 0)
    assert _settle(_signal(), beats)[1:] == (0, 1)


def test_a_mark_on_a_full_wave_is_not_taken_out(monkeypatch):
    """A lead that is blank for half the time carries the level: the beats of the other half are small in it, but alike."""
    v = _signal()
    v[[0, 2, 3, 4, 5]] = 0
    v[9:, :2500] = 0
    new = _settle(v, BEATS)[0]
    assert _exact(new, BEATS)


def test_an_atrial_pacemaker_keeps_its_name(monkeypatch):
    """The marks stood on spikes a quarter of a second before the QRS: put right, the record is still a paced one."""
    spikes = [b - 0.25 for b in BEATS]
    monkeypatch.setattr(M, "_move_off_pacing_spikes", lambda signal, rpeaks, fs, spikes_s: (np.array([int(s * 500) for s in spikes]), 0))
    monkeypatch.setattr(M, "_beats_by_vote", lambda signal, rpeaks, *a: (rpeaks, 0))
    sig = SignalRepresentation(signal=_signal().astype(np.float32), sampling_rate_hz=500.0, lead_names=list(LEADS), duration_s=10.0, source="wfdb")
    m = M.measure(sig, pacing_spikes_s=spikes)
    assert any("(D440)" in t for t in m.notes) and _exact(m.r_peaks_samples, BEATS)
    assert m.atrial_paced_beats >= 9


def test_a_small_early_beat_is_a_beat():
    """A premature beat of a third of the height was taken out of two real records: "severe bradycardia"."""
    t = np.arange(5000) / 500
    small = np.outer(WIDE * 0.45, np.exp(-0.5 * ((t - 5.0) / 0.03) ** 2))
    beats = [b for i, b in enumerate(BEATS) if i != 6]
    assert _settle(_signal(beats) + small, sorted([*beats, 5.0]))[1:] == (0, 0)


def test_without_the_chest_no_mark_is_taken_out():
    v = _signal()
    v[6:] = 0
    assert _settle(v, sorted([*BEATS, 4.2]))[1:] == (0, 0)
    assert _settle(v, [b for i, b in enumerate(BEATS) if i != 5])[1:] == (0, 1)


def test_marks_near_the_ends_are_left():
    v = _signal(BEATS[:-1])                                                  # the last beat at 8.6: nothing at 9.8 nor at 0.15
    new, out, put = _settle(v, [0.15, *BEATS[:5], *BEATS[6:-1], 9.8])
    assert (out, put) == (0, 1) and {75, 4900} <= set(new.tolist())


def test_near_the_end_a_mark_gives_its_place_to_the_beat_beside_it():
    beats = [0.52 + 0.77 * k for k in range(13)]                             # the last at 9.76, its mark 0.12 s before it
    new = _settle(_signal(beats), [*beats[:4], *beats[5:-1], 9.64])[0] / 500
    assert np.abs(new - 9.76).min() < 0.03 and np.abs(new - 9.64).min() > 0.08 and len(new) == len(beats)


def test_a_mark_on_a_beat_that_is_cut_off_stays():
    """The record ends in the upstroke of a broad QRS: its mark has no peak beside it (PTB-XL 07603)."""
    beats = [0.43 + 0.8 * k for k in range(12)]
    v = _signal([], [*beats, 10.03])
    new = _settle(v, [*beats[:4], *beats[5:], 9.96])[0] / 500
    assert np.abs(new - 9.96).min() < 0.01


@pytest.mark.parametrize("before", [0.16, 0.25])
def test_p_waves_marked_for_beats_go_to_the_last(before):
    """The recording ends after the last P wave: with the others moved to their beats, that mark was left as a beat."""
    beats = [0.7 + 0.8 * k for k in range(12)]                               # the next would be at 10.3 (its P wave at 9.9 is drawn)
    t = np.arange(5000) / 500
    v = _signal(beats) + np.outer(P_WAVE, np.exp(-0.5 * ((t - 9.86) / 0.025) ** 2))
    new = _settle(v, [*[b - before for b in beats], 9.86])[0]
    assert _exact(new, beats) and new.max() < 9.7 * 500
    kept = _settle(v, [*beats[:3], *beats[4:], 9.86])[0] / 500               # no such row: the mark stays
    assert np.abs(kept - 9.86).min() < 0.01


def test_two_beats_very_close_are_two_beats():
    """A broad tachycardia with beats 0.25 s apart: the beat put in drove out the mark of the next one (PTB-XL 20877)."""
    beats = [0.5, 1.0, 1.5, 2.1, 2.7, 3.2, 3.65, 3.9, 4.5, 5.0, 5.6, 6.2, 6.7, 7.3, 8.0, 8.6, 9.2]
    marks = [b - 0.045 for b in beats if b != 3.65]
    new, out, put = _settle(_signal(beats), marks)
    assert (out, put) == (0, 1) and all(np.abs(new / 500 - b).min() < 0.06 for b in beats)


def test_beside_an_artefact_like_a_beat_nothing_is_put_in():
    """A jump in all leads was marked, the beat 0.3 s after it was not: with both, the rate went from 59 to 65."""
    t = np.arange(5000) / 500
    jump = np.outer(np.r_[QRS[:6] * -0.6, np.full(6, 700)], np.exp(-0.5 * ((t - 5.08) / 0.012) ** 2))
    marks = [b for i, b in enumerate(BEATS) if i != 6]
    assert _settle(_signal() + jump, sorted([*marks, 5.08]))[1:] == (0, 0)


def test_a_beat_put_in_takes_the_place_of_the_mark_beside_it():
    beats = [0.4 + 0.77 * k for k in range(13)]                              # the last at 9.64
    new = _settle(_signal(beats), [*beats[:-1], 9.75])[0] / 500
    assert np.abs(new - 9.64).min() < 0.03 and np.diff(new).min() > 0.5


def test_a_steep_t_wave_is_no_beat():
    t = np.arange(5000) / 500
    v = _signal() + sum(np.outer(QRS * 0.5, np.exp(-0.5 * ((t - b - 0.3) / 0.013) ** 2)) for b in BEATS)
    new, out, put = _settle(v, sorted([*[b for i, b in enumerate(BEATS) if i != 5], 3.55]))
    assert (out, put) == (1, 1) and _exact(new, BEATS)


@pytest.mark.parametrize("v1, left", [(2000, True), (60, False)])
def test_a_wave_of_the_limbs_and_one_chest_lead(v1, left):
    """A premature beat that only V1 shows is a beat (Chapman JS14390); a tremor of V1 beside an arm that moves is none."""
    r, t = np.random.default_rng(3), np.arange(5000) / 500
    arm = np.r_[-900, -900, 0, 900, -450, -450, np.full(6, -300)]
    size = arm + np.r_[np.zeros(6), v1, np.zeros(5)]
    v = _signal() + np.outer(size, np.exp(-0.5 * ((t - 4.2) / 0.075) ** 2))
    v[6] += r.normal(0, 5, 5000)
    assert (_settle(v, sorted([*BEATS, 4.2]))[1:] == (0, 0)) == left


def test_a_wave_of_two_chest_leads_is_left():
    t = np.arange(5000) / 500
    size = np.zeros(12)
    size[7:9] = 600, 500
    v = _signal() + np.outer(size, np.exp(-0.5 * ((t - 4.2) / 0.075) ** 2))
    assert _settle(v, sorted([*BEATS, 4.2]))[1:] == (0, 0)


def test_waves_of_every_shape_are_no_row():
    """What the marks are worth on fibrillating ventricles is not for this rule to say."""
    r, t, v = np.random.default_rng(4), np.arange(5000) / 500, np.zeros((12, 5000))
    at = np.arange(0.5, 9.6, 0.75)
    for a in at:
        v += np.outer(r.choice([-1, 1], 12) * r.uniform(400, 900, 12), np.exp(-0.5 * ((t - a) / 0.012) ** 2))
    assert _settle(v, sorted([*at, 4.6]))[1:] == (0, 0)


@pytest.mark.parametrize("kind", ["noise", "alike", "drift"])
def test_a_chest_plug_that_comes_off_and_leaves_noise(kind):
    """The leads that are off carry noise, not zeros: 20 of 25 real records lost half of their beats."""
    r, v, n = np.random.default_rng(2), _signal(), 2500
    v[6:, n:] = {"noise": r.normal(0, 30, (6, n)), "alike": np.tile(r.normal(0, 60, n), (6, 1)),
                 "drift": 200 * np.sin(2 * np.pi * np.outer(np.linspace(0.3, 0.8, 6), np.arange(n) / 500))}[kind]
    assert _settle(v, BEATS)[1:] == (0, 0)


def test_alternating_small_beats_are_beats():
    """Every second beat a third as high (120 a minute): they were taken out, "sinus rhythm 60"."""
    v = _signal(BEATS) + 0.3 * _signal([b + 0.4 for b in BEATS[:-1]], noise=0.0)
    marks = sorted([*BEATS, *(b + 0.4 for b in BEATS[:-1])])
    assert _settle(v, marks)[1:] == (0, 0)


def test_an_outflow_premature_beat_is_no_leg_artefact():
    """Tall in II, III and aVF and the same in the whole chest: the leg would show in the chest with the other sign."""
    t = np.arange(5000) / 500
    wave = np.exp(-0.5 * ((t - 5.0) / 0.075) ** 2)
    beats = [b for i, b in enumerate(BEATS) if i != 6]
    pvc = np.r_[100, 1700, 1600, -900, -750, 1650, np.full(6, 750)]
    leg = np.r_[0, 1700, 1700, -850, -850, 1700, np.full(6, -1700 / 3)]
    assert _settle(_signal(beats) + np.outer(pvc, wave), sorted([*beats, 5.0]))[1:] == (0, 0)
    assert _settle(_signal(beats) + np.outer(leg, wave), sorted([*beats, 5.0]))[1:] == (1, 0)


def test_a_run_of_ventricular_beats_is_not_its_own_unrest():
    """A fast even rhythm leaves few calm places, and the run fills them: its one mark was taken out (Chapman JS15015)."""
    t, beats = np.arange(5000) / 500, [0.4 + 0.42 * k for k in range(23)]
    row = [b for b in beats if not 6.9 < b < 8.3]
    v = _signal(row)
    for k, at in enumerate((7.25, 7.55, 7.85, 8.15)):
        v += np.outer(WIDE * 1.3 * (-1) ** k, np.exp(-0.5 * ((t - at) / 0.075) ** 2))
    assert _settle(v, sorted([*row, 7.55]))[1:] == (0, 0)
