"""D434: a tachycardia above 200/min was read at half its rate (the detector takes no beat within 0.3 s of the last)."""
from __future__ import annotations

import itertools
import sys

import numpy as np
import pytest

import cardiolens.pipeline as P
from cardiolens.contracts.signal import SignalRepresentation

M = sys.modules["cardiolens.layer3_measure.measure"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
R = np.array([500, 900, 400, -700, 100, 650, -300, -500, 600, 1200, 1300, 1000.0])


def _draw(peaks, p_uv=0.0, t_uv=0.18, between=None):
    t, v = np.arange(5000), np.random.default_rng(1).normal(0, 4, (12, 5000))
    for i in range(12):
        for p in peaks:
            v[i] += R[i] * np.exp(-0.5 * ((t - p) / 8) ** 2) + t_uv * R[i] * np.exp(-0.5 * ((t - p - 75) / 18) ** 2)
            v[i] += p_uv * R[i] * np.exp(-0.5 * ((t - p + 70) / 11) ** 2)
        for p in ([] if between is None else between):                                   # another wave halfway: wider, other leads
            v[i] += 0.8 * abs(R[11 - i]) * np.exp(-0.5 * ((t - p) / 22) ** 2)
    return v


def _record(v):
    sig = SignalRepresentation(signal=v, sampling_rate_hz=500.0, lead_names=list(LEADS), duration_s=10.0, source="wfdb")
    sig.patient.age_years = 40
    return sig


def _peaks(rate):
    return np.arange(100, 4950, 500 * 60 / rate).round().astype(int)


@pytest.mark.parametrize("rate", [205, 215, 240])
def test_the_lost_half_comes_back_and_the_tachycardia_is_named(monkeypatch, rate):
    v, out = _draw(_peaks(rate)), {}
    for on in (False, True):
        monkeypatch.setattr(M, "HALVED_RATE", on)
        monkeypatch.setattr(M, "NOISY_BEATS", on)                                           # D440 finds these beats too
        out[on] = P.run_pipeline(_record(v), mode="A")
    assert out[False].measurements.heart_rate_bpm == pytest.approx(rate / 2, abs=3)          # the fault itself
    assert out[True].measurements.heart_rate_bpm == pytest.approx(rate, abs=4)
    codes = out[True].findings.codes()
    assert "supraventricular_tachycardia" in codes and not codes & {"sinus_tachycardia", "short_qt", "atrial_flutter"}


@pytest.mark.parametrize("rate", [60, 100, 120, 150, 190])
def test_a_rate_the_detector_can_read_is_left_alone(rate):
    peaks = _peaks(rate)
    out, n = M._undo_halved_rate(_draw(peaks, p_uv=0.15 if rate <= 120 else 0.0), peaks, 500.0)
    assert n == 0 and out is peaks


def test_another_wave_between_the_beats_is_not_a_beat():
    peaks = _peaks(110)
    mid = [int((a + b) / 2) for a, b in itertools.pairwise(peaks)]
    assert M._undo_halved_rate(_draw(peaks, between=mid), peaks, 500.0)[1] == 0


def test_a_few_extra_beats_are_not_a_halved_rate():
    peaks = _peaks(110)
    some = np.sort(np.r_[peaks, (peaks[2] + peaks[3]) // 2, (peaks[8] + peaks[9]) // 2])
    assert M._undo_halved_rate(_draw(some), peaks, 500.0)[1] == 0
    assert M._undo_halved_rate(_draw(peaks), peaks[:4], 500.0)[1] == 0


def test_a_flat_record_does_not_fail():
    peaks = _peaks(110)
    assert M._undo_halved_rate(np.zeros((12, 5000)), peaks, 500.0)[1] == 0


def test_a_single_hole_left_in_the_fast_rhythm_is_filled():
    every = _peaks(212)
    found = np.delete(every[::2], 5)                                     # every second beat, and one more of them missing
    out, n = M._undo_halved_rate(_draw(every), found, 500.0)
    assert n and np.diff(out).max() < 1.3 * np.median(np.diff(out))


def _page(v, windows):
    v = v.copy()
    for i, name in enumerate(LEADS):
        keep = np.zeros(v.shape[1], bool)
        keep[int(windows[name][0] * 500):int(windows[name][1] * 500)] = True
        v[i][~keep] = 0
    sig = _record(v)
    sig.provenance.lead_windows, sig.provenance.digitized = windows, True
    return sig


COLUMNS = {n: (2.5 * (i // 3), 2.5 * (i // 3) + 2.5) for i, n in enumerate(LEADS)}
STRIP = {**COLUMNS, "II": (0.0, 10.0)}


@pytest.mark.parametrize("windows", [STRIP, {n: (0.0, 10.0) for n in LEADS}])
def test_on_a_page_with_a_rhythm_strip_too(monkeypatch, windows):
    out = {}
    for on in (False, True):
        monkeypatch.setattr(M, "HALVED_PAGE", on)
        out[on] = P.run_pipeline(_page(_draw(_peaks(210)), windows), mode="A")
    assert out[False].measurements.heart_rate_bpm == pytest.approx(105, abs=3)
    assert out[True].measurements.heart_rate_bpm == pytest.approx(210, abs=4)
    assert "supraventricular_tachycardia" in out[True].findings.codes()


@pytest.mark.parametrize("rate", [70, 105, 130, 190])
def test_a_slower_page_does_not_change(monkeypatch, rate):
    out = []
    for on in (False, True):
        monkeypatch.setattr(M, "HALVED_PAGE", on)
        r = P.run_pipeline(_page(_draw(_peaks(rate), p_uv=0.12 if rate < 150 else 0.0), STRIP), mode="A")
        out.append((r.measurements.model_dump_json(), sorted(r.findings.codes())))
    assert out[0] == out[1]


def test_columns_that_see_t_waves_do_not_double_the_rate():
    peaks = _peaks(105)
    t_waves = peaks[:-1] + 143
    v = _draw(peaks, between=t_waves)
    assert M._undo_halved_page(v[1:2], peaks, np.sort(np.r_[peaks, t_waves]), 500.0)[1] == 0
    assert M._undo_halved_page(v[1:2], peaks, peaks, 500.0)[1] == 0


@pytest.mark.parametrize("rate,named", [(150, True), (190, False)])
def test_flutter_waves_are_not_the_beats_of_a_faster_rhythm(rate, named):
    """A regular rate above half the fastest flutter leaves no room for 2:1."""
    from cardiolens.layer4_findings import rules

    assert rules.FLUTTER_NEEDS_2TO1
    r = P.run_pipeline(_record(_draw(_peaks(rate))), mode="A")
    assert named or "atrial_flutter" not in r.findings.codes()


def _tool(name):
    import importlib.util
    from pathlib import Path

    f = Path(P.__file__).parents[2] / "tools" / "halved_check" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"halved_{name}", f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _row(name, old, new, counted, svt=False, normal=False, acted=False, **kw):
    a, b = ({"hr": x * 6.0, "n": x, "codes": [], "al": [], "texts": []} for x in (old, new))
    return {"name": name, "db": "x", "dx": [], "svt": svt, "normal": normal, "old": a, "new": b, "counted": counted, "dur": 10.0,
            "acted": acted, "same": old == new, **kw}


def test_the_acceptance_is_scored_by_the_written_rules():
    m = _tool("score")
    good = ([_row(f"h{i}", 17, 35, 35, svt=True, acted=True) for i in range(9)] + [_row("h9", 17, 17, 35, svt=True)]
            + [_row(f"n{i}", 12, 12, 12, normal=True) for i in range(50)])
    said = {f"x h{i}": ["ok"] for i in range(9)}

    def ok(rows, verdicts=said):
        return m.score(rows, verdicts)["accepted"]
    assert ok(good) and m.score(good, said)["halved"] == 10
    assert m.score([*good, _row("none", 1, 1, 33, svt=True)], said)["halved"] == 10               # no beats found: cause C
    for wrong_list in ({}, {**said, "x h99": ["ok"]}, {**said, "x h0": ["fine"]}):                # not looked at, misspelt
        with pytest.raises(ValueError, match="verdicts"):
            m.score(good, wrong_list)
    assert not ok(good, {**said, "x h0": ["wrong"]})
    assert not ok([*good, _row("n", 12, 24, 12, normal=True, acted=True)], {**said, "x n": ["wrong"]})
    assert not ok([*good, {**_row("q", 12, 12, 12), "same": False}])
    assert not ok([*good, {"name": "e", "db": "x", "dx": [], "svt": True, "normal": False, "error": "x"}])
    lost = _row("a", 17, 35, 35, acted=True)
    lost["old"]["al"] = ["ventricular_fibrillation"]
    assert ok([*good, lost], {**said, "x a": ["ok", "false"]}) and not ok([*good, lost], {**said, "x a": ["ok", "true"]})
    still = _row("f", 30, 30, 30)                                                                # the guard above 175/min
    still["same"], still["old"]["codes"] = False, ["atrial_flutter", "short_qt", "supraventricular_tachycardia"]
    still["new"]["codes"] = ["supraventricular_tachycardia"]
    assert ok([*good, still])
    still["old"]["al"] = ["ventricular_fibrillation"]
    assert not ok([*good, still], {**said, "x f": ["ok", "false"]})
    alarm = _row("w", 12, 24, 24, normal=True, acted=True)                                       # a red alert on a healthy record
    alarm["new"]["al"] = ["wide_complex_tachycardia"]
    many = [*good, alarm] + [_row(f"k{i}", 12, 24, 24, acted=True) for i in range(40)] + [
        _row(f"m{i}", 12, 12, 12, normal=True) for i in range(2000)]
    seen = {k: ["ok"] for k in m.to_view(many)}
    assert ok(many, seen) and not ok(many, {**seen, "x w": ["wrong"]})
    bare = _row("b", 30, 30, 30)
    bare["same"], bare["old"]["codes"] = False, ["atrial_flutter"]
    assert m.score([*good, bare], said)["nameless"] == ["x b"] and not ok([*good, bare])
    for label in ("164890007", "AFLT", "51"):
        named = _row("l", 30, 30, 30, dx=[label])
        named["same"], named["old"]["codes"] = False, ["atrial_flutter"]
        assert not ok([*good, named])


def test_of_many_changed_records_sixty_are_looked_at():
    m = _tool("score")
    rows = [_row(f"h{i}", 17, 35, 35, svt=True, acted=True) for i in range(200)]
    ask = m.to_view(rows)
    assert len(ask) == 60 and ask == m.to_view(rows)
    out = m.score(rows, {k: ["wrong" if i < 4 else "ok"] for i, k in enumerate(ask)})
    assert not out["conditions"]["2: wrong on the trace <= 5 % of those viewed"]                 # 4 of 60, not of 200


def test_the_sheets_are_scored_by_the_written_rule():
    m = _tool("sheets")

    def sheet(i, old, new, al=(), fast=True):
        a, b = ({"hr": h, "al": x, "codes": []} for h, x in ((old, list(al)), (new, [])))
        return {"db": "x", "name": f"s{i}", "kind": "clean", "fast": fast, "rate": 210.0 if fast else 120.0, "al": ["st_elevation"],
                "old": a, "new": b}

    def ok(rows, asked=None):
        return m.score(rows if asked is None else asked, rows)["accepted"]
    slow = [sheet(100 + i, 120, 120, fast=False) for i in range(5)]
    good = [sheet(i, 105, 209) for i in range(14)] + [sheet(20 + i, 105, 105) for i in range(6)] + slow
    assert ok(good)
    assert not ok(good[1:])                                                                      # 13 of 19 near
    assert not ok([sheet(i, 105, 209) for i in range(11)] + slow)                                # too few read
    assert not ok(good[:-5]) and not ok([*good, sheet(200, 120, 240, fast=False)])               # no others; one doubled
    assert not ok([*good, sheet(30, 210, 150)]) and not ok([*good, sheet(30, 105, 209, ["st_elevation"])])
    assert ok([*good, sheet(30, 105, 209, ["peaked_t_waves"])])                                  # not on the digital record either
    for rows in (good[1:], [*good, good[0]]):
        with pytest.raises(ValueError, match="incomplete or doubled"):
            m.score(good, rows)


def test_the_sheet_list_takes_corrected_records_and_untouched_ones():
    m = _tool("sheets")
    rows = [{**_row(f"r{i:02d}", 17, 35, 35, acted=i < 25), "age": 40} for i in range(60)]
    for r in rows[25:]:
        r["new"]["hr"] = 120.0
    got = m.choose([{"db": "x", "name": r["name"], "path": "p"} for r in rows], rows)
    assert len(got) == 36 and sum(q["fast"] for q in got) == 18 and {q["kind"] for q in got} == {"clean", "photo"}


@pytest.mark.parametrize("age", [1, 8])
@pytest.mark.parametrize("rate", [200, 220, 250, 290])
def test_a_child_is_never_left_without_a_rhythm_name(age, rate):
    """Flutter replaces "tachycardia"; dropped at the end, it left a child of 200/min with an empty conclusion."""
    sig = _record(_draw(_peaks(rate)))
    sig.patient.age_years = age
    r = P.run_pipeline(sig, mode="A")
    codes = r.findings.codes()
    assert codes & P.FAST_RHYTHM_NAMES and "atrial_flutter" not in codes
    f = r.findings.by_code("sinus_tachycardia")
    assert f is None or f.label_ru.startswith("Тахикардия (ЧСС")


def test_the_vf_like_alert_survives_without_the_flutter_name_and_the_af_model(monkeypatch):
    """The soft alert needed "flutter" or "possible AF" beside it; above 175/min neither is named any more."""
    monkeypatch.setattr(P, "vf_soft_share", lambda *a, **k: 0.9)
    monkeypatch.setattr(P, "detect_vf", lambda *a, **k: (False, []))
    monkeypatch.setattr(P, "_af_second_path", lambda *a, **k: None)
    seen = {}
    for rate in (100, 240):
        r = P.run_pipeline(_record(_draw(_peaks(rate), p_uv=0.12 if rate == 100 else 0.0)), mode="A")
        seen[rate] = [a.code for a in r.safety.alerts]
    assert "ventricular_fibrillation" in seen[240] and "ventricular_fibrillation" not in seen[100]


def test_waves_at_the_rate_of_the_beats_are_a_regular_tachycardia(monkeypatch):
    from cardiolens.arrhythmia import vf

    monkeypatch.setattr(vf, "lead_is_vf", lambda m: True)
    beats = np.arange(100, 4900, 125)                                                            # 240/min = 4 Hz
    assert vf.vf_is_harmonic([{"f_dom": 4.0}], beats, 500.0) and not vf.vf_is_harmonic([{"f_dom": 5.5}], beats, 500.0)
    monkeypatch.setattr(vf, "VF_HARMONIC_FIRST", False)
    assert not vf.vf_is_harmonic([{"f_dom": 4.0}], beats, 500.0)


def test_a_tall_t_halfway_is_not_a_beat_on_a_recording():
    """Equal to the QRS in every lead and exactly halfway; what follows it differs."""
    peaks, t = _peaks(110), np.arange(5000)
    v = np.random.default_rng(2).normal(0, 5, (12, 5000))
    for i in range(12):
        for p in peaks:
            v[i] += R[i] * (np.exp(-0.5 * ((t - p) / 11) ** 2) - 0.25 * np.exp(-0.5 * ((t - p - 24) / 8) ** 2))
            v[i] += R[i] * np.exp(-0.5 * ((t - p - 136) / np.where(t < p + 136, 22, 16)) ** 2)
            v[i] += 0.1 * R[i] * np.exp(-0.5 * ((t - p + 70) / 11) ** 2)
    assert M._undo_halved_rate(v, peaks, 500.0)[1] == 0
