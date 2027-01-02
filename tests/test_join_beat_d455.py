"""D455: a beat on the join of the columns of a 6x2 page was lost: a sinus rhythm of 62 shown as 54 with a pause."""
from __future__ import annotations

import importlib

import numpy as np
import pytest

from cardiolens.layer1_ingestion.synthetic import generate_synthetic_ecg
from cardiolens.pipeline import run_pipeline

M = importlib.import_module("cardiolens.layer3_measure.measure")
FS = 500.0
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SIX_BY_TWO = {n: (0.0, 5.0) if i < 6 else (5.0, 10.0) for i, n in enumerate(LEADS)}


TAKEN: list[int] = []                                       # the marks the last call took away
LOST = {n: [(4.95, 5.0)] if i < 6 else [(5.0, 5.02)] for i, n in enumerate(LEADS)}       # as the digitiser leaves a join


def _page(beats, *, windows=SIX_BY_TWO, silent=(), lost=LOST, t_wave=1.0):
    """Beats with their T waves 0.28 s behind; those in ``silent`` were never there (no QRS, no T). The lost pieces are bridged."""
    t = np.arange(5000) / FS
    x = np.random.default_rng(3).normal(0, 2.0, (12, 5000))
    for i, n in enumerate(LEADS):
        for b in beats:
            if b not in silent:
                x[i] += 1000 * np.exp(-0.5 * ((t - b) / 0.015) ** 2) + 250 * t_wave * np.exp(-0.5 * ((t - b - 0.28) / 0.04) ** 2)
        a, z = windows.get(n, (0.0, 10.0))
        for p, q in (lost or {}).get(n, []):
            x[i, (t >= p) & (t < q)] = 0.0
        x[i, (t < a) | (t >= z)] = 0.0
    return x


def _ask(beats, missed, *, windows=SIX_BY_TWO, lost=LOST, cuts=(), marks=(), **kw):
    """(beats put back, doubtful joins), s; ``missed``: not in the list of found beats; ``marks``: in it beside them."""
    rp = np.array(sorted([int(b * FS) for b in beats if b not in missed] + [int(m * FS) for m in marks]))
    put, TAKEN[:], doubt = M._beats_at_joins(_page(beats, windows=windows, lost=lost, **kw), LEADS, windows, rp, FS, lost, cuts)
    return [5.0 if abs(r / FS - 5.0) < 0.035 else round(r / FS, 2) for r in put], doubt


@pytest.mark.parametrize("at", [4.95, 4.98, 5.0, 5.02, 5.05])
def test_a_beat_cut_by_the_join_is_put_back(at):
    beats = [round(at + 0.9 * k, 3) for k in range(-5, 6) if 0.1 < at + 0.9 * k < 9.6]
    put, doubt = _ask(beats, {at})
    assert len(put) == 1 and put[0] == pytest.approx(at, abs=0.05) and doubt == []


EVEN = [round(0.5 + 0.9 * k, 2) for k in range(11)]              # the sixth stands at 5.0


def test_a_beat_gone_whole_is_put_midway():
    lost = {n: [(4.90, 5.0)] if i < 6 else [(5.0, 5.09)] for i, n in enumerate(LEADS)}
    assert _ask(EVEN, {5.0}, lost=lost) == ([5.0], [])


def test_a_real_pause_is_left_and_named():
    """No T wave behind it: nothing was lost (the review of D455: the rule took away the alert of a standstill)."""
    assert _ask(EVEN, {5.0}, silent={5.0}) == ([], [5.0])


def test_a_step_between_the_leads_is_no_beat():
    """The site marked a beat at 5.01 s on a real pause: the step from II to V2 (a pause of 1.8 s read as a rhythm of 66)."""
    assert _ask(EVEN, {5.0}, silent={5.0}, marks=[5.01]) == ([], [5.0]) and TAKEN == [int(5.01 * FS)]
    assert _ask(EVEN, {5.0}, silent={5.0}, marks=[5.01], lost=None) == ([], [5.0]) and TAKEN == [int(5.01 * FS)]


def test_a_mark_with_a_beat_behind_it_stays():
    assert _ask(EVEN, {5.0}, marks=[5.01]) == ([], []) and not TAKEN                  # its T wave and the lost line
    beats = [round(b - 0.04, 2) for b in EVEN]
    assert _ask(beats, {4.96}, marks=[4.97], lost=None, t_wave=0.0) == ([], []) and not TAKEN     # a piece of its QRS


def test_a_mark_in_an_uneven_rhythm_is_left_alone():
    """Without it the interval would not be two usual ones: an early beat at the join is not asked for a proof."""
    beats = [0.5, 1.4, 2.3, 3.2, 4.1, 6.9, 7.8, 8.7]
    assert _ask(beats, set(), marks=[5.0], silent=set()) == ([], []) and not TAKEN


WIDE = {n: [(4.90, 5.0)] if i < 6 else [(5.0, 5.09)] for i, n in enumerate(LEADS)}       # the whole QRS is gone


@pytest.mark.parametrize(("told", "proof"), [
    (WIDE, True), (None, False), ({n: [(4.985, 5.0)] for n in LEADS}, False), ({n: [(4.975, 5.0)] for n in LEADS}, True),
    ({n: [(4.90, 5.0)] for n in LEADS[:2]}, False), ({n: [(4.90, 5.0)] for n in LEADS[:3]}, True), ({n: [(4.90, 5.0)] for n in LEADS[6:9]}, True),
    ({n: [(4.0, 4.5)] for n in LEADS}, False)])
def test_the_t_wave_counts_only_where_the_line_is_lost(told, proof):
    """No piece of the QRS is left; the T is there; ``told``: what the digitiser says it lost. 20 ms in half of a column's leads."""
    beats = np.array([int(b * FS) for b in EVEN if b != 5.0])
    got = M._beats_at_joins(_page(EVEN, lost=WIDE), LEADS, SIX_BY_TWO, beats, FS, told)
    assert got == (([2500], [], []) if proof else ([], [], [5.0]))


def test_a_piece_of_the_qrs_is_proof_enough():
    assert _ask(EVEN, {5.0}, lost=None, t_wave=0.0) == ([5.0], [])


def test_another_wave_is_not_its_t():
    beats = [b for b in EVEN]
    x = _page(beats, silent={5.0})
    t = np.arange(5000) / FS
    rp = np.array([int(b * FS) for b in beats if b != 5.0])
    for shape in (-250 * np.exp(-0.5 * ((t - 5.28) / 0.04) ** 2), 60 * np.exp(-0.5 * ((t - 5.28) / 0.04) ** 2),
                  250 * np.exp(-0.5 * ((t - 5.15) / 0.02) ** 2)):                    # upside down, too low, elsewhere
        y = x.copy()
        y[6:] += shape
        assert M._beats_at_joins(y, LEADS, SIX_BY_TWO, rp, FS, LOST) == ([], [], [5.0])


def test_an_interval_of_three_seconds_stays_an_alert():
    beats = [0.45, 1.97, 3.48, 5.0, 6.52, 8.03]
    assert _ask(beats, {5.0}) == ([], [5.0])
    beats = [0.6, 2.06, 3.53, 5.0, 6.47, 7.94]                    # 2.94 s
    assert _ask(beats, {5.0}) == ([5.0], [])


@pytest.mark.parametrize(("missed", "windows"), [({2.3}, SIX_BY_TWO), ({5.0, 5.9}, SIX_BY_TWO), (set(), SIX_BY_TWO), ({5.0}, {}),
                                                 ({5.0}, SIX_BY_TWO | {"II": (0.0, 10.0)}),
                                                 ({5.0}, {k: v for k, v in SIX_BY_TWO.items() if k != "II"})],
                         ids=["a pause inside a column", "an interval of three", "nothing missed", "a recording", "II runs through", "II all along"])
def test_where_the_join_is_not_asked(missed, windows):
    assert _ask(EVEN, missed, windows=windows) == ([], [])


@pytest.mark.parametrize(("off", "asked"), [(0.05, True), (0.08, True), (0.14, False), (-0.05, True), (-0.08, True), (-0.14, False)])
def test_the_beat_must_stand_at_the_join(off, asked):
    beats = [round(b + off, 2) for b in EVEN if b + off < 9.6]
    put, doubt = _ask(beats, {round(5.0 + off, 2)})
    assert bool(put or doubt) is asked


@pytest.mark.parametrize(("gap", "asked"), [((4.0, 6.0), True), ((3.8, 6.2), False), ((4.35, 5.65), False), ((3.75, 5.8), False)])
def test_the_interval_is_two_usual_ones(gap, asked):
    """Usual ones of 0.9 s; the last is two of them in all, but its halves are 1.25 and 0.8."""
    a, b = gap
    beats = sorted([round(a - 0.9 * k, 2) for k in range(4) if a - 0.9 * k > 0.1] + [5.0] + [round(b + 0.9 * k, 2) for k in range(4) if b + 0.9 * k < 9.5])
    put, doubt = _ask(beats, {5.0})
    assert bool(put or doubt) is asked


def test_five_beats_are_needed():
    assert _ask([3.2, 4.1, 5.0, 5.9, 6.8], {5.0}) == ([], []) and _ask([2.3, 3.2, 4.1, 5.0, 5.9, 6.8], {5.0}) == ([5.0], [])


def test_photos_of_different_moments_are_not_joined_by_a_beat():
    assert _ask(EVEN, {5.0}, cuts=(5.0,)) == ([], [])


def test_a_silent_page_is_no_error():
    assert M._beats_at_joins(np.zeros((12, 5000)), LEADS, SIX_BY_TWO, np.array([int(b * FS) for b in EVEN if b != 5.0]), FS, LOST) == ([], [], [])


def test_every_join_of_a_page_of_four_columns():
    windows = {n: (2.5 * (i // 3), 2.5 * (i // 3) + 2.5) for i, n in enumerate(LEADS)}
    lost = {n: [(2.5 * (i // 3) + 2.45, 2.5 * (i // 3) + 2.5)] for i, n in enumerate(LEADS)}
    beats = [round(0.5 + 0.5 * k, 2) for k in range(19)]
    assert _ask(beats, {2.5, 7.5}, windows=windows, lost=lost)[0] == [pytest.approx(2.5, abs=0.035), pytest.approx(7.5, abs=0.035)]


def _sheet(at, *, silent=()):
    sig = generate_synthetic_ecg(heart_rate_bpm=60.0, noise_uv=3.0)
    beats = [round(at + 0.95 * k, 3) for k in range(-5, 6) if 0.15 < at + 0.95 * k < 9.6]
    sig.signal = _page(beats, silent=silent).astype("float32")
    sig.provenance.digitized, sig.provenance.lead_windows, sig.provenance.sample_mask = True, dict(SIX_BY_TWO), dict(LOST)
    return sig


def test_the_page_is_read_right_and_the_doctor_is_told(monkeypatch):
    r = run_pipeline(_sheet(4.98), mode="A")
    m = r.measurements
    assert m.heart_rate_bpm == pytest.approx(63.2, abs=1.0) and m.max_rr_ms < 1100 and m.join_beats_s == [pytest.approx(4.98, abs=0.05)]
    f = r.findings.by_code("column_join")
    assert "восстановлен" in f.label_ru and "5,0 с" in f.label_ru and "tiklandi" in f.label_uz
    assert "column_join" not in (r.causal_graph.implausible_flags or [])
    monkeypatch.setattr(M, "JOIN_BEAT", False)
    off = run_pipeline(_sheet(4.98), mode="A").measurements
    assert off.heart_rate_bpm < 58 or off.max_rr_ms > 1700, "the case does not test the rule"


def test_a_pause_on_the_join_keeps_its_findings(monkeypatch):
    r = run_pipeline(_sheet(4.98, silent={4.98}), mode="A")
    monkeypatch.setattr(M, "JOIN_BEAT", False)
    off = run_pipeline(_sheet(4.98, silent={4.98}), mode="A")
    assert r.findings.codes() - {"column_join"} == off.findings.codes() and r.measurements.heart_rate_bpm == off.measurements.heart_rate_bpm
    assert "настоящая пауза" in r.findings.by_code("column_join").label_ru and not off.findings.by_code("column_join")


def test_the_consistency_of_the_qrs_is_of_the_beats_seen(monkeypatch):
    got = []
    real = M._qrs_template_consistency
    monkeypatch.setattr(M, "_qrs_template_consistency", lambda sig, rp, fs: got.append(len(rp)) or real(sig, rp, fs))
    m = run_pipeline(_sheet(4.98), mode="A").measurements
    assert len(m.join_beats_s) == 1 and got == [len(m.r_peaks_samples) - 1]


def test_a_recording_is_not_touched(monkeypatch):
    monkeypatch.setattr(M, "_beats_at_joins", lambda *a: pytest.fail("asked of a recording"))
    assert "column_join" not in run_pipeline(generate_synthetic_ecg(heart_rate_bpm=63.0), mode="A").findings.codes()


def test_the_put_beat_is_drawn_apart(tmp_path):
    from cardiolens.outputs.waveform import render_waveform

    r = run_pipeline(_sheet(4.98), mode="A")
    svg = tmp_path / "x.svg"
    render_waveform(r, str(svg))
    assert "#b26a00" in svg.read_text()
