"""D421: of a printed page a beat is judged only in the leads printed around it (the chest leads first), so an early narrow
beat is no longer "ventricular" because V1 and V5 are blank at its time, and a ventricular run that fills a column of the page
does not become its "normal" beat; a full record is judged as before."""

from itertools import pairwise

import numpy as np
import pytest

from cardiolens.arrhythmia import beats as B
from cardiolens.contracts.signal import Provenance, SignalRepresentation

FS = 500
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
COLUMNS = {n: (2.5 * (i // 3), 2.5 * (i // 3) + 2.5) for i, n in enumerate(LEADS)}
PAGES = {"3x4+II": {**COLUMNS, "II": (0.0, 10.0)}, "3x4+V5": {**COLUMNS, "V5": (0.0, 10.0)}, "3x4": COLUMNS,
         "3x4+V1": {**COLUMNS, "V1": (0.0, 10.0)}, "12x1 cut": dict.fromkeys(LEADS, (0.0, 9.0)),
         "6x2+II": {**{n: (5.0 * (i // 6), 5.0 * (i // 6) + 5.0) for i, n in enumerate(LEADS)}, "II": (0.0, 10.0)},
         "6x2": {n: (5.0 * (i // 6), 5.0 * (i // 6) + 5.0) for i, n in enumerate(LEADS)}, "12x1": dict.fromkeys(LEADS, (0.0, 10.0)),
         "3x4+II,V1,V5": {**COLUMNS, "II": (0.0, 10.0), "V1": (0.0, 10.0), "V5": (0.0, 10.0)}}
STEP = {"NN": 800, "NV": 450, "VV": 380, "VN": 1100}


def _record(rr_ms, wide=(), wide_in=LEADS, page=None, first_ms=400):
    """Narrow beats, the beats ``wide`` broad and inverted in the leads ``wide_in``; ``page`` blanks what it does not print."""
    t_r = np.cumsum([first_ms, *rr_ms]) / 1000.0
    n = 10 * FS
    tt = np.arange(n) / FS
    x = np.random.default_rng(0).normal(0, 1.0, (12, n))          # what a filter leaves where nothing is printed
    for i, lead in enumerate(LEADS):
        wave = np.zeros(n)
        for k, t in enumerate(t_r):
            if k in wide and lead in wide_in:
                wave += 900 * (np.exp(-((tt - t + 0.03) / 0.03) ** 2) - np.exp(-((tt - t - 0.04) / 0.03) ** 2))
            else:
                wave += 1000 * np.exp(-((tt - t) / 0.012) ** 2) + 120 * np.exp(-((tt - t + 0.16) / 0.02) ** 2)
        if page:
            a, b = PAGES[page][lead]
            wave[(tt < a) | (tt >= b)] = 0
        x[i] += wave
    sig = SignalRepresentation(signal=x.astype(np.float32), sampling_rate_hz=FS, lead_names=list(LEADS), duration_s=10.0,
                               source="synthetic", provenance=Provenance(lead_windows=PAGES[page] if page else None))
    return sig, (t_r * FS).astype(int)


def _early(at, post):
    """Eleven beats of 800 ms, the beat ``at`` 240 ms early."""
    rr = [800] * 11
    rr[at - 1], rr[at] = 560, post
    return rr


@pytest.mark.parametrize("page", [None, "3x4+II", "6x2+II"])
@pytest.mark.parametrize("at", [2, 4, 5, 8, 10])
def test_an_early_narrow_beat_is_supraventricular_wherever_it_is_printed(page, at):
    sig, rp = _record(_early(at, 900), page=page)
    assert B.detect_pvc_beats(sig, rp, FS) == []
    assert B.detect_pac_beats(sig, rp, FS) == [at]


@pytest.mark.parametrize("page", [None, "3x4+II", "6x2+II"])
@pytest.mark.parametrize("at", [2, 4, 5, 8, 10])
def test_a_wide_early_beat_is_still_ventricular(page, at):
    sig, rp = _record(_early(at, 1040), wide={at}, page=page)
    assert B.detect_pvc_beats(sig, rp, FS) == [at]


def _plan(kinds, page=None, wide_in=LEADS):
    """A rhythm written as letters: N a beat of the patient's own, V a ventricular one."""
    rr = [STEP[a + b] for a, b in pairwise(kinds)]
    keep = 1 + sum(np.cumsum([400, *rr])[1:] < 9700)
    sig, rp = _record(rr[:keep - 1], wide={k for k in range(keep) if kinds[k] == "V"}, wide_in=wide_in, page=page)
    return sig, rp, [k for k in range(keep) if kinds[k] == "V"]


def _judged(sig, rp):
    ok = list(range(len(rp)))
    shapes = B._Shapes(sig, rp, ok, FS)
    return shapes, shapes.template()


@pytest.mark.parametrize("page", ["3x4+II", "6x2+II", "6x2", "12x1"])
@pytest.mark.parametrize("before", [2, 3, 4, 5, 6, 7])
def test_a_run_of_five_is_found_wherever_it_stands(page, before):
    """In a 3x4 page it fills a column: there is not one normal beat to compare with, the strip tells it."""
    sig, rp, wide = _plan("N" * before + "V" * 5 + "N" * 8, page)
    assert [(a, n) for a, n, _ in B.detect_ventricular_runs(sig, rp, FS)] == [(before, 5)]
    assert not set(B.detect_pac_beats(sig, rp, FS)) & set(wide)


@pytest.mark.parametrize("page", ["3x4+II", "6x2+II"])
def test_a_run_the_strip_does_not_show_is_found_beside_one_beat_in_time(page):
    """The narrowest beats of II are then as many ventricular ones as the patient's own: only those in time are asked."""
    sig, rp, _ = _plan("NNNN" + "V" * 5 + "N" * 6, page, wide_in=[n for n in LEADS if n != "II"])
    assert [(a, n) for a, n, _ in B.detect_ventricular_runs(sig, rp, FS)] == [(4, 5)]


def test_a_run_is_heard_in_the_group_of_leads_that_shows_it():
    """V1 and V2 show it, V3 and II do not: on the average no beat would be unlike enough."""
    sig, rp, wide = _plan("N" * 7 + "V" * 3 + "N" * 6, "3x4+II", wide_in=["V1", "V2"])
    shapes, tmpl = _judged(sig, rp)
    assert all(shapes.alike(k, tmpl) > B._RUN_CORR_CORE > shapes.alike(k, tmpl, min) for k in wide)
    assert [(a, n) for a, n, _ in B.detect_ventricular_runs(sig, rp, FS)] == [(7, 3)]


@pytest.mark.parametrize("after", [2, 0])
def test_a_run_has_no_beats_in_time(after):
    """Bigeminy whose narrow beats of the chest column are unlike too (AF with a bundle branch block): the mean step is fast."""
    rr = [800] * 6 + [450, 430, 760, 430, 760] + [900, 800][:after]              # after = 0: the page ends on it
    for page, found in ((None, [(7, 5)]), ("6x2+II", [])):
        sig, rp = _record(rr, wide={7, 8, 9, 10, 11}, page=page)
        assert np.mean(rr[7:11]) < B._RUN_MAX_RR_MS and [(a, n) for a, n, _ in B.detect_ventricular_runs(sig, rp, FS)] == found


@pytest.mark.parametrize("page", ["3x4+II", "6x2+II", "6x2", "12x1", "12x1 cut"])
@pytest.mark.parametrize("before", [3, 5, 7])
def test_a_run_with_a_missed_complex_or_one_pause_is_still_a_run(page, before):
    """One step twice as long is no beat in time: the alarm must not hang on every R mark of the run."""
    sig, rp, _ = _plan("N" * before + "V" * 5 + "N" * 8, page)
    assert [(a, n) for a, n, _ in B.detect_ventricular_runs(sig, np.delete(rp, before + 2), FS)] == [(before, 4)]
    rr = [800] * (before - 1) + [450, 380, 380, 760, 380, 1100] + [800] * 8
    keep = sum(np.cumsum([400, *rr])[1:] < 9700)
    sig, rp = _record(rr[:keep], wide=set(range(before, before + 5)), page=page)
    assert [(a, n) for a, n, _ in B.detect_ventricular_runs(sig, rp, FS)] == [(before, 5)]


def test_steady_forgives_one_double_step_only():
    assert B._steady(np.array([400, 420, 800])) == 420 and B._steady(np.array([400, 800, 820])) == 820
    assert B._steady(np.array([400, 420, 600])) == 600 and B._steady(np.array([400, 420, 1300])) == 1300
    assert B._steady(np.array([400, 800])) == 800                                   # of two steps none is the odd one


def test_without_a_strip_one_beat_is_no_measure():
    """The columns of such a page show one beat in time beside the early ones, and nothing tells whether it is the usual one."""
    sig, rp, _ = _plan("NNN" + "V" * 5 + "N" * 6, "3x4")
    shapes, tmpl = _judged(sig, rp)
    assert [k for k in sorted(shapes.in_time) if shapes.seen["aVF"][k]] == [] and "aVF" not in tmpl
    sig, rp, _ = _plan("NNNN" + "V" * 4 + "N" * 6, "3x4")
    shapes, tmpl = _judged(sig, rp)
    assert [k for k in sorted(shapes.in_time) if shapes.seen["aVF"][k]] == [3] and "aVF" not in tmpl
    assert B.detect_ventricular_runs(sig, rp, FS) == []


def test_without_a_strip_a_beat_like_the_one_in_time_makes_it_the_measure():
    """The pauses of trigeminy raise the usual cycle: of the first column one beat is left in time, and three look like it."""
    sig, rp, wide = _plan("NNV" * 5, "6x2")
    shapes, tmpl = _judged(sig, rp)
    assert [k for k in sorted(shapes.in_time) if shapes.seen["I"][k]] == [3] and "I" in tmpl
    assert B.detect_pvc_beats(sig, rp, FS) == [k for k in wide if k < len(rp) - 1]


@pytest.mark.parametrize("lead", ["V1", "V5"])
def test_v1_or_v5_alone_does_not_make_a_run(lead):
    """Under it no beat in time is printed: the strip is all there is, and it shows the aberrant beats of AF as ventricular."""
    sig, rp, wide = _plan("NNNNNN" + "V" * 7 + "N" * 3, f"3x4+{lead}")
    shapes, tmpl = _judged(sig, rp)
    assert [lead] in [shapes.leads_at(k, tmpl) for k in wide]
    assert B.detect_ventricular_runs(sig, rp, FS) == []
    assert B.detect_pvc_beats(sig, rp, FS) == wide[-1:]


def test_in_time_is_told_by_the_upper_quartile():
    sig, rp = _record([800, 800, 680, 800, 800, 800, 760, 800, 800, 800], page="3x4+II")
    assert _judged(sig, rp)[0].in_time == {1, 2, 4, 5, 6, 7, 8, 9, 10}              # 0.85 of the cycle is early, 0.95 is not
    sig, rp, wide = _plan("NV" * 8, "3x4+II")                                       # the median cycle would be the short one
    assert not _judged(sig, rp)[0].in_time & set(wide)


def test_a_strip_may_miss_a_beat_or_two():
    sig, rp = _record(_early(8, 1040), wide={8}, page="3x4+II")
    sig.signal[1, int(9.0 * FS):] = 0
    shapes, _ = _judged(sig, rp)
    assert not shapes.seen["II"].all() and shapes.strip == ["II"] and B.detect_pvc_beats(sig, rp, FS) == [8]


def test_a_beat_somewhat_like_the_strip_does_not_speak_for_its_column():
    """As the slow rhythm above, but in II its beats are 0.8 alike: near, and not the patient's own."""
    slow = {9, 10, 11}
    sig, rp = _record([800] * 11, wide=slow, wide_in=[n for n in LEADS if n != "II"], page="3x4+II", first_ms=550)
    t = np.arange(10 * FS) / FS
    for k in slow:
        sig.signal[1] += (500 * np.exp(-((t - rp[k] / FS - 0.045) / 0.03) ** 2)).astype(np.float32)
    shapes, tmpl = _judged(sig, rp)
    assert all(0.72 < B._corr(shapes.segs["II"][k], tmpl["II"]) < 0.88 for k in slow) and "V5" not in tmpl


def test_two_leads_are_enough_for_a_supraventricular_beat():
    sig, rp = _record(_early(10, 900), page="3x4+II")
    for n in ("V5", "V6"):
        sig.signal[LEADS.index(n)] = 0
    shapes, tmpl = _judged(sig, rp)
    assert shapes.leads_at(10, tmpl) == ["II", "V4"] and B.detect_pac_beats(sig, rp, FS) == [10]


def test_a_flat_limb_lead_has_no_say():
    sig, rp = _record(_early(2, 900), page="3x4+II")
    sig.signal[0, :int(2.5 * FS)] = np.random.default_rng(1).normal(0, 20.0, int(2.5 * FS))
    shapes, tmpl = _judged(sig, rp)
    assert abs(B._corr(shapes.segs["I"][2], tmpl["I"])) < 0.5 and shapes.alike(2, tmpl) > 0.95


def test_a_page_with_no_blank_under_a_beat_is_read_as_a_record():
    """II, V1 and V5 printed all along: nothing to correct. One beat past the end of a trace, and it is a page again."""
    for page, as_page in (("12x1", False), ("12x1 cut", True), ("3x4+II", True)):
        sig, rp = _record(_early(8, 1040), wide={8}, page=page)
        shapes, _ = _judged(sig, rp)
        assert shapes.page == as_page and (shapes.leads == ["II", "V1", "V5"]) != as_page
        assert B.detect_pvc_beats(sig, rp, FS) == [8]


@pytest.mark.parametrize("page", ["3x4+II", "6x2+II"])
@pytest.mark.parametrize("before", [5, 6, 7])
def test_a_bigeminy_of_the_last_columns_is_ventricular(page, before):
    sig, rp, wide = _plan("N" * before + "VN" * 5, page)
    inner = [k for k in wide if k < len(rp) - 1]
    assert B.detect_pvc_beats(sig, rp, FS) == inner and B.detect_pac_beats(sig, rp, FS) == []


@pytest.mark.parametrize("page", ["3x4+II", "6x2+II"])
def test_bigeminy_from_the_first_beat_and_trigeminy(page):
    for kinds in ("NV" * 8, "N" + "NNV" * 5):
        sig, rp, wide = _plan(kinds, page)
        assert B.detect_pvc_beats(sig, rp, FS) == [k for k in wide if k < len(rp) - 1]


@pytest.mark.parametrize("page", ["3x4+II", "6x2+II"])
def test_couplets(page):
    for before in (3, 5, 7):
        sig, rp, wide = _plan("N" * before + "VV" + "N" * 8, page)
        assert B.detect_ventricular_couplets(sig, rp, FS) == [rp[before]] and wide == [before, before + 1]


def test_the_chest_leads_are_heard_where_the_strip_shows_nothing():
    """V1-V6 first, the rest as needed (the owner's word): the strip shows this beat like the others, the chest does not."""
    sig, rp = _record(_early(8, 1040), wide={8}, wide_in=LEADS[6:], page="6x2+II")
    assert B.detect_pvc_beats(sig, rp, FS) == [8]


def test_the_strip_is_heard_beside_the_chest():
    sig, rp = _record(_early(8, 1040), wide={8}, wide_in=LEADS[:6], page="6x2+II")
    assert B.detect_pvc_beats(sig, rp, FS) == [8]


def test_the_other_limb_leads_are_heard_where_no_chest_lead_is_printed():
    odd = ("I", "III", "aVR", "aVL", "aVF")
    sig, rp = _record(_early(4, 1040), wide={4}, wide_in=odd, page="3x4+II")
    assert B.detect_pvc_beats(sig, rp, FS) == [4]
    sig, rp = _record(_early(4, 1040), wide={4}, wide_in=odd, page="12x1 cut")   # ... and not beside the whole chest
    assert B.detect_pvc_beats(sig, rp, FS) == []


def test_one_lead_alone_does_not_make_a_beat_supraventricular():
    """A run that fills the column and looks in II like the patient's own beats: nothing on the page says what it is."""
    sig, rp, wide = _plan("NNN" + "V" * 5 + "N" * 6, "3x4+II", wide_in=[n for n in LEADS if n != "II"])
    shapes, tmpl = _judged(sig, rp)
    assert [shapes.leads_at(k, tmpl) for k in wide[1:4]] == [["II"]] * 3
    assert not set(B.detect_pac_beats(sig, rp, FS)) & set(wide)


def test_the_dominant_beat_of_a_column_is_not_its_majority():
    sig, rp, wide = _plan("NNNNNN" + "VN" * 5, "3x4+II")
    shapes, tmpl = _judged(sig, rp)
    assert sum(shapes.seen["V4"][k] for k in wide) >= 1
    assert all(shapes.alike(k, tmpl) < 0.5 for k in wide) and all(shapes.alike(k, tmpl) > 0.95 for k in range(len(rp)) if k not in wide)
    ectopic = shapes.template(wide)                                  # asked for the wrong beats it answers of them
    assert all(shapes.alike(k, ectopic) > 0.95 for k in wide)


def test_a_slow_ventricular_rhythm_that_fills_a_column_is_not_its_dominant_beat():
    """Its beats come in time; only the strip, which shows the other columns too, says whose they are."""
    slow = {9, 10, 11}
    sig, rp = _record([800] * 11, wide=slow, page="3x4+II", first_ms=550)
    shapes, tmpl = _judged(sig, rp)
    assert [k for k in range(len(rp)) if shapes.seen["V5"][k]] == [9, 10, 11] and slow <= shapes.in_time
    assert shapes.strip == ["II"] and "V5" not in tmpl
    assert all(shapes.alike(k, tmpl) < 0.5 for k in slow) and all(shapes.alike(k, tmpl) > 0.95 for k in range(9))


def test_widths_of_a_page_are_those_of_the_strip():
    sig, rp = _record(_early(8, 1040), wide={8}, wide_in=LEADS[6:], page="6x2+II")
    shapes, _ = _judged(sig, rp)
    assert shapes.strip == ["II"] and np.ptp(shapes.widths(FS)) < 10          # wide in the chest only: II does not show it
    assert np.array_equal(shapes.widths(FS), B._beat_widths(shapes.segs, ["II"], FS))


def test_without_a_strip_a_beat_printed_nowhere_in_full_is_not_judged():
    sig, rp = _record(_early(3, 1040), wide={3}, page="3x4", first_ms=320)       # beat 3 straddles two columns
    assert rp[3] / FS == pytest.approx(2.48)
    shapes, tmpl = _judged(sig, rp)
    assert shapes.leads_at(3, tmpl) == [] and np.isnan(shapes.alike(3, tmpl)) and np.isinf(shapes.widths(FS)).all()
    assert B.detect_pvc_beats(sig, rp, FS) == [] and B.detect_pac_beats(sig, rp, FS) == []
    assert B.detect_ventricular_runs(sig, rp, FS) == []


@pytest.mark.parametrize("page", ["3x4+II", "6x2+II"])
def test_a_run_is_ventricular_by_its_shape_not_by_blank_leads(page):
    narrow, rp = _record([800, 800, 800, 430, 430, 430, 430, 900, 800, 800, 800], page=page)
    assert B.detect_ventricular_runs(narrow, rp, FS) == [] and B.detect_pvc_beats(narrow, rp, FS) == []


@pytest.mark.filterwarnings("error")
def test_a_trace_that_ends_before_its_window_is_not_asked():
    sig, rp = _record(_early(8, 1040), wide={8}, page="6x2+II")
    for n in ("V2", "V5"):
        sig.signal[LEADS.index(n), int(6.0 * FS):] = 0
    shapes, tmpl = _judged(sig, rp)
    assert not {"V2", "V5"} & set(shapes.leads_at(8, tmpl)) and B.detect_pvc_beats(sig, rp, FS) == [8]


def test_a_full_record_is_judged_over_ii_v1_v5_as_before():
    sig, rp = _record(_early(8, 1040), wide={8})
    shapes, half = B._Shapes(sig, rp, list(range(len(rp))), FS), int(B._PVC_HALF_S * FS)
    tmpl = shapes.template()
    assert shapes.leads == ["II", "V1", "V5"]
    for k in range(len(rp)):
        by_hand = np.mean([np.corrcoef(sig.lead(n)[rp[k] - half:rp[k] + half].astype(float),
                                       np.median([sig.lead(n)[r - half:r + half].astype(float) for r in rp], axis=0))[0, 1]
                           for n in ("II", "V1", "V5")])
        assert shapes.alike(k, tmpl) == by_hand
    assert B.detect_pvc_beats(sig, rp, FS) == [8]


def _torn(sig, rp, leads, ms, beats=None):
    """The page as a scanner reads it: ``ms`` missing (bridged) at the R of the beats, in ``leads``."""
    w = ms / 2000.0
    sig.provenance.sample_mask = {n: [(r / FS - w, r / FS + w) for k, r in enumerate(rp) if beats is None or k in beats] for n in leads}
    return sig


@pytest.mark.parametrize("leads", [("I",), ("V1",), ("V2",), ("V3", "V6"), ("II",), ("aVL", "V2")])
@pytest.mark.parametrize("at", [2, 4, 8, 10])
def test_a_millimetre_gap_in_one_lead_does_not_silence_its_column(leads, at):
    sig, rp = _record(_early(at, 1040), wide={at}, page="6x2")
    assert B.detect_pvc_beats(_torn(sig, rp, leads, 20), rp, FS) == [at]


@pytest.mark.parametrize(("at", "lost"), [(2, "I"), (2, "II"), (8, "V1"), (8, "V2")])
def test_a_beat_is_judged_in_the_leads_that_were_read(at, lost):
    """Half of the QRS of every beat lost in one lead, the column's first or another: it has no say, the others have."""
    sig, rp = _record(_early(at, 1040), wide={at}, page="6x2")
    shapes, tmpl = _judged(_torn(sig, rp, (lost,), 100), rp)
    assert lost not in shapes.leads_at(at, tmpl)
    assert len(shapes.leads_at(at, tmpl)) == 5
    assert B.detect_pvc_beats(sig, rp, FS) == [at]


@pytest.mark.parametrize(("ms", "seen"), [(20, True), (38, True), (46, False), (100, False)])
def test_how_much_of_a_qrs_may_be_missing(ms, seen):
    sig, rp = _record([800] * 11, page="6x2")
    assert B._seen(_torn(sig, rp, ("V2",), ms), "V2", rp, FS // 10, FS)[8:].all() == seen
    half = _torn(_record([800] * 11, page="6x2")[0], rp, ("V2",), ms / 2)                    # two gaps in one QRS add up
    half.provenance.sample_mask["V2"] = [g for a, b in half.provenance.sample_mask["V2"] for g in ((a - 0.03, b - 0.03), (a + 0.03, b + 0.03))]
    assert B._seen(half, "V2", rp, FS // 10, FS)[8:].all() == seen


@pytest.mark.parametrize("page", ["12x1", "3x4+II,V1,V5"])
def test_gaps_do_not_turn_a_page_with_ii_v1_v5_all_along_into_a_cut_one(page):
    """It is read by the rule of a record, whatever the scanner missed: a gap once made a critical alarm of three beats."""
    sig, rp = _record(_early(4, 900), page=page)
    shapes, _ = _judged(_torn(sig, rp, ("II", "V1", "V5"), 60, beats={3, 6}), rp)
    assert not shapes.page
    assert shapes.leads == ["II", "V1", "V5"]


def test_a_beat_at_the_very_start_does_not_either():
    sig, rp = _record([800] * 11, page="12x1", first_ms=120)
    assert not _judged(sig, rp)[0].page


@pytest.mark.parametrize("lead", ["aVL", "V3"])
def test_a_lead_left_off_does_not_silence_its_column(lead):
    at = 2 if lead == "aVL" else 8
    sig, rp = _record(_early(at, 1040), wide={at}, page="6x2")
    sig.signal[list(LEADS).index(lead)] = 0.0
    assert B.detect_pvc_beats(sig, rp, FS) == [at]


def test_a_torn_lead_has_no_say_in_which_beats_are_alike():
    sig, rp = _record([800] * 11, page="6x2")
    _torn(sig, rp, ("V2",), 100, beats={9})
    sig.signal[LEADS.index("V2"), rp[9] - 50:rp[9] + 50] = np.linspace(400, -400, 100)          # what bridged the gap
    shapes, tmpl = _judged(sig, rp)
    chest = {n: t for n, t in tmpl.items() if n[0] == "V"}
    assert len(chest) == 6
    assert shapes._like(chest, range(len(rp))) == [k for k in range(len(rp)) if 5.15 <= rp[k] / FS <= 9.85]


def test_a_lead_with_nothing_but_the_filter_s_residue_shows_no_beat():
    sig, rp = _record([800] * 11, page="6x2")
    sig.signal[LEADS.index("V3")] = np.random.default_rng(1).normal(0, 1e-3, sig.signal.shape[1])
    assert not B._seen(sig, "V3", rp, FS // 10, FS).any()
    assert B._seen(sig, "V4", rp, FS // 10, FS).any()


@pytest.mark.parametrize(("ratio", "steady"), [(1.55, False), (1.65, True), (2.35, True), (2.45, False)])
def test_which_long_step_of_a_run_is_a_missed_beat(ratio, steady):
    rr = np.array([400.0, 400.0, 400.0 * ratio, 400.0])
    assert B._steady(rr) == pytest.approx(400.0 if steady else 400.0 * ratio)
