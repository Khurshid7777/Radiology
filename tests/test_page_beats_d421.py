"""D421: of a printed page a beat is judged only in the leads printed around it (the chest leads first), so an early narrow
beat is no longer "ventricular" because V1 and V5 are blank at its time; a full record is judged as before."""

import numpy as np
import pytest

from cardiolens.arrhythmia import beats as B
from cardiolens.contracts.signal import Provenance, SignalRepresentation

FS = 500
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
COLUMNS = {n: (2.5 * (i // 3), 2.5 * (i // 3) + 2.5) for i, n in enumerate(LEADS)}
PAGES = {"3x4+II": {**COLUMNS, "II": (0.0, 10.0)}, "3x4": COLUMNS,
         "6x2+II": {**{n: (5.0 * (i // 6), 5.0 * (i // 6) + 5.0) for i, n in enumerate(LEADS)}, "II": (0.0, 10.0)}}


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


def test_the_chest_leads_decide_where_they_are_printed():
    """V1-V6 first, the rest as needed (the owner's word): the strip shows this beat like the others, the chest does not."""
    sig, rp = _record(_early(8, 1040), wide={8}, wide_in=LEADS[6:], page="6x2+II")
    assert B.detect_pvc_beats(sig, rp, FS) == [8]
    shapes = B._Shapes(sig, rp, list(range(len(rp))), FS)
    assert shapes.leads_at(8, shapes.template()) == list(LEADS[6:])
    assert shapes.leads_at(2, shapes.template()) == ["II"]          # no chest lead there: the rhythm strip


def test_without_a_strip_a_beat_printed_nowhere_in_full_is_not_judged():
    sig, rp = _record(_early(3, 1040), wide={3}, page="3x4", first_ms=320)       # beat 3 straddles two columns
    assert rp[3] / FS == pytest.approx(2.48)
    shapes = B._Shapes(sig, rp, list(range(len(rp))), FS)
    assert shapes.leads_at(3, shapes.template()) == [] and np.isnan(shapes.alike(3, shapes.template()))
    assert B.detect_pvc_beats(sig, rp, FS) == [] and B.detect_pac_beats(sig, rp, FS) == []
    assert B.detect_ventricular_runs(sig, rp, FS) == []


@pytest.mark.parametrize("page", ["3x4+II", "6x2+II"])
def test_a_run_is_ventricular_by_its_shape_not_by_blank_leads(page):
    rr = [800, 800, 800, 430, 430, 430, 430, 900, 800, 800, 800]
    narrow, rp = _record(rr, page=page)
    assert B.detect_ventricular_runs(narrow, rp, FS) == []
    wide, rp = _record(rr, wide={4, 5, 6, 7}, page=page)
    assert [n for _, n, _ in B.detect_ventricular_runs(wide, rp, FS)] == [4]


def test_a_mark_beside_the_qrs_is_not_an_extrasystole(monkeypatch):
    sig, rp = _record([800] * 11, page="6x2+II")
    rp[8] -= int(0.12 * FS)                                          # the mark ahead of the QRS of a beat that is in time
    assert B.detect_pvc_beats(sig, rp, FS) == []
    with monkeypatch.context() as m:
        m.setattr(B._Shapes, "mark_off", lambda self, k, tmpl: False)
        assert B.detect_pvc_beats(sig, rp, FS) == [8]                # what the mark alone would have made of it
    wide, rp = _record(_early(8, 1040), wide={8}, page="6x2+II")
    rp[8] -= int(0.05 * FS)
    assert B.detect_pvc_beats(wide, rp, FS) == [8]                   # a ventricular beat has no such QRS beside it


def test_a_full_record_is_judged_over_ii_v1_v5_as_before():
    sig, rp = _record(_early(8, 1040), wide={8})
    ok = list(range(len(rp)))
    shapes, half = B._Shapes(sig, rp, ok, FS), int(B._PVC_HALF_S * FS)
    tmpl = shapes.template()
    assert shapes.leads == ["II", "V1", "V5"] and not shapes.mark_off(5, tmpl)      # mark_off: pages only
    for k in ok:
        by_hand = np.mean([np.corrcoef(sig.lead(n)[rp[k] - half:rp[k] + half].astype(float),
                                       np.median([sig.lead(n)[r - half:r + half].astype(float) for r in rp], axis=0))[0, 1]
                           for n in ("II", "V1", "V5")])
        assert shapes.alike(k, tmpl) == by_hand
    assert B.detect_pvc_beats(sig, rp, FS) == [8]
