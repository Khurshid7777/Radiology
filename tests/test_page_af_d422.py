"""D422: on a page that prints lead II only in part the P waves are looked for in the beats that part shows. The blank rest used
to count as beats without a P wave, and one 6x2 page in five of patients without AF was read as fibrillation. A record and a
page with II along all of it are read as before."""

import importlib

import numpy as np
import pytest

from cardiolens import pipeline
from cardiolens.config import load_norms
from cardiolens.contracts.features import Measurements
from cardiolens.contracts.findings import Finding, FindingSet
from cardiolens.contracts.signal import Provenance, SignalRepresentation
from cardiolens.layer3_measure.atrial_map import conducted_p
from cardiolens.layer3_measure.measure import beats_shown, cut_windows
from cardiolens.layer4_findings import p_consistency as pc
from cardiolens.layer4_findings.rules import pr_findings
from cardiolens.pipeline import run_pipeline

measure_module = importlib.import_module("cardiolens.layer3_measure.measure")        # the package exports the function

FS = 500
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
SIX = {n: (5.0 * (i // 6), 5.0 * (i // 6) + 5.0) for i, n in enumerate(LEADS)}
THREE = {n: (2.5 * (i // 3), 2.5 * (i // 3) + 2.5) for i, n in enumerate(LEADS)}
PAGES = {None: None, "6x2": SIX, "6x2+II": {**SIX, "II": (0.0, 10.0)}, "3x4": THREE, "3x4+II": {**THREE, "II": (0.0, 10.0)},
         "3x4+V1": {**THREE, "V1": (0.0, 10.0)},
         "12x1": dict.fromkeys(LEADS, (0.0, 10.0)), "II last": {n: SIX[LEADS[(i + 6) % 12]] for i, n in enumerate(LEADS)}}
AF = {"atrial_fibrillation", "possible_atrial_fibrillation"}
UNEVEN = [780, 560, 1010, 700, 930, 610, 850, 1040, 640, 900, 720, 980, 590]        # an irregular rhythm, no pattern


def _ecg(rr_ms, page=None, p_wave=True, seed=0, p_uv=190):
    """Narrow beats with T waves; before each a P wave of one shape, or none and coarse waves of its own all along."""
    rng = np.random.default_rng(seed)
    t_r = np.cumsum([400, *rr_ms]) / 1000.0
    t_r = t_r[t_r < 9.7]
    tt = np.arange(10 * FS) / FS
    gain = dict(zip(LEADS, (.6, 1, .5, -.8, .3, .8, -.6, .5, .8, 1.1, 1, .8), strict=True))
    phase = np.cumsum(5.5 + 1.8 * np.interp(tt, np.arange(0, 10.2, .2), rng.normal(size=51))) / FS * 2 * np.pi
    x = rng.normal(0, 4.0, (12, len(tt)))
    for i, lead in enumerate(LEADS):
        wave = np.zeros(len(tt))
        for t in t_r:
            wave += 1000 * np.exp(-((tt - t) / 0.012) ** 2) + 220 * np.exp(-((tt - t - 0.27) / 0.05) ** 2)
            wave += p_uv * np.exp(-((tt - t + 0.16) / 0.022) ** 2) if p_wave else 0
        wave += 0 if p_wave else 70 * np.sin(phase)
        if PAGES[page]:
            a, b = PAGES[page][lead]
            wave[(tt < a) | (tt >= b)] = 0
        x[i] += gain[lead] * wave
    sig = SignalRepresentation(signal=x.astype(np.float32), sampling_rate_hz=FS, lead_names=list(LEADS), duration_s=10.0,
                               source="synthetic", provenance=Provenance(lead_windows=PAGES[page]))
    return sig, (t_r * FS).astype(int)


@pytest.mark.parametrize("page", [None, "6x2+II", "3x4+II", "12x1", "3x4", "3x4+V1"])
@pytest.mark.parametrize("lead", ["II", "V1", "V5"])
def test_with_lead_ii_all_along_or_in_a_short_column_every_beat_counts(page, lead):
    sig, rp = _ecg(UNEVEN, page)
    assert cut_windows(sig) == {}
    assert beats_shown(sig, lead, rp).all()


def test_a_cut_lead_shows_the_beats_of_its_part_with_their_p_waves():
    sig, _ = _ecg(UNEVEN, "6x2")
    r = np.array([0.1, 0.4, 4.9, 5.0, 5.1, 5.29, 5.31, 9.9]) * FS
    assert beats_shown(sig, "II", r).tolist() == [True] * 4 + [False] * 4        # from the page's own start: nothing before it
    assert beats_shown(sig, "V1", r).tolist() == [False] * 6 + [True] * 2        # its P wave must be printed too
    assert beats_shown(sig, "nowhere", r).all()


def test_a_part_that_reaches_the_edge_but_for_a_little_is_the_whole():
    for window, whole in (((0.25, 9.75), True), ((0.35, 10.0), False), ((0.0, 9.65), False)):
        sig, _ = _ecg(UNEVEN, "12x1")
        sig.provenance.lead_windows = {**PAGES["12x1"], "II": window}
        assert (cut_windows(sig) == {}) is whole


@pytest.mark.parametrize("page", ["6x2", "II last"])
def test_p_waves_are_counted_over_the_beats_lead_ii_shows(page):
    whole = run_pipeline(_ecg(UNEVEN)[0], mode="A").measurements
    cut = run_pipeline(_ecg(UNEVEN, page)[0], mode="A").measurements
    assert min(whole.p_onset_ratio, whole.p_wave_ratio) >= 0.9
    assert min(cut.p_onset_ratio, cut.p_wave_ratio) >= 0.8


@pytest.mark.parametrize("page", [None, "6x2"])
def test_a_wave_too_low_for_a_p_is_too_low_on_a_page_as_well(page):
    """13 % of the R height, under the limit of 15 %: the height was taken over the blank half too, came out low, and it passed."""
    assert run_pipeline(_ecg(UNEVEN, page, p_uv=130)[0], mode="A").measurements.p_wave_ratio <= 0.3


@pytest.mark.parametrize("page", [None, "6x2", "6x2+II", "II last"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_an_uneven_rhythm_with_p_waves_is_not_fibrillation(page, seed):
    codes = run_pipeline(_ecg(UNEVEN, page, seed=seed)[0], mode="A").findings.codes()
    assert not codes & AF


@pytest.mark.parametrize("page", [None, "6x2", "6x2+II"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_an_uneven_rhythm_without_p_waves_still_is(page, seed):
    codes = run_pipeline(_ecg(UNEVEN, page, p_wave=False, seed=seed)[0], mode="A").findings.codes()
    assert codes & AF


@pytest.mark.parametrize("chance", [pc.CHANCE_CORR, pc.CHANCE_KEEP])
def test_few_beats_are_scored_as_the_whole_record(chance):
    for own in (0.0, 0.2, 0.6, 1.0):
        few, many = (np.sqrt(own + (1 - own) * chance / n) for n in (5, 12))
        assert pc.as_of_beats(few, chance, 5, 12) == pytest.approx(many, abs=1e-9)
    assert pc.as_of_beats(0.31, chance, 12, 12) == 0.31
    assert pc.as_of_beats(-0.2, chance, 5, 12) == -0.2


def test_waves_that_do_not_repeat_score_the_same_with_few_beats():
    """What the two constants stand for, on drawn noise."""
    rng = np.random.default_rng(3)
    got = {n: [] for n in (5, 12)}
    for _ in range(150):
        x = rng.normal(0, 50, (12, 10 * FS))
        for n, scores in got.items():
            r = (np.linspace(0.5, 4.9 if n == 5 else 9.8, n) * FS).astype(int)
            if n == 5:
                r = np.concatenate([r, (np.linspace(5.4, 9.8, 7) * FS).astype(int)])
            sig = SignalRepresentation(signal=x.astype(np.float32), sampling_rate_hz=FS, lead_names=list(LEADS), duration_s=10.0,
                                       source="synthetic", provenance=Provenance(lead_windows=SIX if n == 5 else None))
            scores.append(pc.p_window_consistency(sig, r.tolist()))
    few, many = np.mean(got[5], axis=0), np.mean(got[12], axis=0)
    assert few == pytest.approx(many, abs=0.09)            # 0.40 and 0.53 before, against 0.26 and 0.34


def test_the_repeat_of_v1_is_asked_where_v1_is_printed():
    whole, rp = _ecg(UNEVEN)
    page, _ = _ecg(UNEVEN, "6x2")
    strip, _ = _ecg(UNEVEN, "6x2+II")
    want = pc.p_window_consistency(whole, rp.tolist(), lead="V1")
    assert pc.p_window_consistency(page, rp.tolist(), lead="V1") == pytest.approx(want, abs=0.1)
    assert pc.p_window_consistency(strip, rp.tolist(), lead="V1")[1] < want[1] - 0.06      # known, left as it was (D422)


def test_ink_outside_the_part_is_not_counted():
    """The reader says lead II ends at 5 s: whatever stands behind it is not lead II."""
    sig, _ = _ecg(UNEVEN)
    sig.provenance.lead_windows = SIX
    m = measure_module.measure(sig)
    assert m.p_wave_ratio == 1.0 and m.p_onset_ratio == 1.0


def test_too_few_beats_in_the_part_say_nothing():
    sig, rp = _ecg([1600] * 6, "6x2")
    assert 0 < beats_shown(sig, "II", rp).sum() < 4
    assert pc.p_window_consistency(sig, rp.tolist()) is None


def test_the_shape_of_a_conducted_p_is_asked_where_the_lead_is_printed(monkeypatch):
    sig, rp = _ecg(UNEVEN, "6x2")
    at = rp - int(0.16 * FS)
    monkeypatch.setattr("cardiolens.layer3_measure.p_cnn.p_peaks", lambda x, fs: at)
    leads = {n: sig.lead(n) for n in ("II", "V1")}
    blank, asked = conducted_p(leads, rp, FS), conducted_p(leads, rp, FS, cut_windows(sig))
    assert asked["share"] == blank["share"]
    assert min(asked["shape_ii"], asked["shape_v1"]) > 0.95
    assert min(blank["shape_ii"], blank["shape_v1"]) < 0.9


@pytest.mark.parametrize("page", ["6x2", "6x2+II"])
def test_the_pipeline_asks_the_shape_of_p_where_the_page_prints_it(monkeypatch, page):
    asked = {}
    monkeypatch.setattr("cardiolens.layer3_measure.atrial_map.conducted_p", lambda leads, rp, fs, windows=None: asked.update(w=windows))
    sig, rp = _ecg(UNEVEN, page)
    found = FindingSet(findings=[Finding(code="atrial_fibrillation", group="rhythm", label_ru="", label_uz="", confidence=0.7)])
    pipeline._withdraw_af_on_same_p(sig, Measurements(r_peaks_samples=rp.tolist()), found, [])
    assert asked["w"] == (SIX if page == "6x2" else {})


NORMS = load_norms("adult")


@pytest.mark.parametrize(("page", "beats", "spread", "named"), [
    ("6x2", 3, 12.0, True), ("6x2", 3, None, True), ("6x2", 2, None, False), ("6x2", None, None, False), ("6x2", 5, 39.0, True), ("6x2", 5, 41.0, False),
    ("6x2+II", 2, None, True), ("6x2+II", 9, 80.0, True), (None, 9, 80.0, True)])
def test_a_long_pr_of_a_cut_lead_is_named_only_when_its_beats_agree(page, beats, spread, named):
    m = Measurements(p_onset_ratio=0.8, p_wave_ratio=0.8, pr_beats=beats, pr_std_ms=spread)
    m.intervals.pr_ms = 240.0
    found = FindingSet()
    pr_findings(_ecg(UNEVEN, page)[0], m, NORMS, found)
    assert ("first_degree_av_block" in found.codes()) is named


def test_a_beat_of_half_blank_leads_does_not_correct_the_pr(monkeypatch):
    seen = []
    monkeypatch.setattr(measure_module, "_median_beat_p", lambda *a: seen.append(1))
    for page, times in (("6x2", 0), ("6x2+II", 1), (None, 1)):
        seen.clear()
        measure_module.measure(_ecg(UNEVEN, page)[0])
        assert len(seen) == times, page


def test_five_beats_do_not_tell_two_rhythms_apart(monkeypatch):
    """A P train over the five seconds of a cut lead made a critical "complete AV block" of a long PR (PTB-XL 1093, 17719)."""
    apart = {"rate_bpm": 100.0, "regular": 1.0, "pr_iqr_s": 0.3, "n_p": 12, "n_r": 8, "lead": "V1", "score": 1.0}
    monkeypatch.setattr(measure_module, "p_train", lambda *a: apart)
    slow = [1100] * 8
    assert measure_module.measure(_ecg(slow)[0]).av_dissociation is True
    assert measure_module.measure(_ecg(slow, "6x2+II")[0]).av_dissociation is True
    assert measure_module.measure(_ecg(slow, "6x2")[0]).av_dissociation is False


# --- the reviewer's breaks that the tests above let through --------------------------------------------------

def test_the_part_must_be_five_seconds_long():
    """The reader gives 3.9-4.8 s on some screens: those are read as before."""
    sig, _ = _ecg(UNEVEN, "6x2")
    for end, cut in ((5.0, True), (4.99, False), (4.0, False)):
        sig.provenance.lead_windows = {**SIX, "II": (0.0, end)}
        assert bool(cut_windows(sig)) is cut, end


def test_a_record_is_scored_on_its_own_beats():
    """The first beat has no room for its P wave: the score is that of the others, not corrected for one beat fewer."""
    sig, rp = _ecg(UNEVEN, p_wave=False)
    early = [int(0.1 * FS), *rp.tolist()]
    assert pc.p_window_consistency(sig, early) == pc.p_window_consistency(sig, rp.tolist())


SLOW_FIRST = [1050, 1080, 1010, 1060, 640, 600, 620, 590, 610, 600, 620]       # five beats in the first half, seven or more after


def test_pr_of_a_cut_lead_comes_from_the_beats_it_shows():
    sig, rp = _ecg(SLOW_FIRST, "6x2")
    shown = int(beats_shown(sig, "II", rp).sum())
    assert 2 * shown < len(rp)
    m = measure_module.measure(sig)
    assert m.pr_beats == shown and not any("PR from dwt" in n for n in m.notes)      # 5 of 5 found: no reason to fall back


def test_the_rough_pr_is_asked_of_the_same_beats(monkeypatch):
    sig, rp = _ecg(SLOW_FIRST, "6x2")
    monkeypatch.setattr(measure_module, "refine_p_onsets", lambda *a, **k: np.full(len(rp), np.nan))
    m = measure_module.measure(sig)
    assert any("PR from dwt" in n for n in m.notes)
    assert 0 < m.pr_beats <= int(beats_shown(sig, "II", rp).sum())


def test_the_width_of_p_comes_from_the_beats_the_lead_shows():
    """Behind 5 s the ink of "lead II" has P waves twice as wide."""
    sig, rp = _ecg(SLOW_FIRST)
    want = measure_module.measure(_ecg(SLOW_FIRST, "6x2")[0]).p_wave_duration_ms
    tt = np.arange(10 * FS) / FS
    for r in rp[rp > 5.2 * FS]:
        sig.signal[1] += (190 * np.exp(-((tt - r / FS + 0.18) / 0.05) ** 2)).astype(np.float32)
    sig.provenance.lead_windows = SIX
    assert measure_module.measure(sig).p_wave_duration_ms == pytest.approx(want, abs=12)


def test_another_rhythm_lead_is_asked_of_its_own_part(monkeypatch):
    sig, rp = _ecg(SLOW_FIRST, "6x2")
    monkeypatch.setattr(measure_module, "_pick_rhythm_lead", lambda s: LEADS.index("V5"))
    m = measure_module.measure(sig)
    assert m.p_onset_ratio >= 0.8 and m.p_wave_ratio >= 0.8
    assert m.pr_beats > int(beats_shown(sig, "II", rp).sum())

