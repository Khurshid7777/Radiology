"""SD-060: the rhythm strip against the panels recorded at the same time."""

import numpy as np
import pytest

from cardiolens.layer1_ingestion import generate_synthetic_ecg
from ecgscan.contract import Trace
from ecgscan.contract.cardiolens_adapter import to_signal_representation
from ecgscan.contract.models import RHYTHM_MISMATCH
from ecgscan.validate import rhythm_check, strip_is_another, strip_is_its_lead, strip_misses

FS = 500.0


@pytest.fixture(scope="module")
def mv():
    from ecgscan.bench.sources import derive_limb_leads

    s = generate_synthetic_ecg(heart_rate_bpm=72, seed=9)
    return derive_limb_leads({n: s.lead(n).astype(np.float64) / 1000.0 for n in s.lead_names})


def _panels(mv):
    cols = (("I", "II", "III"), ("aVR", "aVL", "aVF"), ("V1", "V2", "V3"), ("V4", "V5", "V6"))
    out = {}
    for c, leads in enumerate(cols):
        a, b = int(c * 2.5 * FS), int((c + 1) * 2.5 * FS)
        for ld in leads:
            out[ld] = Trace.from_array(mv[ld][a:b], start_s=c * 2.5, fs=FS, lead=ld, quality=1.0)
    return out


def test_a_faithful_strip_agrees_with_panel_ii_and_goldberger(mv):
    checks = rhythm_check(_panels(mv), Trace.from_array(mv["II"], start_s=0, fs=FS, lead="II", quality=1.0), FS)
    assert set(checks) == {"panel_II", "aVF_aVR"} and max(checks.values()) < 0.1


def test_a_strip_out_of_step_with_the_panels_is_unrelated(mv):
    """Glare read a strip that has nothing to do with the beats the panels show."""
    strip = Trace.from_array(np.roll(mv["II"], 210), start_s=0, fs=FS, lead="II", quality=1.0)   # half an RR off
    checks = rhythm_check(_panels(mv), strip, FS)
    assert min(checks.values()) >= 0.9                               # pipeline.yaml rhythm_unrelated


def test_a_flagged_strip_is_not_measured(mv, result_factory):
    panels = _panels(mv)
    strip = Trace.from_array(mv["II"] * 0 + np.sin(np.arange(5000) / 30), start_s=0, fs=FS, lead="II", quality=0.0)
    strip.flags = [RHYTHM_MISMATCH]
    res = result_factory(status="needs_confirmation", leads=panels, rhythm=[strip])
    sig = to_signal_representation(res)
    ii = sig.lead_names.index("II")
    assert sig.provenance.lead_windows["II"] == (0.0, 2.5)          # the panel only
    assert np.allclose(sig.signal[ii, :1250], panels["II"].array() * 1000, atol=1)


@pytest.mark.parametrize(("misses", "its_own", "another"), [
    ({"V1": 0.05, "V2": 0.30}, True, False), ({"V1": 0.10, "V2": 0.12}, False, False), ({"V1": 0.20, "V2": 0.90}, False, False),
    ({"V1": 0.12, "V2": 0.11}, False, False), ({"V1": 0.15, "V2": 0.11}, False, True), ({"V1": 0.90, "aVF": 0.01}, False, True),
    ({"V1": 0.05}, True, False), ({"V2": 0.05}, False, False), ({}, False, False)])
def test_what_the_misses_say_of_a_strip(misses, its_own, another):
    assert (strip_is_its_lead(misses, "V1"), strip_is_another(misses, "V1")) == (its_own, another)


@pytest.mark.parametrize(("named", "really"), [("V1", "V1"), ("V5", "V5"), ("V1", "aVF"), ("V1", "V2"), ("V1", "aVR"),
                                               ("V5", "V4"), ("V5", "V6"), ("V5", "I"), ("II", "II"), ("II", "aVF"), ("II", "I")])
def test_a_strip_is_the_lead_whose_panel_it_repeats(mv, named, really):
    noise = np.random.default_rng(1).normal(0, 0.005, 5000)
    strip = Trace.from_array(mv[really] + noise, start_s=0, fs=FS, lead=named, quality=1.0)
    misses = strip_misses(_panels(mv), strip, FS)
    assert len(misses) == 12 and min(misses, key=misses.get) == really and misses[really] < 0.01
    assert strip_is_its_lead(misses, named) is (named == really)
    assert not (named == really and strip_is_another(misses, named))


@pytest.mark.parametrize(("off_ms", "same"), [(-16, True), (-6, True), (10, True), (16, True), (40, False), (-60, False)])
def test_a_strip_a_little_off_its_panel_is_still_its_lead(mv, off_ms, same):
    """A tilted or stretched photo puts the strip 4-16 ms off: the real strips V1 and V5 were all refused for it. Without
    a limit on the shift a QRS could be laid on another lead's."""
    x = np.roll(mv["V1"], int(off_ms * FS / 1000))
    misses = strip_misses(_panels(mv), Trace.from_array(x, start_s=0, fs=FS, lead="V1", quality=1.0), FS)
    assert (misses["V1"] < 0.02) is same


def test_a_strip_drawn_off_its_line_is_still_its_lead(mv):
    """Panel and strip have each its own zero: half a millivolt between them says nothing about the lead."""
    strip = Trace.from_array(mv["V1"] + 0.5, start_s=0, fs=FS, lead="V1", quality=1.0)
    misses = strip_misses(_panels(mv), strip, FS)
    assert misses["V1"] < 0.01 and strip_is_its_lead(misses, "V1")


def test_a_panel_mostly_lost_says_nothing_about_a_strip(mv):
    panels = _panels(mv)
    strip = Trace.from_array(mv["V1"], start_s=0, fs=FS, lead="V1", quality=1.0)
    for lost, says in ((0.4, True), (0.6, False)):
        x = mv["V1"][2500:3750].copy()
        x[:int(lost * 1250)] = np.nan
        panels["V1"] = Trace.from_array(x, start_s=5.0, fs=FS, lead="V1", quality=1.0)
        assert ("V1" in strip_misses(panels, strip, FS)) is says
    assert strip_misses({}, strip, FS) == {}
    short = Trace.from_array(mv["V1"][:2000], start_s=0, fs=FS, lead="V1", quality=1.0)       # ends at 4 s
    assert set(strip_misses(_panels(mv), short, FS)) == {"I", "II", "III", "aVR", "aVL", "aVF"}


def test_the_shift_is_of_the_strip_not_of_its_start(mv):
    late = Trace.from_array(mv["V1"][500:], start_s=1.0, fs=FS, lead="V1", quality=1.0)
    misses = strip_misses(_panels(mv), late, FS)
    assert misses["V1"] < 1e-6 and set(misses) == set(_panels(mv))
