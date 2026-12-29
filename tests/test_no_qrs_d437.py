"""D437: seconds without a wave of the size of a QRS in any lead: no beats, no rhythm, and the pulse is asked for."""
from __future__ import annotations

import sys

import numpy as np
import pytest

import cardiolens.pipeline as P
from cardiolens.contracts.signal import SignalRepresentation

M = sys.modules["cardiolens.layer3_measure.measure"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
QRS = np.array([700, 1100, 500, -900, 200, 800, -600, -900, 500, 900, 1100, 900.0])
P_WAVE = np.array([80, 130, 60, -100, 30, 90, 60, 50, 50, 60, 60, 60.0])


def _record(qrs=(), p=(), broad=(), fs=500, seconds=10.0, noise=4.0, size=1.0, leads=12, digitized=False):
    t = np.arange(int(seconds * fs)) / fs
    v = np.random.default_rng(1).normal(0, noise, (12, len(t)))

    def g(at, s):
        return np.exp(-0.5 * ((t - at) / s) ** 2)
    for at in qrs:
        v += size * (np.outer(QRS, g(at, 0.012) - 0.15 * g(at + 0.035, 0.012)) + np.outer(QRS * 0.25, g(at + 0.3, 0.045)))
    for at in p:
        v += np.outer(P_WAVE, g(at, 0.025))
    for at in broad:
        v += np.outer(QRS * 0.6, g(at, 0.11))
    sig = SignalRepresentation(signal=v[:leads].astype(np.float32), sampling_rate_hz=float(fs), lead_names=LEADS[:leads],
                               duration_s=seconds, source="wfdb")
    sig.patient.age_years, sig.provenance.digitized = 60, digitized
    return sig


def _broad(bpm, height=900.0, width=0.045, leads=12, fs=500, seconds=10.0):
    """A row of tall waves without a steep edge."""
    t = np.arange(int(seconds * fs)) / fs
    v = np.random.default_rng(0).normal(0, 4, (12, len(t)))
    for at in np.arange(0.4, seconds - 0.2, 60 / bpm):
        v += np.outer(QRS / 1100 * height, np.exp(-0.5 * ((t - at) / width) ** 2) - 0.4 * np.exp(-0.5 * ((t - at - 0.19) / (1.5 * width)) ** 2))
    sig = _record(fs=fs, seconds=seconds)
    sig.signal, sig.lead_names = v[:leads].astype(np.float32), LEADS[:leads]
    return sig


def _said(sig):
    r = P.run_pipeline(sig, mode="A")
    return r, [a.code for a in r.safety.alerts]


BEATS = [0.6 + 0.8 * k for k in range(12)]
RHYTHMS = {"sinus_rhythm", "sinus_bradycardia", "sinus_tachycardia", "atrial_fibrillation", "wide_rhythm_unclear", "paced_rhythm"}


@pytest.mark.parametrize("fs", [250, 500, 1000])
@pytest.mark.parametrize("first", [0, 1])
def test_p_waves_over_a_standstill_are_no_rhythm(fs, first):
    """One QRS and nine seconds of P waves were "sinus rhythm 87/min"."""
    r, alerts = _said(_record(qrs=BEATS[:first], p=[b - 0.16 for b in BEATS], fs=fs))
    assert alerts == ["rhythm_unread"] and "пульс" in r.safety.alerts[0].label_ru
    assert r.measurements.heart_rate_bpm is None and not r.findings.codes() & RHYTHMS
    assert r.measurements.no_qrs_s >= 8.0


def test_the_broad_waves_of_a_dying_ventricle_are_not_a_missing_signal():
    r, alerts = _said(_record(broad=[1.0 + 1.6 * k for k in range(6)]))
    assert alerts and r.measurements.heart_rate_bpm is None


def test_silence_after_the_last_beat_is_a_pause():
    r, alerts = _said(_record(qrs=BEATS[:7]))
    assert "ventricular_pause" in alerts and r.measurements.max_rr_ms >= 3500
    assert 70 <= r.measurements.heart_rate_bpm <= 80              # what was read before it stays


def test_silence_before_the_first_beat_is_a_pause():
    assert "ventricular_pause" in _said(_record(qrs=BEATS[5:]))[1]


def test_a_rhythm_that_stops_with_p_waves_going_on():
    r, alerts = _said(_record(qrs=BEATS[:6], p=[b - 0.16 for b in BEATS]))
    assert set(alerts) & {"ventricular_pause", "rhythm_unread"}
    assert max(r.measurements.r_peaks_samples or [0]) <= (BEATS[5] + 0.1) * 500


def test_an_ordinary_and_a_low_voltage_record_are_left_alone(monkeypatch):
    for size in (1.0, 0.33):                                    # 0.33: the largest QRS is under 0.4 mV
        on = P.run_pipeline(_record(qrs=BEATS, p=[b - 0.16 for b in BEATS], size=size), mode="A")
        monkeypatch.setattr(M, "NO_QRS", False), monkeypatch.setattr(P, "NO_QRS", False)
        off = P.run_pipeline(_record(qrs=BEATS, p=[b - 0.16 for b in BEATS], size=size), mode="A")
        monkeypatch.setattr(M, "NO_QRS", True), monkeypatch.setattr(P, "NO_QRS", True)
        assert on.measurements.no_qrs_s is None and on.measurements.model_dump_json() == off.measurements.model_dump_json()
        assert [f.model_dump_json() for f in on.findings.findings] == [f.model_dump_json() for f in off.findings.findings]
        assert [a.code for a in on.safety.alerts] == [a.code for a in off.safety.alerts]


def test_two_and_a_half_seconds_are_not_a_standstill():
    beats = [b for b in BEATS if not 3.9 < b < 5.5]             # 0.6 ... 3.8, 6.2 ...: 2.4 s
    r, alerts = _said(_record(qrs=beats))
    assert r.measurements.no_qrs_s is None and "ventricular_pause" not in alerts


@pytest.mark.parametrize("leads, size, silent", [(12, 0.17, True), (6, 0.17, False), (2, 0.17, False), (1, 0.18, False), (6, 0.08, True),
                                                 (2, 0.08, True), (1, 0.05, True)])
def test_small_steep_complexes_of_few_leads_are_beats(leads, size, silent):
    """The limb leads of a living patient show 0.2 mV and no more now and then; twelve leads with nothing larger do not occur."""
    v = _record(qrs=BEATS, size=size, leads=leads, noise=2.0)
    assert (M._without_qrs(v.signal, 500.0, v.lead_names)[0] >= 9) == silent


def test_dead_chest_leads_do_not_count_as_leads():
    v = _record(qrs=BEATS, size=0.17)
    v.signal[6:] = np.random.default_rng(2).normal(0, 3, v.signal[6:].shape)
    assert M._without_qrs(v.signal, 500.0, LEADS)[0] == 0


def test_blunt_waves_in_the_limb_leads_alone_are_no_beats():
    sig = _broad(50, 700.0, 0.045, leads=6)
    steep = _record(qrs=BEATS, size=0.17, leads=6)
    assert M._without_qrs(sig.signal, 500.0, LEADS[:6])[0] >= 9 and M._without_qrs(steep.signal, 500.0, LEADS[:6])[0] == 0


@pytest.mark.parametrize("bpm", [125, 150, 175])
def test_a_fast_row_of_tall_blunt_waves_is_a_wide_tachycardia(bpm):
    """It was called fibrillation, or an electrode that is off."""
    r, _ = _said(_broad(bpm))
    said = " ".join(a.label_ru for a in r.safety.alerts)
    assert "ЖТ" in said and "электроды" not in said and "хаотич" not in " ".join(f.label_ru for f in r.findings.findings)
    assert abs(r.measurements.heart_rate_bpm - bpm) <= 5 and r.measurements.intervals.qrs_ms is None
    assert "ventricular_pause" not in {a.code for a in r.safety.alerts}


def test_the_same_waves_at_an_infants_rate_still_raise_an_alert():
    sig = _broad(140)
    sig.patient.age_years = 0.1
    assert _said(sig)[1]


def test_a_slow_row_of_tall_blunt_waves_is_no_rate():
    r, alerts = _said(_broad(60))
    assert alerts == ["rhythm_unread"] and r.measurements.heart_rate_bpm is None


def test_fast_p_waves_over_a_standstill_are_no_tachycardia():
    r, alerts = _said(_record(p=np.arange(0.3, 9.8, 0.5)))
    assert alerts == ["rhythm_unread"] and r.measurements.heart_rate_bpm is None


@pytest.mark.parametrize("tail", ["zeros", "held"])
def test_a_tail_without_data_is_no_standstill(tail):
    sig = _record(qrs=BEATS)
    k = int(6.3 * 500)
    sig.signal[:, k:] = 0 if tail == "zeros" else sig.signal[:, k:k + 1]
    r, alerts = _said(sig)
    assert not alerts and r.measurements.no_qrs_s is None


def test_silence_to_the_end_asks_for_the_pulse_and_a_pause_does_not():
    end = _said(_record(qrs=BEATS[:7]))[0]
    pause = _said(_record(qrs=BEATS[:4] + BEATS[9:]))[0]
    words = [next(a.label_ru for a in r.safety.alerts if a.code == "ventricular_pause") for r in (end, pause)]
    assert "до конца записи — сразу проверьте пульс" in words[0] and "Холтер" not in words[0] and "Холтер" in words[1]


def test_a_file_in_millivolts_is_not_a_standstill_but_a_flat_one_is():
    small = _record(qrs=BEATS, p=[b - 0.16 for b in BEATS])
    small.signal, small.source = small.signal / 1000, "csv"
    r, alerts = _said(small)
    assert not alerts and "единицы" in r.findings.findings[0].label_ru
    flat = _record(noise=2.0)
    flat.source = "csv"
    r, alerts = _said(flat)
    assert alerts == ["rhythm_unread"] and "единицы" in r.safety.alerts[0].label_ru
    flat.source = "wfdb"
    assert "единицы" not in _said(flat)[0].safety.alerts[0].label_ru


def test_soft_fibrillation_is_named_though_no_beat_is_left(monkeypatch):
    monkeypatch.setattr(P, "detect_vf", lambda *a, **k: (False, [{}]))
    monkeypatch.setattr(P, "vf_soft_share", lambda *a: 1.0)
    monkeypatch.setattr(P, "vf_is_harmonic", lambda *a, **k: False)
    assert "ventricular_fibrillation" in _said(_broad(60))[1]


def test_the_measurements_can_be_read_back():
    r, _ = _said(_record(qrs=BEATS[:1], p=[b - 0.16 for b in BEATS]))
    m = r.measurements
    assert type(m).model_validate_json(m.model_dump_json()) == m and m.r_peaks_recovered == [] and not m.beats_by_repeat


def test_one_p_wave_in_a_pause_does_not_take_the_rate_away(monkeypatch):
    sig = _record(qrs=BEATS[:4] + BEATS[9:], p=[5.0])
    marks = np.array([round(b * 500) for b in [*BEATS[:4], 5.0, *BEATS[9:]]])
    monkeypatch.setattr(M, "_recover_missed_qrs", lambda s, rp, fs, notes: (marks, 0))
    m = M.measure(sig)
    assert m.n_beats == 7 and m.max_rr_ms >= 4000


def test_p_waves_beside_an_artefact_are_no_beats_either():
    """The artefact cuts the silence: two seconds before it are too short to count, their P waves are no beats all the same."""
    sig = _record(p=[b - 0.16 for b in BEATS])
    sig.signal[8, 1200:1500] += np.concatenate([np.linspace(0, 900, 20), np.linspace(900, 0, 280)]).astype(np.float32)
    r, alerts = _said(sig)
    assert alerts and not r.findings.codes() & RHYTHMS and len(r.measurements.r_peaks_samples) <= 1


def test_a_photo_without_a_trace_raises_no_alert():
    sig = _record(digitized=True)
    r, alerts = _said(sig)
    assert not alerts and r.measurements.no_qrs_s is None


def test_fibrillation_named_already_is_not_said_twice(monkeypatch):
    monkeypatch.setattr(P, "detect_vf", lambda *a, **k: (True, [{}]))
    monkeypatch.setattr(P, "vf_is_harmonic", lambda *a, **k: False)
    _, alerts = _said(_record())
    assert alerts == ["ventricular_fibrillation"]


@pytest.mark.parametrize("seconds, asked", [(2.5, False), (4.0, True), (6.0, True)])
def test_a_short_strip(seconds, asked):
    assert ("rhythm_unread" in _said(_record(broad=[0.5, 1.6], seconds=seconds))[1]) == asked


# --- one case for each value and guard: with it changed the answer is another one


def _steepness(sig):
    """8-40 Hz peak to peak over 0.12 s, the largest lead: written here again, not taken from the code."""
    from scipy.signal import butter, sosfiltfilt

    fs = sig.sampling_rate_hz
    y = sosfiltfilt(butter(2, [8, 40], btype="band", fs=fs, output="sos"), np.asarray(sig.signal, float), axis=-1)
    w = int(0.12 * fs)
    v = np.lib.stride_tricks.sliding_window_view(y, w, axis=-1)
    return float(np.percentile((v.max(-1) - v.min(-1)).max(0), 97))


def _sized(sig, uv):
    sig.signal = (sig.signal * (uv / _steepness(sig))).astype(np.float32)
    return sig


@pytest.mark.parametrize("leads, uv, silent", [(12, 230, True), (12, 275, False), (6, 130, True), (6, 175, False), (1, 60, True), (1, 95, False)])
def test_the_size_of_a_qrs(leads, uv, silent):
    v = _sized(_record(qrs=BEATS, noise=0.5, leads=leads), uv)
    assert (M._without_qrs(v.signal, 500.0, v.lead_names)[0] > 0) == silent


def test_blunt_waves_of_200_uv_in_the_limb_leads_are_no_qrs():
    v = _sized(_broad(50, width=0.03, leads=6), 200)
    assert 600 < np.ptp(v.signal, axis=1).max() < 1500 and M._without_qrs(v.signal, 500.0, v.lead_names)[0] > 0


def test_a_silence_of_three_seconds_and_a_little():
    r, alerts = _said(_record(qrs=[0.6, 1.4, 2.2, 3.0, 6.35, 7.15, 7.95, 8.75, 9.55]))
    assert "ventricular_pause" in alerts and 3.0 <= r.measurements.no_qrs_s < 3.5


def _with_marks(monkeypatch, sig, times, recovered=0):
    marks = np.array([round(t * 500) for t in times])
    monkeypatch.setattr(M, "_recover_missed_qrs", lambda s, rp, fs, notes: (marks, recovered))
    monkeypatch.setattr(M, "_beats_by_vote", lambda s, rp, *a, **k: (rp, 0))
    monkeypatch.setattr(M, "_beats_by_repeat", lambda s, rp, fs: (rp, 0))
    monkeypatch.setattr(M, "_undo_halved_rate", lambda s, rp, fs: (rp, 0))
    return M.measure(sig)


def test_a_mark_beside_its_qrs_is_a_beat_and_one_a_t_wave_away_is_not(monkeypatch):
    sig = _record(qrs=BEATS[:6])
    assert _with_marks(monkeypatch, sig, [b + 0.12 for b in BEATS[:6]]).n_beats == 6
    assert _with_marks(monkeypatch, sig, [*BEATS[:6], BEATS[4] + 0.4]).n_beats == 6


def test_three_p_waves_among_the_beats_take_the_rate_away(monkeypatch):
    sig = _record(qrs=BEATS[:6])
    m = _with_marks(monkeypatch, sig, [*BEATS[:6], 6.4, 7.2, 8.0], recovered=3)
    assert m.n_beats == 0 and m.heart_rate_bpm is None and m.r_peaks_recovered == []


def test_an_uneven_fast_row_of_blunt_waves_has_no_rate(monkeypatch):
    sig = _broad(150)
    times = np.cumsum([0.4, 0.3, 0.6, 0.25, 0.7, 0.3, 0.65, 0.3, 0.5, 0.75, 0.3, 0.6, 0.3, 0.7])
    assert _with_marks(monkeypatch, sig, times).heart_rate_bpm is None


def test_p_waves_found_by_the_repeat_of_the_signal_are_no_rhythm(monkeypatch):
    marks = np.array([round((b - 0.16) * 500) for b in BEATS])
    monkeypatch.setattr(M, "_beats_by_repeat", lambda s, rp, fs: (marks, len(marks)))
    r, alerts = _said(_record(p=[b - 0.16 for b in BEATS]))
    assert alerts == ["rhythm_unread"] and not r.measurements.beats_by_repeat and not r.findings.codes() & RHYTHMS


def test_a_blunt_row_within_an_infants_norm_raises_the_alert_of_silence():
    sig = _broad(110)
    sig.patient.age_years = 0.1
    alerts = _said(sig)[1]
    assert "rhythm_unread" in alerts and "wide_complex_tachycardia" not in alerts


def test_what_is_kept_of_a_blunt_fast_row():
    r, _ = _said(_broad(150))
    assert r.measurements.no_qrs_s >= 9 and r.measurements.beats_by_repeat


def _tall_p(seconds=10.0):
    """P waves of 0.2 mV: the size at which the record is still called a signal."""
    return _sized(_record(p=[b for b in np.arange(0.4, seconds - 0.2, 0.8)], seconds=seconds, noise=1.0), 200)


def test_soft_fibrillation_opens_the_gate_where_nothing_else_does(monkeypatch):
    monkeypatch.setattr(P, "detect_vf", lambda *a, **k: (False, [{}]))
    monkeypatch.setattr(P, "vf_soft_share", lambda *a: 1.0)
    monkeypatch.setattr(P, "vf_is_harmonic", lambda *a, **k: False)
    assert "ventricular_fibrillation" in _said(_tall_p())[1]


def test_four_seconds_are_long_enough():
    r, alerts = _said(_tall_p(4.0))
    assert "no_ecg_signal" not in r.findings.codes() and alerts == ["rhythm_unread"]


def test_a_missing_signal_is_critical_whatever_cuts_the_silence():
    """Six leads, a click every 2.4 s: nowhere three seconds of silence, and yet "no signal" may not stand without an alert."""
    sig = _record(qrs=[1.2, 3.6, 6.0, 8.4], leads=6, noise=0.5)
    sig.signal = sig.signal * 0.001
    for uv in range(155, 240, 5):
        r, alerts = _said(_sized(sig, uv))
        if "no_ecg_signal" in r.findings.codes() and r.measurements.no_qrs_s is None:
            assert alerts == ["rhythm_unread"] and r.findings.by_code("no_ecg_signal").critical
            return
    pytest.fail("no such size: the two measures of a signal have come to agree")


def test_a_tiny_ecg_from_a_device_has_no_wrong_units():
    small = _record(qrs=BEATS)
    small.signal = small.signal / 1000
    assert _said(small)[1] == ["rhythm_unread"]
