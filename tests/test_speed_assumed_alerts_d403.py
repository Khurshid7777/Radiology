"""D403: on a photo read at the assumed 25 mm/s the rate and pause alerts stay and name the 50 mm/s value."""
from cardiolens.contracts.features import Measurements
from cardiolens.contracts.signal import Provenance
from cardiolens.paper_scale import paper_speed_assumed
from cardiolens.pipeline import _speed_assumed_alerts
from cardiolens.safety.critical import SLOW_HINT, CriticalAlert, SafetyResult

ASSUMED = Provenance(digitized=True, notes=["calibration: speed=None (None) gain=None (None) px/mm=8.0 conf=0.0"])


def _safety() -> SafetyResult:
    return SafetyResult(alerts=[
        CriticalAlert(code="severe_bradycardia", label_ru="Тяжёлая брадикардия" + SLOW_HINT[0],
                      label_uz="Og'ir bradikardiya" + SLOW_HINT[1], reason="HR 32 bpm < 40", log_id="crit-1"),
        CriticalAlert(code="ventricular_pause", label_ru="Значимая пауза / асистолия",
                      label_uz="Muhim pauza / asistoliya", reason="max RR", log_id="crit-2"),
        CriticalAlert(code="ventricular_fibrillation", label_ru="ФЖ", label_uz="QF", reason="x", log_id="crit-3"),
    ])


def test_speed_assumed_only_on_a_photo_without_read_or_given_speed():
    assert paper_speed_assumed(ASSUMED)
    assert paper_speed_assumed(Provenance(digitized=True))
    assert not paper_speed_assumed(Provenance(digitized=False))
    assert not paper_speed_assumed(Provenance(digitized=True, notes=["scale given by the user: 50 mm/s"]))
    assert not paper_speed_assumed(Provenance(
        digitized=True, notes=["calibration: speed=50.0 (header_ocr) gain=10.0 (pulse) px/mm=8.0 conf=0.9"]))
    assert not paper_speed_assumed(Provenance(
        digitized=True, notes=["calibration: speed=50.0 (user) gain=10.0 (user) px/mm=8.0 conf=1.0"]))


def test_alerts_stay_and_name_the_50_mm_s_value():
    s = _safety()
    m = Measurements(heart_rate_bpm=32.2, max_rr_ms=3400.0)
    _speed_assumed_alerts(s, m)
    assert [a.code for a in s.alerts] == ["severe_bradycardia", "ventricular_pause", "ventricular_fibrillation"]
    brady, pause, vf = s.alerts
    assert "ЧСС 32/мин при 25 мм/с" in brady.label_ru and "50 мм/с — 64/мин" in brady.label_ru
    assert brady.label_ru.startswith("Тяжёлая брадикардия;") and brady.label_ru.endswith(SLOW_HINT[0])
    assert "64/daq" in brady.label_uz and brady.label_uz.endswith(SLOW_HINT[1])
    assert "пауза 3.4 с при 25 мм/с" in pause.label_ru and "— 1.7 с" in pause.label_ru
    assert vf.label_ru == "ФЖ"                      # a rate-independent alert is untouched
