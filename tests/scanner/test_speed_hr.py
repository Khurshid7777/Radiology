"""SD-188: a wrong paper speed halves or doubles our heart rate against the recorder's printed one."""

import sys
from pathlib import Path

import numpy as np

from ecgscan.contract import Trace
from ecgscan.contract.models import WARNING_CODES
from ecgscan.validate.speed_hr import our_hr, speed_hr_ratio, speed_suspect

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/scanner"))
import speed_hr_check

FS = 500.0


def _trace(hr: float, seconds: float = 10.0) -> Trace:
    n = int(seconds * FS)
    x = np.zeros(n)
    for t in np.arange(0.4, seconds - 0.2, 60.0 / hr):         # a narrow spike per beat: a steep QRS
        i = int(t * FS)
        x[i - 5:i + 1] = np.linspace(0, 1.2, 6)
        x[i + 1:i + 7] = np.linspace(-0.3, 0, 6)
    return Trace(lead="II", samples_mv=x.tolist(), start_s=0.0, duration_s=seconds, quality=1.0)


def test_the_ratio_follows_the_speed_error():
    tr = [_trace(75)]
    assert abs(our_hr(tr, FS) - 75) < 2
    assert abs(speed_hr_ratio(tr, FS, 75) - 1.0) < 0.05
    assert abs(speed_hr_ratio(tr, FS, 150) - 0.5) < 0.03          # our time axis twice as long: half the rate
    assert abs(speed_hr_ratio(tr, FS, 37.5) - 2.0) < 0.06
    assert not speed_suspect(speed_hr_ratio(tr, FS, 75)) and speed_suspect(speed_hr_ratio(tr, FS, 150))


def test_nothing_is_said_without_both_rates_or_with_too_few_beats():
    assert speed_hr_ratio([_trace(75)], FS, None) is None and speed_hr_ratio([_trace(75)], FS, 0) is None
    assert our_hr([_trace(30, seconds=6.0)], FS) is None          # 2-3 beats
    assert speed_hr_ratio([], FS, 75) is None and not speed_suspect(None)


def test_the_warning_is_known_and_translated_and_off_by_default():
    from ecgscan.config import load_yaml
    from ecgscan.i18n import strings
    assert "SPEED_HR_MISMATCH" in WARNING_CODES
    for lang in ("ru", "uz"):
        assert strings(lang)["warning.SPEED_HR_MISMATCH"].strip()
    assert load_yaml("pipeline.yaml")["validate"]["speed_hr_check"] is False


def test_the_stand_rule():
    good = [{"ratio": 1.0 + 0.01 * (i % 5), "calc_s": 0.01} for i in range(60)] + [{"ratio": None} for _ in range(40)]
    assert speed_hr_check.verdict(good)["pass"]
    bad = good[:55] + [{"ratio": 0.5, "calc_s": 0.01}] * 5 + good[60:]       # 5 right-speed sheets in the band: > 2 % false
    assert not speed_hr_check.verdict(bad)["pass"]
    assert not speed_hr_check.verdict([{"ratio": None}] * 10)["pass"]
