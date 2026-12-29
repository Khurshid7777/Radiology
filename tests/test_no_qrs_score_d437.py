"""D437: the scoring of the acceptance refuses what the written conditions refuse."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("no_qrs_score", Path(__file__).parents[1] / "tools" / "no_qrs_check" / "score.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)


def _row(i, spoke=False, old=(), new=(), **kw):
    return {"db": "x", "name": str(i), "spoke": spoke, "old": {"al": list(old)}, "new": {"al": list(new)}, **kw}


def _real(rows, said):
    return S.score_real(rows, said)["accepted"]


REST = [_row(i) for i in range(20000)]


def test_real():
    seen = _row("a", True, ["st_elevation"], ["rhythm_unread"])
    assert _real([*REST, seen], {"x a": ["true", "false"]})
    assert _real([*REST, seen], {"x a": ["true", "covered"]})
    assert not _real([*REST, seen], {"x a": ["true", "true"]})
    assert not _real([*REST, seen], {"x a": ["false", "covered"]})          # a silence that is none covers nothing
    assert not _real([*REST, _row("a", True, ["long_qt"], [])], {"x a": ["true", "false"]})
    assert not _real([*REST, _row("a", same=False)], {})
    many = [_row(f"u{k}", True, [], ["rhythm_unread"]) for k in range(5)]
    assert not _real([*REST, *many], {f"x u{k}": ["false"] for k in range(5)})
    assert _real([*REST, *many], {f"x u{k}": ["true"] for k in range(5)})
    with pytest.raises(ValueError):
        _real([*REST, seen], {"x a": ["true"]})
    with pytest.raises(ValueError):
        _real([*REST, seen], {"x a": ["covered", "false"]})


def _erased(al, codes):
    return {"db": "x", "name": "e", **{f"{m} {w}": {"al": al, "codes": codes} for m in ("all", "first", "tail") for w in ("old", "new")}}


def test_erased():
    good = _erased(["rhythm_unread"], ["rhythm_unread"])
    assert S.score_erased([good] * 10)["accepted"]
    assert not S.score_erased([good] + [{"db": "x", "name": "e", "error": "boom"}])["accepted"]
    assert not S.score_erased([good] * 8 + [_erased([], ["rhythm_unread"])] * 2)["accepted"]
    assert not S.score_erased([good] * 99 + [_erased(["rhythm_unread"], ["complete_av_block"])])["accepted"]
    assert not S.score_erased([])["accepted"]


def test_alarms():
    def rec(true, on, **kw):
        return {"db": "c", "name": "a", "true": true, "old": {"al": []}, "new": {"al": ["rhythm_unread"] if on else []}, **kw}
    base = [rec(True, True)] * 8 + [rec(False, False)] * 30
    assert S.score_alarms([*base, rec(True, False), rec(True, False)])["accepted"]
    assert not S.score_alarms([*base, *[rec(True, False)] * 3])["accepted"]
    assert not S.score_alarms([*base, *[{"db": "c", "name": "b", "true": True, "error": "boom"}] * 3])["accepted"]
    assert S.score_alarms([*base, *[{"db": "c", "name": "b", "true": True, "error": f"ValueError: {S.NOTHING}"}] * 3])["accepted"]
    assert not S.score_alarms([*base, *[rec(False, True)] * 11])["accepted"]
    assert not S.score_alarms([])["accepted"]


def test_erasing_beside_a_missing_sample():
    import sys

    import numpy as np
    spec = importlib.util.spec_from_file_location("no_qrs_check", Path(__file__).parents[1] / "tools" / "no_qrs_check" / "check.py")
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    x = np.random.default_rng(0).normal(0, 5, (3, 1000))
    x[0, 100], x[1, 396:404], x[2] = np.nan, np.nan, np.nan
    check.erase(x, 100, 400, np.random.default_rng(1))
    assert np.isfinite(x[:2, 101:395]).all() and np.isnan(x[2]).all() and "halved_check" not in sys.modules
