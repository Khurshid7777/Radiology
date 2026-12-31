"""D416: a beat whose QRS bounds only the wider retry (D236) found gives ST those bounds; PR and QT keep theirs (D238)."""
import sys

import numpy as np

import cardiolens.layer3_measure.measure  # noqa: F401
from cardiolens.layer1_ingestion.synthetic import generate_synthetic_ecg

M = sys.modules["cardiolens.layer3_measure.measure"]
ON_S, OFF_S = 0.04, 0.15


def _measured(monkeypatch, lost, *, digitized=False, notes=()):
    """measure() with the usual search blind on the ``lost`` beats -> (m, beats' bounds as ST got them, rpeaks, fs)."""
    got = {}

    def bounds(signal, rpeaks, fs, *, search_ms=None, **kw):
        rp = np.asarray(rpeaks, dtype=float)
        on, off = rp - ON_S * fs, rp + OFF_S * fs
        if search_ms is None:
            on[lost], off[lost] = np.nan, np.nan
            on, off = on + 1, off - 1                # so a beat the usual search did find is told apart
        return on, off

    real = M._measure_st

    def st(sig, rpeaks, on, off, m):
        got.update(on=np.array(on), off=np.array(off), rp=np.asarray(rpeaks, dtype=float), fs=sig.sampling_rate_hz)
        return real(sig, rpeaks, on, off, m)

    monkeypatch.setattr(M, "qrs_bounds_envelope", bounds)
    monkeypatch.setattr(M, "_measure_st", st)
    sig = generate_synthetic_ecg(bbb="lbbb", qrs_width_scale=1.9)
    sig.provenance.digitized = digitized
    sig.provenance.notes = list(notes)
    return M.measure(sig), got


def test_lost_beats_give_st_the_found_bounds_and_the_others_keep_theirs(monkeypatch):
    _, g = _measured(monkeypatch, slice(None, None, 2))
    on, off, rp, fs = g["on"], g["off"], g["rp"], g["fs"]
    assert np.allclose(off[::2], rp[::2] + OFF_S * fs) and np.allclose(on[::2], rp[::2] - ON_S * fs)
    assert np.allclose(off[1::2], rp[1::2] + OFF_S * fs - 1) and np.allclose(on[1::2], rp[1::2] - ON_S * fs + 1)


def test_pr_and_qt_do_not_take_the_found_bounds(monkeypatch):
    seen = {}
    real_qt, real_pr = M.qt_multilead, M._pr_multilead

    def qt(signal, names, rpeaks, on, off, fs, **kw):
        seen.update(qt_on=np.array(on), qt_off=np.array(off))
        return real_qt(signal, names, rpeaks, on, off, fs, **kw)

    def pr(sig, on, *a):
        seen.update(pr_on=np.array(on))
        return real_pr(sig, on, *a)

    monkeypatch.setattr(M, "qt_multilead", qt)
    monkeypatch.setattr(M, "_pr_multilead", pr)
    _, g = _measured(monkeypatch, slice(None))
    found_on, found_off = g["rp"] - ON_S * g["fs"], g["rp"] + OFF_S * g["fs"]
    assert np.allclose(g["on"], found_on) and np.allclose(g["off"], found_off)          # ST has them
    assert not np.allclose(np.nan_to_num(seen["qt_off"]), found_off)
    for k in ("qt_on", "pr_on"):
        assert not np.allclose(np.nan_to_num(seen[k]), found_on), k


def test_a_clean_read_of_the_scanner_goes_the_recordings_way(monkeypatch):
    """D261: such a page is measured as a recording, so its ST takes the found bounds too; a warned read does not."""
    _, g = _measured(monkeypatch, slice(None), digitized=True, notes=["ecgscan read"])
    assert np.allclose(g["off"], g["rp"] + OFF_S * g["fs"])
    warned = ["ecgscan read", "warnings: " + min(M._RETRY_BLOCKING_WARNINGS)]
    monkeypatch.undo()
    _, g = _measured(monkeypatch, slice(None), digitized=True, notes=warned)
    assert not np.allclose(np.nan_to_num(g["off"]), g["rp"] + OFF_S * g["fs"])


def test_an_ordinary_photo_has_no_retry_so_st_is_as_before(monkeypatch):
    """D256: only a clean read of the scanner (D261) goes the recording's way."""
    m, g = _measured(monkeypatch, slice(None), digitized=True)
    assert m.qrs_width_from_retry is False
    assert not np.allclose(np.nan_to_num(g["off"]), g["rp"] + OFF_S * g["fs"])
