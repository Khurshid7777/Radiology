"""Supraventricular tachycardia of a child against a fast sinus rhythm (D441): two small networks, their mean log-odds.

One reads 12 leads x 10 s as ``svt_check`` (D431), the other the median beat of each lead as ``junction_check`` (D433), where a P
before the QRS shows best, with the rate as a share of the fastest sinus rhythm of the age. Both learned on adults first and then on
children, patients of odd numbers: ZZU-pECG (labels of ECG physicians; nine leads in part of the children) and the Leipzig Heart
Center database (AVNRT / AVRT during an electrophysiological study). See tools/child_svt_check. Without onnxruntime or the model
files nothing is named.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import numpy as np

from cardiolens.ml import junction_check as beat
from cardiolens.ml.af_check import network_input
from cardiolens.ml.wpw_check import median_beats

log = logging.getLogger(__name__)
FOLDER = Path(__file__).resolve().parents[3] / "models" / "child_svt_check"
WINDOWS = 4          # the first 40 s: a longer recording may hold the end of an attack
RATE_ROW = 36        # of the beats' input
MIN_BEATS = 5
MIN_LEADS = 6        # trained with nine or twelve, at most three of them hidden; with one or two the false calls grow (review)


@lru_cache(maxsize=2)
def _session(name: str):
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    if not (FOLDER / name).exists():
        return None
    try:                 # a damaged model or an onnxruntime it does not suit: nothing named, never a failed analysis
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        return ort.InferenceSession(str(FOLDER / name), opts, providers=["CPUExecutionProvider"])
    except Exception:
        return None


def fastest_sinus(age_years: float) -> float:
    """About the fastest sinus rhythm of a sick child of the age, a minute (a scale for the network, not a norm)."""
    return float(np.interp(age_years, [0, 0.1, 1, 3, 8, 15], [210, 215, 205, 195, 185, 180]))


def with_rate_for_age(x: np.ndarray, share) -> np.ndarray:
    """The beats' input with the rate of adults replaced by the share of ``fastest_sinus``."""
    x[:, RATE_ROW] = ((np.asarray(share, np.float32) - 0.75) * 5)[:, None]
    return x


def child_svt_score(sig, r_peaks, age_years: float, uneven: float) -> float | None:
    """Mean log-odds of a supraventricular tachycardia by both networks; None when either cannot read the record.
    ``uneven``: the spread of the RR by the median, as ``rr_mad_cv``."""
    long, beats = _session("child_svt_long_d441.onnx"), _session("child_svt_beat_d441.onnx")
    if long is None or beats is None or len(r_peaks or []) < MIN_BEATS:
        return None
    try:
        return _score(sig, r_peaks, age_years, uneven, long, beats)
    except Exception as e:               # an odd record: nothing named, the analysis goes on, but not unseen
        log.warning("child_svt_check gave no answer: %s", type(e).__name__)
        return None


def _score(sig, r_peaks, age_years: float, uneven: float, long, beats) -> float | None:
    x = network_input(sig)
    if x is None:
        return None
    rr = float(np.median(np.diff(np.asarray(r_peaks, float)))) / float(sig.sampling_rate_hz)
    if not rr > 0:
        return None
    m, mask = median_beats(sig, r_peaks, beat.BEFORE_S, beat.AFTER_S, beat.N)
    if mask.sum() < MIN_LEADS:
        return None
    b = with_rate_for_age(beat.network_input(m, mask, rr, uneven), [60.0 / rr / fastest_sinus(age_years)])
    z = (float(np.mean(np.asarray(long.run(None, {"x": x[:WINDOWS]})[0], float)))
         + float(np.asarray(beats.run(None, {"x": b})[0], float).ravel()[0])) / 2
    return z if np.isfinite(z) else None
