"""Physiological consistency and per-lead quality (TZ §5.8).

Limb-lead identities hold for any heart (they follow from how the leads are
derived): II = I + III, aVR = -(I + II)/2, aVL = I - II/2, aVF = II - I/2, and
therefore aVR + aVL + aVF = 0. Each is checked only where all of its leads were
recorded *at the same time* (a 3x4 page has I/II/III together in 0-2.5 s,
aVR/aVL/aVF together in 2.5-5 s, and the rhythm strip overlaps every panel of its
lead). A violation means a digitisation error or swapped electrodes; either way it
lowers confidence and is flagged — it is never "corrected".

Every signal is compared after removing its own median (the absolute baseline
on paper is unknown to a digitiser).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ecgscan.contract import Trace

# name -> (target, {lead: coefficient}) with target = sum(coef * lead)
IDENTITIES = {
    "einthoven": ("II", {"I": 1.0, "III": 1.0}),
    "avr": ("aVR", {"I": -0.5, "II": -0.5}),
    "avl": ("aVL", {"I": 1.0, "II": -0.5}),
    "avf": ("aVF", {"II": 1.0, "I": -0.5}),
    "goldberger_sum": ("aVR", {"aVL": -1.0, "aVF": -1.0}),
}


@dataclass
class Consistency:
    score: float | None                     # 1 = identities hold exactly, None = nothing overlapped
    checks: dict[str, float] = field(default_factory=dict)   # identity -> residual / RMS if unrelated


def _on_axis(tr: Trace, fs: float, n: int) -> np.ndarray:
    out = np.full(n, np.nan)
    a = tr.array()
    i0 = int(round(tr.start_s * fs))
    seg = a[: max(0, n - i0)]
    out[i0:i0 + len(seg)] = seg
    return out


def limb_consistency(traces: list[tuple[str, Trace]], fs: float, *, min_overlap_s: float = 1.0,
                     drift_s: float | None = None) -> Consistency:
    """``drift_s`` (SD-207): the slow part of the residual (a running median this long) is left out: on rows as wide as the
    sheet the paper's bend moves each row its own way by half a millimetre. Leads mixed up differ in every beat, not slowly."""
    if not traces:
        return Consistency(None)
    n = int(round(max(t.start_s + len(t.samples_mv) / fs for _, t in traces) * fs))
    # Several traces of one lead (a panel and its rhythm strip) -> one axis, panel first.
    axis: dict[str, np.ndarray] = {}
    for lead, tr in traces:
        a = _on_axis(tr, fs, n)
        axis[lead] = a if lead not in axis else np.where(np.isfinite(axis[lead]), axis[lead], a)
    checks = {}
    for name, (target, terms) in IDENTITIES.items():
        leads = [target, *terms]
        if not all(ld in axis for ld in leads):
            continue
        ok = np.ones(n, dtype=bool)
        for ld in leads:
            ok &= np.isfinite(axis[ld])
        if ok.sum() < min_overlap_s * fs:
            continue
        cen = {ld: axis[ld][ok] - np.median(axis[ld][ok]) for ld in leads}
        pred = sum(coef * cen[ld] for ld, coef in terms.items())
        # Residual relative to what it would be if the leads were unrelated: normalising by
        # the target alone made digitisation noise on a small lead (aVL 0.15 mV) look like
        # a 40 % violation on a clean page.
        rms = {ld: float(np.sqrt(np.mean(cen[ld] ** 2))) for ld in leads}
        scale = max(float(np.sqrt(rms[target] ** 2 + sum((c * rms[ld]) ** 2 for ld, c in terms.items()))), 0.05)
        res = cen[target] - pred
        if drift_s:
            from scipy.ndimage import median_filter

            step = max(1, int(round(0.02 * fs)))        # 20 ms are enough for a drift
            slow = median_filter(res[::step], size=max(3, int(round(drift_s * fs / step)) | 1), mode="nearest")
            res = res - np.interp(np.arange(res.size), np.arange(slow.size) * step, slow)
        checks[name] = round(float(np.sqrt(np.mean(res ** 2)) / scale), 4)
    if not checks:
        return Consistency(None)
    worst = max(checks.values())
    return Consistency(round(float(np.clip(1.0 - worst, 0.0, 1.0)), 4), checks)


def rhythm_agreement(panel: Trace, rhythm: Trace, fs: float) -> float | None:
    """Correlation of a lead's panel with its rhythm strip over the panel's time window."""
    n = int(round(max(panel.start_s + len(panel.samples_mv) / fs, rhythm.start_s + len(rhythm.samples_mv) / fs) * fs))
    a, b = _on_axis(panel, fs, n), _on_axis(rhythm, fs, n)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 0.5 * fs or a[ok].std() == 0 or b[ok].std() == 0:
        return None
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def _residual(a: np.ndarray, b: np.ndarray, fs: float) -> float | None:
    """RMS(a - b) relative to RMS of the two together, after each loses its median:
    0 = the same signal, ~1 = unrelated signals, ~1.4 = opposite."""
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 0.5 * fs:
        return None
    a, b = a[ok] - np.median(a[ok]), b[ok] - np.median(b[ok])
    scale = max(float(np.sqrt(np.mean(a ** 2) + np.mean(b ** 2))), 0.05)
    return float(np.sqrt(np.mean((a - b) ** 2)) / scale)


def rhythm_check(panels: dict[str, Trace], rhythm: Trace, fs: float) -> dict[str, float]:
    """The rhythm strip of lead II against what the panels say it must be, where they
    were recorded at the same time (SD-060): panel II itself, and (aVF - aVR) / 1.5 from
    Goldberger's identities (aVF = II - I/2, aVR = -(I + II)/2). Name -> residual."""
    if rhythm.lead != "II":
        return {}
    n = int(round(max([rhythm.start_s + len(rhythm.samples_mv) / fs]
                      + [t.start_s + len(t.samples_mv) / fs for t in panels.values()]) * fs))
    r = _on_axis(rhythm, fs, n)
    out = {}
    if "II" in panels:
        v = _residual(r, _on_axis(panels["II"], fs, n), fs)
        if v is not None:
            out["panel_II"] = round(v, 4)
    if "aVR" in panels and "aVF" in panels:
        v = _residual(r, (_on_axis(panels["aVF"], fs, n) - _on_axis(panels["aVR"], fs, n)) / 1.5, fs)
        if v is not None:
            out["aVF_aVR"] = round(v, 4)
    return out


def strip_misses(panels: dict[str, Trace], strip: Trace, fs: float, *, lag_ms: float = 16.0,
                 min_share: float = 0.5) -> dict[str, float]:
    """D423: which lead a full-width strip is, by the panel of every lead: Σ(strip - panel)² / (Σstrip² + Σpanel²), each less
    its median (0 the same curve, 1 unrelated, 2 opposite), at the best shift within ``lag_ms``. On a photographed sheet a
    strip stands 4-16 ms off its own panel (tilt, stretch), enough to make the right lead look foreign. A panel with less
    than ``min_share`` of it to compare is left out."""
    x, out = strip.array(), {}
    reach = int(round(lag_ms * fs / 1000))
    for lead, panel in panels.items():
        y = panel.array()
        at = int(round((panel.start_s - strip.start_s) * fs))
        best = None
        for d in range(-reach, reach + 1):
            lo, hi = max(0, at + d), min(len(x), at + d + len(y))
            if hi <= lo:
                continue
            u, v = x[lo:hi], y[lo - at - d:hi - at - d]
            ok = np.isfinite(u) & np.isfinite(v)
            if ok.sum() < min_share * len(y):
                continue
            u, v = u[ok] - np.median(u[ok]), v[ok] - np.median(v[ok])
            miss = float(((u - v) ** 2).sum() / max(float((u ** 2).sum() + (v ** 2).sum()), 1e-9))
            best = miss if best is None else min(best, miss)
        if best is not None:
            out[lead] = best
    return out


def _nearest_other(misses: dict[str, float], lead: str) -> float:
    return min((v for m, v in misses.items() if m != lead), default=float("inf"))


def strip_is_its_lead(misses: dict[str, float], lead: str, same: float = 0.15, ratio: float = 0.7) -> bool:
    """The strip repeats the panel of the lead it is named, and clearly better than any other lead's (D423)."""
    return lead in misses and misses[lead] <= min(same, ratio * _nearest_other(misses, lead))


def strip_is_another(misses: dict[str, float], lead: str, margin: float = 0.02) -> bool:
    """Another lead's panel is nearer to the strip than its own (D423)."""
    return lead in misses and misses[lead] > _nearest_other(misses, lead) + margin


def rhythm_inconsistent(checks: dict[str, float], warn: float, rule: str = "any") -> bool:
    """RHYTHM_INCONSISTENT from ``rhythm_check``. ``all`` (R3, SD-103): the strip is suspect only
    when it disagrees with every reference it has; one reference off while the other agrees is
    that panel misread (ecgdig 1494-v1: panel II 0.77, (aVF - aVR)/1.5 0.08), and the limb-lead
    check is about the panels. ``any``: one reference is enough (SD-060)."""
    if not checks:
        return False
    return (min if rule == "all" else max)(checks.values()) > warn


def lead_quality(missing_fraction: float, ambiguity: float, edge_contact: float, *,
                 weights: dict | None = None) -> float:
    """0..1 from what the tracer saw: coverage, competing ink, contact with the band edge."""
    w = weights or {"ambiguity": 1.0, "edge": 0.5}
    q = (1.0 - missing_fraction) * (1.0 - w["ambiguity"] * min(1.0, ambiguity)) * (1.0 - w["edge"] * min(1.0, edge_contact))
    return float(np.clip(q, 0.0, 1.0))


@dataclass
class MeasurementCheck:
    """What the CardioLens measurement says about a digitised result (D130, D131)."""

    beats_agree: bool | None = None          # its final beats match the page columns'
    qrs_ms: float | None = None              # its QRS width
    qrs_ms_low_hump: float | None = None     # the same with the R' hump threshold lowered
    pr_ms: float | None = None               # its PR interval ...
    p_onset_ratio: float | None = None       # ... and the share of beats whose P onset it refined (SD-110)


def measurement_check(result, *, hump_scale: float | None = None) -> MeasurementCheck:
    """Run CardioLens on this result (once, or twice with ``hump_scale``).

    ``hump_scale``: measure again with the terminal-hump threshold of the QRS end
    (``QRS_HUMP_FRACTION``) scaled by this. A wide QRS whose R' sits near that threshold
    (right bundle branch block) reads 50 ms shorter or longer on a fraction of a pixel:
    the amplitude of a small R' is within the digitisation error, so a width that
    depends on the threshold is not a measurement to return as ``ok`` (SD-057).
    """
    from cardiolens.config import load_app_config
    from cardiolens.layer2_preprocess import preprocess
    from cardiolens.layer3_measure import measure
    from cardiolens.layer3_measure.delineation import QRS_HUMP_FRACTION
    from ecgscan.contract.cardiolens_adapter import to_signal_representation

    cfg = load_app_config()
    pp = cfg.preprocessing
    out = MeasurementCheck()
    try:
        sig = preprocess(to_signal_representation(result), mains_frequency_hz=cfg.mains_frequency_hz,
                         bandpass_low_hz=pp.bandpass_low_hz, bandpass_high_hz=pp.bandpass_high_hz,
                         target_sampling_rate_hz=pp.target_sampling_rate_hz)
        m = measure(sig)
        out.beats_agree, out.qrs_ms = m.page_beat_agreement, m.intervals.qrs_ms
        out.pr_ms, out.p_onset_ratio = m.intervals.pr_ms, m.p_onset_ratio
        if hump_scale is not None and out.qrs_ms is not None:
            out.qrs_ms_low_hump = measure(sig, qrs_hump_fraction=QRS_HUMP_FRACTION * hump_scale).intervals.qrs_ms
    except ValueError:
        pass
    return out


def pr_unstable(check: MeasurementCheck, min_onset_ratio: float | None) -> bool:
    """PR_UNSTABLE (SD-110): CardioLens gives a PR, but it refined the P onset on fewer than
    ``min_onset_ratio`` of the beats, so the PR rests on its fallback (wavelet) onsets. On digitised
    pages that is where a PR off by 40-60 ms came out as ``ok`` with RR, QRS and QT all right."""
    if min_onset_ratio is None or check.pr_ms is None:
        return False
    return (check.p_onset_ratio or 0.0) < min_onset_ratio


def beats_agree(result) -> bool | None:
    """The CardioLens measurement on this result: do its final beats match the page
    columns' (D130)? ``None`` when there is nothing to compare (no page columns, too few
    beats) or CardioLens cannot measure it."""
    return measurement_check(result).beats_agree
