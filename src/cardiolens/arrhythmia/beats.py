"""Per-beat classification for ventricular ectopy (TZ §7.1).

Rate-based rhythm findings (brady/tachy, AF) ride reliable R-peaks; ectopic-beat
findings need per-beat morphology, which a single median interval can't express.
This module classifies each beat as N (normal), S (supraventricular ectopic) or
V (ventricular ectopic) from scale-invariant features, using a transparent LDA
whose coefficients live in ``configs/beat_lda.json`` (trained offline on MIT-BIH;
see ``cardiolens.train_beats``). Like the confidence calibrator, it degrades to a
no-op when the model file is absent.

Only ventricular ectopy (V) is reported: on an inter-patient MIT-BIH split it
reaches ~0.84 sensitivity / 0.99 PPV, whereas the supraventricular class is not
reliably separable from normal with these features (documented in DECISIONS.md).
Features are scale/rate-invariant (RR ratios, QRS width in ms, amplitude relative
to the record's own beats, morphology correlation to the dominant beat) so a model
trained at 360 Hz in mV transfers to the pipeline's 500 Hz µV lead II.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# QRS half-window for morphology features (~70 ms each side).
_HALF_MS = 70.0
# Number of normalized QRS-shape samples (scale/rate-invariant morphology).
# Higher K doesn't raise VEB sensitivity (a feature-family ceiling ~0.67) but
# sharpens precision: 10->20 lifts VEB PPV 0.86->0.89 at the same recall.
_SHAPE_K = 20

FEATURES = (["pre_rr_ratio", "post_rr_ratio", "local_rr_ms",
             "qrs_width_ms", "amp_ratio", "template_corr", "prematurity", "comp_ratio"]
            + [f"shape_{i}" for i in range(_SHAPE_K)])


def extract_beat_features(lead: np.ndarray, rpeaks, fs: float) -> tuple[np.ndarray, list[int]]:
    """Scale-invariant per-beat features from one (filtered) lead in µV.

    Returns the feature matrix and the beat indices it covers (interior beats
    with a full QRS window). The morphology template is the median of ALL beat
    windows — label-free, so runtime matches training. See module docstring.
    """
    lead = np.asarray(lead, dtype=float)
    rp = np.asarray(rpeaks, dtype=int)
    n = len(rp)
    half = int(_HALF_MS / 1000.0 * fs)
    if n < 4 or half < 3:
        return np.empty((0, len(FEATURES))), []

    rr = np.diff(rp) / fs * 1000.0  # ms, length n-1
    segs = [lead[r - half:r + half] for r in rp if r - half >= 0 and r + half < len(lead)]
    if len(segs) < 10:
        return np.empty((0, len(FEATURES))), []
    tmpl = np.median(np.vstack(segs), axis=0)
    tmpl_amp = float(np.max(tmpl) - np.min(tmpl)) or 1.0

    rows, idx = [], []
    for i in range(1, n - 1):
        r = rp[i]
        if r - half < 0 or r + half >= len(lead):
            continue
        pre, post = rr[i - 1], rr[i]
        lo = max(0, i - 6)
        loc = float(np.median(rr[lo:i + 6])) if i + 6 <= len(rr) else float(np.median(rr))
        loc = loc or 1.0
        seg = lead[r - half:r + half]
        base = np.median(seg)
        amp = (float(np.max(seg) - np.min(seg))) / (tmpl_amp + 1e-9)
        thr = 0.2 * np.max(np.abs(seg - base))
        above = np.where(np.abs(seg - base) >= thr)[0]
        width = (above[-1] - above[0]) / fs * 1000.0 if len(above) >= 2 else 0.0
        denom = (np.std(seg) * np.std(tmpl))
        corr = float(np.mean((seg - seg.mean()) * (tmpl - tmpl.mean())) / denom) if denom else 0.0
        # Normalized QRS shape (baseline-removed, unit-amplitude, resampled to K):
        # scale/rate-invariant morphology that separates wide ectopic beats.
        norm = (seg - base)
        peak = np.max(np.abs(norm)) or 1.0
        shape = np.interp(np.linspace(0, len(norm)-1, _SHAPE_K),
                          np.arange(len(norm)), norm / peak)
        rows.append([pre / loc, post / loc, loc, width, amp, corr,
                     (loc - pre) / loc, post / loc, *shape.tolist()])
        idx.append(i)
    return np.asarray(rows), idx


@dataclass
class BeatClassifier:
    """Transparent LDA over beat features; loads coefficients from JSON."""

    classes: list[str] = field(default_factory=list)
    mu: np.ndarray | None = None
    sd: np.ndarray | None = None
    means: dict[str, np.ndarray] = field(default_factory=dict)
    inv_cov: np.ndarray | None = None
    log_priors: dict[str, float] = field(default_factory=dict)
    fitted: bool = False

    @classmethod
    def load(cls, path: str | Path) -> BeatClassifier:
        path = Path(path)
        if not path.exists():
            return cls()  # no-op until a model is trained (mirrors the calibrator)
        d = json.loads(path.read_text())
        import math
        return cls(
            classes=list(d["classes"]),
            mu=np.asarray(d["mu"], float), sd=np.asarray(d["sd"], float),
            means={c: np.asarray(v, float) for c, v in d["means"].items()},
            inv_cov=np.asarray(d["inv_cov"], float),
            log_priors={c: math.log(p) for c, p in d["priors"].items()},
            fitted=True,
        )

    def predict(self, X: np.ndarray) -> list[str]:
        if not self.fitted or len(X) == 0:
            return ["N"] * len(X)
        Xz = (X - self.mu) / self.sd
        out = []
        for x in Xz:
            best, bs = "N", -np.inf
            for c in self.classes:
                d = x - self.means[c]
                score = -0.5 * d @ self.inv_cov @ d + self.log_priors[c]
                if score > bs:
                    bs, best = score, c
            out.append(best)
        return out


def ectopy_findings(summary: EctopySummary, *, vt_only: bool = False):
    """Build ventricular-ectopy findings from a beat-classification summary (§7.1).

    Reported only when ≥2 ventricular beats are classified (a single beat is
    within the per-beat error), so an incidental misclassification on a short
    strip doesn't raise a finding.
    """
    from cardiolens.contracts.findings import Evidence, Finding

    out = []
    if summary.n_ventricular < 2:
        return out
    ev = [Evidence(feature="pvc_count", value=str(summary.n_ventricular)),
          Evidence(feature="beats", value=str(summary.n_beats)),
          Evidence(feature="burden", value=f"{summary.burden:.0%}")]
    # A fast run of >=4 consecutive ventricular beats is ventricular tachycardia
    # — a §10 must-not-miss; takes precedence. Gated for zero false positives on
    # MIT-BIH DS2 windows (see summarize_ectopy / DECISIONS.md D15b).
    if summary.vt:
        out.append(Finding(
            code="ventricular_tachycardia", group="rhythm",
            label_ru=f"Желудочковая тахикардия (пробежка {summary.max_vt_run} ЖЭ подряд)",
            label_uz=f"Ventrikulyar taxikardiya ({summary.max_vt_run} ta ketma-ket VES)",
            evidence=[*ev, Evidence(feature="run", value=str(summary.max_vt_run))],
            confidence=0.8, critical=True,
        ))
        return out
    if vt_only:
        # D25: isolated-PVC and bigeminy calls come from detect_pvc_beats; the
        # Holter-trained LDA over-calls them on 10-s 12-lead records.
        return out
    if summary.bigeminy:
        out.append(Finding(
            code="ventricular_bigeminy", group="rhythm",
            label_ru=f"Желудочковая бигеминия (ЖЭ {summary.burden:.0%} ударов)",
            label_uz=f"Ventrikulyar bigeminiya (VES {summary.burden:.0%})",
            evidence=ev, confidence=0.7,
        ))
    else:
        code = "ventricular_couplet" if summary.max_vt_run == 2 else "ventricular_ectopy"
        label_ru = ("Парная желудочковая экстрасистолия (куплет"
                    if code == "ventricular_couplet" else "Желудочковая экстрасистолия")
        label_uz = ("Juft ventrikulyar ekstrasistoliya (kuplet"
                    if code == "ventricular_couplet" else "Ventrikulyar ekstrasistoliya")
        suffix = ")" if code == "ventricular_couplet" else ""
        out.append(Finding(
            code=code, group="rhythm",
            label_ru=f"{label_ru}{suffix} — {summary.n_ventricular} ЖЭ / "
                     f"{summary.n_beats} уд., {summary.burden:.0%}",
            label_uz=f"{label_uz}{suffix} — {summary.n_ventricular} VES / "
                     f"{summary.n_beats}, {summary.burden:.0%}",
            evidence=ev, confidence=0.75,
        ))
    return out


@dataclass
class EctopySummary:
    n_beats: int = 0
    n_ventricular: int = 0
    bigeminy: bool = False
    max_vt_run: int = 0  # longest run of consecutive ventricular beats
    vt: bool = False      # ventricular tachycardia (fast, sustained-enough run)

    @property
    def burden(self) -> float:
        return round(self.n_ventricular / self.n_beats, 3) if self.n_beats else 0.0


# VT requires a fast, several-beat run — tuned on MIT-BIH DS2 windows to a
# false-positive-free operating point (PPV 1.0) for a §10 critical alert:
# a shorter/slower run over-calls on misclassified-V clusters (PPV ~0.1).
_VT_MIN_RUN = 4
_VT_MAX_RR_MS = 600.0  # run rate > ~100 bpm


def summarize_ectopy(lead: np.ndarray, rpeaks, fs: float, model: BeatClassifier) -> EctopySummary:
    """Classify beats and summarise ventricular ectopy (count, burden, bigeminy, VT)."""
    X, idx = extract_beat_features(lead, rpeaks, fs)
    if len(X) == 0 or not model.fitted:
        return EctopySummary(n_beats=len(idx))
    labels = model.predict(X)
    is_v = [lab == "V" for lab in labels]
    n_v = sum(is_v)
    rp = np.asarray(rpeaks, dtype=int)
    # Longest run of consecutive ventricular beats, and whether any run qualifies
    # as VT (>=_VT_MIN_RUN beats at a tachycardic rate).
    max_run = 0
    vt = False
    i = 0
    while i < len(is_v):
        if is_v[i]:
            j = i
            while j < len(is_v) and is_v[j]:
                j += 1
            runlen = j - i
            max_run = max(max_run, runlen)
            if runlen >= _VT_MIN_RUN:
                rr = [(rp[idx[k + 1]] - rp[idx[k]]) / fs * 1000.0 for k in range(i, j - 1)]
                if rr and float(np.mean(rr)) <= _VT_MAX_RR_MS:
                    vt = True
            i = j
        else:
            i += 1
    # Bigeminy: a PVC every 2nd beat (gap 2 between ventricular beats). Trigeminy
    # was evaluated on MIT-BIH but is too fragile under imperfect V-detection to
    # report (0.0 sensitivity on DS2 windows).
    v_pos = [k for k, v in enumerate(is_v) if v]
    from itertools import pairwise
    gaps = [b - a for a, b in pairwise(v_pos)]
    bigeminy = False
    if len(gaps) >= 3 and max_run < 3:  # a run is VT, not an allorhythmia
        bigeminy = sum(g == 2 for g in gaps) / len(gaps) >= 0.6
    return EctopySummary(n_beats=len(is_v), n_ventricular=n_v, max_vt_run=max_run,
                         vt=vt, bigeminy=bigeminy)


# 12-lead PVC beat rule (D25). Chosen on development data only (Chapman/Ningbo +
# PTB-XL outside test fold 10): record-level sens 0.73/0.74, spec 0.965/0.968,
# versus 0.31/0.29 and 0.93/0.89 for the MIT-BIH LDA with >=2 V beats.
_PVC_PRE_MAX = 0.90       # premature: preceding RR <= 0.90 x median RR
_PVC_POST_MIN = 1.10      # compensatory pause: following RR >= 1.10 x median RR
_PVC_CORR_MAX = 0.90      # shape differs from the dominant beat (mean over leads)
_PVC_LEADS = ("II", "V1", "V5")
_PVC_HALF_S = 0.10
_PAGE_EDGE_S = 0.15        # D421: whole complexes only, this far from where a lead begins and ends (measure's own margin)
_QRS_GAP_MAX_S = 0.04      # ... and with no more than this of the QRS window (200 ms) missing
_PAGE_STRIP_BEATS = 0.8    # D421: the rhythm strip of a page is what shows this share of the beats
# D387: a beat the rule above calls PVC whose QRS is as narrow as the dominant beat's and alike in shape is a premature
# supraventricular beat (SPH 12-lead, D386: such "PVCs" were 27 of 239 PAC records and 0 of 411 PVC records).
PVC_NARROW_SKIP = False      # D387 / D388: not accepted (fresh PTB-XL PVC -1.8 p.p.) — off; see DECISIONS
PVC_NARROW_QRS_MAX_MS = 120.0   # D388: the record's QRS must be narrower than this (BBB / IVCD: a PVC is no wider)
PVC_NARROW_WIDTH_MAX = 1.15   # QRS width (10-90 % of the derivative's energy in +-100 ms) / the dominant beat's
PVC_NARROW_CORR_MIN = 0.70    # QRS correlation in +-50 ms (mean over the leads)
_PVC_QRS_HALF_S = 0.05


def _qrs_width(x: np.ndarray, fs: float) -> float:
    """Span holding the central 80 % of the derivative's energy (D376's width proxy), in seconds."""
    d = np.diff(np.asarray(x, dtype=float)) ** 2
    c = np.cumsum(d) / (d.sum() + 1e-12)
    return float((np.searchsorted(c, 0.9) - np.searchsorted(c, 0.1)) / fs)


def _narrow_and_alike(segs: dict, tmpl: dict, k: int, half: int, fs: float) -> bool:
    """D387: the beat's QRS is no wider than PVC_NARROW_WIDTH_MAX x the template's and correlates >= PVC_NARROW_CORR_MIN."""
    q = int(_PVC_QRS_HALF_S * fs)
    ratios, cors = [], []
    for n in segs:
        x, t = segs[n][k], tmpl[n]
        ratios.append(_qrs_width(x, fs) / max(_qrs_width(t, fs), 1e-3))
        a, b = x[half - q:half + q], t[half - q:half + q]
        cors.append(float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else 0.0)
    return float(np.median(ratios)) <= PVC_NARROW_WIDTH_MAX and float(np.mean(cors)) >= PVC_NARROW_CORR_MIN


def _bigeminal_rr(rr: np.ndarray) -> bool:
    """RR alternating short-long: most consecutive pairs differ by >= 15 % in alternating sign."""
    if rr.size < 5:
        return False
    d = np.diff(rr) / np.median(rr)
    big = np.abs(d) >= 0.15
    alt = np.sign(d[1:]) != np.sign(d[:-1])
    return bool(np.mean(big) >= 0.7 and np.mean(alt) >= 0.7)


class _Shapes:
    """The QRS shapes of the beats ``ok`` (indices into ``rp``) and how alike they are to the dominant beat.

    A record: over II, V1 and V5, as the rules were tuned. A digitised page (D421) prints each lead for a part of the time
    only; where it is not printed the samples are blank, and a blank correlates with anything or nothing: every early beat of
    a 3x4 page looked ventricular. There a beat is compared in the leads printed around it: the chest leads as one voice, II
    as another, the other limb leads only where fewer than two chest leads stand (the owner's word: V1-V6, the rest as
    needed). A column shows three to seven beats and a ventricular run may be most of them, so its dominant beat is made not
    of all of them but of those that came in time and look so in the rhythm strip. Without a strip every column stands on
    its own: two beats alike, at least one of them in time."""

    def __init__(self, sig, rp: np.ndarray, ok: list[int], fs: float, leads=None):
        half = int(_PVC_HALF_S * fs)
        windows = getattr(sig.provenance, "lead_windows", None)
        printed = [n for n in sig.lead_names if n in (windows or {})]
        usual = [n for n in leads or _PVC_LEADS if n in sig.lead_names] or list(sig.lead_names[:3])
        self.seen = {n: _seen(sig, n, rp[ok], half, fs) for n in printed}
        self.page = bool(printed) and not all(n in printed and _spans(windows[n], rp[ok] / fs) for n in usual)
        self.leads = printed if self.page else usual             # a page that prints these all along is read as a record
        self.window = {n: tuple(windows[n]) for n in printed}
        self.segs = {n: np.stack([sig.lead(n)[rp[i] - half:rp[i] + half].astype(float) for i in ok]) for n in self.leads}
        if not self.page:
            return
        rr = np.diff(rp).astype(float)
        ref = float(np.percentile(rr, _RUN_TEMPLATE_RR_PCT))
        self.in_time = {k for k, i in enumerate(ok) if i and rr[i - 1] >= _RUN_TEMPLATE_PRE_MIN * ref}
        shown = {n: int(v.sum()) for n, v in self.seen.items()}
        most = max(shown.values())                               # the rhythm strip: what is printed (nearly) all the time
        self.strip = [n for n in self.leads if shown[n] == most] if most >= _PAGE_STRIP_BEATS * len(ok) else []

    def template(self, pick=None) -> dict[str, np.ndarray]:
        """The dominant beat of every lead: the median of the beats ``pick`` (of all, when None)."""
        if not self.page:
            return {n: np.median(self.segs[n] if pick is None else self.segs[n][pick], axis=0) for n in self.leads}
        every = range(len(self.segs[self.leads[0]]))
        if pick is None:
            pick = sorted(self.in_time) if len(self.in_time) >= 3 else every
        tmpl = self._medians(self.strip, pick)
        if tmpl:                                                 # one beat of a column is enough: the strip vouches for it
            own = [k for k in self._like(tmpl, every) if k in self.in_time or k in pick]
            return self._medians(self.leads, own if len(own) >= 2 else pick)
        out = {}
        for column in dict.fromkeys(self.window.values()):       # the pause after an ectopic beat may leave one beat in time
            leads = [n for n in self.leads if self.window[n] == column]
            here = [k for k in pick if any(self.seen[n][k] for n in leads)]
            if len(here) == 1:
                here = self._like(self._medians(leads, here), every)
            out |= self._medians(leads, here, 2)
        return out

    def _like(self, tmpl: dict, beats) -> list[int]:
        """Those of ``beats`` that look like ``tmpl`` in the leads that show them, taken together."""
        alike = {k: [_corr(self.segs[n][k], t) for n, t in tmpl.items() if self.seen[n][k]] for k in beats}
        return [k for k, r in alike.items() if r and np.mean(r) > _PVC_CORR_MAX]

    def _medians(self, leads: list[str], pick, least: int = 1) -> dict[str, np.ndarray]:
        own = {n: [k for k in pick if self.seen[n][k]] for n in leads}
        return {n: np.median(self.segs[n][beats], axis=0) for n, beats in own.items() if len(beats) >= least}

    def leads_at(self, k: int, tmpl: dict) -> list[str]:
        """The leads beat ``k`` can be compared in; of a page may be none: the beat is not judged."""
        return [n for n in tmpl if self.seen[n][k]] if self.page else self.leads

    def alike(self, k: int, tmpl: dict, of=np.mean) -> float:
        """Correlation with the dominant beat, mean over the leads (of a page: ``of`` their groups); nan when there is none."""
        leads = self.leads_at(k, tmpl)
        if not self.page:
            return float(np.mean([np.corrcoef(self.segs[n][k], tmpl[n])[0, 1] for n in leads]))
        chest, limb = [n for n in leads if n[0] == "V"], [n for n in leads if n[0] != "V" and n != "II"]
        voices = [np.mean([_corr(self.segs[n][k], tmpl[n]) for n in chest])] if chest else []
        if "II" in leads:
            voices.append(_corr(self.segs["II"][k], tmpl["II"]))
        if limb and len(chest) < 2:                              # together, each by its size: a flat aVL has no say
            voices.append(_corr(np.stack([self.segs[n][k] for n in limb]), np.stack([tmpl[n] for n in limb])))
        return float(of(voices)) if voices else float("nan")

    def widths(self, fs: float) -> np.ndarray:
        """QRS width of every beat; of a page in the rhythm strip (widths of different leads do not compare), inf where
        there is none."""
        if not self.page:
            return _beat_widths(self.segs, self.leads, fs)
        if not self.strip:
            return np.full(len(self.segs[self.leads[0]]), np.inf)
        return np.where(np.all([self.seen[n] for n in self.strip], axis=0), _beat_widths(self.segs, self.strip, fs), np.inf)


def _spans(window: tuple[float, float], t: np.ndarray) -> bool:
    """Whether a lead printed in ``window`` (s) has every beat ``t`` in it."""
    return len(t) == 0 or bool(window[0] <= t[0] and t[-1] <= window[1])


def _seen(sig, lead: str, rp: np.ndarray, half: int, fs: float) -> np.ndarray:
    """Which beats of a digitised page ``lead`` shows: their QRS is inside its window and all of it but _QRS_GAP_MAX_S was read.
    A clean page is read with a dozen gaps of a millimetre or less: they are bridged, and spoil no shape."""
    from cardiolens.layer3_measure.measure import _lead_off

    if _lead_off(sig, lead):
        return np.zeros(len(rp), dtype=bool)
    t, w = np.asarray(rp, dtype=float) / fs, half / fs
    t0, t1 = sig.provenance.lead_windows[lead]
    keep = (t >= t0 + _PAGE_EDGE_S) & (t <= t1 - _PAGE_EDGE_S)
    lost = np.zeros(len(rp))
    for a, b in (getattr(sig.provenance, "sample_mask", None) or {}).get(lead, []):
        lost += np.clip(np.minimum(t + w, b) - np.maximum(t - w, a), 0.0, None)
    return keep & (lost <= _QRS_GAP_MAX_S) & np.array([np.ptp(sig.lead(lead)[r - half:r + half]) > 0 for r in rp], dtype=bool)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    """Correlation of two shapes, or of two sets of them (leads x samples), each lead about its own mean."""
    a, b = a - a.mean(axis=-1, keepdims=True), b - b.mean(axis=-1, keepdims=True)
    return float((a * b).sum() / max(float(np.sqrt((a * a).sum() * (b * b).sum())), 1e-9))


def detect_pvc_beats(sig, rpeaks, fs: float, qrs_ms: float | None = None) -> list[int]:
    """Indices (into ``rpeaks``) of beats meeting the 12-lead PVC rule.

    A PVC is premature, followed by a compensatory pause, and shaped unlike
    the record's dominant beat in several leads at once (mean correlation to
    the per-lead median beat over II, V1 and V5). Interior beats only.
    """
    rp = np.asarray(rpeaks, dtype=int)
    if rp.size < 5:
        return []
    narrow_ok = (PVC_NARROW_SKIP and len(sig.lead_names) >= 8          # D387: 12-lead records only (a Holter keeps the rule)
                 and qrs_ms is not None and qrs_ms < PVC_NARROW_QRS_MAX_MS)   # D388: and a narrow dominant QRS
    half = int(_PVC_HALF_S * fs)
    n_samples = sig.signal.shape[1]
    ok = [i for i, r in enumerate(rp) if r - half >= 0 and r + half < n_samples]
    if len(ok) < 5:
        return []
    shapes = _Shapes(sig, rp, ok, fs)
    rr = np.diff(rp).astype(float)
    med = float(np.median(rr)) or 1.0
    # Bigeminy (D204): half the beats are early, so the median RR sits between the short and the
    # long one and the median beat blends both shapes. Prematurity is then judged against the
    # upper-quartile RR, and the template is built from the beats that are not early.
    ref = med
    if _bigeminal_rr(rr):
        ref = float(np.percentile(rr, _RUN_TEMPLATE_RR_PCT))
        late = [k for k, i in enumerate(ok) if i > 0 and rr[i - 1] >= 0.92 * ref]
        tmpl = shapes.template(late if len(late) >= 3 else None)
    else:
        tmpl = shapes.template()
    out = []
    for k, i in enumerate(ok):
        if i == 0 or i >= len(rp) - 1:
            continue
        if rr[i - 1] / ref > _PVC_PRE_MAX or rr[i] / med < _PVC_POST_MIN:
            continue
        if shapes.alike(k, tmpl) <= _PVC_CORR_MAX:
            if narrow_ok and _narrow_and_alike({n: shapes.segs[n] for n in shapes.leads_at(k, tmpl)}, tmpl, k, half, fs):
                continue                                   # D387: a narrow, alike premature beat is not a PVC
            out.append(i)
    return out




# Ventricular couplets (D253): two consecutive beats shaped unlike the dominant beat, the first premature, the
# pause after the second; the single-PVC rule cannot see the first one (no compensatory pause after it).
# Thresholds picked on MIT-BIH + INCART (D254: 0.65 of couplet windows, false 4.9 %), accepted on SVDB (0.69, false
# 3.6 %). The pause after the second beat is not required (post_min 0) and the envelope recovery is off by default.
COUPLET_CORR_MAX = 0.85     # both beats unlike the dominant beat (mean over II, V1, V5); D253 even-half pick
COUPLET_PRE_MAX = 1.00      # first beat: preceding RR <= this x reference RR
COUPLET_POST_MIN = 0.0      # after the second beat: RR >= this x median RR (0 = not required, D254)


def detect_ventricular_couplets(sig, rpeaks, fs: float, *, corr_max: float = COUPLET_CORR_MAX,
                                pre_max: float = COUPLET_PRE_MAX, post_min: float = COUPLET_POST_MIN,
                                recover: bool = False) -> list[int]:
    """Sample position (R) of the first beat of each couplet (a pair not inside a run of >= 3 unlike-shaped
    beats); with ``recover`` the search also uses envelope peaks the beat detector left out (D254)."""
    rp0 = np.asarray(rpeaks, dtype=int)
    if rp0.size < 6:
        return []
    rr0 = np.diff(rp0).astype(float)
    med = float(np.median(rr0)) or 1.0
    ref = float(np.percentile(rr0, _RUN_TEMPLATE_RR_PCT)) or med
    # D254: complexes the global recovery (D75) leaves out because an inserted ectopic beat makes the rhythm
    # less regular are added here, for the couplet search only (the record's beats and rate are unchanged).
    rp = _with_missed_complexes(sig, rp0, fs) if recover else rp0
    half = int(_PVC_HALF_S * fs)
    n_samples = sig.signal.shape[1]
    ok = [i for i, r in enumerate(rp) if r - half >= 0 and r + half < n_samples]
    if len(ok) < 5:
        return []
    shapes = _Shapes(sig, rp, ok, fs)
    rr = np.diff(rp).astype(float)
    normal = [k for k, i in enumerate(ok) if i >= 1 and rr[i - 1] >= 0.92 * ref]
    pick = normal if len(normal) >= 3 else list(range(len(ok)))
    tmpl = shapes.template(pick)
    corr = np.ones(len(rp))
    for k, i in enumerate(ok):
        corr[i] = shapes.alike(k, tmpl)
    unlike = corr <= corr_max
    out = []
    for i in range(1, len(rp) - 2):
        if not (unlike[i] and unlike[i + 1]) or unlike[i - 1] or unlike[i + 2]:
            continue
        if rr[i - 1] / ref <= pre_max and rr[i + 1] / med >= post_min:
            out.append(int(rp[i]))
    return out


COUPLET_RECOVER_FRACTION = 0.5   # D254: an added complex reaches half the accepted beats' envelope level ...
COUPLET_RECOVER_GAP_S = 0.25     # ... and lies this far from every accepted beat


def _with_missed_complexes(sig, rp: np.ndarray, fs: float) -> np.ndarray:
    from scipy.signal import find_peaks

    from cardiolens.layer3_measure.delineation import spatial_velocity

    env = spatial_velocity(sig.signal, fs)
    w = int(0.15 * fs)
    ref = float(np.median([env[max(0, int(r) - w):int(r) + w].max() for r in rp]))
    if ref <= 0:
        return rp
    cand, _ = find_peaks(env, height=COUPLET_RECOVER_FRACTION * ref, distance=max(1, int(COUPLET_RECOVER_GAP_S * fs)))
    new = [int(c) for c in cand if np.min(np.abs(rp - c)) > COUPLET_RECOVER_GAP_S * fs]
    return np.unique(np.concatenate([rp, np.asarray(new, dtype=int)])) if new else rp


def couplet_finding(couplets: list[int]):
    """ventricular_couplets (D254): non-critical, 'show a physician'."""
    from cardiolens.contracts.findings import Evidence, Finding

    n = len(couplets)
    return Finding(
        code="ventricular_couplets", group="rhythm",
        label_ru=f"Парные желудочковые экстрасистолы (куплеты): {n} — предвестник ЖТ, покажите врачу",
        label_uz=f"Juft qorincha ekstrasistolalari (kupletlar): {n} — JT xabarchisi, shifokorga ko'rsating",
        evidence=[Evidence(feature="couplets", value=str(n))], confidence=0.65)


# Supraventricular (atrial / junctional) premature beats (D204; AHA/ACCF/HRS 2009 statement list,
# ESC 2019 SVT): early, but shaped like the dominant beat — the impulse reaches the ventricles over
# the normal pathway. Prematurity is judged against the strip's reference RR (upper quartile, as for
# the runs: the median is ectopic when ectopy dominates) and against the RR just before, so the slow
# drift of a sinus arrhythmia is not called premature.
PAC_PRE_REF_MAX = 0.80     # preceding RR <= this x reference RR
PAC_PRE_PREV_MAX = 0.85    # ... and <= this x the RR before it
PAC_CORR_MIN = 0.90        # same shape as the dominant beat (mean over II, V1, V5)


def pac_beat_stats(sig, rpeaks, fs: float, skip=()) -> list[tuple[int, float, float, float]]:
    """(index, pre-RR / reference RR, pre-RR / previous RR, shape correlation) for interior beats
    not in ``skip`` (the PVCs); the PAC rule thresholds these."""
    rp = np.asarray(rpeaks, dtype=int)
    if rp.size < 5:
        return []
    half = int(_PVC_HALF_S * fs)
    n_samples = sig.signal.shape[1]
    ok = [i for i, r in enumerate(rp) if r - half >= 0 and r + half < n_samples]
    if len(ok) < 5:
        return []
    shapes = _Shapes(sig, rp, ok, fs)
    tmpl = shapes.template()
    rr = np.diff(rp).astype(float)
    ref = float(np.percentile(rr, _RUN_TEMPLATE_RR_PCT)) or 1.0
    skip = set(skip)
    out = []
    for k, i in enumerate(ok):
        if i < 2 or i >= len(rp) - 1 or i in skip or (i - 1) in skip:
            continue
        if shapes.page and len(shapes.leads_at(k, tmpl)) < 2:    # D421: one lead shows many a ventricular beat like the others
            continue
        out.append((i, rr[i - 1] / ref, rr[i - 1] / rr[i - 2], shapes.alike(k, tmpl)))
    return out


def detect_pac_beats(sig, rpeaks, fs: float, skip=()) -> list[int]:
    return [i for i, pre_ref, pre_prev, corr in pac_beat_stats(sig, rpeaks, fs, skip)
            if pre_ref <= PAC_PRE_REF_MAX and pre_prev <= PAC_PRE_PREV_MAX and corr >= PAC_CORR_MIN]


# Sinus arrhythmia (D204; AHA/ACCF/HRS 2009: sinus rhythm whose P-P varies by more than 10 %, here
# 25 % of the median RR — PTB-XL labels only the marked kind): a conducted P with a stable PR on a
# rhythm without premature beats. Where the P is beyond doubt it replaces "irregular rhythm, exclude
# AF"; otherwise both are named.
SA_RANGE_MIN = 0.25        # (max RR - min RR) / median RR
SA_PR_STD_MAX_MS = 40.0
SA_SURE_P_ONSET = 0.8      # refined P onset before >= 80 % of beats ...
SA_SURE_PR_STD_MS = 25.0   # ... with the PR within this


def sinus_arrhythmia_finding(m, fs: float):
    from cardiolens.contracts.findings import Evidence, Finding

    rp = np.asarray(m.r_peaks_samples or [], dtype=float)
    if rp.size < 5 or m.pr_std_ms is None or m.pr_std_ms >= SA_PR_STD_MAX_MS:
        return None
    rr = np.diff(rp) / fs * 1000.0
    rel = float((rr.max() - rr.min()) / np.median(rr))
    if rel < SA_RANGE_MIN:
        return None
    return Finding(code="sinus_arrhythmia", group="rhythm",
                   label_ru=f"Синусовая аритмия (RR {rr.min():.0f}–{rr.max():.0f} мс, P перед каждым QRS)",
                   label_uz=f"Sinus aritmiyasi (RR {rr.min():.0f}–{rr.max():.0f} ms)",
                   evidence=[Evidence(feature="rr_range_rel", value=f"{rel:.2f}"),
                             Evidence(feature="pr_std_ms", value=str(m.pr_std_ms))], confidence=0.6)


def _allorhythmia(idx: list[int], every: int) -> bool:
    """Ectopic beats on every ``every``-th beat (bigeminy 2, trigeminy 3): >= 3 beats, most gaps equal."""
    from itertools import pairwise

    gaps = [b - a for a, b in pairwise(idx)]
    return len(idx) >= 3 and sum(g == every for g in gaps) / len(gaps) >= 0.6


def pac_findings(pac_idx: list[int], n_beats: int):
    """supraventricular_ectopy, or atrial bigeminy / trigeminy (D204)."""
    from cardiolens.contracts.findings import Evidence, Finding

    if not pac_idx:
        return []
    burden = len(pac_idx) / max(1, n_beats)
    ev = [Evidence(feature="pac_count", value=str(len(pac_idx))),
          Evidence(feature="beats", value=str(n_beats)),
          Evidence(feature="burden", value=f"{burden:.0%}")]
    if _allorhythmia(pac_idx, 2):
        return [Finding(code="atrial_bigeminy", group="rhythm",
                        label_ru=f"Наджелудочковая (предсердная) бигеминия (НЖЭ {burden:.0%} ударов)",
                        label_uz=f"Supraventrikulyar bigeminiya (SVES {burden:.0%})", evidence=ev, confidence=0.65)]
    if _allorhythmia(pac_idx, 3):
        return [Finding(code="atrial_trigeminy", group="rhythm",
                        label_ru=f"Наджелудочковая (предсердная) тригеминия (НЖЭ {burden:.0%} ударов)",
                        label_uz=f"Supraventrikulyar trigeminiya (SVES {burden:.0%})", evidence=ev, confidence=0.65)]
    return [Finding(code="supraventricular_ectopy", group="rhythm",
                    label_ru=f"Наджелудочковая экстрасистолия — {len(pac_idx)} НЖЭ / {n_beats} уд.",
                    label_uz=f"Supraventrikulyar ekstrasistoliya — {len(pac_idx)} SVES / {n_beats}",
                    evidence=ev, confidence=0.65)]

# Ventricular runs (non-sustained VT) on a 10-s strip (D40; first iteration D38).
# Chosen on MIT-BIH DS1+DS2, INCART windows and PTB-XL/Chapman development records.
_RUN_LEADS = ("II", "MLII", "V1", "V5")
_RUN_TEMPLATE_PRE_MIN = 0.92   # template beats: not premature (pre-RR >= 0.92 x reference RR)
_RUN_TEMPLATE_RR_PCT = 75.0    # reference RR: upper quartile of the strip RR (D94; the median is ectopic when ectopy dominates)
_RUN_CORR_MAX = 0.80           # every run beat: mean correlation to that template
_RUN_CORR_CORE = 0.70          # ... and at least one clearly abnormal beat
_RUN_MIN_BEATS = 3
_RUN_PRE_MAX = 0.90            # the run starts early: RR <= 0.90 x the RR before it
_RUN_PRE_INNER = 0.70          # ... or the run inside is clearly faster: mean inner RR <= 0.70 x the RR before it (D95)
_RUN_MAX_RR_MS = 600.0         # >= 100/min inside the run
_RUN_FASTER_THAN_REF = 0.90    # the run is faster than the rhythm: inner RR <= 0.90 x the reference RR (D98)
# A beat recovered from the multi-lead envelope (D75) is marked at the envelope peak,
# not the rhythm lead's R: it is compared with the template at its best alignment
# within this shift. Off-R, a normal beat reads as abnormal and three in a row made a
# false VT run (PTB-XL 15108, 18619, 4885, D87). Detector beats keep the strict match:
# a shift for every beat lets wide complexes fit too (INCART VT 46 -> 42 of 86).
_RUN_RECOVERED_SHIFT_MS = 40.0
# A detector beat marked off its R by up to the same shift is rescued only when the
# shifted match is near-perfect: the same shape displaced, not a wide complex that
# partly lines up (a plain shift for every beat cost INCART VT 46 -> 42, D87).
_RUN_SHIFTED_RESCUE_MIN = 0.95
_RUN_RECOVER = False                          # D314 (under test): recover missed complexes before the run search
_RUN_TEMPLATE_NARROW_MS: float | None = 20.0   # D307: template from beats within this (ms) of the narrowest QRS
# D265 (tuned in D264 on MIT-BIH + even INCART): a run at the strip's start or end (no beat before or
# after it): at least this many abnormal beats, inner RR <= this share of the reference RR. 0 turns it off.
_RUN_EDGE_MIN_BEATS = 4
_RUN_EDGE_FASTER = 0.80


def _best_corr(x: np.ndarray, tmpl: np.ndarray, shift: int) -> float:
    """Max correlation of the template against ``x`` (template length + 2*shift)."""
    n = tmpl.size
    best = -1.0
    for s in range(2 * shift + 1):
        with np.errstate(invalid="ignore"):                    # a trace that ends inside the beat
            c = np.corrcoef(x[s:s + n], tmpl)[0, 1]
        if np.isfinite(c) and c > best:
            best = float(c)
    return best


def _beat_widths(segs: dict, leads, fs: float) -> np.ndarray:
    """QRS width (ms) of each beat window: span where the summed |slope| over the leads stays >= 30 % of its peak."""
    env = sum(np.abs(np.diff(segs[n], axis=1)) / (np.abs(np.diff(segs[n], axis=1)).max(axis=1, keepdims=True) + 1e-9)
              for n in leads)
    out = np.empty(env.shape[0])
    for k, e in enumerate(env):
        above = np.flatnonzero(e >= 0.3 * e.max())
        out[k] = (above[-1] - above[0]) / fs * 1000.0 if above.size >= 2 else 0.0
    return out


def _steady(rr: np.ndarray) -> float:
    """The longest step of a run, but for one twice as long as the others: a complex the detector missed, or one pause."""
    rr = np.sort(rr)
    return float(rr[-2] if len(rr) >= 3 and 1.6 <= rr[-1] / np.median(rr[:-1]) <= 2.4 else rr[-1])


def detect_ventricular_runs(sig, rpeaks, fs: float, recovered=None) -> list[tuple[int, int, float]]:
    """Runs of >= 3 consecutive premature, abnormally shaped beats at >= 100/min.

    Returns ``(first_beat, n_beats, rate_per_min)`` per run. The template is built
    from beats that are not premature, so a run that is a large share of the strip
    does not become the template itself; a run must be followed by a beat (a run
    cut by the strip end is indistinguishable from end-of-strip filter artefact).
    """
    rp = np.asarray(rpeaks, dtype=int)
    if rp.size < 6:
        return []
    if _RUN_RECOVER:
        # D314: wide complexes inside a run are what the R detector misses most (10 of 18 missed 3-beat runs); the
        # couplet rule's recovery (D254) adds complexes the multi-lead envelope shows but the detector skipped
        rp = _with_missed_complexes(sig, rp, fs)
    half = int(_PVC_HALF_S * fs)
    n_samples = sig.signal.shape[1]
    ok = [i for i, r in enumerate(rp) if r - half >= 0 and r + half < n_samples]
    if len(ok) < 5:
        return []
    shapes = _Shapes(sig, rp, ok, fs, _RUN_LEADS)
    rr = np.diff(rp).astype(float)
    med = float(np.percentile(rr, _RUN_TEMPLATE_RR_PCT)) or 1.0
    timing_normal = [k for k, i in enumerate(ok) if i >= 1 and rr[i - 1] >= _RUN_TEMPLATE_PRE_MIN * med]
    pick = timing_normal if len(timing_normal) >= 3 else list(range(len(ok)))
    if _RUN_TEMPLATE_NARROW_MS is not None:
        # D307: when the run is most of the strip, its own beats are "not premature" and become the template
        # (D306: 7 of 13 missed runs); a sinus / conducted beat is the narrowest QRS of the strip.
        width = shapes.widths(fs)
        narrow = [k for k in range(len(ok)) if np.isfinite(width[k]) and width[k] <= float(np.min(width)) + _RUN_TEMPLATE_NARROW_MS]
        if shapes.page:                             # D421: in one lead a ventricular beat may be the narrowest: only those in time
            narrow = [k for k in narrow if k in shapes.in_time]
        if len(narrow) >= 3:
            pick = narrow
            # ... and the reference cycle is the one that ends on those beats, not the strip's (fast) RR
            ends = [rr[ok[k] - 1] for k in narrow if ok[k] >= 1]
            if ends:
                med = float(np.median(ends)) or med
    tmpl = shapes.template(pick)
    corr = np.ones(len(rp))
    shift = int(_RUN_RECOVERED_SHIFT_MS / 1000.0 * fs)
    rec = {int(r) for r in (recovered or [])}
    for k, i in enumerate(ok):
        leads = shapes.leads_at(k, tmpl)
        if shapes.page and leads in ([], ["V1"], ["V5"]):
            continue                                # D421: V1 or V5 alone shows the aberrant beats of AF as ventricular ones
        corr[i] = shapes.alike(k, tmpl, min)        # of a page the least alike group of leads: three beats in a row must be so
        r = int(rp[i])
        if (corr[i] <= _RUN_CORR_MAX and shift and r - half - shift >= 0
                and r + half + shift < n_samples):
            shifted = float(np.mean([
                _best_corr(sig.lead(n)[r - half - shift:r + half + shift].astype(float), tmpl[n], shift)
                for n in leads]))
            if r in rec or shifted >= _RUN_SHIFTED_RESCUE_MIN:
                corr[i] = max(corr[i], shifted)
    abnormal = corr <= _RUN_CORR_MAX
    step = _steady if shapes.page else np.mean      # D421: of a page every step of a run is fast: one beat in time, and it is none
    out = []
    j = 0
    while j < len(rp):
        if not abnormal[j]:
            j += 1
            continue
        e = j
        while e < len(rp) and abnormal[e]:
            e += 1
        inner_ms = rr[j:e - 1] / fs * 1000.0
        # Prematurity against the preceding cycle, not the strip median: with frequent
        # ectopy the median itself is short (D38 missed 19 INCART runs this way).
        if (e - j >= _RUN_MIN_BEATS and j >= 2 and e < len(rp)
                and float(corr[j:e].min()) <= _RUN_CORR_CORE
                and (rr[j - 1] <= _RUN_PRE_MAX * rr[j - 2]
                     or float(np.mean(rr[j:e - 1])) <= _RUN_PRE_INNER * rr[j - 2])
                and float(np.mean(inner_ms)) <= _RUN_MAX_RR_MS
                and (not _RUN_FASTER_THAN_REF or float(step(rr[j:e - 1])) <= _RUN_FASTER_THAN_REF * med)):
            out.append((j, e - j, round(60000.0 / float(np.mean(inner_ms)))))
        elif (_RUN_EDGE_MIN_BEATS and e - j >= _RUN_EDGE_MIN_BEATS and (j < 2 or e >= len(rp))
                and float(corr[j:e].min()) <= _RUN_CORR_CORE
                and float(np.mean(inner_ms)) <= _RUN_MAX_RR_MS
                and float(step(rr[j:e - 1])) <= _RUN_EDGE_FASTER * med):
            # D265: a run cut by the strip's start or end has no beat before / after it to judge its
            # prematurity; it counts when it is longer and clearly faster than the rhythm instead.
            out.append((j, e - j, round(60000.0 / float(np.mean(inner_ms)))))
        j = e
    return out


def vt_run_finding(runs: list[tuple[int, int, float]]):
    """ventricular_tachycardia (critical) for the longest detected run (D40)."""
    from cardiolens.contracts.findings import Evidence, Finding

    _, n, rate = max(runs, key=lambda r: r[1])
    return Finding(
        code="ventricular_tachycardia", group="rhythm",
        # The run detector sees premature beats shaped unlike the dominant QRS: VT and an
        # aberrated SVT run look alike to it (D92: PTB-XL 21033, 12490), and a run on a
        # 10 s strip is non-sustained by definition.
        label_ru=(f"Пробежка широких комплексов ({n} комплексов, ~{int(rate)}/мин): "
                  "вероятна неустойчивая ЖТ, аберрация не исключена"),
        label_uz=(f"Keng komplekslar yugurishi ({n} kompleks, ~{int(rate)}/daq): "
                  "ehtimoliy beqaror JT, aberratsiya istisno qilinmagan"),
        evidence=[Evidence(feature="run_beats", value=str(n)),
                  Evidence(feature="run_rate_per_min", value=str(int(rate))),
                  Evidence(feature="runs", value=str(len(runs)))],
        confidence=0.7, critical=True,
    )


def pvc_findings(pvc_idx: list[int], n_beats: int):
    """ventricular_bigeminy (PVC on alternate beats) or ventricular_ectopy (D25)."""
    from itertools import pairwise

    from cardiolens.contracts.findings import Evidence, Finding

    if not pvc_idx:
        return []
    burden = len(pvc_idx) / max(1, n_beats)
    ev = [Evidence(feature="pvc_count", value=str(len(pvc_idx))),
          Evidence(feature="beats", value=str(n_beats)),
          Evidence(feature="burden", value=f"{burden:.0%}")]
    gaps = [b - a for a, b in pairwise(pvc_idx)]
    if len(pvc_idx) >= 3 and sum(g == 2 for g in gaps) / len(gaps) >= 0.6:
        return [Finding(code="ventricular_bigeminy", group="rhythm",
                        label_ru=f"Желудочковая бигеминия (ЖЭ {burden:.0%} ударов)",
                        label_uz=f"Ventrikulyar bigeminiya (VES {burden:.0%})",
                        evidence=ev, confidence=0.7)]
    if _allorhythmia(pvc_idx, 3):   # D204
        return [Finding(code="ventricular_trigeminy", group="rhythm",
                        label_ru=f"Желудочковая тригеминия (ЖЭ {burden:.0%} ударов)",
                        label_uz=f"Ventrikulyar trigeminiya (VES {burden:.0%})",
                        evidence=ev, confidence=0.7)]
    return [Finding(code="ventricular_ectopy", group="rhythm",
                    label_ru=f"Желудочковая экстрасистолия — {len(pvc_idx)} ЖЭ / {n_beats} уд.",
                    label_uz=f"Ventrikulyar ekstrasistoliya — {len(pvc_idx)} VES / {n_beats}",
                    evidence=ev, confidence=0.75)]
