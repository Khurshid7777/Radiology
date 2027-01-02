"""Layer 3 — detection and measurements (TZ §6).

QRS detection and P/QRS/T delineation via neurokit2, interval measurement
(PR/QRS/QT + QTc Bazett/Fridericia/Framingham), heart rate / regularity / HRV,
frontal QRS axis, ST measurement at J+60/80 ms, Sokolow-Lyon voltage, and simple
morphology descriptors (peaked/flat/inverted T, U waves).

Where delineation is unreliable we record a note and leave the field ``None``
rather than fabricating a value (TZ §0).
"""

from __future__ import annotations

import warnings
from itertools import pairwise

import numpy as np

from cardiolens.contracts.features import (
    Axes,
    Intervals,
    Measurements,
    STMeasurement,
    TWave,
)
from cardiolens.contracts.signal import SignalRepresentation
from cardiolens.layer2_preprocess.quality import is_lead_off
from cardiolens.layer3_measure.atrial import (
    FLUTTER_BAND_BPM,
    FLUTTER_SPECTRAL_LEADS,
    P_TRAIN_LEADS,
    atrial_activity,
    fwave_index,
    p_train,
    p_train_dissociated,
)
from cardiolens.layer3_measure.delineation import (
    P_ONSET_MIN_FRACTION,
    P_ONSET_MIN_UV,
    QT_AVERAGED_LONGER_MS,
    QT_BORDER_QTC,
    QT_NOISY,
    envelope_floor,
    qrs_bounds_envelope,
    qt_multilead,
    qt_of_averaged_beat,
    refine_p_onsets,
    spatial_velocity,
    terminal_qrs_sign,
)
from cardiolens.layer3_measure.global_beat import (
    global_q_waves,
    global_right_precordial_st,
    global_rsr_prime,
    global_terminal_s,
)
from cardiolens.layer3_measure.intervals import (
    qtc_bazett,
    qtc_framingham,
    qtc_fridericia,
)
from cardiolens.layer3_measure.pacing import pacing_spike_coupling
from cardiolens.layer3_measure.voltages import measure_voltages

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Lead preferred for rhythm/delineation.
_RHYTHM_LEAD_PREFERENCE = ["II", "V5", "V2", "I"]

# A beat's P wave counts as "present/organized" when its P-region peak-to-peak is at
# least this fraction of the R-wave amplitude reference. Below it (e.g. AF fibrillatory
# waves) the beat contributes to a low p_wave_ratio, which the AF rule keys on (§7.1).
# Calibrated on the PhysioNet ecg-arrhythmia set (sinus P/R ~0.21 vs AF ~0.10).
P_PRESENCE_FRACTION = 0.15

# PR-segment window used as the ST baseline: [onset-50 ms, onset-10 ms].
ST_BASELINE_MS = (50.0, 10.0)
J_REFINE_MS = 40                 # per-lead J may move this far past the envelope QRS offset
J_REFINE_SLOPE_FRACTION = 0.15   # ... to where the lead's slope is this fraction of its QRS slope

# Non-QRS detection filter: envelope peak below this fraction of the 90th-percentile
# envelope peak across detections = P or T wave, not a beat.
OVERSENSE_ENV_FRACTION = 0.25

# Beat-to-beat PR standard deviation below this = a fixed PR = conducted rhythm;
# an AV-dissociation candidate with a stable PR is rejected.
PR_STD_DISSOCIATION_MS = 40.0
SHORT_RECORD_S = 3.0          # shorter (a device-screen photo, D122): delineate from two beats
SHORT_RECORD_MIN_BEATS = 2
# QRS upstroke ~30 mV/s; P and T waves 1-3 mV/s. Kept below by a 2x scale error (D122).
SHORT_RECORD_MIN_SLOPE_UV_S = 8000.0
# D112 (plan step 5a): AV dissociation from the QRS-independent P train instead of the
# residual autocorrelation and its PR vetoes. Accepted on the held-out check.
ATRIAL_P_TRAIN = True
# ... and a dissociation candidate needs organised P waves (AF has none).
AV_DISSOCIATION_MIN_P_RATIO = 0.3


P_GRID_BLOCK = False   # D316: atrial grid route for complete AV block (off until accepted)

def _lacks_organised_p(p_wave_ratio: float | None, n_beats: int) -> bool:
    """Too few beats with an organised P for AV dissociation (AF with a slow response).

    A complete block at 35-45/min leaves only 6-7 beats on a 10 s strip, so one beat
    more or less at the record edge moved the plain share across the threshold (2/6 =
    0.33 passed, 2/7 = 0.29 vetoed a synthetic block). The share is taken with one beat
    of slack, (P + 1) / (beats + 1): a paced record with P before 2 of 11 beats (PTB-XL
    12000) is still vetoed, and on PTB-XL no other record reached this veto.
    """
    n_p = round((p_wave_ratio or 0.0) * n_beats)
    return (n_p + 1) / (n_beats + 1) < AV_DISSOCIATION_MIN_P_RATIO


# D261: scanner warnings that mark a read the D236 retry overshoots on (noisy traces).
_RETRY_BLOCKING_WARNINGS = ("SEGMENTER_FALLBACK", "GRID_IN_TRACE", "LOW_RESOLUTION_COARSE")


def _clean_scanner_read(sig: SignalRepresentation) -> bool:
    """A page read by the ECG scanner (adapter note ``ecgscan ...``) with none of the warnings
    above (the adapter's ``warnings: A, B`` note)."""
    notes = list(getattr(sig.provenance, "notes", None) or [])
    if not notes or not notes[0].startswith("ecgscan"):
        return False
    warned = {w.strip() for n in notes if n.startswith("warnings:") for w in n[len("warnings:"):].split(",")}
    return not warned & set(_RETRY_BLOCKING_WARNINGS)


def _keep_steep_beats(sig: SignalRepresentation, rpeaks: np.ndarray, fs: float) -> np.ndarray:
    """Beats whose steepest slope over the leads with a signal (+-40 ms) reaches a QRS's."""
    windows = getattr(sig.provenance, "lead_windows", None)
    rows = [i for i, n in enumerate(sig.lead_names)
            if not is_lead_off(sig.lead(n)) and (not windows or n in windows)]
    if not rows:
        return rpeaks
    d = np.abs(np.diff(sig.signal[rows].astype(np.float64), axis=1)) * fs
    w = max(1, int(0.04 * fs))
    keep = [r for r in rpeaks
            if d[:, max(0, int(r) - w):int(r) + w].max(initial=0.0) >= SHORT_RECORD_MIN_SLOPE_UV_S]
    return np.asarray(keep, dtype=int)


def _pick_rhythm_lead(sig: SignalRepresentation) -> int:
    """First preferred lead that carries a signal. A lead missing from a digitised
    screen (its row is not on the photo, D120) or detached is flat and has no beats."""
    windows = getattr(sig.provenance, "lead_windows", None)
    usable = [n for n in sig.lead_names
              if not is_lead_off(sig.lead(n)) and (not windows or n in windows)]
    for name in _RHYTHM_LEAD_PREFERENCE:
        if name in usable:
            return sig.lead_names.index(name)
    return sig.lead_names.index(usable[0]) if usable else 0


def _reject_non_qrs_detections(
    signal: np.ndarray, rpeaks: np.ndarray, fs: float,
    windows: dict[str, tuple[float, float]] | None = None, lead_names: list[str] | None = None,
) -> np.ndarray:
    """Drop peak detections that are a P or T wave, not a QRS.

    At slow rates or after long pauses the adaptive peak detector accepts a tall
    T wave or a P wave as a beat. Amplitude cannot tell them apart robustly (a
    small conducted beat next to a tall PVC, a lead-II R flattened by axis
    deviation), but slope can: the multi-lead spatial-velocity envelope peaks at
    >= 0.7 of the record's reference on every true QRS and at <= 0.11 on P/T waves
    (PTB-XL and synthetic checks). A detection below OVERSENSE_ENV_FRACTION of the
    90th-percentile envelope peak is discarded.

    On a digitised 3x4 page each column carries a different set of leads (the
    other channels are zero there), so the envelope of a beat under aVR/aVL/aVF
    is a fraction of one under V1–V3 and a whole column of true beats would be
    rejected against a reference set by the chest leads (D52). With lead windows
    given, beats are grouped by the leads valid at their time, the envelope is
    built from those leads only and the reference is taken within the group; a
    group too small for a percentile (< 3 beats) keeps all its beats.
    """
    if len(rpeaks) < 3:
        return rpeaks
    w = int(0.03 * fs)
    names = lead_names or []
    valid_sets: list[tuple[int, ...]] = []
    for r in rpeaks:
        t = float(r) / fs
        if windows and names:
            rows = tuple(i for i, ln in enumerate(names) if ln not in windows or windows[ln][0] <= t <= windows[ln][1])
        else:
            rows = tuple(range(signal.shape[0]))
        valid_sets.append(rows)
    keep = np.ones(len(rpeaks), dtype=bool)
    for rows in set(valid_sets):
        members = np.flatnonzero([vs == rows for vs in valid_sets])
        if len(members) < 3 or not rows:
            continue
        env = spatial_velocity(signal[list(rows)], fs)
        peaks = np.array([float(env[max(0, int(rpeaks[i]) - w):int(rpeaks[i]) + w].max()) for i in members])
        ref = float(np.percentile(peaks, 90))
        if ref <= 0:
            continue
        keep[members] = peaks >= OVERSENSE_ENV_FRACTION * ref
    return rpeaks[keep]



RECOVER_ENV_FRACTION = 0.5    # a recovered QRS reaches half the accepted beats' median envelope peak
RECOVER_MIN_GAP_S = 0.25      # ... and lies a refractory period from every accepted beat: a wide
                              # (LBBB) QRS has two envelope peaks ~130 ms apart (PTB-XL 13820)
RECOVER_REF_HALF_S = 0.15     # an accepted beat's envelope level = max within this of its R (QRS search half-width)
R_EDGE_PAD_S = 1.0            # D322: a second detector run on the lead with this much mirrored padding at each end
R_EDGE_ZONE_S = 0.6           # ... adds only beats in the first / last this many seconds, missing from the plain run,
R_EDGE_START_S = 0.3          # ... not closer than this to the start (room for P) ...
R_EDGE_END_S = 0.15           # ... nor this to the end (a whole QRS); plain-run beats are never removed
R_EDGE_MIN_RECORD_S = 5.0     # ... and only on records at least this long
R_EDGE_MIN_RR = 0.6           # ... at least this share of the median RR from every plain-run beat
RECOVER_MAX_FLOOR = 0.25      # no recovery when the envelope between beats is this high relative
                              # to the beats: noise, not QRS, reaches half their level (PTB-XL 15973)


PACED_QRS_COUPLING_MIN = 0.5   # D220: spikes locked to the QRS on half of the beats ...
PACED_QRS_SEARCH_MS = 250.0    # ... widen the QRS-bounds search (a paced QRS is ~190-200 ms)
PACED_QRS_MAX_MS = 260.0
PACED_PHOTO_MEDIAN_MS = 30.0   # D413: on a photo with the doctor's "pacemaker: yes", the envelope's running median
                               # (a drawn pacing spike set the threshold: 70-84 ms for a 190 ms paced QRS)
# D236: the wider envelope search for beats the +-150 ms window left without QRS bounds (PTB-XL even
# half vs GE 12SL: complete BBB measured <= 110 ms 20 -> 8 of 329, MAE 8.36 -> 7.76 ms, NORM unchanged).
QRS_RETRY_SEARCH_MS = 200.0
PACED_R_MAX_OFFSET_S = 0.010   # a detection this close to a pacing spike sits on the spike
PACED_QRS_WINDOW_S = (0.08, 0.30)   # an atrially paced QRS follows its spike after the AV delay
PACED_QUIET_S = (0.02, 0.07)   # ... with a quiet envelope right after the spike (a ventricular
PACED_QUIET_FRACTION = 0.3     #     spike is followed at once by its own wide QRS: left alone)
PACED_QRS_MIN_RATIO = 2.3      # the QRS outweighs the spike point on the envelope (atrial pacing
                               # 2.5-4.2; a late hump of a ventricular paced beat 1.1-2.0)


def _move_off_pacing_spikes(signal: np.ndarray, rpeaks: np.ndarray, fs: float,
                            spikes_s: list[float] | None) -> tuple[np.ndarray, int]:
    """Move detections that sit on an atrial pacing spike onto the QRS that follows (D98).

    With atrial pacing the single-lead detector can lock onto the spikes instead of the
    QRS 250-300 ms later; the oversense gate then keeps some of them and HR halves
    (Georgia E00850: 33/min at 60). A detection within PACED_R_MAX_OFFSET_S of a raw
    pacing spike, with a quiet envelope just after the spike and an envelope peak in
    PACED_QRS_WINDOW_S, is moved to that peak; one that lands on an already detected
    QRS is dropped. Ventricular pacing (QRS right after the spike) is left alone.
    """
    if not spikes_s or len(rpeaks) == 0:
        return rpeaks, 0
    env = spatial_velocity(signal, fs)
    sp = np.asarray(spikes_s, dtype=float) * fs
    q0, q1 = (int(x * fs) for x in PACED_QUIET_S)
    w0, w1 = (int(x * fs) for x in PACED_QRS_WINDOW_S)
    out, moved = [], 0
    for r in (int(x) for x in rpeaks):
        k = int(np.argmin(np.abs(sp - r)))
        s0 = int(round(sp[k]))
        if abs(sp[k] - r) > PACED_R_MAX_OFFSET_S * fs or s0 + w1 >= env.size:
            out.append(r)
            continue
        win = env[s0 + w0:s0 + w1]
        peak = s0 + w0 + int(np.argmax(win))
        at_r = float(env[max(0, r - q0):r + q0].max())
        if (float(env[s0 + q0:s0 + q1].max()) >= PACED_QUIET_FRACTION * float(env[peak])
                or float(env[peak]) < PACED_QRS_MIN_RATIO * at_r):
            out.append(r)
            continue
        out.append(peak)
        moved += 1
    if not moved:
        return rpeaks, 0
    merged = []
    for r in sorted(out):
        if merged and r - merged[-1] < int(0.25 * fs):
            continue
        merged.append(r)
    return np.asarray(merged, dtype=rpeaks.dtype), moved



def _edge_beats(cleaned: np.ndarray, rpeaks: np.ndarray, fs: float, nk) -> np.ndarray:
    """D322: beats the detector misses in the first / last seconds of a strip (its smoothing and thresholds start up
    there; 70 % of the missed beats on the Holter bench, D319). A second run on the lead with mirrored padding finds
    them; only beats absent from the plain run are added, inside the edge zones and clear of the very edges."""
    if not R_EDGE_PAD_S or len(cleaned) < R_EDGE_MIN_RECORD_S * fs:
        return rpeaks
    pad = int(R_EDGE_PAD_S * fs)
    padded = np.concatenate([cleaned[pad:0:-1], cleaned, cleaned[-2:-pad - 2:-1]])
    try:
        _, info = nk.ecg_peaks(padded, sampling_rate=fs)
    except Exception:
        return rpeaks
    cand = np.asarray(info["ECG_R_Peaks"], dtype=int) - pad
    n, tol = len(cleaned), int(0.075 * fs)
    lo, hi = int(R_EDGE_START_S * fs), n - int(R_EDGE_END_S * fs)
    zone = int(R_EDGE_ZONE_S * fs)
    add = [int(c) for c in cand
           if lo <= c < hi and (c < zone or c >= n - zone)
           and (rpeaks.size == 0 or np.min(np.abs(rpeaks - c)) > tol)]
    if add and rpeaks.size >= 2:
        # D322 review: the padded run marks another point of the same wide / paced QRS (90-130 ms off) or a tall T
        # wave; a missed beat sits a plausible cycle away (>= 0.6 x the median RR, as PAGE_BEAT_ADD_MIN_RR) and
        # reaches half the accepted beats' envelope (D75's RECOVER_ENV_FRACTION)
        med = float(np.median(np.diff(np.sort(rpeaks))))
        env = spatial_velocity(cleaned[None, :], fs)
        w = int(RECOVER_REF_HALF_S * fs)
        lvl = lambda r: float(env[max(0, r - w):r + w].max())
        ref = float(np.median([lvl(int(r)) for r in rpeaks]))
        add = [c for c in add if np.min(np.abs(rpeaks - c)) >= R_EDGE_MIN_RR * med
               and lvl(c) >= RECOVER_ENV_FRACTION * ref]
    elif add:
        add = []                                       # nothing to compare a new beat with
    return np.unique(np.concatenate([rpeaks, np.asarray(add, dtype=int)])) if add else rpeaks

def _recover_missed_qrs(signal: np.ndarray, rpeaks: np.ndarray, fs: float,
                        notes: list[str] | None = None) -> tuple[np.ndarray, int]:
    """Add QRS complexes the single-lead detector missed (D75).

    The primary detector runs on one lead. Where the QRS is small in that lead and the
    T or P wave tall (low-voltage II, large T), it locks onto T/P; the oversense gate
    then rightly drops those and the true complexes were never detected: a 104/min
    rhythm read as 22/min (PTB-XL 18191) and raised a false severe-bradycardia alert.
    The multi-lead spatial-velocity envelope peaks on every QRS, so peaks of it at >=
    RECOVER_ENV_FRACTION of the accepted beats' median (P/T reach <= 0.11 of the
    reference, D29), at least a refractory 250 ms apart and RECOVER_MIN_GAP_S from any
    accepted beat, are added — only when the rhythm becomes more regular with them.
    """
    if len(rpeaks) < 2:
        return rpeaks, 0
    from scipy.signal import find_peaks

    env = spatial_velocity(signal, fs)
    # The reference is each accepted beat's whole complex, not the detected point: on a
    # wide (LBBB) QRS the detector often sits on the weaker first of two envelope humps,
    # and half of that let the T waves through as beats (13820: 124/min at 75).
    w = int(RECOVER_REF_HALF_S * fs)
    ref = float(np.median([env[max(0, int(r) - w):int(r) + w].max() for r in rpeaks]))
    if ref <= 0:
        return rpeaks, 0
    # Quality gate: on a noisy strip the accepted "beats" are themselves partly noise and
    # noise peaks pass the half-level test (15973, floor 0.45 of the beats: 33 -> 164/min,
    # true 44). Where recovery helped on PTB-XL the floor was <= 0.15 (median 0.03).
    floor = envelope_floor(env, rpeaks)
    if floor > RECOVER_MAX_FLOOR * ref:
        if notes is not None:
            notes.append(f"QRS recovery skipped: noisy envelope (floor {floor / ref:.2f} of beats) (D79)")
        return rpeaks, 0
    cand, _ = find_peaks(env, height=RECOVER_ENV_FRACTION * ref, distance=max(1, int(0.25 * fs)))
    gap = RECOVER_MIN_GAP_S * fs
    new = [int(c) for c in cand if np.min(np.abs(rpeaks - c)) > gap]
    if not new:
        return rpeaks, 0
    merged = np.unique(np.concatenate([rpeaks, np.asarray(new, dtype=rpeaks.dtype)]))
    # Missed complexes fill the long gaps and make the rhythm more regular; pacemaker
    # spikes or notched/wide complexes add peaks inside normal RR intervals and make it
    # less regular (paced PTB-XL records read 70 -> 120-140/min without this check).
    def _cv(b):
        rr = np.diff(b.astype(float))
        return float(np.std(rr) / (np.mean(rr) + 1e-9)) if rr.size >= 2 else float("inf")
    if _cv(merged) >= _cv(rpeaks):
        return rpeaks, 0
    return merged, len(new)

HALVED_RATE = True            # D434: recordings
HALVED_PAGE = False           # D434: pages with a rhythm strip: not accepted (10 of 15 sheets right, 70 % was asked)
HALVED_RR_S = (0.36, 0.62)    # the detector takes no beat within 0.3 s of the last: above 200/min it keeps every second one
HALVED_HALF_S = 0.06          # a QRS is compared over its R +- this, in all leads at once
HALVED_LIKE = (0.90, 0.70, 1.5)   # least correlation, least and most size and steepness of a beat put back, against the found
                              # ones (on 46 records: 0.93 and more, 0.91-1.27; a drawn tall T: up to 0.89 and 0.64)
HALVED_LIKE_PAGE = (0.92, 0.5, 4.0)    # ... on a page the height of a stroke wanders and the columns vouch for the beat: the
                              # shape must be closer (sheets: 0.95 and more; a drawn tall T up to 0.89), the size may differ
HALVED_LIKE_PAGE_REST = (0.85, 0.3, 5.0)   # ... and, the rhythm once taken, its other beats
HALVED_SHARE = 0.8            # ... in this share of the intervals (records: 0.92 and more when halved, others up to 0.73)
HALVED_CYCLE, HALVED_CYCLE_CORR = 0.42, 0.97   # the found and the added beats alike over this much of the RR to each side
                              # (46 records: 0.979 and more)
HALVED_CYCLE_CORR_PAGE = 0.96   # sheets really doubled: 0.961 and more; a broad QRS with an equal T: 0.916-0.995
PAGE_FAST_RR_S = 0.32         # on a page: the columns' own rhythm, this fast ...
PAGE_FAST_EVEN, PAGE_FAST_MATCH = 0.85, 0.9   # ... with this share of its RR within 15 % of their median, and holding this
                                              # share of the beats found so far


def _beat_likeness(signal: np.ndarray, rpeaks: np.ndarray, fs: float):
    """A function of a sample: (correlation, size, steepness) of what stands there against the median found beat, all
    leads at once. A tall T in one lead has the shape, not the steepness. None when there is no beat to compare with."""
    w, n, x = int(HALVED_HALF_S * fs), signal.shape[1], signal.astype(np.float64)

    def beat(c: int) -> np.ndarray | None:
        if c - w < 0 or c + w >= n:
            return None
        b = x[:, c - w:c + w + 1]
        return b - b.mean(axis=1, keepdims=True)
    found = [b for b in (beat(int(r)) for r in rpeaks) if b is not None]
    ref = np.median(found, axis=0) if len(found) >= 3 else np.zeros(1)
    size = float(np.sqrt((ref ** 2).sum()))
    if size <= 0:
        return None
    steep = float(np.sqrt((np.diff(ref) ** 2).sum()))

    def like(c: int) -> tuple[float, float, float]:
        b = beat(c)
        if b is None:
            return -1.0, 0.0, 0.0
        e = float(np.sqrt((b ** 2).sum()))
        return (float((b * ref).sum()) / (e * size + 1e-9), e / size,
                float(np.sqrt((np.diff(b) ** 2).sum())) / (steep + 1e-9))
    return like


def _best_alike(like, around, limits=HALVED_LIKE) -> int | None:
    """The sample of ``around`` that holds the same beat best, or None when none does."""
    c = max(around, key=lambda i: like(i)[0])
    r, size, steep = like(c)
    least, lo, hi = limits
    return c if r > least and lo < size < hi and lo < steep < hi else None


def _fill_holes(like, beats: np.ndarray, med: float, limits=HALVED_LIKE) -> list[int]:
    """In a fast rhythm already put back: the same beat where some are still missing, cycle by cycle from the last one
    (the detector missing one of its own leaves three; a hole was named a pause beside the tachycardia)."""
    out = []
    for a, b in pairwise(np.sort(beats)):
        at = float(a)
        while b - at >= 1.6 * med:
            c = _best_alike(like, range(int(at + 0.85 * med), int(at + 1.15 * med) + 1), limits)
            out.append(c)
            at = at + med if c is None else c
    return [c for c in out if c is not None]


def _same_cycle(signal: np.ndarray, found: np.ndarray, new: list[int], med: float) -> float:
    """Correlation, over HALVED_CYCLE of the new RR to each side, of the median found and the median added beat: beats of
    one rhythm are followed by the same wave; a tall narrow T taken for a beat is followed by a P or by nothing."""
    w, n = int(HALVED_CYCLE * med), signal.shape[1]
    halves = []
    for beats in (found, new):
        b = [signal[:, int(c) - w:int(c) + w + 1].astype(np.float64) for c in beats if c - w >= 0 and c + w < n]
        if len(b) < 2:
            return 0.0
        x = np.median(b, axis=0)
        halves.append(x - x.mean(axis=1, keepdims=True))
    a, b = halves
    return float((a * b).sum() / (np.sqrt((a ** 2).sum() * (b ** 2).sum()) + 1e-9))


def _undo_halved_rate(signal: np.ndarray, rpeaks: np.ndarray, fs: float) -> tuple[np.ndarray, int]:
    """D434: put back every second beat of a tachycardia above 200/min (NeuroKit's ``mindelay`` of 0.3 s).

    A 210/min tachycardia was read as a regular 105/min and named sinus. The recovery of D75 cannot help: it asks for a
    more regular rhythm, and this one is regular already. Here the middle of the intervals must hold the same QRS as the
    found beats, in every lead; a P, T or flutter wave or a pacing spike has another shape."""
    if len(rpeaks) < 5:
        return rpeaks, 0
    rp = np.sort(np.asarray(rpeaks, dtype=int))
    med = float(np.median(np.diff(rp)))
    if not HALVED_RR_S[0] * fs <= med <= HALVED_RR_S[1] * fs:
        return rpeaks, 0
    like = _beat_likeness(signal, rp, fs)
    if like is None:
        return rpeaks, 0
    gaps = [(a, b) for a, b in pairwise(rp) if 0.7 * med <= b - a <= 1.3 * med]
    new = [_best_alike(like, range(int(a + 0.38 * (b - a)), int(a + 0.62 * (b - a)) + 1)) for a, b in gaps]
    if len(gaps) < 3 or sum(c is not None for c in new) < HALVED_SHARE * len(gaps):
        return rpeaks, 0
    if _same_cycle(signal, rp, [c for c in new if c is not None], med / 2) < HALVED_CYCLE_CORR:
        return rpeaks, 0
    for edge in (rp[0] - med / 2, rp[-1] + med / 2):      # the lost beat before the first and after the last
        new.append(_best_alike(like, range(int(edge - 0.12 * med), int(edge + 0.12 * med) + 1)))
    new = [c for c in new if c is not None]
    new += _fill_holes(like, np.r_[rp, new], med / 2)
    return np.unique(np.concatenate([rp, np.asarray(new, dtype=int)])), len(new)


def _undo_halved_page(strip: np.ndarray, rpeaks: np.ndarray, page: np.ndarray, fs: float) -> tuple[np.ndarray, int]:
    """D434, a page with a rhythm strip: the columns see every beat of a tachycardia above 200/min, but
    PAGE_BEAT_ADD_MIN_RR keeps out a beat halfway between two confirmed ones (210/min read as 105, or 90-150 with holes).
    Their rhythm is taken when it is fast and even, holds the beats found so far, and what it adds looks like them on
    the strip (a T wave does not)."""
    if len(rpeaks) < 5 or len(page) < 8:
        return rpeaks, 0
    rp, page = np.sort(np.asarray(rpeaks, dtype=int)), np.sort(np.asarray(page, dtype=int))
    rr = np.diff(page)
    med = float(np.median(rr))
    tol = 0.25 * med
    grid = np.r_[page, [(a + b) / 2 for a, b in pairwise(page) if 1.7 * med <= b - a <= 2.3 * med]]   # a beat they missed
    if med > PAGE_FAST_RR_S * fs or np.mean(np.abs(rr - med) <= 0.15 * med) < PAGE_FAST_EVEN \
            or np.mean([np.min(np.abs(grid - r)) <= tol for r in rp if page[0] - tol <= r <= page[-1] + tol] or [0]) \
            < PAGE_FAST_MATCH:          # the columns judge no beat at the very ends of a page
        return rpeaks, 0
    lost = [int(p) for p in page if np.min(np.abs(rp - p)) > 0.6 * med]
    like = _beat_likeness(strip, rp, fs)
    if not lost or like is None:
        return rpeaks, 0
    w = int(0.12 * med)
    around = [range(p - w, p + w + 1) for p in lost]
    if sum(_best_alike(like, a, HALVED_LIKE_PAGE) is not None for a in around) < HALVED_SHARE * len(lost):
        return rpeaks, 0
    new = [c for c in (_best_alike(like, a, HALVED_LIKE_PAGE_REST) for a in around) if c is not None]
    if _same_cycle(strip, rp, new, med) < HALVED_CYCLE_CORR_PAGE:
        return rpeaks, 0
    new += _fill_holes(like, np.r_[rp, new], med, HALVED_LIKE_PAGE_REST)
    return np.unique(np.concatenate([rp, np.asarray(new, dtype=int)])), len(new)


REPEAT_SEARCH = True          # D435
REPEAT_FEW = 0.35             # looked for only when fewer beats were found than this share of the cycles
REPEAT_LAG_S = (0.2, 1.6)     # cycles of 300 to 37 a minute
REPEAT_MIN = 0.80             # the whole signal, all leads at once, repeats itself this well after one cycle
REPEAT_SURE = 0.70            # the shortest cycle this good is the cycle: its multiples repeat as well, and better when the
                              # beats alternate (a 210/min tachycardia repeated 0.85 / 0.85 / 0.95 after 1 / 2 / 3 beats)
REPEAT_DOUBT = 0.55           # a half, a third or a quarter of it that still repeats this well: the rate is not stated
REPEAT_HALFWAY, REPEAT_HALFWAY_S = 0.6, 0.5   # something this steep, against the beat, halfway between two beats 0.5 s apart and
                              # more: every second beat would be missed (records so read: 0.72-1.0; right ones: 99 % up to 0.4)
REPEAT_MIN_CYCLES = 5
REPEAT_LIKE = 0.7             # a cycle is a beat when it looks like the median one ...
REPEAT_SHARE = 0.8            # ... and this share of the cycles must


def _repeat_cycle(signal: np.ndarray, fs: float) -> tuple[float, float]:
    """(cycle in samples, how well the signal repeats at best): the autocorrelation of all leads with a signal together. The
    cycle is 0 when the signal does not repeat, or when it may be a multiple of the true one."""
    rows = np.ptp(signal, axis=1) > 150.0
    if not rows.any():
        return 0.0, 0.0
    step = max(1, int(fs // 125))
    x = signal[rows].astype(np.float64)
    x = x[:, :x.shape[1] // step * step].reshape(rows.sum(), -1, step).mean(axis=2)
    f = fs / step
    w = int(0.9 * f) | 1
    c = np.cumsum(np.pad(x, ((0, 0), (w // 2 + 1, w // 2)), "edge"), axis=1)
    x = x - (c[:, w:] - c[:, :-w]) / w
    x /= x.std(axis=1, keepdims=True) + 1e-9
    n = x.shape[1]
    lo, hi = int(REPEAT_LAG_S[0] * f) - 1, min(int(REPEAT_LAG_S[1] * f) + 1, n // 2)
    if hi - lo < 3:
        return 0.0, 0.0
    size = 1 << (2 * n - 1).bit_length()
    both = np.fft.irfft((np.abs(np.fft.rfft(x, size, axis=1)) ** 2).sum(axis=0), size)[lo:hi + 1]
    e = np.r_[0.0, np.cumsum((x ** 2).sum(axis=0))]
    lags = np.arange(lo, hi + 1)
    r = both / (np.sqrt(e[n - lags] * (e[n] - e[lags])) + 1e-9)
    tops = [i for i in range(1, len(r) - 1) if r[i] >= r[i - 1] and r[i] >= r[i + 1]]
    if not tops:
        return 0.0, 0.0
    best = max(r[i] for i in tops)
    if best < REPEAT_MIN:
        return 0.0, float(best)
    i = next(i for i in tops if r[i] >= REPEAT_SURE)
    for part in (2, 3, 4):
        if any(r[j] >= REPEAT_DOUBT and abs(lags[j] * part - lags[i]) <= 0.08 * lags[i] for j in tops if j < i):
            return 0.0, float(best)
    return float(lags[i]) * step, float(best)


def _beats_by_repeat(signal: np.ndarray, rpeaks: np.ndarray, fs: float) -> tuple[np.ndarray, int]:
    """D435: the beats of a regular wide rhythm in which the detector found hardly one.

    NeuroKit asks for a slope 1.5 times the average over 0.75 s: the broad waves of a wide tachycardia are never that much
    steeper than the rest, and a paced QRS that points down in II holds no peak to mark. Such a record ended in an empty
    report. The whole signal repeats itself exactly, though, and one cycle holds the QRS and its T together, so a T wave is not
    counted. The beat is the steepest place of the cycle; a beat the detector did find stays where it is."""
    n = signal.shape[1]
    if n < 4 * fs or len(rpeaks) >= REPEAT_FEW * n / (REPEAT_LAG_S[0] * fs):
        return rpeaks, 0
    cycle, repeat = _repeat_cycle(signal, fs)
    if repeat < REPEAT_MIN or not cycle or n < REPEAT_MIN_CYCLES * cycle or len(rpeaks) >= REPEAT_FEW * n / cycle:
        return rpeaks, 0
    x = signal[np.ptp(signal, axis=1) > 150.0].astype(np.float64)
    t = int(round(cycle))
    k = max(1, int(0.04 * fs))
    env = np.convolve(spatial_velocity(x, fs), np.ones(k) / k, mode="same")
    fold = np.median(env[:n // t * t].reshape(-1, t), axis=0)
    w = max(2, int(min(0.10 * fs, 0.3 * cycle)))
    near = max(1, int(0.12 * cycle))

    def cut(c: int) -> np.ndarray | None:
        if c - w < 0 or c + w >= n:
            return None
        b = x[:, c - w:c + w + 1]
        return b - b.mean(axis=1, keepdims=True)
    first = int(np.argmax(fold))
    halfway = np.roll(fold, -first)[int(0.3 * t):int(0.7 * t) + 1]
    if cycle >= REPEAT_HALFWAY_S * fs and halfway.max() >= REPEAT_HALFWAY * fold.max():
        return rpeaks, 0
    whole = [b for b in map(cut, range(first, n, t)) if b is not None]
    if len(whole) < 3:
        return rpeaks, 0
    ref = np.median(whole, axis=0)

    def like(c: int) -> float:
        b = cut(c)
        return -1.0 if b is None else float((b * ref).sum() / (np.sqrt((b ** 2).sum() * (ref ** 2).sum()) + 1e-9))
    start = max(range(first, n, t), key=like)
    found, asked = {}, 0
    for way in (1, -1):
        c = start if way == 1 else start - t
        while w <= c < n - w:
            best = max(range(max(w, c - near), min(n - w, c + near + 1)), key=like)
            asked += 1
            if like(best) >= REPEAT_LIKE:
                found[best] = True
                c = best
            c += way * t
    if asked < REPEAT_MIN_CYCLES - 1 or len(found) < REPEAT_SHARE * asked:
        return rpeaks, 0
    level = np.abs(ref).sum(axis=0)                                    # the R is the tallest point of the QRS, not its steepest
    half = min(w, int(0.06 * fs))
    shift = int(np.argmax(level[w - half:w + half + 1])) - half
    old = np.asarray(rpeaks, dtype=int)
    new = [c + shift for c in found if 0 <= c + shift < n and (old.size == 0 or np.min(np.abs(old - c)) > 0.35 * cycle)]
    return np.unique(np.concatenate([old, np.asarray(new, dtype=int)])), len(new)


VOTE_LEADS = True             # D436
VOTE_SHARE = 0.6              # of the leads with a signal show the beat, upright or inverted
VOTE_STEEP = 0.35             # its multi-lead steepness against the beats found
VOTE_SIZE = (0.4, 2.5)        # its height over all leads against theirs: added beats 0.65 and more, P waves and spikes under 0.2
VOTE_NEAR_S = 0.09            # the same beat in two leads
VOTE_GAP_S = 0.25             # no nearer than this to a beat (as RECOVER_MIN_GAP_S)
VOTE_T_S, VOTE_T_SHARE = 0.45, 0.5   # so soon after a beat, and this much flatter: its T wave (as PAGE_BEAT_T_*)
VOTE_EVENER = 0.03            # the spread of the RR must fall by this much: pacing spikes make an even rhythm uneven
VOTE_EDGE_RR, VOTE_EDGE_S = 2.0, 3.0   # no longer silence than so many cycles, or seconds, before the first beat and after the last
VOTE_LEFT_GAP_S = 0.15        # what is left is counted nearer to a beat than one is added: a torsade beats every 0.25 s
VOTE_LEFT = 0.1               # steep waves still unexplained, of the beats: more, and only a part of a fast rhythm was found
VOTE_FEW = 4                  # with fewer beats than this there is no rhythm to compare with ...
VOTE_FEW_CV = 0.35            # ... what the leads show must be a rhythm itself ...
VOTE_FEW_TIMES = 2            # ... of twice as many beats: of a rhythm that is slow indeed, three are nearly all of them
VOTE_SPIKE_S = 0.03           # the signal so near a pacing spike is left out: a spike without a QRS after it is no beat
VOTE_RUN_S, VOTE_RUN_SHARE = 0.6, 0.8   # three beats this near, this much nearer than the rhythm's: a run


def _beats_by_vote(signal: np.ndarray, rpeaks: np.ndarray, fs: float, nk,
                   spikes_s: list[float] | None = None) -> tuple[np.ndarray, int]:
    """D436: beats the rhythm lead does not show and most of the other leads do.

    The detector reads one lead. A QRS that points down there, or is small, or stands beside an artefact, is lost: a pause, an
    AF or half the rate came out of a regular rhythm. The same detector is asked on every lead, upright and inverted; a T wave
    and a pacing spike are seen by most leads too, so a beat must also be steep, stand clear of the others and make the rhythm
    more even, and nothing steep may stay unexplained. Asked only when something steep is left between the beats.

    What is added takes a pause or a bradycardia away, so it is refused wherever it may be something else: steep is only what
    is steep beside a beat found (with none found, the P waves of a standstill were compared with themselves and read as a calm
    rate), and as high as one; the spikes are cut out first (without capture they stood in a true pause as beats, and made it
    even); a short fast run is not hidden in a calm mean rate; and a silence at the start or the end of the strip, which no RR
    shows, is not left without its alert."""
    from scipy.signal import find_peaks

    rows = np.flatnonzero(np.ptp(signal, axis=1) > 150.0)
    n = signal.shape[1]
    old = np.sort(np.asarray(rpeaks, dtype=int))
    old = old[(old >= 0) & (old < n)]
    if len(rows) < 3 or n < 4 * fs or not len(old):
        return rpeaks, 0
    whole = signal[rows].astype(np.float64)
    x = whole.copy()
    for s in spikes_s or []:
        a, b = max(0, round((s - VOTE_SPIKE_S) * fs)), min(n - 1, round((s + VOTE_SPIKE_S) * fs))
        if b > a:
            x[:, a:b + 1] = np.linspace(x[:, a], x[:, b], b - a + 1, axis=1)
    k = max(1, int(0.03 * fs))
    w, gap, late = int(0.08 * fs), VOTE_GAP_S * fs, VOTE_T_S * fs

    def slope(v: np.ndarray) -> np.ndarray:
        return np.convolve(spatial_velocity(v, fs), np.ones(k) / k, mode="same")
    env = slope(x)
    tops, _ = find_peaks(env, distance=max(1, int(0.2 * fs)))

    def steep(t: int, e: np.ndarray = env) -> float:
        return float(e[max(0, t - w):t + w + 1].max())

    def height(t: int, v: np.ndarray = x) -> float:
        return float(np.sqrt((np.ptp(v[:, max(0, t - w):t + w + 1], axis=1) ** 2).mean()))
    # The beats found are measured whole: a sharp QRS may itself be listed as a spike, and cut out it is no measure of a beat.
    found = slope(whole)
    ref = float(np.median([steep(int(t), found) for t in old]))
    high = float(np.median([height(int(t), whole) for t in old]))
    if not (ref > 0 and high > 0):
        return rpeaks, 0

    def room(t: int, have: list[int]) -> bool:
        e = steep(t)
        return e >= VOTE_STEEP * ref and all(abs(t - h) > gap for h in have) and not any(
            0 < t - h <= late and e < VOTE_T_SHARE * steep(h, found) for h in have)
    if not any(room(int(t), old.tolist()) for t in tops):
        return rpeaks, 0
    seen = []
    for i, lead in enumerate(x):
        for way in (1.0, -1.0):
            try:
                _, info = nk.ecg_peaks(way * lead, sampling_rate=fs)
            except Exception:  # noqa: S112 - a lead the detector cannot read simply does not vote
                continue
            seen += [(int(t), i) for t in info["ECG_R_Peaks"]]
    seen.sort()
    groups: list[tuple[list[int], set[int]]] = []
    for t, i in seen:
        if groups and t - groups[-1][0][0] <= VOTE_NEAR_S * fs:
            groups[-1][0].append(t)
            groups[-1][1].add(i)
        else:
            groups.append(([t], {i}))
    need, edge = max(3.0, VOTE_SHARE * len(rows)), int(0.1 * fs)
    shown = [int(np.median(at)) for at, by in groups if len(by) >= need]
    have, new = old.tolist(), []
    for t in sorted((t for t in shown if edge < t < n - edge), key=steep, reverse=True):
        if room(t, have) and height(t) >= VOTE_SIZE[0] * high:
            if height(t) > VOTE_SIZE[1] * high:       # then it is those found that are not beats
                return rpeaks, 0
            have.append(t)
            new.append(t)
    if not new:
        return rpeaks, 0
    merged = np.unique(np.asarray(have, dtype=int))
    if max(merged[0], n - 1 - merged[-1]) > min(VOTE_EDGE_S * fs, VOTE_EDGE_RR * float(np.median(np.diff(merged)))):
        return rpeaks, 0

    # A part of a tachycardia or of a fibrillation would be told as a calm rate and take the alert away: all or nothing. Beside a
    # sharp sinus QRS the waves of a torsade are not steep, but they are as high and stand too late for a T.
    def unexplained(e: np.ndarray, v: np.ndarray, least: float) -> int:
        count = 0
        for t in (int(t) for t in find_peaks(e, distance=max(1, int(0.2 * fs)))[0]):
            if not edge < t < n - edge or any(abs(t - h) <= VOTE_LEFT_GAP_S * fs for h in have):
                continue
            up, big = steep(t, e), height(t, v)
            after = [h for h in have if 0 < t - h <= late]
            count += (up >= VOTE_STEEP * ref and big >= least * high and not any(up < VOTE_T_SHARE * steep(h, found) for h in after)
                      or big >= VOTE_SIZE[0] * high and not after)
        return count
    # On the whole signal too: a QRS listed as a spike was cut out, and nobody missed it.
    if max(unexplained(env, x, 0.0), unexplained(found, whole, VOTE_SIZE[0])) > max(1.0, VOTE_LEFT * len(merged)):
        return rpeaks, 0
    steps, added = np.diff(merged) / fs, set(new)
    near = steps <= min(VOTE_RUN_S, VOTE_RUN_SHARE * float(np.percentile(steps, 75))) if len(steps) else steps
    if any(near[i] and near[i + 1] and added & {int(t) for t in merged[i:i + 3]} for i in range(len(steps) - 1)):
        return rpeaks, 0

    def spread(beats: np.ndarray) -> float:
        rr = np.diff(beats)
        return float(np.std(rr) / (np.mean(rr) + 1e-9)) if len(rr) >= 2 else float("inf")
    if len(old) < VOTE_FEW:
        ok = len(merged) >= max(VOTE_FEW, VOTE_FEW_TIMES * len(old)) and spread(merged) <= VOTE_FEW_CV
    else:
        ok = spread(merged) <= spread(old) - VOTE_EVENER
    return (merged, len(new)) if ok else (rpeaks, 0)


QT_AVERAGED = True            # D440 C

NOISY_BEATS = True            # D440
NOISE_BAND_HZ = (8.0, 25.0)   # the QRS band, and its level over NOISE_LEVEL_S
NOISE_LEVEL_S = 0.08
NOISE_FLOOR_UV = 30.0         # a lead whose QRS band never rises above this has no say
NOISE_PEAK = (0.15, 0.4)      # a beat: so much above its surroundings, and this share of the usual beat
NOISE_T = (0.36, 0.6)         # a T wave: so soon after a beat (s) and under this share of it
NOISE_NEAR_S = 0.06           # the same beat in two lists
NOISE_EDGE_S = (0.3, 0.05)    # so near the ends of the recording no mark is taken out, none is put in: a beat may be cut there; only
#                               a mark beside a beat gives its place to it (a P wave marked in every beat, in the last one too),
#                               and that up to the second limit
NOISE_P_MARKS = (3, 0.3)      # so many marks that stand the same time (s, at most) before their beats: P waves or their spikes
NOISE_SECOND_S = 0.1          # beside a beat, but so far from it and with a level of its own: the next beat, very soon
NOISE_ALIVE_S = 1.0           # no mark is taken out where fewer than three chest leads live so near it (s): a chest plug that
#                               came off at the fifth second left a sinus rhythm of 81 as "44, a pause"
NOISE_FASTEST_S = 0.24        # the level cannot part beats that follow each other faster
NOISE_FALSE = 0.35            # a mark at which all leads together show less than this share of a beat is an artefact ...
NOISE_BESIDE_S = 0.2          # ... or that stands so near a beat of all leads that it can only be the same one, misplaced ...
NOISE_UNLIKE = (0.85, 0.2)    # ... and it does not look like the beats that stand (a lead blank for half the time lowers the level)
NOISE_REAL = (2.0, 2, 3, 4.0)   # ... and no wave stands there so many times the unrest of its own lead between the beats, in so many
#                               chest leads, or in so many of any with a chest lead among them that shows it so many times: a broad or a small beat is not
#                               steep, but it stands on a calm line. Without three living chest leads no mark is taken out: an arm
#                               that moves and a small beat look the same in the limb leads
NOISE_TALL = (1.2, 3)         # ... nor one so much taller than the usual QRS in so many chest leads: a run of ventricular beats is its own
#                               unrest (Chapman JS15015)
NOISE_REAL_S = 0.1
NOISE_IN_LIMBS_S = 0.12       # a mark stands so far, at most, from the steepest part of its own broad QRS
NOISE_ONE_LIMB = 0.5          # an electrode of a limb enters every chest lead alike, with a third of its size in the limb leads:
#                               up to this share what the chest leads have in common is taken off, a beat may have more
NOISE_ROW = 0.8               # the beats of all leads look alike (median correlation), or there are none: fibrillating ventricles
NOISE_CALM_S = 0.2            # between the beats: so far from any mark
NOISE_SAME = (0.15, 0.2, 0.15)   # where the usual beat is so broad (s, at 0.3 of its height; of 40 sinus rhythms the broadest: 0.148),
#                               two marks so near, the level between never under this share of a beat, are of one beat
NOISE_PACED = 0.3             # spikes before this share of the beats: a pacemaker, the marks may stand on spikes, nothing is changed
NOISE_MISSED = (0.5, 0.7)     # ... and a beat missed shows this much, and looks like the others (correlation, the clean leads)
NOISE_CLEAN = 0.5             # a clean lead: at least this share of the best one's height above its own noise


def _level_of_all_leads(signal: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """D440: (the QRS band of all leads together, each weighed by how far its beats stand out of its own noise; those heights)."""
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import butter, filtfilt

    x = np.nan_to_num(np.asarray(signal, dtype=np.float64))
    b, a = butter(2, [f / (fs / 2) for f in NOISE_BAND_HZ], btype="band")
    e = np.sqrt(np.maximum(uniform_filter1d(filtfilt(b, a, x, axis=-1) ** 2, max(1, int(NOISE_LEVEL_S * fs)), axis=-1), 0.0))
    floor, top = np.percentile(e, 50, axis=-1), np.percentile(e, 96, axis=-1)
    stands = np.where(top > NOISE_FLOOR_UV, top / np.maximum(floor, 2.0), 0.0)
    w = np.maximum(stands - 1.5, 0.0) ** 2
    if w.sum() <= 0:
        return np.zeros(x.shape[-1]), stands
    each = np.clip((e - floor[:, None]) / np.maximum(top - floor, 1.0)[:, None], 0.0, 1.5)
    return (w[:, None] * each).sum(axis=0) / w.sum(), stands


def _beats_in_noise(signal: np.ndarray, rpeaks: np.ndarray, fs: float, names: list[str], spikes_s: list[float] | None = None
                    ) -> tuple[np.ndarray, int, int]:
    """D440: (beats, artefacts taken out, beats put in). The detector reads one lead, and an electrode of a limb that moves or a
    muscle that trembles spoils just that one: a sinus rhythm became an uneven row of marks and was called atrial fibrillation.
    A QRS stands in many leads at once. The list is changed only when every mark in dispute is settled by them."""
    from scipy.signal import find_peaks, peak_widths

    level, stands = _level_of_all_leads(signal, fs)
    peaks = find_peaks(level, distance=max(1, int(0.24 * fs)), prominence=NOISE_PEAK[0])[0]
    if len(peaks) < 4 or len(rpeaks) < 2 or np.median(np.diff(np.sort(rpeaks))) < NOISE_FASTEST_S * fs:
        return rpeaks, 0, 0
    usual = float(np.median(np.sort(level[peaks])[-max(3, len(peaks) // 2):]))
    peaks = peaks[level[peaks] >= NOISE_PEAK[1] * usual]
    soon, share = NOISE_T
    beats = np.array([i for i in peaks if not any(0 < i - j < soon * fs and level[i] < share * level[j] for j in peaks)], dtype=int)
    near, n = NOISE_NEAR_S * fs, len(level)
    if len(beats) < 4:
        return rpeaks, 0, 0

    broad = float(np.median(peak_widths(level, beats, rel_height=0.7)[0])) >= NOISE_SAME[2] * fs

    def same(i, j) -> bool:
        a, b = sorted((int(i), int(j)))
        return b - a <= near or broad and b - a <= NOISE_SAME[0] * fs and level[a:b + 1].min() >= NOISE_SAME[1] * usual

    def apart(one, other):
        def looked_at(i, nearest) -> bool:
            edge = NOISE_EDGE_S[int(abs(nearest - i) <= NOISE_BESIDE_S * fs)]
            return edge * fs < i < n - edge * fs and not same(i, nearest)
        return np.array([i for i in one if looked_at(i, other[np.abs(other - i).argmin()])], dtype=int)
    old = np.asarray(rpeaks, dtype=int)
    extra, missed = apart(old, beats), apart(beats, old)
    # a mark beside a beat goes when that beat has a mark of its own or gets one
    own = {int(b) for b in beats if any(same(b, i) for i in old)} | {int(b) for b in missed}
    extra = np.array([i for i in extra if (b := int(beats[np.abs(beats - i).argmin()])) in own or abs(b - i) > NOISE_BESIDE_S * fs], dtype=int)
    if not len(extra) and not len(missed):
        return rpeaks, 0, 0
    if spikes_s and pacing_spike_coupling(list(spikes_s), [i / fs for i in beats]) >= NOISE_PACED:
        return rpeaks, 0, 0
    w = int(0.04 * fs)
    clean = signal[stands >= NOISE_CLEAN * stands.max()].astype(np.float64)
    like = _beat_likeness(clean, np.setdiff1d(beats, missed) if len(beats) - len(missed) >= 3 else beats, fs)
    if like is None:
        return rpeaks, 0, 0
    around = range(-w, w + 1, max(1, int(0.004 * fs)))

    def alike(i, least_size=0.0) -> float:
        return max((c for c, size, _ in (like(int(i) + d) for d in around) if size >= least_size), default=-1.0)
    if float(np.median([alike(i) for i in beats])) < NOISE_ROW:
        return rpeaks, 0, 0
    x, half = np.nan_to_num(signal.astype(np.float64)), int(NOISE_REAL_S * fs)
    living = living_leads(x)
    chest = living & np.array([ln.upper() in _CHEST for ln in names])
    limb, own_of_chest = living & ~chest, x.copy()
    common = np.median(x[chest], axis=0) if chest.sum() >= 3 else np.zeros(n)
    own_of_chest[chest] -= common

    def height(v, i) -> np.ndarray:
        return np.ptp(v[..., max(0, int(i) - half):int(i) + half + 1], axis=-1)
    calm = np.ones(n, dtype=bool)
    for i in np.concatenate([beats, old]):
        calm[max(0, int(i) - int(NOISE_CALM_S * fs)):int(i) + int(NOISE_CALM_S * fs) + 1] = False
    between = np.flatnonzero(calm)[::max(1, int(0.02 * fs))]
    times, in_chest, in_any, alone_times = NOISE_REAL

    def least(v) -> np.ndarray:
        return times * np.percentile([height(v, i) for i in between], 75, axis=0) if len(between) >= 10 else np.zeros(len(x))
    whole, parts = (x, least(x)), (own_of_chest, least(own_of_chest))
    tall = NOISE_TALL[0] * np.median([height(own_of_chest, i) for i in beats], axis=0)
    # where the chest plug came off the chest leads may carry noise and look alive: a beat still looks like a beat in the limb leads
    in_limbs = _beat_likeness(x[limb], np.setdiff1d(beats, missed) if len(beats) - len(missed) >= 3 else beats, fs) if limb.any() else None

    def one_limb(i) -> bool:
        """What the chest has in common there may be a third of an arm or of the leg, with the other sign."""
        if height(common, i) > NOISE_ONE_LIMB * (height(x[limb], i).max() if limb.any() else 0.0):
            return False
        at = {ln.upper(): k for k, ln in enumerate(names)}
        if not {"I", "II", "III"} <= set(at):
            return True
        part = slice(max(0, int(i) - half), int(i) + half + 1)
        one, two, three = (x[at[ln], part] - x[at[ln], part].mean() for ln in ("I", "II", "III"))
        electrode = min(((np.abs(one).max(), two + three), (np.abs(two).max(), one - three), (np.abs(three).max(), -one - two)), key=lambda t: t[0])[1]
        return float((electrode * (common[part] - common[part].mean())).sum()) <= 0

    def real(i) -> bool:
        near_s = slice(max(0, int(i - NOISE_ALIVE_S * fs)), int(i + NOISE_ALIVE_S * fs) + 1)
        if (chest & living_leads(x[:, near_s])).sum() < 3:
            return True
        reach = int(NOISE_IN_LIMBS_S * fs)
        if in_limbs is not None and any(c >= NOISE_UNLIKE[0] and size >= NOISE_UNLIKE[1] for c, size, _ in
                                        (in_limbs(int(i) + d) for d in range(-reach, reach + 1, max(1, int(0.004 * fs))))):
            return True
        if ((height(own_of_chest, i) >= tall) & chest).sum() >= NOISE_TALL[1]:
            return True
        v, floor = parts if one_limb(i) else whole
        size = height(v, i)
        stands_out = (size >= floor) & living
        in_v = int((stands_out & chest).sum())
        return in_v >= in_chest or stands_out.sum() >= in_any and bool(((size >= alone_times / times * floor) & chest).any())
    alone = [i for i in extra if np.abs(beats - i).min() > NOISE_BESIDE_S * fs]
    half_beat, soon_s = int(HALVED_HALF_S * fs), NOISE_T[0] * fs

    def settled(i) -> bool:          # a beat to put in
        whole_beat = half_beat <= i < n - half_beat
        # beside a wave unlike the beats, an artefact or a premature beat: two of them there, or one? not known
        by = [j for j in np.setdiff1d(old, extra) if abs(j - i) < soon_s and level[j] > NOISE_FALSE * usual and half_beat <= j < n - half_beat]
        return level[i] >= NOISE_MISSED[0] * usual and (not whole_beat or alike(i) >= NOISE_MISSED[1]) and all(alike(j) >= NOISE_MISSED[1] for j in by)
    if any(NOISE_SECOND_S * fs < np.abs(beats - i).min() <= NOISE_BESIDE_S * fs and level[i] > NOISE_FALSE * usual for i in extra):
        return rpeaks, 0, 0
    if any(level[max(0, i - w):i + w + 1].max() > NOISE_FALSE * usual or alike(i, NOISE_UNLIKE[1]) >= NOISE_UNLIKE[0] or real(i)
           for i in alone) or not all(settled(i) for i in missed):
        return rpeaks, 0, 0
    kept = np.setdiff1d(old, extra)
    if len(missed):                  # at the ends the old marks stand, but not a second one beside a beat put in
        kept = np.array([i for i in kept if np.abs(missed - i).min() > NOISE_BESIDE_S * fs or any(same(b, i) for b in beats)], dtype=int)
    # P waves were marked in place of the beats: the last one, whose beat the recording no longer holds, goes with them
    lags = [int(beats[beats > i].min() - i) for i in extra if (beats > i).any()]
    if len(lags) >= NOISE_P_MARKS[0] and max(lags) <= NOISE_P_MARKS[1] * fs and min(lags) > near and max(lags) - min(lags) <= near and len(kept):
        last = kept.max()
        if last > beats.max() + NOISE_BESIDE_S * fs and last + min(lags) >= n - NOISE_EDGE_S[1] * fs and level[last] <= NOISE_FALSE * usual:
            kept = kept[kept != last]
            extra = np.append(extra, last)
    return np.unique(np.concatenate([kept, missed])), len(extra), len(missed)


NO_QRS = True                 # D437
NO_QRS_UV = 250.0             # 8-40 Hz peak to peak over NO_QRS_SPAN_S, largest of the leads: of 28,176 recordings those that stay
#                               under it for 3 s are VF, ventricular escape, standstill or a true pause; the first other one: 274
NO_QRS_UV_FEW = 150.0         # ... without three living chest leads: a small QRS may be all the others show. Of 4,044 living rhythms
#                               the six limb leads alone stay under 150 in none, one lead alone in 14-33, under 75 in one.
NO_QRS_BLUNT = 0.36           # ... but 250 still when the steep part is this small a share of the waves: dying ventricles and VF
#                               0.04-0.60 (44 of 50 under it), small complexes of living ones 0.29-0.88 (14 of 16 above it)
NO_QRS_UV_ONE = 75.0          # ... one living lead
NO_QRS_LIVING_UV = 30.0       # a lead that moves less than this (0.1-99.9 % of its samples) is off: noise
NO_QRS_SEVERAL = True         # D438
NO_QRS_UV_THIRD = 200.0       # with three living chest leads a QRS shows in several leads at once: there is none where the 2nd
#                               largest stays under 250 or the 3rd under 200 (for 3 s: one of 14,000 living records, a broad
#                               tachycardia): an artefact in one or two leads hid a standstill
NO_QRS_MOVING = (6, 5.0, 1.0)   # ... where so many leads move at all just then (leads, uV, over s). On a page of columns, or with
#                               leads that end half way, the third largest is the smallest of what is left
NO_QRS_SPAN_S = 0.12
NO_QRS_MIN_S = 3.0            # as the pause that raises the alert
NO_QRS_NEAR_S = 0.1           # such a stretch found, a mark without a wave of that size this near is no beat, wherever it stands
NO_QRS_FALSE = 2              # so many of them: nothing is said of the rate ...
NO_QRS_TACHY = (5, 100.0, 0.15, 500.0)   # ... unless they are a fast even row of tall waves (marks, a minute, spread, uV): a wide
#                               tachycardia without a steep edge. P waves over a standstill are not so tall


def living_leads(signal: np.ndarray) -> np.ndarray:
    """D437: which rows carry more than the noise of a lead that is off."""
    return np.subtract(*np.percentile(np.nan_to_num(np.asarray(signal, dtype=np.float64)), [99.9, 0.1], axis=-1)) >= NO_QRS_LIVING_UV


def _silence(quiet: np.ndarray, fs: float) -> tuple[float, float]:
    """(longest stretch, the one that lasts to the end of the recording), s; 0 for one under NO_QRS_MIN_S."""
    turns = np.flatnonzero(np.diff(np.r_[0, quiet.astype(int), 0]))
    lengths = (turns[1::2] - turns[::2]) / fs
    last = lengths[-1] if len(turns) and turns[-1] == len(quiet) else 0.0
    return tuple(float(v) if v >= NO_QRS_MIN_S else 0.0 for v in (lengths.max(initial=0.0), last))


def _without_qrs(signal: np.ndarray, fs: float, names: list[str], blank_s: list[tuple[float, float]] | None = None
                 ) -> tuple[float, float, np.ndarray]:
    """D437: the longest time (s; 0 under NO_QRS_MIN_S) in which no lead has a wave of the size of a QRS, the one that lasts to
    the end of the recording, and where it is so. ``blank_s``: where the file holds no data; nothing is known there.

    What stands there and was taken for beats are P waves over a standstill, fine fibrillation or the broad waves of a dying
    ventricle: a calm "sinus rhythm 87/min" was said of one QRS and nine seconds of P waves."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    from scipy.signal import butter, filtfilt

    x = np.nan_to_num(np.asarray(signal, dtype=np.float64))
    n = x.shape[-1]
    if n < NO_QRS_MIN_S * fs:
        return 0.0, 0.0, np.zeros(n, dtype=bool)
    living = living_leads(x)
    chest = sum(bool(a) for a, ln in zip(living, names, strict=True) if ln.upper() in _CHEST)
    b, a = butter(2, [8.0 / (fs / 2), min(40.0, fs / 2 - 1) / (fs / 2)], btype="band")

    def sizes(v, seconds):
        w = max(3, int(seconds * fs))
        return maximum_filter1d(v, w, axis=-1) - minimum_filter1d(v, w, axis=-1)
    every = sizes(filtfilt(b, a, x, axis=-1), NO_QRS_SPAN_S)
    steep = every.max(axis=0)
    if chest >= 3 and NO_QRS_SEVERAL:
        third, second = np.sort(every, axis=0)[-3:-1]
        count, least, seconds = NO_QRS_MOVING
        many = (sizes(x, seconds) >= least).sum(axis=0) >= count
        quiet = (steep < NO_QRS_UV) | (many & ((second < NO_QRS_UV) | (third < NO_QRS_UV_THIRD)))
    elif chest >= 3 or living.sum() > 1 and np.percentile(steep, 97) <= NO_QRS_BLUNT * np.percentile(sizes(x, 0.4).max(axis=0), 97):
        quiet = steep < NO_QRS_UV
    else:
        quiet = steep < (NO_QRS_UV_FEW if living.sum() != 1 else NO_QRS_UV_ONE)
    for t0, t1 in blank_s or []:
        quiet[max(0, int(t0 * fs)):int(np.ceil(t1 * fs))] = False
    return (*_silence(quiet, fs), quiet)


UNANSWERED = True             # D439
UNANSWERED_CHEST = 3          # living chest leads it needs. On the two leads of a monitor a living patient whose small QRS lies in
#                               the spikes was called unanswered (a429l of the Challenge 2015: the arterial pressure beats on)
SPIKE_MEDIAN_S = 0.020        # a running median this long takes a pacing spike away, a QRS not; at 250 Hz a spike is three samples
SPIKE_MEDIAN_N = 7            # wide at its foot and more: so many samples at least
SPIKE_REST = 0.4              # what the median leaves within 15 ms, in any lead, of its size: a QRS as narrow as 10 ms in one lead
#                               has a broad part in another, and a spike that falls into a QRS belongs to a beat
SPIKE_LEAST = (150.0, 0.85)   # ... at least so much of it (uV), and this share of its height
SPIKE_WIDTH_S = 0.012         # at half its height: 2-8 ms, a monitor draws it 8 ms wide; a narrow QRS 20 ms and more
SPIKE_ALONE = 0.6             # what else is as narrow 18-45 ms beside it, of its size: hum and tremor 0.8-1, the ringing of a filter 0.45
SPIKE_CUT_S = 0.06            # what a filter leaves on both sides of it goes too
ANSWER_S = (0.18, 0.48)       # the T wave (and the end of a broad QRS) of an answered spike ...
ANSWER_UV = 90.0              # ... in the second largest lead, straightened, the mean of three spikes in a row: P waves that fall
#                               there by chance are not in all three
SLOW_UV = 300.0               # a beat of the heart's own, too blunt for a QRS: a slow wave this high over 0.4 s ...
SLOW_MEAN_S = 0.8             # ... above the mean of so long around it: a wandering baseline is no beat


def _spikes(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """D439: (the signal without the narrowest waves, the samples of the pacing spikes)."""
    from scipy.ndimage import maximum_filter1d, median_filter

    least, share = SPIKE_LEAST
    smooth = median_filter(x, size=(1, max(SPIKE_MEDIAN_N, int(round(SPIKE_MEDIAN_S * fs)) | 1)))
    gone = np.abs(x - smooth)
    top, w = gone.max(axis=0), int(0.04 * fs)
    tops = np.flatnonzero((top >= least) & (top == maximum_filter1d(top, 2 * w + 1)))
    near, far, out = int(0.018 * fs), int(0.045 * fs) + 1, []
    for i in tops if len(tops) >= 2 else []:
        if out and i - out[-1] <= w:                     # a flat top: one spike
            continue
        row = int(gone[:, i].argmax())
        beside = max(gone[row, max(0, i - far):max(0, i - near)].max(initial=0.0), gone[row, i + near:i + far].max(initial=0.0))
        if beside > SPIKE_ALONE * gone[row, i]:
            continue
        mid = int(0.015 * fs)
        level = np.median(x[:, max(0, i - int(0.1 * fs)):max(1, i - near)], axis=1, keepdims=True)
        if np.abs(smooth[:, max(0, i - mid):i + mid + 1] - level).max() > SPIKE_REST * gone[row, i]:
            continue
        a = max(0, i - w)
        v = np.abs(x[row, a:i + w + 1] - level[row])
        half = v >= v[i - a] / 2
        left, right = i - a, i - a
        while left > 0 and half[left - 1]:
            left -= 1
        while right < len(v) - 1 and half[right + 1]:
            right += 1
        if gone[row, i] >= share * v.max() and (right - left + 1) / fs <= SPIKE_WIDTH_S:
            out.append(int(i))
    return smooth, np.array(out, dtype=int)


def _answered(y: np.ndarray, spikes: np.ndarray, fs: float) -> np.ndarray:
    """Which spikes a slow wave follows. ``y``: the signal with the spikes cut out."""
    a, b = (int(t * fs) for t in ANSWER_S)
    t = np.linspace(-1.0, 1.0, b - a)
    after = []
    for i in spikes:
        if i + b >= y.shape[1]:
            break
        v = y[:, i + a:i + b] - y[:, i + a:i + b].mean(axis=1, keepdims=True)
        after.append(v - (v @ t / (t @ t))[:, None] * t)
    if not after:
        return np.zeros(len(spikes), dtype=bool)
    k = min(3, len(after))
    size = [np.sort(np.ptp(np.mean(after[i:i + k], axis=0), axis=1))[-2 if len(y) >= NO_QRS_MOVING[0] else -1]
            for i in range(len(after) - k + 1)]
    # the smallest of the means it is part of: the first spike without an answer still has two answered ones before it
    out = [min(size[max(0, i - k + 1):i + 1]) >= ANSWER_UV for i in range(len(after))]
    return np.array(out + [out[-1]] * (len(spikes) - len(out)), dtype=bool)


def unanswered_spikes(signal: np.ndarray, fs: float, names: list[str]) -> list[tuple[float, float]]:
    """D439: the stretches (s) of NO_QRS_MIN_S and more in which a pacemaker fires (two spikes at least) and the heart does not
    answer: with the spikes cut out there is neither a wave of the size of a QRS nor a slow one after them. On the RAW signal: the
    band-pass makes a spike as broad as a narrow QRS. Four spikes without an answer were "sinus rhythm 70/min"."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d

    x = np.nan_to_num(np.asarray(signal, dtype=np.float64))
    n = x.shape[-1]
    if n < NO_QRS_MIN_S * fs:
        return []
    chest = sum(bool(a) for a, ln in zip(living_leads(x), names, strict=True) if ln.upper() in _CHEST)
    if chest < UNANSWERED_CHEST:
        return []
    y, spikes = _spikes(x, fs)
    if len(spikes) < 2:
        return []
    hole, w = np.zeros(n, dtype=bool), int(SPIKE_CUT_S * fs)
    for i in spikes:
        hole[max(0, i - w):i + w + 1] = True
    left = np.flatnonzero(~hole)
    if len(left) < fs:
        return []
    for row in y:
        row[hole] = np.interp(np.flatnonzero(hole), left, row[left])
    quiet, w = _without_qrs(y, fs, names)[2].copy(), int(0.4 * fs)
    level = y - uniform_filter1d(y, int(SLOW_MEAN_S * fs), axis=-1)
    slow = np.sort(maximum_filter1d(level, w, axis=-1) - minimum_filter1d(level, w, axis=-1), axis=0)
    quiet &= slow[-2 if len(y) >= NO_QRS_MOVING[0] else -1] < SLOW_UV
    for i in spikes[_answered(y, spikes, fs)]:
        quiet[i:i + int(ANSWER_S[1] * fs)] = False
    turns = np.flatnonzero(np.diff(np.r_[0, quiet.astype(int), 0]))
    return [(a / fs, b / fs) for a, b in zip(turns[::2].tolist(), turns[1::2].tolist(), strict=True)
            if b - a >= NO_QRS_MIN_S * fs and ((spikes >= a) & (spikes < b)).sum() >= 2]


_CHEST = frozenset({"V1", "V2", "V3", "V4", "V5", "V6"})


def _wide_and_fast(signal: np.ndarray, rpeaks: np.ndarray, fs: float) -> bool:
    """D437: a fast even row of tall waves without a steep edge: a wide tachycardia, not P waves over a standstill."""
    count, bpm, spread, tall = NO_QRS_TACHY
    if len(rpeaks) < count:
        return False
    rr, half = np.diff(np.sort(rpeaks)) / fs, int(0.15 * fs)
    lead = -min(2, max(1, int(living_leads(signal).sum())))          # two leads show it, if there are two: one alone may tremble
    high = np.median([np.sort(np.ptp(signal[:, max(0, r - half):r + half + 1], axis=1))[lead] for r in rpeaks])
    return bool(60.0 / rr.mean() > bpm and rr.std() / rr.mean() < spread and high >= tall)


DROPPED_BEAT_RR_RANGE = (1.8, 2.2)   # an RR this many medians long is one missed detection
DROPPED_BEAT_MAX_FRACTION = 0.25     # more such RRs than this is a rhythm, not detector loss


JOIN_BEAT = True                       # D455: a beat cut in two by the join of the columns of a 6x2 page
JOIN_THROUGH_S = 0.1                   # a lead printed so far on both sides runs through the join: it shows the beat itself
JOIN_NEAR_S = 0.06                     # a mark so close to the join is asked for its proof
JOIN_PLACE_S = 0.10                    # the lost beat stands so close to it (at 50 ms the edge of the column still cost a beat)
JOIN_SEEN_S = 0.10                     # where the rest of its QRS, and the lost piece of the line, are looked for
JOIN_GAP_RR = (1.6, 2.4)               # the interval over the join, in usual ones
JOIN_HALF_RR = (0.75, 1.30)            # ... and each of its halves
JOIN_STEEP = 0.35                      # of a usual beat's steepness: a piece of a QRS
JOIN_LOST_S = 0.02                     # so much of the line is lost there in half of the leads of one column
JOIN_T_S = (0.10, 0.45)                # where the T wave of the lost beat is looked for, after it (to 0.6 of the interval at most)
JOIN_T_ALIKE, JOIN_T_SIZE = 0.6, 0.4   # as the T of the other beats in the same leads
JOIN_MAX_GAP_S = 3.0                   # such an interval is an alert, and stays one


def _t_after(signal: np.ndarray, rows: list[int], rp: np.ndarray, at: int, span: tuple[int, int], usual: float, fs: float) -> bool:
    """Whether the leads printed after the join show, behind ``at``, the T wave they show behind their own beats."""
    a, b = int(JOIN_T_S[0] * fs), int(min(JOIN_T_S[1] * fs, 0.6 * usual))
    own = [r for r in rp if r - at and span[0] <= r + a and r + b <= span[1]]
    if not rows or len(own) < 2 or at + b > span[1] or at + a < span[0]:
        return False
    flat = lambda x: x - x.mean(axis=1, keepdims=True)
    usual_t = flat(np.median(np.stack([signal[rows, r + a:r + b] for r in own]), axis=0).astype(float))
    here = flat(signal[rows, at + a:at + b].astype(float))
    size, both = float((usual_t ** 2).sum()), float((usual_t * here).sum())
    if size <= 0:
        return False
    return both / size >= JOIN_T_SIZE and both / (np.sqrt(size * float((here ** 2).sum())) + 1e-9) >= JOIN_T_ALIKE


def _beats_at_joins(signal: np.ndarray, names, windows: dict, rpeaks: np.ndarray, fs: float, lost: dict | None = None,
                    cuts=()) -> tuple[list[int], list[int], list[float]]:
    """D455: ``(put, taken, doubts)`` for the joins of the columns where no lead runs through: the beats to put there, the marks to
    take away from there, and the joins (s) over which the interval is about two usual ones without a proof of a beat.

    The digitiser loses the last 50-60 ms of a column, and a QRS there is gone from both sides: one interval of two usual ones, read
    as a sinus rhythm of 54 for 62 with a pause. And the step from one lead to the next was taken for a beat where there is none: a
    real pause was hidden. The paper shows which it is: a piece of the QRS at the edge, or a lost piece of the line with the T wave
    of the beat in the next column. Without either nothing is put and a mark found there goes. An interval of 3 s gets no beat
    whatever they say; a join of two photos taken at different moments (``cuts``) is left alone."""
    rp = np.sort(np.asarray(rpeaks, dtype=int))
    if len(rp) < 5 or not windows:
        return [], [], []
    n = signal.shape[1]
    spans = {ln: windows.get(ln, (0.0, n / fs)) for ln in names}
    joins: list[float] = []
    for t in sorted({t for ab in spans.values() for t in ab if 0.5 < t < n / fs - 0.5}):
        if (not any(a < t - JOIN_THROUGH_S and b > t + JOIN_THROUGH_S for a, b in spans.values())
                and not any(abs(t - c) < JOIN_THROUGH_S for c in cuts) and (not joins or t - joins[-1] > JOIN_THROUGH_S)):
            joins.append(t)
    steps = []
    for i, ln in enumerate(names):                       # the steepness of each lead inside its own column only
        a, b = (int(round(t * fs)) for t in spans[ln])
        step = np.zeros(n)
        part = np.nan_to_num(signal[i, max(0, a):min(n, b)].astype(float))
        if part.size > 2:
            step[max(0, a) + 1:max(0, a) + part.size] = np.abs(np.diff(part))
        steps.append(step)
    env = np.convolve(np.sum(steps, axis=0), np.ones(max(1, int(0.012 * fs))), mode="same")
    near = int(0.05 * fs)
    beat = float(np.median([env[max(0, r - near):r + near].max() for r in rp]))
    put: list[int] = []
    taken: list[int] = []
    doubts: list[float] = []
    for t in joins:
        j = int(t * fs)
        marks = [int(r) for r in rp if abs(r - j) <= JOIN_NEAR_S * fs]
        rest = np.array([r for r in rp if r not in marks])
        rr = np.diff(rest)
        k = int(np.searchsorted(rest, j)) - 1
        if beat <= 0 or len(rest) < 5 or not 0 <= k < len(rr):
            continue
        usual = float(np.median(rr))
        a, b = int(rest[k]), int(rest[k + 1])
        if not JOIN_GAP_RR[0] * usual <= b - a <= JOIN_GAP_RR[1] * usual:
            continue
        lo, hi = max(a + near, j - int(JOIN_SEEN_S * fs)), min(b - near, j + int(JOIN_SEEN_S * fs))
        piece = np.flatnonzero(env[lo:hi] >= JOIN_STEEP * beat) if hi > lo else np.array([], dtype=int)
        # the middle of what is left of the QRS; of nothing, the mark found there, or midway
        at = (lo + int(round(np.average(piece, weights=env[lo:hi][piece]))) if piece.size else marks[0] if marks else (a + b) // 2)
        if abs(at - j) > JOIN_PLACE_S * fs or not all(JOIN_HALF_RR[0] * usual <= h <= JOIN_HALF_RR[1] * usual for h in (at - a, b - at)):
            continue
        broken = False
        for edge in (1, 0):
            leads = [ln for ln in names if ln in windows and abs(windows[ln][edge] - t) < JOIN_THROUGH_S]
            gone = [sum(max(0.0, min(e, t + JOIN_SEEN_S) - max(s, t - JOIN_SEEN_S)) for s, e in (lost or {}).get(ln, [])) for ln in leads]
            broken |= bool(leads) and sum(g >= JOIN_LOST_S - 1e-9 for g in gone) * 2 >= len(leads)
        after = [i for i, ln in enumerate(names) if ln in windows and abs(windows[ln][0] - t) < JOIN_THROUGH_S]
        end = min((int(windows[names[i]][1] * fs) for i in after), default=j)
        proof = bool(piece.size) or (broken and _t_after(signal, after, rest, at, (j, min(n, end)), usual, fs))
        if proof and marks:
            continue                                     # found, and the page shows it
        if proof and b - a < JOIN_MAX_GAP_S * fs:
            put.append(at)
        else:
            taken += marks
            doubts.append(round(t, 2))
    return put, taken, doubts


def _rr_for_regularity(rr: np.ndarray) -> tuple[np.ndarray, int]:
    """RR series for the regularity statistic with isolated missed beats healed.

    One undetected R (a small complex on a digitised page, a beat under
    artefact) leaves a single RR of twice the median; on a 10-s strip that one
    interval alone drives the RR coefficient of variation past the AF gate. An
    RR within ``DROPPED_BEAT_RR_RANGE`` of the median is split into two halves
    for the statistic, as long as such intervals are a minority
    (``DROPPED_BEAT_MAX_FRACTION``): in 2:1 block the long interval *is* the
    median and nothing is touched; in AF the intervals do not cluster at 2x.
    HR and the stored R peaks are left as measured. Returns the series and the
    number of healed intervals.
    """
    if len(rr) < 3:
        return rr, 0
    med = float(np.median(rr))
    lo, hi = DROPPED_BEAT_RR_RANGE
    long = (rr >= lo * med) & (rr <= hi * med)
    n = int(long.sum())
    if n == 0 or n > DROPPED_BEAT_MAX_FRACTION * len(rr):
        return rr, 0
    out = []
    for v, is_long in zip(rr, long):
        out.extend([v / 2.0, v / 2.0] if is_long else [v])
    return np.asarray(out), n


PRINTED_EDGE_S = 0.3     # D422: a lead that starts / ends this near the page's own start / end is printed along all of it
P_BEFORE_R_S = 0.3       # ... the P wave of a beat lies within this before its R
PART_MIN_S = 5.0         # ... of a shorter part (2.5 s: two or three beats) nothing is counted, the page is read as before


def cut_windows(sig: SignalRepresentation) -> dict[str, tuple[float, float]]:
    """Where each lead is printed, on a page that prints lead II only in part but for 5 s at least (6x2 without a strip);
    empty for a record, for a page with II along all of it and for one with II in a 2.5-s column (D422: read as before)."""
    windows = getattr(sig.provenance, "lead_windows", None) or {}
    t0, t1 = windows.get("II", (0.0, sig.duration_s))
    cut = t0 > PRINTED_EDGE_S or t1 < sig.duration_s - PRINTED_EDGE_S
    return windows if cut and t1 - t0 >= PART_MIN_S else {}


def beats_shown(sig: SignalRepresentation, lead: str, rpeaks) -> np.ndarray:
    """Which beats ``lead`` shows with their P waves: all, but on a page with lead II cut short (``cut_windows``) those of the
    part where ``lead`` is printed (D422: the blank rest counted as beats without a P wave, and a 6x2 page read as
    fibrillation)."""
    t = np.asarray(rpeaks, dtype=float) / float(sig.sampling_rate_hz)
    t0, t1 = cut_windows(sig).get(lead, (0.0, sig.duration_s))
    keep = np.ones(len(t), dtype=bool)
    if t0 > PRINTED_EDGE_S:
        keep &= t - P_BEFORE_R_S >= t0
    if t1 < sig.duration_s - PRINTED_EDGE_S:
        keep &= t <= t1
    return keep


def _lead_off(sig: SignalRepresentation, lead: str) -> bool:
    """True when ``lead`` carries no signal (Layer-2 lead-off criterion)."""
    return lead in sig.lead_names and is_lead_off(sig.lead(lead))


def _lead_mask(sig: SignalRepresentation, lead: str, rpeaks: np.ndarray, fs: float) -> np.ndarray:
    """Beats that fall inside ``lead``'s valid time window (all, when no windows).

    A digitised 3x4 page carries each lead for 2.5 s only; per-lead statistics
    must ignore beats outside that window (the samples there are zero, not data).
    A lead that carries no signal at all (lead-off / unrecorded channel) has no
    valid beats — callers that fall back to "all beats" on an empty mask must
    check ``_lead_off`` first (D45).
    """
    if _lead_off(sig, lead):
        return np.zeros(len(rpeaks), dtype=bool)
    t = np.asarray(rpeaks, dtype=float) / fs
    keep = np.ones(len(rpeaks), dtype=bool)
    windows = getattr(sig.provenance, "lead_windows", None)
    if windows and lead in windows:
        t0, t1 = windows[lead]
        pad = 0.15  # keep whole complexes away from the window edges
        keep &= (t >= t0 + pad) & (t <= t1 - pad)
    # A beat whose P-QRS-T overlaps a stretch missing on the digitised page is measured
    # on bridged samples, not data (ECG scanner SD-006): not used for this lead.
    for g0, g1 in (getattr(sig.provenance, "sample_mask", None) or {}).get(lead, []):
        keep &= ~((t + SAMPLE_MASK_AFTER_S > g0) & (t - SAMPLE_MASK_BEFORE_S < g1))
    return keep


def _aligned(values, rpeaks: np.ndarray, before: bool) -> np.ndarray:
    """neurokit wave marks as a float array, one slot per R peak (NaN where missing).

    neurokit can return fewer marks than beats (it drops beats at the record edge);
    padding by order then shifts every later mark to the wrong beat (D90: 14323,
    PR -1031 ms). On a count mismatch each mark goes to its own beat by position:
    an onset (``before``) to the next R, an offset to the previous R.
    """
    r = np.asarray(rpeaks)
    n = len(r)
    arr = np.full(n, np.nan)
    vals = np.asarray(list(values), dtype=float)
    if len(vals) == n:
        return vals
    for v in vals[np.isfinite(vals)]:
        k = int(np.searchsorted(r, v, side="left")) if before else int(np.searchsorted(r, v, side="right")) - 1
        if 0 <= k < n and not np.isfinite(arr[k]):
            arr[k] = v
    return arr


def _median_ms(values: list[float], fs: float) -> float | None:
    vals = [v for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return None
    return float(np.median(vals) / fs * 1000.0)


def _delineate(cleaned: np.ndarray, rpeaks: np.ndarray, fs: float):
    """Return per-beat onset/offset arrays via neurokit2 (best-effort)."""
    import neurokit2 as nk

    try:
        _, waves = nk.ecg_delineate(
            cleaned, {"ECG_R_Peaks": rpeaks}, sampling_rate=fs, method="dwt"
        )
        return waves
    except Exception:
        return None


SAMPLE_MASK_BEFORE_S = 0.30    # a beat's P-QRS reaches this far before its R ...
SAMPLE_MASK_AFTER_S = 0.45     # ... and its T this far after (same spans as the page edges)
PAGE_BEAT_MIN_FRACTION = 0.35   # envelope peak, as a fraction of its column's 90th-percentile peak
PAGE_BEAT_T_WINDOW_S = 0.45      # D114: a weak envelope peak this soon after a beat is its T wave
PAGE_BEAT_T_FRACTION = 0.5
PAGE_BEAT_MIN_RR_S = 0.24       # refractory distance between beats (250 bpm)
PAGE_BEAT_SNAP_S = 0.06         # a beat is snapped to the column's summed-deflection apex within this window
PAGE_BEAT_EDGE_START_S = 0.30   # no beat without a full P-QRS window before it
PAGE_BEAT_EDGE_END_S = 0.45     # no beat without a T wave window after it
PAGE_BEAT_RHYTHM_FRACTION = 0.3 # the rhythm lead's own extreme is used when its deflection is this fraction of the column's
PAGE_BEAT_MATCH_S = 0.10        # a single-lead beat within this of a column beat is the same beat
PAGE_BEAT_ADD_FRACTION = 0.6    # a column beat with no single-lead partner is added only above this envelope height
PAGE_BEAT_MIN_AGREEMENT = 0.6   # the columns are trusted when they confirm this share of the judgeable single-lead beats, or when their list is the more regular one
PAGE_BEAT_ADD_MIN_RR = 0.6      # an added beat needs this fraction of the confirmed median RR to each neighbour (room for a missed beat)
PAGE_BEAT_DROP_MAX_GAP = 1.6    # dropping a beat may not open a gap longer than this × the confirmed median RR (a true beat the columns missed)
PAGE_BEAT_GATE_MIN_CONFIRMED = 5  # fewer confirmed beats define no rhythm (three gave a median RR twice the true one)
# T-wave measurement validity (D61): a deflection narrower than this at half amplitude
# is a QRS remnant, not a T wave; the T window ends this long before the next beat.
T_MIN_HALF_WIDTH_S = 0.04
T_NEXT_BEAT_GUARD_S = 0.20


def _fit_page_edits_to_rhythm(confirmed: list, kept: list, added: list, rpeaks: np.ndarray) -> tuple[list, list]:
    """Keep only the column-detector edits that fit the rhythm the confirmed beats
    define (D55). An added beat needs room for itself — PAGE_BEAT_ADD_MIN_RR of
    the confirmed median RR to each kept neighbour; dropping a single-lead beat may
    not open a gap longer than PAGE_BEAT_DROP_MAX_GAP median RRs *after the
    additions* (a gap the columns fill with their own beat is no gap; a gap nobody
    fills is a true beat the columns missed). Fewer than
    PAGE_BEAT_GATE_MIN_CONFIRMED confirmed beats define no rhythm — on a page whose
    single-lead list sat on the P waves, three confirmed beats gave a median RR
    twice the true one and the gate rejected the true beats — and the edits pass
    unchanged, left to the agreement / regularity decision."""
    if len(confirmed) < PAGE_BEAT_GATE_MIN_CONFIRMED:
        return kept, added
    med_rr = float(np.median(np.diff(np.sort(np.asarray(confirmed, dtype=float)))))
    base = np.sort(np.asarray(kept, dtype=int))

    def _neighbours(x, arr):
        left, right = arr[arr < x], arr[arr > x]
        return (left[-1] if left.size else None), (right[0] if right.size else None)

    def _has_room(p):
        left, right = _neighbours(p, base)
        return ((left is None or p - left >= PAGE_BEAT_ADD_MIN_RR * med_rr)
                and (right is None or right - p >= PAGE_BEAT_ADD_MIN_RR * med_rr))

    added = [p for p in added if _has_room(p)]
    kept = list(kept)
    merged = np.sort(np.asarray(kept + added, dtype=int))
    for r in sorted(set(np.asarray(rpeaks).tolist()) - set(kept)):
        left, right = _neighbours(r, merged)
        if left is not None and right is not None and right - left > PAGE_BEAT_DROP_MAX_GAP * med_rr:
            kept.append(r)
            merged = np.sort(np.append(merged, r))
    return kept, added


def _page_beat_agreement(sig: SignalRepresentation, windows: dict, rhythm_row: np.ndarray,
                         rpeaks: np.ndarray, fs: float) -> bool | None:
    """Do the final beats match the column detector's beats (D130)?

    Both are compared where both can judge: inside the rhythm lead's own window, away
    from the page edges and the column boundaries. A beat in one list without a partner
    within ``PAGE_BEAT_MATCH_S`` in the other is a disagreement: on a digitised page the
    rhythm (and every interval anchored on it) is then uncertain however clean the
    traces are. ``None`` when the columns find no rhythm to compare with."""
    found = _page_beats(sig, windows, rhythm_row, fs)
    if found is None or len(found[0]) < 3:
        return None
    page = np.asarray(found[0], dtype=int)
    n = sig.signal.shape[1]
    lead = sig.lead_names[_pick_rhythm_lead(sig)]
    t0, t1 = windows.get(lead, (0.0, n / fs))
    tol = int(PAGE_BEAT_MATCH_S * fs)
    lo = max(int(round(t0 * fs)), int(PAGE_BEAT_EDGE_START_S * fs)) + tol
    hi = min(int(round(t1 * fs)), n - int(PAGE_BEAT_EDGE_END_S * fs)) - tol
    bounds = np.array(sorted({int(round(w[0] * fs)) for w in windows.values()}))

    def _judged(x):
        return lo <= x < hi and (bounds.size == 0 or np.min(np.abs(bounds - x)) > tol)

    a = [int(r) for r in rpeaks if _judged(r)]
    b = [int(p) for p in page if _judged(p)]
    if len(b) < 2:
        return None
    unmatched = [x for x in a if not b or min(abs(x - y) for y in b) > tol]
    unmatched += [y for y in b if not a or min(abs(x - y) for x in a) > tol]
    return not unmatched


def _page_beats(sig: SignalRepresentation, windows: dict, rhythm_row: np.ndarray,
                fs: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Beat times on a 3x4 page from every lead valid at each moment (D55).

    The rhythm strip alone drops beats when lead II is near-isoelectric (a 0.2-mV
    QRS with a 20-ms S lost to the page) or a P wave outranks a small R under
    LBBB. Each time column of the page carries four leads; the spatial-velocity
    envelope over the leads valid in that column peaks on every true QRS. The
    envelope is normalised per column (its own 90th-percentile peak, so a column
    of limb leads is not judged against the chest leads), beats are its peaks
    above ``PAGE_BEAT_MIN_FRACTION`` with a ``PAGE_BEAT_MIN_RR_S`` refractory
    distance, and each beat is snapped to the rhythm lead's nearest extreme so
    downstream delineation sees an R on the strip. Returns None when the page
    has no column structure.
    """
    from scipy.signal import find_peaks

    n = sig.signal.shape[1]
    t = np.arange(n) / fs
    valid = np.zeros((len(sig.lead_names), n), dtype=bool)
    for i, ln in enumerate(sig.lead_names):
        if ln in windows:
            t0, t1 = windows[ln]
            valid[i] = (t >= t0) & (t <= t1)
        else:
            valid[i] = True
    starts = sorted({0} | {int(round(w[0] * fs)) for w in windows.values()} | {n})
    cols = [(a, b) for a, b in pairwise(starts) if b - a > int(0.5 * fs)]
    # One column = a strip where every lead runs over the whole record (12x1
    # layout, D72): the envelope over all leads is the point, so it still applies
    # — but only when the windows say so; no windows at all means no page.
    if len(cols) < 1 or (len(cols) < 2 and not windows):
        return None
    env = np.zeros(n)
    for a, b in cols:
        rows = [i for i in range(len(sig.lead_names)) if valid[i, a:b].all() and not is_lead_off(sig.signal[i, a:b])]
        if not rows:
            continue
        e = spatial_velocity(sig.signal[rows, a:b], fs)
        pk, _ = find_peaks(e, distance=max(1, int(PAGE_BEAT_MIN_RR_S * fs)))
        ref = float(np.percentile(e[pk], 90)) if pk.size >= 3 else float(e.max())
        if ref > 0:
            env[a:b] = e / ref
    peaks, props = find_peaks(env, height=PAGE_BEAT_MIN_FRACTION, distance=max(1, int(PAGE_BEAT_MIN_RR_S * fs)))
    heights = props["peak_heights"]
    # The page's first/last columns start on a filter transient, and a beat needs
    # a full P-QRS before it and a T wave after it for the delineation that
    # follows (the single-lead detector skips such edge beats too).
    inside = (peaks >= int(PAGE_BEAT_EDGE_START_S * fs)) & (peaks < n - int(PAGE_BEAT_EDGE_END_S * fs))
    peaks, heights = peaks[inside], heights[inside]
    # A tall T wave of a slow rhythm reaches the envelope threshold in the chest-lead
    # column (D114: 0.42-0.44 at 38/min, 0.39 s after R; HR read 53). Its slope is
    # well below the QRS it follows; a premature QRS (PVC, tachycardia) is not.
    t_win = int(PAGE_BEAT_T_WINDOW_S * fs)
    keep = np.ones(peaks.size, dtype=bool)
    for k in range(1, peaks.size):
        prev = [j for j in range(k) if keep[j] and 0 < peaks[k] - peaks[j] <= t_win]
        if prev and heights[k] < PAGE_BEAT_T_FRACTION * max(heights[j] for j in prev):
            keep[k] = False
    peaks, heights = peaks[keep], heights[keep]
    if peaks.size < 2:
        return None
    # The envelope peaks on the steepest slope, not the apex: snap each beat to
    # the moment of maximal summed |deflection| over the column's valid leads
    # (the R/S apex seen by all of them), so the beat times are as steady as on
    # the digital record and a near-isoelectric rhythm lead cannot jitter them.
    w = int(PAGE_BEAT_SNAP_S * fs)
    col_rows = {}
    for a, b in cols:
        rows = [i for i in range(len(sig.lead_names)) if valid[i, a:b].all() and not is_lead_off(sig.signal[i, a:b])]
        col_rows[(a, b)] = (rows, np.median(sig.signal[rows, a:b], axis=1) if rows else None)
    # Downstream delineation is anchored on the rhythm lead's R, so a beat is
    # placed on that lead's own extreme whenever it carries a clear complex
    # there (its deflection at least PAGE_BEAT_RHYTHM_FRACTION of the column's
    # mean per-lead deflection); only a near-flat rhythm lead falls back to the
    # column apex — otherwise the QRS/QT search windows would shift.
    rhythm_base = float(np.median(rhythm_row))
    snapped, kept_heights = [], []
    for p, hgt in zip(peaks, heights, strict=True):
        kept_heights.append(float(hgt))
        key = next(((a, b) for a, b in cols if a <= p < b), None)
        rows, base = col_rows.get(key, ([], None))
        lo, hi = max(0, p - w), min(n, p + w + 1)
        own_pos = rhythm_row[lo:hi] - rhythm_base            # the R the single-lead detector marks
        own = np.abs(own_pos)
        if rows:
            per_lead = np.abs(sig.signal[rows, lo:hi] - base[:, None])
            level = PAGE_BEAT_RHYTHM_FRACTION * per_lead.max(axis=1).mean()
            if own_pos.max() >= level:
                seg = own_pos
            elif own.max() >= level:
                seg = own
            else:
                seg = per_lead.sum(axis=0)
        else:
            seg = own_pos if own_pos.max() > 0 else own
        snapped.append(lo + int(np.argmax(seg)))
    pos = np.asarray(snapped, dtype=int)
    order = np.argsort(pos)
    return pos[order], np.asarray(kept_heights)[order]



# D250 (the D242 way, kept as a second estimate only): the global P onset = the earliest refined onset that
# PR_AGREE_LEADS more leads confirm within PR_AGREE_MS.
PR_MULTILEAD_LEADS = ("II", "I", "aVF", "V1", "V2", "III")
PR_AGREE_MS = 30.0
PR_AGREE_LEADS = 2


def _pr_multilead(sig: SignalRepresentation, qrs_on: np.ndarray, t_off: np.ndarray | None,
                  fs: float) -> float | None:
    """Median PR (ms) from the per-beat earliest refined P onset confirmed by PR_AGREE_LEADS more leads
    within PR_AGREE_MS; None when fewer than half of the beats have one."""
    onsets = []
    for ln in PR_MULTILEAD_LEADS:
        if ln not in sig.lead_names:
            continue
        x = sig.signal[sig.lead_names.index(ln)].astype(np.float64)
        if not np.isfinite(x).all():
            continue
        r_ref = float(np.percentile(np.abs(x - np.median(x)), 99)) or 1.0
        onsets.append(refine_p_onsets(x, qrs_on, t_off, fs, max(P_ONSET_MIN_UV, P_ONSET_MIN_FRACTION * r_ref)))
    if len(onsets) <= PR_AGREE_LEADS:
        return None
    p = np.array(onsets)
    tol = PR_AGREE_MS / 1000.0 * fs
    prl = []
    for i in range(len(qrs_on)):
        if not np.isfinite(qrs_on[i]):
            continue
        col = np.sort(p[:, i][np.isfinite(p[:, i])])
        for k in range(col.size - PR_AGREE_LEADS):
            if col[k + PR_AGREE_LEADS] - col[k] <= tol:
                prl.append(qrs_on[i] - col[k])
                break
    if not prl or len(prl) < 0.5 * len(qrs_on):
        return None
    return _median_ms(prl, fs)


def pr_alternatives(source, **measure_kwargs) -> dict:
    """Two PR estimates for a stability check (D250): ``source`` is a SignalRepresentation (measured here,
    ``measure_kwargs`` passed on) or an existing Measurements. ``delta_ms`` = multi - single, None when
    either is missing."""
    m = source if isinstance(source, Measurements) else measure(source, **measure_kwargs)
    single, multi = m.intervals.pr_ms, m.pr_multilead_ms
    delta = round(multi - single, 1) if single is not None and multi is not None else None
    return {"pr_single_ms": single, "pr_multi_ms": multi, "delta_ms": delta, "n_beats": m.pr_beats}

def measure(sig: SignalRepresentation, pacing_spikes_s: list[float] | None = None, *,
            qrs_hump_fraction: float | None = None,
            amplitude_sig: SignalRepresentation | None = None,
            blank_s: list[tuple[float, float]] | None = None,
            unanswered_s: list[tuple[float, float]] | None = None) -> Measurements:
    """Full Layer-3 measurement pass (TZ §6). ``pacing_spikes_s``: raw-signal pacing
    spike times (the band-pass erases them), used to keep R off atrial pacing spikes.
    ``qrs_hump_fraction`` overrides the QRS-end terminal-hump threshold for this call
    only (D93 of the scanner branch, now D131: the scanner's stability check).
    ``amplitude_sig``: the same record on a wider band, sample-aligned with ``sig``; the
    limb QRS amplitude (low voltage) is measured on it when given (D148).
    ``blank_s``: stretches in which the file holds no data (D437). ``unanswered_s``: stretches of pacing spikes without an
    answer, read off the raw signal (D439)."""
    import neurokit2 as nk

    fs = sig.sampling_rate_hz
    m = Measurements()
    qt_averaged = None                # D440: set where the QT is read off the averaged beat
    lead_idx = _pick_rhythm_lead(sig)
    cleaned = sig.signal[lead_idx].astype(np.float64)

    # --- R-peaks, HR, regularity, HRV ---
    try:
        _, info = nk.ecg_peaks(cleaned, sampling_rate=fs)
        rpeaks = np.asarray(info["ECG_R_Peaks"], dtype=int)
        rpeaks = _edge_beats(cleaned, rpeaks, fs, nk)
    except Exception:
        rpeaks = np.array([], dtype=int)
    rpeaks, n_moved = _move_off_pacing_spikes(sig.signal, rpeaks, fs, pacing_spikes_s)
    m.atrial_paced_beats = n_moved
    if n_moved:
        m.notes.append(f"{n_moved} R detection(s) moved off atrial pacing spikes onto the QRS (D98)")
    page_windows = getattr(sig.provenance, "lead_windows", None)
    page_confirmed = False
    page_seen = np.array([], dtype=int)
    if page_windows:
        # The single-lead detector both drops beats (small complexes lost to the
        # page) and adds P/T waves on the strip; the column detector sees four
        # leads at every moment and replaces it whenever it finds a rhythm.
        found = _page_beats(sig, page_windows, cleaned, fs)
        if found is not None and len(found[0]) >= 3:
            page, heights = found
            page_seen = page
            # Merge, do not replace: a single-lead beat confirmed by the column
            # detector keeps its own position (the R the delineation is tuned
            # to); an unconfirmed one is a P/T oversense and goes; a column beat
            # with no single-lead partner is a missed beat and is added when its
            # envelope is unmistakably a QRS (a tall T wave of a slow rhythm
            # reaches the confirmation level but not this one).
            tol = int(PAGE_BEAT_MATCH_S * fs)
            # A beat on a column boundary or at the page's time edges is clipped
            # in the panel leads and cannot be judged by the columns: keep it.
            n_s = sig.signal.shape[1]
            edges = np.array(sorted({int(round(w[0] * fs)) for w in page_windows.values()} | {0, n_s}))
            def _unjudgeable(r):
                return (np.min(np.abs(edges - r)) <= tol or r < int(PAGE_BEAT_EDGE_START_S * fs)
                        or r >= n_s - int(PAGE_BEAT_EDGE_END_S * fs))
            confirmed = [r for r in rpeaks if page.size and np.min(np.abs(page - r)) <= tol]
            # The rhythm lead's own window may end before the page does (6x2: lead II
            # stops at 5 s and is 0 after it). A single-lead beat at that edge is the
            # step into the padding, not a QRS (a 6x2 page read HR 77 for 69, D130):
            # there it counts only when the columns confirm it.
            own = page_windows.get(sig.lead_names[lead_idx])
            own_edges = [int(round(e * fs)) for e in (own or ()) if 0 < e * fs < n_s]

            def _own_edge(r):
                return any(abs(r - e) <= tol for e in own_edges)
            # Such a beat is judged on the rhythm strip alone, which runs across
            # every boundary: its slope must reach half of the confirmed beats'.
            slope = spatial_velocity(cleaned[None, :], fs)
            w_s = int(0.03 * fs)
            s_at = lambda r: float(slope[max(0, int(r) - w_s):int(r) + w_s].max())
            s_ref = float(np.median([s_at(r) for r in confirmed])) if confirmed else 0.0
            kept = [r for r in rpeaks if (r in confirmed)
                    or (_unjudgeable(r) and not _own_edge(r) and s_at(r) >= 0.5 * s_ref)]
            added = [p for p, hgt in zip(page, heights, strict=True)
                     if hgt >= PAGE_BEAT_ADD_FRACTION and (not rpeaks.size or np.min(np.abs(rpeaks - p)) > tol)]
            # Both edits must fit the rhythm the confirmed beats define. On a
            # badly extracted photo the column envelopes peak on noise and the
            # merge added a third of the beats inside normal RR intervals (HR
            # 69 -> 95 on a page read at r 0.77) or dropped true beats the
            # columns failed to confirm (HR 100 -> 79). A missed beat has room
            # for itself; dropping a true beat opens a gap no rhythm has.
            kept, added = _fit_page_edits_to_rhythm(confirmed, kept, added, rpeaks)
            # On a badly extracted page (a strong photo) the column envelopes are
            # noise and would re-write a sound single-lead list: the columns are
            # trusted only when they confirm most of the judgeable single-lead beats.
            judged = [r for r in rpeaks if not _unjudgeable(r)]
            agreement = len([r for r in judged if r in confirmed]) / max(1, len(judged))
            merged = np.unique(np.asarray(kept + added, dtype=int))

            def _cv(beats):
                rr = np.diff(np.sort(np.asarray(beats, dtype=float)))
                return float(np.std(rr) / (np.mean(rr) + 1e-9)) if len(rr) >= 2 else float("inf")
            # When the two detectors disagree, the more regular list is the rhythm:
            # P/T oversenses on the strip and noise peaks on a bad page both make
            # the offending list more irregular than the true beats.
            columns_trusted = agreement >= PAGE_BEAT_MIN_AGREEMENT or _cv(merged) < _cv(rpeaks)
            if len(merged) >= 3 and columns_trusted:
                n_add, n_drop = len(added), len(rpeaks) - len(kept)
                rpeaks = merged
                page_confirmed = True
                if n_add or n_drop:
                    m.notes.append(f"page beats: {n_add} added, {n_drop} dropped by the column detector (D55)")

    # The column detector has already judged every page beat within its own
    # column; the single-lead oversense gate would re-judge a confirmed beat at
    # the rhythm lead's R, up to 50 ms from the envelope peak, and drop it.
    if not page_confirmed:
        rpeaks = _reject_non_qrs_detections(
            sig.signal, rpeaks, fs, windows=getattr(sig.provenance, "lead_windows", None), lead_names=sig.lead_names)
        if not getattr(sig.provenance, "lead_windows", None):
            before = {int(r) for r in rpeaks}
            rpeaks, n_rec = _recover_missed_qrs(sig.signal, rpeaks, fs, m.notes)
            if n_rec:
                m.notes.append(f"{n_rec} QRS recovered from the multi-lead envelope (D75)")
                m.r_peaks_recovered = sorted(int(r) for r in rpeaks if int(r) not in before)
            if HALVED_RATE:
                before = {int(r) for r in rpeaks}
                rpeaks, n_half = _undo_halved_rate(sig.signal, rpeaks, fs)
                if n_half:
                    m.notes.append(f"{n_half} beats put back: every second one was lost above 200/min (D434)")
                    m.r_peaks_recovered = sorted({*(m.r_peaks_recovered or []), *(int(r) for r in rpeaks if int(r) not in before)})
    if REPEAT_SEARCH and not page_windows and not sig.provenance.digitized:
        before = {int(r) for r in rpeaks}
        rpeaks, n_rep = _beats_by_repeat(sig.signal, rpeaks, fs)
        if n_rep:
            m.beats_by_repeat = True
            m.notes.append(f"{n_rep} beats found by the repeat of the whole signal: the detector had {len(before)} (D435)")
            m.r_peaks_recovered = sorted({*(m.r_peaks_recovered or []), *(int(r) for r in rpeaks if int(r) not in before)})
    if VOTE_LEADS and not page_windows and not sig.provenance.digitized and not m.beats_by_repeat:
        before = {int(r) for r in rpeaks}
        rpeaks, n_vote = _beats_by_vote(sig.signal, rpeaks, fs, nk, pacing_spikes_s)
        if n_vote:
            m.notes.append(f"{n_vote} beats most leads show were missing in the rhythm lead, which had {len(before)} (D436)")
            m.r_peaks_recovered = sorted({*(m.r_peaks_recovered or []), *(int(r) for r in rpeaks if int(r) not in before)})
            m.beats_by_repeat = len(before) < VOTE_FEW      # the rate holds, the widths do not: as D435
    if NOISY_BEATS and not page_windows and not sig.provenance.digitized and not m.beats_by_repeat and len(sig.lead_names) >= 3:
        before = {int(r) for r in rpeaks}
        settled, n_out, n_in = _beats_in_noise(sig.signal, rpeaks, fs, list(sig.lead_names), pacing_spikes_s)
        # where no lead shows a QRS for 3 s the marks themselves are the evidence of it (D437): left as they are
        if (n_out or n_in) and not unanswered_s and not _without_qrs(sig.signal, fs, sig.lead_names, blank_s)[0]:
            taken = np.setdiff1d(rpeaks, settled) / fs
            off_spikes = sum(bool(np.abs(np.asarray(pacing_spikes_s) - t).min() <= NOISE_NEAR_S) for t in taken) if pacing_spikes_s else 0
            m.atrial_paced_beats += off_spikes            # as D98: the marks stood on the spikes of an atrial pacemaker
            rpeaks = settled
            m.notes.append(f"beats by all leads: {n_out} artefacts taken out, {n_in} beats put in (D440)")
            now = {int(r) for r in rpeaks}
            m.r_peaks_recovered = sorted(({*(m.r_peaks_recovered or [])} | (now - before)) & now)
    silence_s = 0.0
    if NO_QRS and not page_windows and not sig.provenance.digitized:
        longest, last, quiet = _without_qrs(sig.signal, fs, sig.lead_names, blank_s)
        spiked = np.zeros(len(quiet), dtype=bool)
        for t0, t1 in unanswered_s or []:
            spiked[int(t0 * fs):int(np.ceil(t1 * fs))] = True
        if spiked.any():
            quiet = quiet | spiked
            longest, last = _silence(quiet, fs)
            m.unanswered_spikes_s = round(max(t1 - t0 for t0, t1 in unanswered_s), 1)
        if longest:
            m.no_qrs_s, near = round(longest, 1), int(NO_QRS_NEAR_S * fs)
            false = np.array([quiet[max(0, r - near):r + near + 1].all() for r in rpeaks], dtype=bool)
            on_spikes = np.array([spiked[r] for r in rpeaks], dtype=bool)
            if (false & ~on_spikes).sum() >= NO_QRS_FALSE and _wide_and_fast(sig.signal, rpeaks, fs):
                m.beats_by_repeat = True      # the rate and no more: the alert asks to rule a ventricular tachycardia out (D435)
                m.notes.append(f"a fast even row of {len(rpeaks)} tall waves without the steepness of a QRS (D437)")
                # the row may stop: what lies outside of it is a silence like any other
                half = int(0.75 * np.median(np.diff(np.sort(rpeaks))))
                quiet[max(0, rpeaks.min() - half):rpeaks.max() + half + 1] = False
                silence_s, last = _silence(quiet, fs)
                m.no_qrs_s, m.no_qrs_end_s = round(silence_s or longest, 1), round(last, 1) or None
            else:
                m.no_qrs_end_s, silence_s = round(last, 1) or None, m.no_qrs_s
                if false.any():
                    # Two and more: waves that are no QRS were counted, and the beats left tell no rate either (a broad paced
                    # rhythm of 70 came out as 30, a fibrillation as 143). One: a P wave in a pause.
                    # A mark on a spike without an answer (D439) says nothing against the beats that were answered.
                    n_false = int(false.sum())
                    rpeaks = rpeaks[~false] if (false & ~on_spikes).sum() < NO_QRS_FALSE else rpeaks[:0]
                    m.beats_by_repeat = m.beats_by_repeat and len(rpeaks) > 0
                    m.r_peaks_recovered = sorted({*(m.r_peaks_recovered or [])} & {int(r) for r in rpeaks})
                    m.notes.append(f"{n_false} marks have no wave of the size of a QRS, no lead shows one for {m.no_qrs_s} s: "
                                   "no beats (D437)")
    if HALVED_PAGE and page_windows:
        # D434: the same on a page: PAGE_BEAT_ADD_MIN_RR keeps out a beat halfway between two confirmed ones
        n_s = sig.signal.shape[1]
        through = [i for i, ln in enumerate(sig.lead_names) if not is_lead_off(sig.signal[i])
                   and (ln not in page_windows or page_windows[ln][1] - page_windows[ln][0] >= 0.95 * n_s / fs)]
        if through:
            rpeaks, n_half = _undo_halved_page(sig.signal[through], rpeaks, page_seen, fs)
            if n_half:
                m.notes.append(f"{n_half} beats of a fast rhythm put back from the page columns (D434)")
    # A ~2-s window may hold no QRS at all; the detector then marks P/T waves (D122: a
    # 35/min record read as 105/min). On so short a record a beat needs a QRS slope.
    if sig.duration_s < SHORT_RECORD_S and len(rpeaks):
        rpeaks = _keep_steep_beats(sig, rpeaks, fs)
    seen_beats = rpeaks                     # the consistency of the QRS is that of the complexes the page shows
    if JOIN_BEAT and page_windows:
        put, taken, m.join_doubts_s = _beats_at_joins(sig.signal, sig.lead_names, page_windows, rpeaks, fs,
                                               getattr(sig.provenance, "sample_mask", None), sig.provenance.discontinuities_s or ())
        m.join_beats_s = [round(r / fs, 2) for r in put]
        if put:
            rpeaks = np.unique(np.r_[rpeaks, put]).astype(int)
            m.r_peaks_recovered = sorted({*(m.r_peaks_recovered or []), *put})
            m.notes.append(f"{len(put)} beat(s) on the join of the page's columns put back (D455)")
        if taken:
            rpeaks = rpeaks[~np.isin(rpeaks, taken)]
            m.r_peaks_recovered = [r for r in m.r_peaks_recovered or [] if r not in set(taken)]
            seen_beats = seen_beats[~np.isin(seen_beats, taken)]
            m.notes.append(f"{len(taken)} mark(s) on the join of the page's columns are no beat (D455)")
    if page_windows:
        m.page_beat_agreement = _page_beat_agreement(sig, page_windows, cleaned, rpeaks, fs)
        if m.page_beat_agreement is False:
            m.notes.append("beats disagree with the page columns: the rhythm needs a look (D130)")
    m.r_peaks_samples = rpeaks.tolist()
    m.qrs_template_consistency = _qrs_template_consistency(sig, seen_beats, fs)
    m.qrs_partner_consistency = _qrs_partner_consistency(sig, seen_beats, fs)
    # Median-beat Q waves and right-precordial ST (ported from claude/vibrant-curie-ro1zsz
    # D36, D89, D90): pathological Q and the Brugada type-1 pattern.
    # A ~2-s device-screen preview (D120) holds two or three beats; a 10-s record has
    # fewer than three only below 18/min, so two suffice when the record is that short.
    min_beats = SHORT_RECORD_MIN_BEATS if sig.duration_s < SHORT_RECORD_S else 3
    if len(rpeaks) >= min_beats:
        names = list(sig.lead_names)
        win = getattr(sig.provenance, "lead_windows", None)   # a short lead's own beats only (D401)
        m.morphology.q_waves = global_q_waves(sig.signal, rpeaks, fs, names, windows=win)
        m.morphology.right_precordial_st = global_right_precordial_st(sig.signal, rpeaks, fs, names, windows=win)
        m.morphology.terminal_s_lateral = global_terminal_s(sig.signal, rpeaks, fs, names, windows=win)
        m.rsr_prime_lead = global_rsr_prime(sig.signal, rpeaks, fs, names, windows=win)
    m.n_beats = len(rpeaks)

    rr_s_mean = None
    # RR intervals across a jump between pages recorded at different moments are not RR
    # (D123: two photos of a recorder's screen joined into one record).
    cuts = getattr(sig.provenance, "discontinuities_s", None) or []
    spans_cut = (lambda a, b: any(a / fs < c <= b / fs for c in cuts)) if cuts else (lambda a, b: False)
    rr_ok = [(a, b) for a, b in pairwise(rpeaks) if not spans_cut(a, b)]
    if len(rpeaks) >= 2 and rr_ok:
        rr = np.array([b - a for a, b in rr_ok], dtype=float) / fs  # seconds
        rr_s_mean = float(np.mean(rr))
        m.heart_rate_bpm = round(60.0 / rr_s_mean, 1)
        m.rr_std_ms = round(float(np.std(rr) * 1000.0), 1)
        m.hrv_sdnn_ms = round(float(np.std(rr) * 1000.0), 1)
        # Regularity: coefficient of variation of RR < 10% -> regular. An isolated
        # RR of twice the median is a dropped detection, not irregularity (D52).
        rr_reg, dropped = _rr_for_regularity(rr)
        cv = float(np.std(rr_reg) / (np.mean(rr_reg) + 1e-9))
        m.rr_cv = round(cv, 3)
        m.rhythm_regular = bool(cv < 0.10)
        med = float(np.median(rr))
        m.rr_mad_cv = round(1.4826 * float(np.median(np.abs(rr - med))) / (med + 1e-9), 3)
        m.max_rr_ms = round(float(np.max(rr)) * 1000.0, 1)
        m.pause_ratio = round(float(np.max(rr) / (med + 1e-9)), 2)
        if silence_s * 1000.0 > m.max_rr_ms:              # D437: before the first beat or after the last one
            m.max_rr_ms, m.pause_ratio = silence_s * 1000.0, round(silence_s / (med + 1e-9), 2)
        if dropped:
            m.notes.append(f"{dropped} RR interval(s) of twice the median: possible missed beat(s), "
                           "excluded from the regularity statistic")
    else:
        m.notes.append("insufficient R-peaks for rhythm analysis (low confidence)")

    # --- QRS bounds from the multi-lead envelope + dwt for P/T ---
    # The spatial-velocity envelope gives QRS onsets/offsets that hold up on real
    # BBB morphology (dwt under-estimates width); dwt still supplies P and T marks.
    n_beats = len(rpeaks)
    qrs_on = np.full(n_beats, np.nan)
    qrs_off = np.full(n_beats, np.nan)
    t_off: np.ndarray | None = None
    p_on = p_off = None
    if n_beats >= min_beats:
        # D220: a ventricular-paced QRS (~190-200 ms) ends beyond the usual +-150 ms search; when the
        # pacing spikes are locked to the QRS the envelope looks further (other records: unchanged).
        paced_wide = bool(pacing_spikes_s) and pacing_spike_coupling(
            list(pacing_spikes_s), [r / fs for r in rpeaks]) >= PACED_QRS_COUPLING_MIN
        # D407: a photo shows no spikes (D114); when the doctor says the patient has a pacemaker (D406)
        # the search widens the same way, or a paced QRS falls back to the dwt bounds (30-90 ms).
        said_paced = bool(getattr(sig.provenance, "digitized", False)) and sig.context.pacemaker is True
        paced_wide = paced_wide or said_paced
        qrs_on, qrs_off = qrs_bounds_envelope(sig.signal, rpeaks, fs, hump_fraction=qrs_hump_fraction,
                                              **({"search_ms": PACED_QRS_SEARCH_MS, "max_ms": PACED_QRS_MAX_MS}
                                                 if paced_wide else {}),
                                              **({"median_ms": PACED_PHOTO_MEDIAN_MS} if said_paced else {}))
        if paced_wide:
            m.notes.append("paced QRS: envelope search widened (" + ("D407, doctor's answer; D413 spike-free envelope"
                                                                     if said_paced else "D220") + ")")
        # D236: a wide QRS (bundle branch block) often has no quiet envelope within +-150 ms of R, so the
        # beat came back empty and its dwt bounds (which cut a BBB at 60-100 ms) stood in. Those beats are
        # retried with a wider search -- for the QRS width (D238) and ST (D416): the PR / QT marks keep the bounds
        # below, since a retried onset moved them on digitised pages (scanner standard_m3: 3 silent errors).
        digitised = bool(getattr(sig.provenance, "digitized", False)) or sig.source in ("image", "telegram-photo")
        # D261: a clean read of the ECG scanner keeps the D236 retry (a complete BBB on a clean scan read
        # 72 for 203 ms without it); the CardioLens readers and the scanner's fallback / grid / coarse
        # reads keep the pre-D236 width (D256).
        if digitised and _clean_scanner_read(sig):
            digitised = False
        w_on, w_off = qrs_on.copy(), qrs_off.copy()
        lost = ~(np.isfinite(qrs_on) & np.isfinite(qrs_off))
        # D256: not on digitised pages — on noisy photo traces the wider search overshoots (ecgdig: 90 -> 154 ms).
        if not paced_wide and lost.any() and not digitised:
            on2, off2 = qrs_bounds_envelope(sig.signal, rpeaks, fs, hump_fraction=qrs_hump_fraction,
                                            search_ms=QRS_RETRY_SEARCH_MS)
            w_on, w_off = np.where(lost, on2, w_on), np.where(lost, off2, w_off)
        env_found = np.isfinite(w_on) & np.isfinite(w_off)
        # D416: ST needs the true J point, so a retried beat gives ST its found bounds; PR / QT keep theirs (D238).
        st_from_retry = lost & env_found
        p_on = p_off = None
        waves = _delineate(cleaned, rpeaks, fs)
        if waves is not None:
            p_on = _aligned(waves.get("ECG_P_Onsets", []), rpeaks, before=True)
            p_off = _aligned(waves.get("ECG_P_Offsets", []), rpeaks, before=True)
            dwt_on = _aligned(waves.get("ECG_R_Onsets", []), rpeaks, before=True)
            dwt_off = _aligned(waves.get("ECG_R_Offsets", []), rpeaks, before=False)
            t_off = _aligned(waves.get("ECG_T_Offsets", []), rpeaks, before=False)
            # Fall back to dwt bounds only where the envelope found nothing.
            qrs_on = np.where(np.isfinite(qrs_on), qrs_on, dwt_on)
            qrs_off = np.where(np.isfinite(qrs_off), qrs_off, dwt_off)
        else:
            m.notes.append("delineation failed (P/T marks unavailable, low confidence)")

        # The height of R is taken where the lead is printed: over a half-blank page it came out low, and noise passed for P (D422).
        t0, t1 = cut_windows(sig).get(sig.lead_names[lead_idx], (0.0, sig.duration_s))
        part = cleaned[max(0, round(t0 * fs)):round(t1 * fs)]
        part = part if part.size else cleaned
        base = float(np.median(part))
        r_ref = float(np.percentile(np.abs(part - base), 99)) or 1.0

        # PR from amplitude-refined P onsets: dwt onsets land late on real signals,
        # which under-estimates PR and hides first-degree AV block.
        p_on_ref = refine_p_onsets(
            cleaned, qrs_on, t_off, fs, max(P_ONSET_MIN_UV, P_ONSET_MIN_FRACTION * r_ref))
        shown = np.flatnonzero(beats_shown(sig, sig.lead_names[lead_idx], rpeaks))   # P is asked of the beats this lead shows
        pr_list = [qrs_on[i] - p_on_ref[i] for i in shown
                   if np.isfinite(p_on_ref[i]) and np.isfinite(qrs_on[i])]
        m.p_onset_ratio = round(len(pr_list) / len(shown), 2) if len(shown) else None
        if len(pr_list) >= 3:
            m.pr_std_ms = round(float(np.std(pr_list) / fs * 1000.0), 1)
        if len(pr_list) < 0.5 * len(shown):
            pr_list = ([qrs_on[i] - p_on[i] for i in shown
                        if np.isfinite(p_on[i]) and np.isfinite(qrs_on[i])]
                       if p_on is not None else [])
            if pr_list:
                m.notes.append("PR from dwt P onsets (refined P on <50% of beats)")
        # D250: a second PR estimate for the scanner's stability check (rules keep pr_ms).
        m.pr_beats = len(pr_list)
        m.pr_multilead_ms = _pr_multilead(sig, qrs_on, t_off, fs)
        # D236: the width comes from the envelope beats alone when there are any; dwt bounds only when
        # the envelope found no beat (mixing them pulled a BBB median down to the dwt width).
        qrs_list = ([w_off[i] - w_on[i] for i in range(n_beats) if env_found[i] and w_off[i] > w_on[i]]
                    if not digitised else [])   # D256: digitised pages keep the pre-D236 width
        # D239: the width rests on retried beats (their bounds are not the ones PR / QT use).
        retried = [i for i in range(n_beats) if env_found[i] and lost[i]]
        m.qrs_width_from_retry = bool(qrs_list) and not digitised and len(retried) > 0.5 * len(qrs_list)
        if not qrs_list:
            qrs_list = [qrs_off[i] - qrs_on[i] for i in range(n_beats) if np.isfinite(qrs_on[i])
                        and np.isfinite(qrs_off[i]) and qrs_off[i] > qrs_on[i]]
        # QT: tangent-method T offset per lead, measured in the lead with the longest
        # QT (guideline practice); the single-lead dwt offset is only a fallback.
        qt_tan, qt_lead, t_off_tan = qt_multilead(
            sig.signal, sig.lead_names, rpeaks, qrs_on, qrs_off, fs,
            masks={ln: _lead_mask(sig, ln, rpeaks, fs) for ln in sig.lead_names})
        if qt_tan is not None:
            qt_ms, qt_source = qt_tan, "tangent"
            t_off = t_off_tan
            paced = bool(pacing_spikes_s) and pacing_spike_coupling(list(pacing_spikes_s), [r / fs for r in rpeaks]) >= NOISE_PACED
            if QT_AVERAGED and not digitised and not page_windows and not paced:
                averaged, noise = qt_of_averaged_beat(sig.signal, qrs_on, qrs_off, float(np.median(np.diff(rpeaks))) / fs, fs)
                a_second = (float(np.median(np.diff(rpeaks))) / fs) ** (1 / 3)
                border = averaged is not None and QT_BORDER_QTC[0] <= averaged / a_second < QT_BORDER_QTC[1] <= qt_tan / a_second
                if (averaged is not None and noise is not None and noise > QT_NOISY and averaged - qt_tan <= QT_AVERAGED_LONGER_MS
                        and not border):
                    m.notes.append(f"QT {averaged:g} ms from the averaged beat, {qt_tan:g} beat by beat: noise {noise:.2f} of the T wave (D440)")
                    qt_averaged = averaged          # the windows that need a QT below keep the one beat by beat
        else:
            qt_list = ([t_off[i] - qrs_on[i] for i in range(n_beats)
                        if np.isfinite(t_off[i]) and np.isfinite(qrs_on[i])]
                       if t_off is not None else [])
            qt_ms, qt_source = _median_ms(qt_list, fs), ("dwt" if qt_list else None)
            if qt_ms is not None:
                m.notes.append("QT from dwt T offset (tangent method found no usable lead)")
        m.intervals = Intervals(
            pr_ms=_median_ms(pr_list, fs),
            qrs_ms=_median_ms(qrs_list, fs),
            qt_ms=qt_ms, qt_lead=qt_lead, qt_source=qt_source,
        )

        if p_on is not None and p_off is not None:
            # Fraction of beats with an *organized* P wave, by amplitude (low ->
            # suspect AF, §7.1). neurokit's delineation interpolates a P onset for
            # nearly every beat, so an onset-only ratio saturates at 1.0 even in AF
            # (where P waves are replaced by fibrillatory waves). Gate on the P-region
            # deflection instead: a peak-to-peak below ~15% of the R reference counts
            # as an absent/disorganized P.
            p_present = 0
            for i in shown:
                a, b = p_on[i], p_off[i]
                if np.isfinite(a) and np.isfinite(b) and 0 <= a < b < len(cleaned):
                    seg = cleaned[int(a):int(b)] - base
                    if seg.size and float(seg.max() - seg.min()) >= P_PRESENCE_FRACTION * r_ref:
                        p_present += 1
            m.p_wave_ratio = round(p_present / len(shown), 2) if len(shown) else None
            # P-wave duration/amplitude for atrial enlargement (P-mitrale/-pulmonale).
            pdur = [(p_off[i] - p_on[i]) for i in shown
                    if np.isfinite(p_on[i]) and np.isfinite(p_off[i]) and p_off[i] > p_on[i]]
            m.p_wave_duration_ms = _median_ms(pdur, fs)
            # Global P and PR on the 12-lead median beat (D111), like 12SL/Glasgow: the
            # single-lead per-beat P is noisy (D103: P 28 ms short, SD 26; PR SD 15-21).
            # (Not on a page with lead II cut short, D422: the median of a beat over leads half of which are blank under it.)
            if P_MEDIAN_BEAT and (m.p_wave_ratio or 0.0) >= 0.5 and not cut_windows(sig):
                mb = _median_beat_p(sig.signal, rpeaks, qrs_on, fs, m.intervals.qt_ms)
                if mb is not None:
                    mb_pd, mb_pr = mb
                    if not P_MB_CONSENSUS or (m.p_wave_duration_ms is not None
                                              and abs(mb_pd - m.p_wave_duration_ms) <= 40.0):
                        m.p_wave_duration_ms = mb_pd
                    if m.intervals.pr_ms is not None and (
                            not P_MB_CONSENSUS or abs(mb_pr - m.intervals.pr_ms) <= 20.0):
                        m.intervals.pr_ms = mb_pr
            m.p_wave_amplitude_uv = _p_amplitude(sig, p_on, p_off)
        # D290: the amplitude-refined P onset lands late (PR 7 ms short against LUDB, half the first-degree AV
        # blocks under 200 ms). Corrected only when the multi-lead PR (D250) agrees with the corrected value — a
        # plain offset added false first-degree blocks on PTB-XL (D288). Recordings only: a photo's PR has its own error.
        from_photo = bool(getattr(sig.provenance, "digitized", False)) or sig.source in ("image", "telegram-photo")
        pr0, multi = m.intervals.pr_ms, m.pr_multilead_ms
        if (not from_photo and pr0 is not None and multi is not None
                and abs(multi - (pr0 + PR_ONSET_OFFSET_MS)) <= PR_OFFSET_AGREE_MS):
            m.intervals.pr_ms = round(pr0 + PR_ONSET_OFFSET_MS, 1)
            m.pr_onset_offset_ms = PR_ONSET_OFFSET_MS

        # ST measured off the envelope QRS offsets (J points), PR-segment baseline.
        _measure_st(sig, rpeaks, np.where(st_from_retry, w_on, qrs_on), np.where(st_from_retry, w_off, qrs_off), m)

        # Atrial activity independent of the QRS: flutter / AV dissociation (§7.1).
        atrial_leads = {ln: sig.lead(ln).astype(np.float64)
                        for ln in ("II", "V1") if ln in sig.lead_names}
        if not atrial_leads:
            atrial_leads = {sig.lead_names[lead_idx]: cleaned}
        pr_unstable = bool((m.p_onset_ratio or 0.0) >= 0.5 and m.pr_std_ms is not None
                           and m.pr_std_ms >= PR_STD_DISSOCIATION_MS)
        rate, av, notes = atrial_activity(
            atrial_leads, rpeaks, fs,
            heart_rate_bpm=m.heart_rate_bpm, rr_cv=m.rr_cv, r_ref=r_ref,
            pr_unstable=pr_unstable, qrs_on=qrs_on, qrs_off=qrs_off,
            # The spectral flutter search reads its own leads (II, III, aVF, V1): F waves are
            # best seen inferiorly; with II and V1 alone it missed flutter one lead short
            # of the two required (PTB-XL 15676, D83).
            spectral_leads={ln: sig.lead(ln).astype(np.float64)
                            for ln in FLUTTER_SPECTRAL_LEADS if ln in sig.lead_names} or None,
        )
        # AV dissociation means no fixed PR: when a P onset was found before most
        # beats and the PR is stable, the atria are conducting (sinus rhythm with a
        # long PR / long QT left a periodic residual) — not a complete block.
        if (av is True and (m.p_onset_ratio or 0.0) >= 0.5
                and m.pr_std_ms is not None and m.pr_std_ms < PR_STD_DISSOCIATION_MS):
            av = False
            notes.append(f"atrial activity: stable PR (std {m.pr_std_ms} ms) -> conducted, not dissociated")
        # A complete block has P waves by definition: without organised P waves the
        # periodic residual is fibrillatory/noise (AF with a slow response), not
        # dissociation.
        if (av is True and _lacks_organised_p(m.p_wave_ratio, len(shown))
                and (m.p_onset_ratio or 0.0) < 0.5):
            av = False
            notes.append("atrial activity: no organised P waves -> not AV dissociation")
        if cut_windows(sig):         # D422: no lead shows the P waves long enough to tell two rhythms apart (five beats of 5 s)
            av = False
        elif ATRIAL_P_TRAIN:
            train = p_train({ln: sig.lead(ln).astype(np.float64)
                             for ln in P_TRAIN_LEADS if ln in sig.lead_names}, rpeaks, fs,
                            m.intervals.qrs_ms)
            flutter = rate is not None and FLUTTER_BAND_BPM[0] <= rate <= FLUTTER_BAND_BPM[1]
            av = p_train_dissociated(train, m.heart_rate_bpm) and not flutter
            if av:
                rate = round(train["rate_bpm"], 1)
                notes.append(f"atrial activity: P train {rate}/min, PR spread "
                             f"{round(1000 * train['pr_iqr_s'])} ms -> AV dissociation")
            if not av and not flutter and P_GRID_BLOCK:
                # D316 (owner, 19.11): the atrial grid on the residual (D313), when the P train found nothing
                from cardiolens.layer3_measure.p_grid import grid_block
                g = grid_block({ln: sig.lead(ln) for ln in ("II", "V1") if ln in sig.lead_names}, rpeaks, fs,
                               m.intervals.qrs_ms, m.heart_rate_bpm)
                if g is not None:
                    av, rate = True, round(g["rate"], 1)
                    notes.append(f"atrial activity: atrial grid {rate}/min in {g['lead']}, PR spread "
                                 f"{round(1000 * g['pr_iqr_s'])} ms -> AV dissociation (D316)")
        m.atrial_rate_bpm, m.av_dissociation = rate, av
        m.fwave_index = fwave_index(atrial_leads, rpeaks, fs, qrs_on=qrs_on, qrs_off=qrs_off)
        m.notes.extend(notes)

    # --- QTc ---
    if qt_averaged is not None:
        beats = m.intervals.qt_ms
        if rr_s_mean:
            m.intervals.qtc_beats_ms = round(qtc_bazett(beats, rr_s_mean), 1), round(qtc_fridericia(beats, rr_s_mean), 1)
        m.intervals.qt_beats_ms, m.intervals.qt_ms, m.intervals.qt_source = beats, qt_averaged, "averaged"
    if m.intervals.qt_ms is not None and rr_s_mean:
        m.intervals.qtc_bazett_ms = round(qtc_bazett(m.intervals.qt_ms, rr_s_mean), 1)
        m.intervals.qtc_fridericia_ms = round(
            qtc_fridericia(m.intervals.qt_ms, rr_s_mean), 1
        )
        m.intervals.qtc_framingham_ms = round(
            qtc_framingham(m.intervals.qt_ms, rr_s_mean), 1
        )

    # --- Frontal QRS axis ---
    m.axes = Axes(qrs_deg=_qrs_axis(sig, rpeaks, fs, qrs_on, qrs_off),
                  p_deg=_p_axis(sig, rpeaks, fs, p_on, p_off) if p_on is not None and p_off is not None else None)

    # --- Sokolow-Lyon voltage (LVH) + the other hypertrophy voltages ---
    m.sokolow_lyon_uv = _sokolow_lyon(sig, rpeaks, fs)
    m.voltages = measure_voltages(sig, rpeaks, qrs_on, fs,
                                  {ld: _lead_mask(sig, ld, rpeaks, fs) for ld in sig.lead_names},
                                  exclude={ld for ld in sig.lead_names if _lead_off(sig, ld)})

    # --- Terminal QRS forces in V1/V6 (RSR' / broad-S typing for BBB) ---
    for lead, attr in (("V1", "qrs_v1_terminal_positive"), ("V6", "qrs_v6_terminal_positive")):
        if lead in sig.lead_names and not _lead_off(sig, lead):
            mk = _lead_mask(sig, lead, rpeaks, fs)
            setattr(m, attr, terminal_qrs_sign(sig.lead(lead), rpeaks[mk], qrs_off[mk], fs, qrs_on[mk]))

    # --- Limb-lead QRS amplitude (for low-voltage detection, TZ §7.5) ---
    m.qrs_amplitude_limb_uv = _limb_qrs_amplitude(
        amplitude_sig if amplitude_sig is not None and amplitude_sig.signal.shape == sig.signal.shape else sig,
        rpeaks, fs)

    # --- Morphology (peaked/flat/inverted T) ---
    m.morphology.st = m.morphology.st  # populated by _measure_st
    _measure_t_morphology(sig, rpeaks, fs, m)
    _measure_delta(sig, rpeaks, qrs_on, qrs_off, fs, m)

    return m


def _qrs_amplitude(row: np.ndarray, rpeaks: np.ndarray, fs: float) -> float:
    """Net QRS deflection = median signed peak amplitude at R locations (µV)."""
    if len(rpeaks) == 0:
        return 0.0
    win = int(0.05 * fs)
    vals = []
    for r in rpeaks:
        a, b = max(0, r - win), min(len(row), r + win)
        seg = row[a:b]
        # Signed extreme (largest absolute deflection keeps its sign).
        vals.append(seg[np.argmax(np.abs(seg))])
    return float(np.median(vals))


_LIMB_ANGLES_DEG = {"I": 0.0, "II": 60.0, "III": 120.0, "aVR": -150.0, "aVL": -30.0, "aVF": 90.0}


def _qrs_net_deflection(sig: SignalRepresentation, lead: str, rpeaks: np.ndarray,
                        qrs_on: np.ndarray, qrs_off: np.ndarray, fs: float) -> float | None:
    """Median over beats of (max + min) of the QRS relative to the PR baseline (µV)."""
    row = sig.lead(lead)
    mk = _lead_mask(sig, lead, rpeaks, fs)
    b_lo, b_hi = int(0.05 * fs), int(0.01 * fs)
    vals = []
    for i in np.flatnonzero(mk):
        a, b = qrs_on[i], qrs_off[i]
        if not (np.isfinite(a) and np.isfinite(b)) or b <= a:
            continue
        a, b = int(a), int(b)
        base = float(np.median(row[max(0, a - b_lo):max(1, a - b_hi)]))
        seg = row[a:b] - base
        if seg.size:
            vals.append(float(seg.max() + seg.min()))
    return float(np.median(vals)) if vals else None


PR_ONSET_OFFSET_MS = 10.0  # D290: chosen on even LUDB ids
PR_OFFSET_AGREE_MS = 10.0  # D290: the multi-lead PR must agree with the corrected PR within this
P_MEDIAN_BEAT = True       # D111: accepted on the held-out check (fold 10)
P_MB_FRACTION = 0.20       # P bounds: 20 % of the P peak above the window's 10th percentile
P_MB_CONSENSUS = 1         # use the median-beat value only near the per-beat one (D111)


def _median_beat_p(signal: np.ndarray, rpeaks: np.ndarray, qrs_on: np.ndarray, fs: float,
                   qt_ms: float | None) -> tuple[float, float] | None:
    """(P duration, PR) in ms from the 12-lead median beat (D111).

    Beats not premature (RR >= 0.8 x median) are aligned to the strip median beat by
    +-10 ms cross-correlation (r >= 0.9 kept); on their median, the P is searched from the
    previous T end (QRS onset + QT - RR) to 10 ms before the QRS onset: spatial magnitude
    above the straight line joining the window ends, bounded where it falls to
    P_MB_FRACTION of its peak above the window's 10th percentile. The QRS onset is the
    envelope onset (median offset to R), validated against 12SL (D103).
    """
    rp = np.asarray(rpeaks, dtype=int)
    if len(rp) < 4 or not np.isfinite(qrs_on).any():
        return None
    rr = np.diff(rp)
    med = float(np.median(rr))
    pre, post = int(min(0.5, 0.8 * med / fs) * fs), int(min(0.3, 0.6 * med / fs) * fs)
    sh = int(0.01 * fs)
    idx = [k for k in range(1, len(rp)) if rr[k - 1] >= 0.8 * med
           and rp[k] - pre - sh >= 0 and rp[k] + post + sh < signal.shape[1]]
    if len(idx) < 3:
        return None
    x = np.asarray(signal, dtype=np.float64)
    m0 = np.median(np.stack([x[:, rp[k] - pre:rp[k] + post] for k in idx]), axis=0)
    aligned = []
    for k in idx:
        best, bs = -2.0, 0
        for d in range(-sh, sh + 1):
            c = np.corrcoef(x[:, rp[k] - pre + d:rp[k] + post + d].ravel(), m0.ravel())[0, 1]
            if c > best:
                best, bs = c, d
        if best >= 0.9:
            aligned.append(x[:, rp[k] - pre + bs:rp[k] + post + bs])
    mb = np.median(np.stack(aligned), axis=0) if len(aligned) >= 3 else m0
    q = int(round(pre + float(np.nanmedian(qrs_on - rp))))
    t_end = (qt_ms / 1000.0 * fs) if qt_ms else 0.40 * fs
    lo = max(1, int(q + t_end - med + 0.02 * fs), int(q - 0.35 * fs))
    hi = q - int(0.01 * fs)
    if hi - lo < int(0.06 * fs):
        return None
    seg = mb[:, lo:hi]
    line = np.linspace(seg[:, :3].mean(axis=1), seg[:, -3:].mean(axis=1), seg.shape[1]).T
    mag = np.convolve(np.sqrt(((seg - line) ** 2).sum(axis=0)), np.ones(5) / 5, mode="same")
    pk = int(np.argmax(mag))
    base = float(np.percentile(mag, 10))
    thr = base + P_MB_FRACTION * (float(mag[pk]) - base)
    a = pk
    while a > 0 and mag[a] > thr:
        a -= 1
    b = pk
    while b < len(mag) - 1 and mag[b] > thr:
        b += 1
    if b - a < int(0.03 * fs):
        return None
    return (b - a) / fs * 1000.0, (q - (lo + a)) / fs * 1000.0


def _p_axis(sig: SignalRepresentation, rpeaks: np.ndarray, fs: float,
            p_on: np.ndarray, p_off: np.ndarray) -> float | None:
    """Frontal P axis (degrees), D99.

    Per limb lead, the median over beats of the P-wave area above the straight line
    joining its onset and offset (a slope across the P — T wave tail, wander — is not
    taken for P), combined on the hexaxial frame like the QRS axis. Sinus P points
    down and to the left (0-75 deg); a low atrial or retrograde focus points up.
    """
    names = set(sig.lead_names)
    x = y = 0.0
    n = 0
    for lead, deg in _LIMB_ANGLES_DEG.items():
        if lead not in names or _lead_off(sig, lead):
            continue
        row = sig.lead(lead).astype(np.float64)
        vals = []
        for i in range(len(rpeaks)):
            a, b = p_on[i], p_off[i]
            if not (np.isfinite(a) and np.isfinite(b)) or b - a < int(0.02 * fs) or a < 0 or b >= row.size:
                continue
            seg = row[int(a):int(b) + 1]
            vals.append(float(np.mean(seg - np.linspace(seg[0], seg[-1], seg.size))))
        if len(vals) < 3:
            continue
        net = float(np.median(vals))
        x += net * np.cos(np.radians(deg))
        y += net * np.sin(np.radians(deg))
        n += 1
    if n < 2 or (abs(x) < 1e-6 and abs(y) < 1e-6):
        return None
    return round(float(np.degrees(np.arctan2(y, x))), 1)


def _qrs_axis(sig: SignalRepresentation, rpeaks: np.ndarray, fs: float,
              qrs_on: np.ndarray | None = None, qrs_off: np.ndarray | None = None) -> float | None:
    """Frontal QRS axis (degrees).

    Net QRS deflection (R + S, i.e. max + min inside the QRS relative to the PR
    baseline) of all six limb leads, combined as a least-squares vector on the
    hexaxial frame — the conventional definition. Against the GE 12SL and
    Glasgow axes on PTB-XL (1691 records) this reads within 15° on 94 % of
    records (MAE 4.7°, the two commercial algorithms differ by 4.7° between
    themselves); the earlier largest-peak-in-I/aVF estimate managed 72 %
    (MAE 13°) (D49). Falls back to I/aVF peaks when no QRS bounds exist.
    """
    names = set(sig.lead_names)
    if len(rpeaks) == 0:
        return None
    if qrs_on is not None and qrs_off is not None and np.isfinite(qrs_on).any():
        x = y = 0.0
        n = 0
        for lead, deg in _LIMB_ANGLES_DEG.items():
            if lead not in names or _lead_off(sig, lead):
                continue
            net = _qrs_net_deflection(sig, lead, rpeaks, qrs_on, qrs_off, fs)
            if net is None:
                continue
            x += net * np.cos(np.radians(deg))
            y += net * np.sin(np.radians(deg))
            n += 1
        if n >= 2 and (abs(x) > 1e-6 or abs(y) > 1e-6):
            return round(float(np.degrees(np.arctan2(y, x))), 1)
    if not {"I", "aVF"}.issubset(names) or _lead_off(sig, "I") or _lead_off(sig, "aVF"):
        return None
    rp_i, rp_f = rpeaks[_lead_mask(sig, "I", rpeaks, fs)], rpeaks[_lead_mask(sig, "aVF", rpeaks, fs)]
    if len(rp_i) == 0 or len(rp_f) == 0:
        return None
    i_amp = _qrs_amplitude(sig.lead("I"), rp_i, fs)
    f_amp = _qrs_amplitude(sig.lead("aVF"), rp_f, fs)
    return round(float(np.degrees(np.arctan2(f_amp, i_amp))), 1)


def _sokolow_lyon(sig: SignalRepresentation, rpeaks: np.ndarray, fs: float) -> float | None:
    names = set(sig.lead_names)
    if not {"V1", "V5", "V6"}.issubset(names) or len(rpeaks) == 0:
        return None
    if any(_lead_off(sig, ld) for ld in ("V1", "V5", "V6")):
        return None
    win = int(0.05 * fs)

    def deep_s(lead: str) -> float:
        row = sig.lead(lead)
        vals = []
        for r in rpeaks[_lead_mask(sig, lead, rpeaks, fs)]:
            a, b = max(0, r - win), min(len(row), r + win)
            vals.append(abs(min(row[a:b])))
        if not vals:
            raise ValueError(f"no beats inside the {lead} window")   # median([]) is NaN (D165)
        return float(np.median(vals))

    def tall_r(lead: str) -> float:
        row = sig.lead(lead)
        vals = []
        for r in rpeaks[_lead_mask(sig, lead, rpeaks, fs)]:
            a, b = max(0, r - win), min(len(row), r + win)
            vals.append(max(row[a:b]))
        if not vals:
            raise ValueError(f"no beats inside the {lead} window")
        return float(np.median(vals))

    try:
        value = round(deep_s("V1") + max(tall_r("V5"), tall_r("V6")), 1)
    except ValueError:  # a lead with no beats inside its window
        return None
    return value if np.isfinite(value) else None


def _p_amplitude(sig: SignalRepresentation, p_on: np.ndarray, p_off: np.ndarray) -> float | None:
    """Median P-wave amplitude in lead II (µV) — P-pulmonale if tall."""
    if "II" not in sig.lead_names:
        return None
    row = sig.lead("II")
    baseline = float(np.median(row))
    amps = []
    n = min(len(p_on), len(p_off))
    for i in range(n):
        a, b = p_on[i], p_off[i]
        if np.isfinite(a) and np.isfinite(b) and 0 <= a < b < len(row):
            seg = row[int(a):int(b)] - baseline
            if seg.size:
                amps.append(float(np.max(seg)))
    return round(float(np.median(amps)), 1) if amps else None


def _limb_qrs_amplitude(sig: SignalRepresentation, rpeaks: np.ndarray, fs: float) -> float | None:
    """Median QRS peak-to-peak across the limb leads I/II/III (µV, TZ §7.5).

    Per lead the median over its beats, then the median across leads. A pooled
    median over all (lead, beat) pairs is dominated by whichever lead has the
    most beats — on a 3x4 page the rhythm strip carries ten beats and I/III two
    each, so the "limb" amplitude became the lead-II amplitude (D52).
    """
    limb = [ln for ln in ("I", "II", "III") if ln in sig.lead_names and not _lead_off(sig, ln)]
    if not limb or len(rpeaks) == 0:
        return None
    win = int(0.05 * fs)
    per_lead = []
    for lead in limb:
        row = sig.lead(lead)
        amps = []
        for r in rpeaks[_lead_mask(sig, lead, rpeaks, fs)]:
            a, b = max(0, r - win), min(len(row), r + win)
            seg = row[a:b]
            amps.append(float(np.max(seg) - np.min(seg)))
        if amps:
            per_lead.append(float(np.median(amps)))
    return round(float(np.median(per_lead)), 1) if per_lead else None


def _error_of_median(values: list) -> float | None:
    """The standard error of the median of the beats, from their scatter."""
    if len(values) < 3:
        return None
    v = np.asarray(values, dtype=float)
    return round(1.2533 * 1.4826 * float(np.median(np.abs(v - np.median(v)))) / np.sqrt(len(v)), 1)


def _measure_st(
    sig: SignalRepresentation,
    rpeaks: np.ndarray,
    qrs_on: np.ndarray,
    qrs_off: np.ndarray,
    m: Measurements,
) -> None:
    """ST deviation at J, J+60, J+80 ms per lead (TZ §6).

    J = envelope QRS offset. Baseline = median of the PR segment
    ([onset-50, onset-10] ms) per beat — a single sample is too noisy on real
    recordings and produced spurious ST calls. Also records the net QRS
    deflection per lead so Layer 4 can judge concordance (secondary ST-T changes).
    """
    fs = sig.sampling_rate_hz
    pairs = [(int(a), int(b)) for a, b in zip(qrs_on, qrs_off)
             if np.isfinite(a) and np.isfinite(b) and b > a]
    if not pairs:
        return
    s60, s80 = int(0.06 * fs), int(0.08 * fs)
    b_lo, b_hi = int(ST_BASELINE_MS[0] / 1000.0 * fs), int(ST_BASELINE_MS[1] / 1000.0 * fs)
    j_win = int(J_REFINE_MS / 1000.0 * fs)
    st_list: list[STMeasurement] = []
    all_pairs = [(int(a), int(b), i) for i, (a, b) in enumerate(zip(qrs_on, qrs_off))
                 if np.isfinite(a) and np.isfinite(b) and b > a]
    for li, lead in enumerate(sig.lead_names):
        row = sig.signal[li]
        if _lead_off(sig, lead):
            continue  # no ST measurement for a lead that was not recorded (D45)
        # Per-lead J refinement: the multi-lead envelope offset can land on the
        # upstroke of a deep S wave in V1-V3 (anterior MI), reading the J point on
        # the S wave; move J forward (<= J_REFINE_MS) to where this lead's slope has
        # flattened to J_REFINE_SLOPE_FRACTION of its own QRS slope.
        slope = np.abs(np.convolve(np.diff(row, prepend=row[0]), np.ones(max(1, int(0.005 * fs))) / max(1, int(0.005 * fs)), mode="same"))
        mk = _lead_mask(sig, lead, rpeaks, fs)
        lead_pairs = [(on, j) for on, j, i in all_pairs if mk[i]] or pairs
        j_vals, j60_vals, j80_vals, s_vals, r_vals = [], [], [], [], []
        for on, j in lead_pairs:
            lo, hi = max(0, on - b_lo), max(1, on - b_hi)
            baseline = float(np.median(row[lo:hi])) if hi > lo else float(row[max(0, on - 1)])
            if j > on:
                q = row[on:min(len(row), j + 1)]
                s_vals.append(baseline - float(np.min(q)))
                r_vals.append(float(np.max(q)) - baseline)
            if j_win > 0 and j + j_win < len(row) and j > on:
                qrs_slope = float(np.max(slope[on:j + 1]))
                flat = np.flatnonzero(slope[j:j + j_win] <= J_REFINE_SLOPE_FRACTION * qrs_slope)
                j = j + int(flat[0]) if flat.size else j + j_win
            if j < len(row):
                j_vals.append(row[j] - baseline)
            if j + s60 < len(row):
                j60_vals.append(row[j + s60] - baseline)
            if j + s80 < len(row):
                j80_vals.append(row[j + s80] - baseline)
        st_list.append(
            STMeasurement(
                lead=lead,
                j_point_uv=round(float(np.median(j_vals)), 1) if j_vals else None,
                j60_uv=round(float(np.median(j60_vals)), 1) if j60_vals else None,
                j80_uv=round(float(np.median(j80_vals)), 1) if j80_vals else None,
                qrs_net_uv=round(_qrs_amplitude(row, rpeaks[mk] if mk.any() else rpeaks, fs), 1),
                s_depth_uv=round(float(np.median(s_vals)), 1) if s_vals else None,
                r_height_uv=round(float(np.median(r_vals)), 1) if r_vals else None,
                j_error_uv=_error_of_median(j_vals),
            )
        )
    m.morphology.st = st_list


DELTA_SLOPE_FRACTION = 0.5


def _measure_delta(sig: SignalRepresentation, rpeaks: np.ndarray, qrs_on: np.ndarray,
                   qrs_off: np.ndarray, fs: float, m: Measurements) -> None:
    """Delta-wave descriptor (D51): per lead, ms from the QRS onset until the
    smoothed |slope| first reaches DELTA_SLOPE_FRACTION of the beat's maximal QRS
    slope, median over beats; ``delta_ms`` = median over leads. On PTB-XL the
    median over leads is 54 ms (p10-p90 26-88) on WPW records and 24 ms (18-35)
    otherwise. Needs QRS bounds; leads without signal are skipped."""
    if len(rpeaks) < 3 or qrs_on is None or not np.isfinite(qrs_on).any():
        return
    k = max(1, int(0.004 * fs))
    out: dict[str, float] = {}
    for li, lead in enumerate(sig.lead_names):
        if _lead_off(sig, lead):
            continue
        row = sig.signal[li]
        slope = np.abs(np.convolve(np.diff(row, prepend=row[0]), np.ones(k) / k, mode="same"))
        mk = _lead_mask(sig, lead, rpeaks, fs)
        vals = []
        for i in np.flatnonzero(mk):
            a, b = qrs_on[i], qrs_off[i]
            if not (np.isfinite(a) and np.isfinite(b)) or b <= a + 5:
                continue
            a, b = int(a), int(b)
            s = slope[a:b]
            mx = float(s.max())
            if mx <= 0:
                continue
            idx = np.flatnonzero(s >= DELTA_SLOPE_FRACTION * mx)
            vals.append((int(idx[0]) if idx.size else b - a) / fs * 1000.0)
        if vals:
            out[lead] = round(float(np.median(vals)), 1)
    m.morphology.delta_ms_by_lead = out
    m.morphology.delta_ms = round(float(np.median(list(out.values()))), 1) if out else None


def _measure_t_morphology(
    sig: SignalRepresentation, rpeaks: np.ndarray, fs: float, m: Measurements
) -> None:
    """Measure the T wave per lead on the median beat (amplitude, QRS ratio,
    half-width, asymmetry) and classify flat / inverted T (TZ §6).

    The T window starts after the QRS (half the QRS width plus 40 ms past the R,
    at least 100 ms) and ends 200 ms before the next beat: the fixed 100-450 ms
    window reached the next QRS at fast rates and the S wave under a wide QRS,
    and 68 of 141 "peaked T" calls on the 664 set were QRS remnants 8-20 ms wide
    (D61). A deflection narrower than T_MIN_HALF_WIDTH_S is not a T wave and is
    neither inverted nor peaked. Peaked T itself is decided by the rules from the
    norm table (``t_wave``), on the descriptors stored in ``morphology.t_waves``."""
    if len(rpeaks) < 2:
        return
    rr = int(np.median(np.diff(rpeaks))) if len(rpeaks) >= 2 else int(0.8 * fs)
    qrs_ms = m.intervals.qrs_ms or 90.0
    t_start = max(int(0.10 * fs), int((qrs_ms / 2000.0 + 0.04) * fs))
    t_end = min(int(0.45 * fs), rr - int(T_NEXT_BEAT_GUARD_S * fs))
    if t_end - t_start < int(0.08 * fs):
        t_end = min(int(0.45 * fs), rr - 1)          # very fast rhythm: keep what room there is
    min_hw = int(T_MIN_HALF_WIDTH_S * fs)
    for li, lead in enumerate(sig.lead_names):
        row = sig.signal[li]
        if _lead_off(sig, lead):
            continue  # an unrecorded lead is not a flat T wave (D45)
        rp = rpeaks[_lead_mask(sig, lead, rpeaks, fs)]
        if len(rp) == 0:
            continue
        qrs_amp = abs(_qrs_amplitude(row, rp, fs)) + 1e-6
        base = float(np.median(row))
        segs = [row[r + t_start:r + t_end] - base for r in rp if r + t_end < len(row) and t_end > t_start]
        if not segs:
            continue
        length = min(len(s) for s in segs)
        med = np.median(np.stack([s[:length] for s in segs]), axis=0)
        peak = int(np.argmax(np.abs(med)))
        t_amp = float(med[peak])
        ratio = t_amp / qrs_amp
        # Half-amplitude width and up/down-slope asymmetry of the median beat's T.
        above = np.abs(med) >= 0.5 * abs(t_amp)
        lo = peak
        while lo > 0 and above[lo - 1]:
            lo -= 1
        hi = peak
        while hi < length - 1 and above[hi + 1]:
            hi += 1
        half_width = hi - lo + 1
        asym = (peak - lo + 0.5) / (hi - peak + 0.5)
        is_t = half_width >= min_hw
        m.morphology.t_waves.append(TWave(
            lead=lead, amplitude_uv=round(t_amp, 1), qrs_ratio=round(ratio, 3),
            half_width_ms=round(half_width / fs * 1000.0, 1) if is_t else None,
            asymmetry=round(asym, 2) if is_t else None))
        if is_t and t_amp < 0 and abs(t_amp) > 100.0:
            m.morphology.inverted_t_leads.append(lead)
        elif abs(t_amp) < 100.0 and abs(ratio) < 0.15:
            # "Flat" needs to be small in absolute AND relative terms: a 100 uV
            # absolute cut alone flagged 70 % of children (small limb-lead
            # voltages) (D44).
            m.morphology.flat_t_leads.append(lead)


def _qrs_partner_consistency(sig: SignalRepresentation, rpeaks: np.ndarray, fs: float) -> float | None:
    """Median over beats of each beat's best correlation to another beat (D89).

    The single-template consistency drops when a strip has two or more stable QRS
    shapes (PVCs, bigeminy, intermittent pacing): the median template blends them
    (PTB-XL 17939, RBBB with PVCs: 0.37). Every beat there still has a near-identical
    twin (0.997); noise does not repeat itself. Same lead and window as the template
    measure. ``None`` with fewer than three beats.
    """
    if len(rpeaks) < 3:
        return None
    row = sig.signal[_pick_rhythm_lead(sig)].astype(np.float64)
    w = int(0.09 * fs)
    beats = [row[int(r) - w:int(r) + w] for r in rpeaks
             if int(r) - w >= 0 and int(r) + w < len(row)]
    if len(beats) < 3:
        return None
    m = np.vstack(beats)
    if np.any(np.std(m, axis=1) < 1e-9):
        return 0.0
    c = np.corrcoef(m)
    np.fill_diagonal(c, -1.0)
    return round(float(np.median(c.max(axis=1))), 3)


def _qrs_template_consistency(
    sig: SignalRepresentation, rpeaks: np.ndarray, fs: float,
) -> float | None:
    """Median correlation of each QRS complex to the median beat, in [0,1] (§5).

    Real ECG has a self-consistent QRS shape from beat to beat — even in atrial
    fibrillation, where timing is irregular but morphology is stable — so this
    stays high (~0.98). Band-limited noise and artifact have no repeatable beat,
    so spurious "R-peaks" correlate poorly (~0.6-0.75). It is the organization
    signal a plain SNR/HF quality index misses once the band-pass has smoothed
    broadband noise into the ECG band. ``None`` if too few beats to judge.
    """
    if len(rpeaks) < 3:
        return None
    row = sig.signal[_pick_rhythm_lead(sig)].astype(np.float64)   # II, or the first lead with a signal (D120)
    # +-90 ms captures the full QRS even for wide (BBB/paced) complexes, and the
    # wider window also drives noise correlation down (a random signal decorrelates
    # over a longer span) — sharpening the separation from real ECG.
    w = int(0.09 * fs)
    beats = [row[int(r) - w:int(r) + w] for r in rpeaks
             if int(r) - w >= 0 and int(r) + w < len(row)]
    if len(beats) < 3:
        return None
    m = np.vstack(beats)
    templ = np.median(m, axis=0)
    if np.std(templ) < 1e-9:
        return 0.0
    cors = [float(np.corrcoef(b, templ)[0, 1]) if np.std(b) > 1e-9 else 0.0 for b in m]
    return round(float(np.median(cors)), 3)
