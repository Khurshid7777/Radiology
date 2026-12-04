"""Bench metrics (TZ §11): signal agreement per trace, clinical intervals, calibration.

Signal metrics compare each true trace with the digitiser's trace of the same lead
after a time-origin search (``max_lag_s``): Pearson r, RMSE (mV) and SNR (dB) on
median-centred signals (a digitiser cannot know the paper's absolute baseline), and
the R-amplitude error (tallest positive deflection). Missing samples are excluded
and reported as lower coverage, never filled.

Clinical metrics follow SD-010: the *same* CardioLens delineator (Layers 2-3) runs on
(a) the truth as a perfect digitiser would deliver it (same layout windows) and
(b) the digitiser's output; the difference is the error the digitisation adds.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import find_peaks

from ecgscan.bench.cases import Case
from ecgscan.contract import Calibration, Layout, QualitySummary, ScanResult, Source, Trace

INTERVALS = ("rr_ms", "qrs_ms", "qt_ms", "pr_ms")


@dataclass
class TraceMetrics:
    lead: str
    kind: str
    r: float | None
    rmse_mv: float | None
    snr_db: float | None
    r_amp_err_mv: float | None
    lag_s: float | None
    coverage: float
    r_wide: float | None = None       # R8/SD-112: r after a wider time-origin search (``wide_lag_s``), if configured
    lag_wide_s: float | None = None
    snr100_db: float | None = None    # SD-195: SNR as in the open digitisation papers (shift <= 100 ms, mean-centred, no cap)
    st_err_uv: float | None = None    # SD-195: error of (ST level - isoline) in microvolts, median over beats (+ = ST shown too high)
    st_beats: int = 0
    fwave: dict | None = None         # SD-199: fidelity of the 4-9 Hz band (r_f, slope, rms truth / out in microvolts)


@dataclass
class CaseMetrics:
    case_id: str
    slice: str
    digitizer: str
    status: str                  # ok | needs_confirmation | rejected | error
    error: str | None = None
    reject_reasons: list[str] = field(default_factory=list)
    elapsed_s: float | None = None
    traces: list[TraceMetrics] = field(default_factory=list)
    r_median: float | None = None
    r_wide_median: float | None = None
    rmse_median: float | None = None
    snr_median: float | None = None
    snr100_median: float | None = None
    st_err_median_uv: float | None = None      # median over leads of the signed ST error (SD-195)
    st_abs_median_uv: float | None = None      # median over leads of |ST error|
    fwave_r_median: float | None = None          # SD-199: fidelity of the 4-9 Hz band over the traces (median)
    fwave_slope_median: float | None = None
    fwave_rms_truth_uv: float | None = None
    fwave_rms_out_uv: float | None = None
    st_reliable: bool | None = None            # SD-196: the scanner's own verdict on the ST level (from its output only)
    st_scatter_uv: float | None = None
    coverage_med: float | None = None
    st_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    artifacts: dict = field(default_factory=dict)        # SD-198: wander / noise / mains / step measured on the output
    artifact_codes: list[str] = field(default_factory=list)
    artifacts_truth: dict = field(default_factory=dict)  # the same four measures on the true signal (SD-198 control on real records)
    r_amp_err_median: float | None = None
    leads_missing: int = 0
    interval_err_ms: dict = field(default_factory=dict)   # name -> |Δ| ms or None
    unmeasured: list[str] = field(default_factory=list)   # measured on the truth, not on the output
    speed_ok: bool | None = None
    gain_ok: bool | None = None
    gain_rel_err: float | None = None
    px_per_mm_rel_err: float | None = None
    bad: bool | None = None      # any RR/QRS/QT error above the bad-interval threshold (or unmeasured)
    pr_ms: float | None = None           # R7 (SD-110): the PR measured on the output (single-lead onset) ...
    pr_multi_ms: float | None = None     # ... and by the multi-lead onset (CardioLens D250): the stability pair
    pr_std_ms: float | None = None       # beat-to-beat spread of that PR
    p_onset_ratio: float | None = None   # share of beats with a refined P onset
    pr_beats: int | None = None          # beats behind the PR
    pr_dwt: bool | None = None           # the PR fell back to the wavelet P onsets (refined P on < 50 % of beats)


def _centre(x: np.ndarray) -> np.ndarray:
    return x - np.nanmedian(x)


def snr_shifted(truth: np.ndarray, t_start: float, out: np.ndarray, o_start: float, fs: float, *, max_shift_s: float,
                min_overlap: float) -> float | None:
    """SD-195: SNR as the open digitisation papers report it (SD-193): the output may be shifted by up to ``max_shift_s`` against
    the nominal time (the shift giving the best SNR is taken), both signals are centred by their mean over the compared samples,
    SNR = 10 log10(sum y^2 / sum (y - yhat)^2), no cap. Samples the digitiser did not resolve (NaN) are left out."""
    g0, o0 = int(round(t_start * fs)), int(round(o_start * fs))
    n_g, n_o = len(truth), len(out)
    m = int(round(max_shift_s * fs))
    best = None
    for lag in range(-m, m + 1):
        a, b = max(g0, o0 + lag), min(g0 + n_g, o0 + lag + n_o)
        if b - a < min_overlap * n_g:
            continue
        g = truth[a - g0:b - g0]
        d = out[a - o0 - lag:b - o0 - lag]
        ok = np.isfinite(d)
        if ok.sum() < min_overlap * n_g:
            continue
        gc, dc = g[ok] - g[ok].mean(), d[ok] - d[ok].mean()
        p_sig, p_err = float(np.sum(gc ** 2)), float(np.sum((gc - dc) ** 2))
        if p_sig <= 0:
            continue
        snr = 10 * np.log10(p_sig / max(p_err, 1e-12))
        if best is None or snr > best:
            best = snr
    return None if best is None else float(best)


def st_error_uv(g: np.ndarray, d: np.ndarray, fs: float, *, st_ms=(80.0, 120.0), base_ms=(-70.0, -45.0),
                min_beats: int = 3) -> tuple[float | None, int]:
    """SD-195/B1: how much the digitisation moves the ST level against the isoline of the same beat (microvolts, + = shown too
    high). ``g``: the true trace, ``d``: the output on the same samples (NaN where unresolved), both in mV. R peaks come from the truth;
    per beat: median(d - g) in the ST window (R + ``st_ms``) minus the same in the isoline window (R + ``base_ms``); the median over
    beats. Independent of any wave delineation: windows only decide where the error is looked at."""
    x = np.abs(g - np.nanmedian(g))
    if not np.isfinite(x).any() or float(np.nanmax(x)) <= 0:
        return None, 0
    pk, _ = find_peaks(np.nan_to_num(x), height=0.5 * float(np.nanmax(x)), distance=max(1, int(0.3 * fs)))
    e = d - g
    a0, a1 = (int(round(v * fs / 1000.0)) for v in st_ms)
    b0, b1 = (int(round(v * fs / 1000.0)) for v in base_ms)
    vals = []
    for p in pk:
        if p + b0 < 0 or p + a1 >= len(g):
            continue
        st, bs = e[p + a0:p + a1], e[p + b0:p + b1]
        if np.isfinite(st).sum() < 0.5 * len(st) or np.isfinite(bs).sum() < 0.5 * len(bs):
            continue
        vals.append((float(np.nanmedian(st)) - float(np.nanmedian(bs))) * 1000.0)
    return (float(np.median(vals)), len(vals)) if len(vals) >= min_beats else (None, len(vals))


def compare_trace(truth: np.ndarray, t_start: float, out: np.ndarray, o_start: float, fs: float, *,
                  max_lag_s: float, min_overlap: float, snr_cap_db: float, snr100_shift_s: float | None = None,
                  st_cfg: dict | None = None, fwave: bool = False) -> dict | None:
    """Align ``out`` to ``truth`` in time and compare; None if they never overlap enough."""
    g0, o0 = int(round(t_start * fs)), int(round(o_start * fs))
    n_g, n_o = len(truth), len(out)
    max_lag = int(round(max_lag_s * fs))
    best = None
    for lag in range(-max_lag, max_lag + 1):
        a, b = max(g0, o0 + lag), min(g0 + n_g, o0 + lag + n_o)
        if b - a < min_overlap * n_g:
            continue
        g = truth[a - g0:b - g0]
        d = out[a - o0 - lag:b - o0 - lag]
        ok = np.isfinite(d)
        if ok.sum() < min_overlap * n_g or g[ok].std() == 0 or d[ok].std() == 0:
            continue
        r = float(np.corrcoef(g[ok], d[ok])[0, 1])
        if best is None or r > best[0]:
            best = (r, lag, g, d, ok)
    if best is None:
        return None
    r, lag, g, d, ok = best
    gc, dc = _centre(g[ok]), _centre(d[ok])
    err = gc - dc
    p_sig, p_err = float(np.sum(gc ** 2)), float(np.sum(err ** 2))
    snr = snr_cap_db if p_err == 0 else min(snr_cap_db, 10 * np.log10(max(p_sig, 1e-12) / p_err))
    res = {"r": round(r, 4), "rmse_mv": round(float(np.sqrt(np.mean(err ** 2))), 4), "snr_db": round(float(snr), 2),
           "r_amp_err_mv": round(abs(float(gc.max()) - float(dc.max())), 4), "lag_s": round(lag / fs, 4),
           "coverage": round(float(ok.sum()) / n_g, 4)}
    if snr100_shift_s:
        v = snr_shifted(truth, t_start, out, o_start, fs, max_shift_s=snr100_shift_s, min_overlap=min_overlap)
        res["snr100_db"] = None if v is None else round(v, 2)
    if st_cfg:
        st, n = st_error_uv(g, d, fs, st_ms=tuple(st_cfg.get("st_window_ms", (80.0, 120.0))),
                            base_ms=tuple(st_cfg.get("st_base_ms", (-70.0, -45.0))))
        res["st_err_uv"], res["st_beats"] = (None if st is None else round(st, 1)), n
    if fwave:
        from ecgscan.validate.fwaves import fwave_fidelity

        res["fwave"] = fwave_fidelity(g, d, fs)
    return res


def truth_scan_result(case: Case) -> ScanResult:
    """The truth as a perfect digitiser would return it (same windows, exact samples)."""
    t = case.truth
    leads, rhythm = {}, []
    for tr in t.traces:
        trace = Trace.from_array(tr.samples_mv, start_s=tr.start_s, fs=t.fs, lead=tr.lead, quality=1.0)
        if tr.kind == "rhythm":
            rhythm.append(trace)
        else:
            leads[tr.lead] = trace
    return ScanResult(
        scan_id=str(uuid.uuid4()), status="ok", source=Source(original_sha256="0" * 64, pipeline_version="truth"),
        calibration=Calibration(paper_speed_mm_s=int(t.speed_mm_s), gain_mm_mv=int(t.gain_mm_mv),
                                speed_source="user", gain_source="user", confidence=1.0),
        layout=Layout(name=t.layout, confidence=1.0), sampling_rate_hz=t.fs, leads=leads, rhythm=rhythm,
        quality=QualitySummary(overall=1.0))


def clinical_measurements(result: ScanResult) -> dict[str, float | None]:
    """Heart rate and intervals by the CardioLens delineator (Layers 2-3)."""
    from cardiolens.config import load_app_config
    from cardiolens.layer2_preprocess import preprocess
    from cardiolens.layer3_measure import measure
    from ecgscan.contract.cardiolens_adapter import to_signal_representation

    cfg = load_app_config()
    pp = cfg.preprocessing
    sig = preprocess(to_signal_representation(result), mains_frequency_hz=cfg.mains_frequency_hz,
                     bandpass_low_hz=pp.bandpass_low_hz, bandpass_high_hz=pp.bandpass_high_hz,
                     target_sampling_rate_hz=pp.target_sampling_rate_hz)
    m = measure(sig)
    hr = m.heart_rate_bpm
    return {"heart_rate_bpm": hr, "rr_ms": 60000.0 / hr if hr else None, "qrs_ms": m.intervals.qrs_ms,
            "qt_ms": m.intervals.qt_ms, "pr_ms": m.intervals.pr_ms, "pr_multi_ms": m.pr_multilead_ms,
            "pr_std_ms": m.pr_std_ms, "p_onset_ratio": m.p_onset_ratio, "pr_beats": m.pr_beats,
            "pr_dwt": any(n.startswith("PR from dwt") for n in m.notes)}


def _pick_output(result: ScanResult, lead: str, kind: str) -> Trace | None:
    same = result.leads.get(lead) if kind == "panel" else next((t for t in result.rhythm if t.lead == lead), None)
    if same is not None:
        return same
    other = next((t for t in result.rhythm if t.lead == lead), None) if kind == "panel" else result.leads.get(lead)
    return other


def _med(vals: list) -> float | None:
    vals = [v for v in vals if v is not None]
    return round(float(np.median(vals)), 4) if vals else None


def score_case(case: Case, digitizer: str, run, reference: dict, cfg: dict) -> CaseMetrics:
    """All metrics of one digitiser on one case; ``reference`` = clinical measurements of the truth."""
    mcfg, acc = cfg["metrics"], cfg["acceptance"]
    cm = CaseMetrics(case_id=case.case_id, slice=case.slice, digitizer=digitizer, status="error",
                     error=run.error, elapsed_s=None if run.elapsed_s is None else round(run.elapsed_s, 3))
    res: ScanResult | None = run.result
    if res is None:
        cm.bad = True
        return cm
    cm.status = res.status
    cm.reject_reasons = list(res.reject_reasons)
    t = case.truth
    cal = res.calibration
    cm.speed_ok = cal.paper_speed_mm_s is not None and float(cal.paper_speed_mm_s) == float(t.speed_mm_s)
    gain_raw = (run.extra or {}).get("gain_raw") or cal.gain_mm_mv
    if gain_raw:
        cm.gain_rel_err = round(abs(float(gain_raw) - t.gain_mm_mv) / t.gain_mm_mv, 4)
    cm.gain_ok = cal.gain_mm_mv is not None and float(cal.gain_mm_mv) == float(t.gain_mm_mv)
    if cal.px_per_mm_x and case.meta.get("true_px_per_mm"):
        cm.px_per_mm_rel_err = round(abs(cal.px_per_mm_x - case.meta["true_px_per_mm"]) / case.meta["true_px_per_mm"], 4)
    if res.status == "rejected":
        return cm
    for tr in t.traces:
        out = _pick_output(res, tr.lead, tr.kind)
        if out is None:
            cm.leads_missing += 1
            cm.traces.append(TraceMetrics(tr.lead, tr.kind, None, None, None, None, None, 0.0))
            continue
        c = compare_trace(tr.samples_mv, tr.start_s, out.array(), out.start_s, t.fs,
                          max_lag_s=mcfg["max_lag_s"], min_overlap=mcfg["min_overlap"], snr_cap_db=mcfg["snr_cap_db"],
                          snr100_shift_s=mcfg.get("snr100_shift_s"), st_cfg=mcfg.get("st"), fwave=bool(mcfg.get("fwave")))
        if c is None:
            cm.traces.append(TraceMetrics(tr.lead, tr.kind, None, None, None, None, None, 0.0))
            continue
        wide = None
        if mcfg.get("wide_lag_s"):
            wide = compare_trace(tr.samples_mv, tr.start_s, out.array(), out.start_s, t.fs,
                                 max_lag_s=mcfg["wide_lag_s"], min_overlap=mcfg["min_overlap"], snr_cap_db=mcfg["snr_cap_db"])
        cm.traces.append(TraceMetrics(tr.lead, tr.kind, c["r"], c["rmse_mv"], c["snr_db"], c["r_amp_err_mv"],
                                      c["lag_s"], c["coverage"], wide["r"] if wide else None,
                                      wide["lag_s"] if wide else None, c.get("snr100_db"), c.get("st_err_uv"),
                                      c.get("st_beats", 0), c.get("fwave")))
    cm.r_median = _med([x.r for x in cm.traces])
    cm.r_wide_median = _med([x.r_wide for x in cm.traces])
    cm.rmse_median = _med([x.rmse_mv for x in cm.traces])
    cm.snr_median = _med([x.snr_db for x in cm.traces])
    cm.snr100_median = _med([x.snr100_db for x in cm.traces])
    from ecgscan.config import load_yaml
    from ecgscan.validate.st_reliability import assess

    v = assess(res, load_yaml("pipeline").get("validate", {}).get("st_reliability"))
    cm.st_reliable, cm.st_scatter_uv, cm.coverage_med, cm.st_reasons = v["reliable"], v["scatter_uv"], v["coverage_med"], v["reasons"]
    cm.warnings = list(res.warnings)
    from ecgscan.validate.artifacts import assess as assess_artifacts

    found = assess_artifacts(res, load_yaml("pipeline").get("validate", {}).get("artifacts"))
    cm.artifacts, cm.artifact_codes = found["values"], found["codes"]
    try:
        from ecgscan.validate.artifacts import measure as measure_artifacts

        cm.artifacts_truth = measure_artifacts(truth_scan_result(case))
    except Exception:                                    # a truth that cannot be measured: the control skips the case
        cm.artifacts_truth = {}
    fw = [x.fwave for x in cm.traces if x.fwave]
    cm.fwave_r_median = _med([f["r_f"] for f in fw])
    cm.fwave_slope_median = _med([f["slope"] for f in fw])
    cm.fwave_rms_truth_uv = _med([f["rms_truth_uv"] for f in fw])
    cm.fwave_rms_out_uv = _med([f["rms_out_uv"] for f in fw])
    st = [x.st_err_uv for x in cm.traces if x.st_err_uv is not None]
    cm.st_err_median_uv = _med(st)
    cm.st_abs_median_uv = _med([abs(v) for v in st])
    cm.r_amp_err_median = _med([x.r_amp_err_mv for x in cm.traces])
    try:
        dig = clinical_measurements(res)
    except Exception as exc:  # a broken signal may break the delineator: counts as unmeasured
        dig = {k: None for k in reference}
        cm.error = f"measure: {type(exc).__name__}: {exc}"[:200]
    cm.pr_ms, cm.pr_multi_ms = dig.get("pr_ms"), dig.get("pr_multi_ms")
    cm.pr_std_ms, cm.p_onset_ratio = dig.get("pr_std_ms"), dig.get("p_onset_ratio")
    cm.pr_beats, cm.pr_dwt = dig.get("pr_beats"), dig.get("pr_dwt")
    for k in INTERVALS:
        ref, got = reference.get(k), dig.get(k)
        if ref is None:
            continue
        if got is None:
            cm.unmeasured.append(k)
            cm.interval_err_ms[k] = None
        else:
            cm.interval_err_ms[k] = round(abs(got - ref), 1)
    core = [cm.interval_err_ms.get(k) for k in acc.get("bad_intervals", ("rr_ms", "qrs_ms", "qt_ms"))
            if k in cm.interval_err_ms]
    cm.bad = any(v is None or v > acc["bad_interval_ms"] for v in core) if core else True
    return cm
