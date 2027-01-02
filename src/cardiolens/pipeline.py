"""End-to-end pipeline orchestration (TZ §3 layer flow).

Runs Layer 1 -> Layer 6 plus the cross-cutting safety scan, and assembles a
``PipelineResult`` carrying every intermediate artifact plus an audit log for
traceability (TZ §11.1, §12). Output rendering (JSON/SVG/graph/PDF) lives in
``cardiolens.outputs`` and consumes this result.
"""

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

from cardiolens.arrhythmia import (
    SA_SURE_P_ONSET,
    SA_SURE_PR_STD_MS,
    detect_pac_beats,
    detect_pvc_beats,
    detect_ventricular_runs,
    pac_findings,
    pvc_findings,
    sinus_arrhythmia_finding,
    vt_run_finding,
)
from cardiolens.arrhythmia.descriptive import (
    alternans_finding,
    avb_2to1_finding,
    ectopic_atrial_finding,
)
from cardiolens.arrhythmia.vf import (
    VF_SOFT_SHARE_MIN,
    detect_vf,
    vf_is_harmonic,
    vf_soft_share,
    vf_window,
)
from cardiolens.arrhythmia.wide_runs import wide_run_finding, wide_runs
from cardiolens.calibration import TemperatureScaler
from cardiolens.clinical_context import ESCALATING, Advice, advise
from cardiolens.config import (
    AppConfig,
    configs_dir,
    load_app_config,
    load_rule_base,
    norms_for_patient,
)
from cardiolens.contracts.causal import CausalGraph
from cardiolens.contracts.features import Intervals, Measurements, Voltages
from cardiolens.contracts.findings import RATE_RELEASED, Evidence, Finding, FindingSet
from cardiolens.contracts.report import InterpretationReport
from cardiolens.contracts.signal import SignalRepresentation
from cardiolens.layer1_ingestion.checks import check_record
from cardiolens.layer1_ingestion.known_page import (
    HIDDEN_NOTE,
    NAMES_NOTE,
    ROWS_CROSS_NOTE,
    TWICE_NOTE,
)
from cardiolens.layer1_ingestion.known_page import NOTE as KNOWN_PAGE_NOTE
from cardiolens.layer1_ingestion.strip import (
    GRID_IN_TRACE_NOTE,
    LAYOUT_OPEN_NOTE,
    LEADS_INCONSISTENT_NOTE,
    RATES_DIFFER_NOTE,
    SCALE_CONFLICT_NOTE,
    SEGMENTER_FALLBACK_NOTE,
)
from cardiolens.layer2_preprocess import assess_quality, preprocess
from cardiolens.layer2_preprocess.photo_quality import (
    align_panels,
    limb_disagreement,
    page_consistency,
    page_unreliable,
)
from cardiolens.layer3_measure import measure
from cardiolens.layer3_measure.measure import (
    NO_QRS,
    NO_QRS_MIN_S,
    UNANSWERED,
    living_leads,
    unanswered_spikes,
)
from cardiolens.layer3_measure.pacing import (
    pacing_multilead_spike_times,
    pacing_spike_coupling,
    pacing_spike_ratio,
    pacing_spike_times,
)
from cardiolens.layer4_findings import detect_findings
from cardiolens.layer4_findings.ml import apply_ml_evidence
from cardiolens.layer4_findings.rules import (
    FAST_RHYTHM_NAMES,
    _hr_range,
    av_dissociation_findings,
    name_by_rate,
    names_without_ground,
    paced_primary_elevation,
    pr_findings,
)
from cardiolens.layer5_causal import analyze
from cardiolens.layer6_interpret import InterpretationInput, default_provider, interpret
from cardiolens.layer6_interpret.provider import LLMProvider
from cardiolens.paper_scale import paper_speed_assumed
from cardiolens.safety import SafetyResult, scan_critical
from cardiolens.safety.critical import SLOW_HINT, CriticalAlert
from cardiolens.serial import SerialComparison, compare
from cardiolens.serial.compare import UNRELIABLE as SERIAL_UNRELIABLE
from cardiolens.serial.compare import skipped as serial_skipped


@dataclass
class PipelineResult:
    signal: SignalRepresentation
    measurements: Measurements
    findings: FindingSet
    causal_graph: CausalGraph
    safety: SafetyResult
    report: InterpretationReport
    config: AppConfig
    audit_log: list[str] = field(default_factory=list)
    serial: SerialComparison | None = None
    symptom_advice: list[Advice] = field(default_factory=list)     # D195


# TZ 18.6: how far ours may differ from the recorder's printed values (D183).
DEVICE_TOLERANCE = {"hr_bpm": 5, "pr_ms": 15, "qrs_ms": 15, "qt_ms": 20}
_DEV_RU = {"hr_bpm": "ЧСС", "pr_ms": "PR", "qrs_ms": "QRS", "qt_ms": "QT"}
_DEV_UZ = {"hr_bpm": "YuQS", "pr_ms": "PR", "qrs_ms": "QRS", "qt_ms": "QT"}


def device_mismatches(m: Measurements, dev: dict[str, int]) -> list[tuple[str, float, int]]:
    """(field, ours, device) for each value both have that differs beyond the tolerance."""
    ours = {"hr_bpm": m.heart_rate_bpm, "pr_ms": m.intervals.pr_ms,
            "qrs_ms": m.intervals.qrs_ms, "qt_ms": m.intervals.qt_ms}
    return [(k, float(ours[k]), int(dev[k])) for k, tol in DEVICE_TOLERANCE.items()
            if ours.get(k) is not None and dev.get(k) is not None and abs(ours[k] - dev[k]) > tol]


def run_pipeline(
    sig: SignalRepresentation,
    *,
    mode: str | None = None,
    provider: LLMProvider | None = None,
    config: AppConfig | None = None,
    calibrator: TemperatureScaler | None = None,
    prior: PipelineResult | None = None,
) -> PipelineResult:
    """Run the full CardioLens pipeline on one signal."""
    cfg = config or load_app_config()
    rule_base = load_rule_base()
    # Confidence calibration (TZ §13): identity until a scaler is fitted/saved.
    if calibrator is None:
        calibrator = TemperatureScaler.load(configs_dir() / "calibrator.json")
    audit: list[str] = []
    fs_in = sig.sampling_rate_hz     # a digitised photo's px/mm x 25 mm/s, before resampling
    # A record that cannot be measured is refused here, whatever route it came by (D135).
    n_notes = len(sig.provenance.notes)
    sig = check_record(sig, cfg.ingestion)
    audit.extend(f"[L1] {n}" for n in sig.provenance.notes[n_notes:])

    # Pacing spikes are erased by the Layer-2 band-pass, so measure them on the raw signal.
    # Not on a digitised image (D114): at the pixel rate (~150 Hz) the steep QRS upstroke
    # is a one-sample step, the largest |diff| outlier, and it sits just before R, so the
    # coupling check passes too: 3 of 4 clean synthetic pages were read as paced.
    pacing_ratio = 0.0 if sig.provenance.digitized else pacing_spike_ratio(sig)
    # Ventricular fibrillation / flutter (D204): read off the raw signal, before any QRS search —
    # VF has no QRS, and the R-peak path called it "no ECG signal" or nothing. Not on a photo: a
    # digitised trace's own noise is not a rhythm, and photos stay under their gates (D178).
    vf_on, vf_mts = (False, [])
    if not sig.provenance.digitized:
        vf_on, vf_mts = detect_vf(sig.signal.astype("float64"), sig.sampling_rate_hz)
    vf_soft = (not sig.provenance.digitized) and not vf_on and vf_soft_share(vf_mts) >= VF_SOFT_SHARE_MIN
    spike_times = pacing_spike_times(sig) if pacing_ratio >= cfg.pacing.spike_ratio_min else []
    ml_spike_times = pacing_multilead_spike_times(sig, cfg.pacing.multilead_k,
                                                  cfg.pacing.multilead_min_leads)

    # Photo consistency on the digitised traces as read, before any filtering (D114); the
    # rows' time lag against the lead-II strip is then undone (D115).
    photo = page_consistency(sig)
    photo_aligned = None
    # D420: a page laid on its known form has every lead in its place already; a lag of a sample or two found by the
    # beats would only break the simultaneity of I, II and III.
    known_page = bool(sig.provenance.digitized and sig.provenance.notes and sig.provenance.notes[0].startswith(KNOWN_PAGE_NOTE))
    limb_gap = limb_disagreement(sig) if known_page else None
    if photo is not None and not known_page:
        aligned = align_panels(sig)
        photo_aligned = page_consistency(aligned)
        ein0, ein1 = photo["einthoven_r"], photo_aligned and photo_aligned["einthoven_r"]
        if ein0 is not None and ein1 is not None and ein1 < ein0:
            # D191: shifting I and III each by its own one-sample lag broke their
            # simultaneity on good scans (ecgdig 1184-v2: r 0.905 -> 0.600). An alignment
            # that makes II = I + III worse is not kept; the page is judged as read.
            audit.append(f"[L1] alignment not kept: Einthoven r {ein0} -> {ein1} (D191)")
            photo_aligned = None
        else:
            sig = aligned
            audit.append(f"[L1] page aligned on the lead-II strip: lag {photo['panel_lag_ms']} ms, "
                         f"Einthoven r {ein0} -> {ein1}")

    # Layer 2 — preprocess + quality (TZ §5). preprocess() filters in place: work on a
    # copy so the caller's raw signal survives — a second run on the same object
    # would otherwise see the band-passed signal and lose the pacing spikes.
    pp = cfg.preprocessing
    raw = sig
    sig = preprocess(
        raw.model_copy(deep=True),
        mains_frequency_hz=cfg.mains_frequency_hz,
        bandpass_low_hz=pp.bandpass_low_hz,
        bandpass_high_hz=pp.bandpass_high_hz,
        target_sampling_rate_hz=pp.target_sampling_rate_hz,
    )
    # The QRS amplitude for low voltage on a wider band (D148): same resampling, so the
    # samples and R peaks line up; the 40-Hz pass shaves the QRS peaks (median 7 %).
    # Recorded signals only: on a digitised trace the wider band keeps the pixel steps
    # (real photos: +33 % "amplitude"), so photos stay on the measuring band.
    amp_sig = None
    if pp.amplitude_bandpass_high_hz and not raw.provenance.digitized:
        high = min(float(pp.amplitude_bandpass_high_hz), 0.45 * sig.sampling_rate_hz)
        if high > pp.bandpass_high_hz:
            amp_sig = preprocess(raw.model_copy(deep=True), mains_frequency_hz=cfg.mains_frequency_hz,
                                 bandpass_low_hz=pp.bandpass_low_hz, bandpass_high_hz=high,
                                 target_sampling_rate_hz=pp.target_sampling_rate_hz)
    quality, la_ra_reversed = assess_quality(sig, sqi_accept_threshold=pp.sqi_accept_threshold)
    quality_ok = _quality_ok(quality, pp.sqi_accept_threshold)
    audit.append(f"[L2] SQI mean-ok={quality_ok}, flags={quality.flags}")

    # Layer 3 — measurements (TZ §6).
    blank_s = [] if raw.provenance.digitized else _blank_stretches(raw)
    m = measure(sig, pacing_spikes_s=sorted(set(spike_times) | set(ml_spike_times)), amplitude_sig=amp_sig,
                blank_s=blank_s,
                unanswered_s=unanswered_spikes(raw.signal, raw.sampling_rate_hz, raw.lead_names)
                if UNANSWERED and not raw.provenance.digitized else [])
    audit.append(
        f"[L3] HR={m.heart_rate_bpm} PR={m.intervals.pr_ms} "
        f"QRS={m.intervals.qrs_ms} QTcB={m.intervals.qtc_bazett_ms}"
    )

    # Learnable layer (TZ §17): probabilities as extra evidence, never authority.
    model = _ml_model(cfg) if cfg.ml.enabled else None
    if model is not None:
        from cardiolens.ml.features import features_from_measurements

        m.ml_probabilities = model.predict_proba(features_from_measurements(m, sig.sampling_rate_hz))

    # Layer 4 — findings (TZ §7).
    norms = norms_for_patient(sig.patient.age_years, sig.patient.age_days)
    findings = detect_findings(sig, m, norms=norms, la_ra_reversed=la_ra_reversed)
    if model is not None:
        for line in apply_ml_evidence(findings, m, model.meta.get("suggest_classes")):
            audit.append(f"[ML] {line}")
    # Ventricular ectopy (TZ §7.1). VT (a §10 alert): runs of premature, abnormally
    # shaped beats on the 12-lead strip; isolated PVCs and bigeminy by the 12-lead
    # PVC rule (ported from claude/vibrant-curie-ro1zsz D25, D38, D40, D41).
    runs = detect_ventricular_runs(sig, m.r_peaks_samples or [], sig.sampling_rate_hz,
                                   recovered=m.r_peaks_recovered)
    if runs:
        findings.findings.append(vt_run_finding(runs))
        audit.append(f"[L4] ventricular run(s) (first beat, beats, rate): {runs}")
    pvc_idx = detect_pvc_beats(sig, m.r_peaks_samples or [], sig.sampling_rate_hz, m.intervals.qrs_ms)   # D388
    pvc_withdrew_af = False        # D371: the PR rule runs after the AF second path has had its say
    if pvc_idx and not runs:
        findings.findings.extend(pvc_findings(pvc_idx, len(m.r_peaks_samples)))
        audit.append(f"[L4] 12-lead PVC rule: {len(pvc_idx)} PVC beat(s)")
        # AF read off the irregularity PVCs make (D106): the PVC rule needs a compensatory
        # pause, which AF lacks; without the RR intervals around the PVCs a sinus rhythm is
        # regular again, AF stays irregular.
        cv_left = _rr_cv_without(m.r_peaks_samples, pvc_idx)
        af_cv = norms.get("rhythm", {}).get("af_rr_cv_min", 0.10)
        if (AF_PVC_RECHECK and cv_left is not None and cv_left <= af_cv
                and "atrial_fibrillation" in findings.codes()):
            findings.findings = [f for f in findings.findings if f.code != "atrial_fibrillation"]
            audit.append(f"[L4] AF withdrawn: RR CV {cv_left:.3f} without the PVC intervals (D106)")
            _qt_after_af_withdrawn(findings, audit)        # D365
            pvc_withdrew_af = True
    big_cycles = bigeminy_cycles(m.r_peaks_samples, pvc_idx) if pvc_idx and not runs else (0, None, None)
    big_withdrew = _withdraw_af_on_bigeminy(m, findings, audit, big_cycles)      # D374
    pvc_withdrew_af = pvc_withdrew_af or big_withdrew
    # D361: a false AF is withdrawn before the ectopy and sinus-arrhythmia rules, so they name what made the rhythm
    # irregular (and a compensatory pause stays one); again after the AF model's second path below.
    same_p: dict = {}             # D361: the conducted-P features, computed once for both calls
    withdrawn = _withdraw_af_on_same_p(sig, m, findings, audit, same_p)
    # Supraventricular premature beats and sinus arrhythmia (D204): only over an organised atrial
    # rhythm — in AF or flutter every beat is "early" or "late" by chance.
    pac_idx: list[int] = []
    # D374: after an AF withdrawn beside a bigeminy the PAC rule stays as silent as under the AF (on even ids it named
    # supraventricular ectopy in labelled ventricular bigeminy).
    if not runs and not big_withdrew and not findings.codes() & {"atrial_fibrillation", "atrial_flutter"}:
        pac_idx = detect_pac_beats(sig, m.r_peaks_samples or [], sig.sampling_rate_hz, skip=pvc_idx)
        if pac_idx:
            findings.findings.extend(pac_findings(pac_idx, len(m.r_peaks_samples)))
            audit.append(f"[L4] PAC rule: {len(pac_idx)} supraventricular premature beat(s)")
        elif not pvc_idx:
            sa = sinus_arrhythmia_finding(m, sig.sampling_rate_hz)
            if sa is not None:
                findings.findings.append(sa)
                if (m.p_onset_ratio or 0) >= SA_SURE_P_ONSET and (m.pr_std_ms or 99) < SA_SURE_PR_STD_MS:
                    findings.findings = [f for f in findings.findings if f.code != "irregular_rhythm"]
                audit.append("[L4] sinus arrhythmia")
    if not withdrawn and not (big_withdrew and AF_BIG_BLOCK_SECOND):   # D361 / D374: not offered back by the AF model
        _af_second_path(sig, m, findings, audit)
        _withdraw_af_on_same_p(sig, m, findings, audit, same_p)
        if not big_withdrew and _withdraw_af_on_bigeminy(m, findings, audit, big_cycles):   # D374: a possible AF
            pvc_withdrew_af = True
    if pvc_withdrew_af:           # D371: a D106-withdrawn AF stays open to the second path (it was right on PTB-XL)
        _pr_after_af_withdrawn(sig, m, findings, audit, norms)
    _af_wide_note(m, norms, findings, audit)
    # Paced rhythm (TZ §7.1): the spike must be time-locked to the QRS (an artifact
    # spike lands at random), or seen by many leads at once and QRS-locked (D75).
    r_times = [r / sig.sampling_rate_hz for r in (m.r_peaks_samples or [])]
    coupling = pacing_spike_coupling(spike_times, r_times)
    ml_coupling = pacing_spike_coupling(ml_spike_times, r_times)
    # D424: a page with six leads side by side (6x2, 12x1) shows a narrow QRS's upstroke in six leads at once, like a spike:
    # healthy people were named paced. Read off a photo, pacing needs the wide QRS it makes.
    if sig.provenance.digitized and (m.intervals.qrs_ms or 0) < SAID_PACED_QRS_MIN_MS:
        ml_coupling = 0.0
    single = pacing_ratio >= cfg.pacing.spike_ratio_min and coupling >= cfg.pacing.coupling_min
    # Atrial pacing (D98): the spike precedes its QRS by the AV delay, beyond the coupling
    # window; beats whose detection was moved off such a spike are the paced ones.
    atrial = m.atrial_paced_beats / max(1, len(r_times))
    detected = (single or ml_coupling >= cfg.pacing.multilead_coupling_min
                or atrial >= cfg.pacing.multilead_coupling_min)
    # D406: on a photo spikes are not read (D114); the doctor's "the patient has a pacemaker" stands in for them.
    said = not detected and sig.context.pacemaker is True
    # D406 (review): the doctor's word says a pacemaker is implanted, not that these beats are paced: most pace on
    # demand. A narrow (or unmeasured) QRS is taken as the patient's own conduction — nothing is withheld, the
    # STEMI alert stays; only a wide QRS gets the paced rules.
    said_own = said and (m.intervals.qrs_ms or 0) < SAID_PACED_QRS_MIN_MS
    if said_own:
        q = m.intervals.qrs_ms
        q_ru = f"QRS {q:.0f} мс — узкий" if q else "ширина QRS не измерена"
        q_uz = f"QRS {q:.0f} ms — tor" if q else "QRS kengligi o'lchanmadi"
        # Its own code, not "paced_rhythm": that one switches off the P-wave block rules (D391) and the
        # brady hints — a pacemaker not pacing over a complete block must still raise it (review 2).
        findings.findings.append(Finding(
            code="pacemaker_said", group="rhythm",
            label_ru=f"Электрокардиостимулятор — со слов врача; {q_ru}: вероятно собственный ритм, находки не снимались",
            label_uz=f"Elektrokardiostimulyator — shifokor so'zi bo'yicha; {q_uz}: ehtimol o'z ritmi, topilmalar olib "
                     "tashlanmadi",
            evidence=[Evidence(feature="pacemaker_said_by_doctor", value="true"),
                      Evidence(feature="qrs_ms", value=str(q))],
            confidence=0.5))
        audit.append(f"[L4] pacemaker by the doctor's word, QRS {q} ms: own conduction taken, nothing withheld (D406)")
    elif detected or said:
        if said:
            paced = Finding(code="paced_rhythm", group="rhythm",
                            label_ru="Электрокардиостимулятор — со слов врача (спайки по фото не оцениваются)",
                            label_uz="Elektrokardiostimulyator — shifokor so'zi bo'yicha (fotoda spayklar baholanmaydi)",
                            evidence=[Evidence(feature="pacemaker_said_by_doctor", value="true")],
                            confidence=0.5)
        else:
            how_ru = (f"спайк ×{pacing_ratio}, связан с QRS в {coupling:.0%} ударов" if single else
                      f"спайк в ≥ {cfg.pacing.multilead_min_leads} отведениях, связан с QRS в {ml_coupling:.0%} ударов"
                      if ml_coupling >= cfg.pacing.multilead_coupling_min else
                      f"предсердная стимуляция: спайк за АВ-задержку до QRS в {atrial:.0%} ударов")
            paced = Finding(
                code="paced_rhythm", group="rhythm",
                label_ru=f"Ритм электрокардиостимулятора ({how_ru})",
                label_uz="Kardiostimulyator ritmi",
                evidence=[Evidence(feature="pacing_spike_ratio", value=str(pacing_ratio)),
                          Evidence(feature="spike_qrs_coupling", value=str(coupling)),
                          Evidence(feature="multilead_spike_qrs_coupling", value=str(ml_coupling))],
                confidence=0.8)
        findings.findings.append(paced)
        withheld = [f for f in findings.findings if f.code in _PACED_EXCLUDES]
        dropped = [f.code for f in withheld]
        findings.findings = [f for f in findings.findings if f.code not in _PACED_EXCLUDES]
        # D217: ST elevation discordant to a paced QRS is expected (as under LBBB); the STEMI alert
        # stays only with a concordant or proportionally large discordant elevation (Sgarbossa-Smith).
        # A ventricular-paced QRS is wide; measured under 100 ms its end was not found and the "J point"
        # lies inside the QRS (PTB-XL PACE: QRS 54-64 ms, "elevation" 1-1.3 mV) — ST is not assessable.
        # D406: by the doctor's word the pacing is taken as ventricular (the commonest; the spikes are not seen).
        ventricular = said or single or ml_coupling >= cfg.pacing.multilead_coupling_min
        qrs_unreliable = ventricular and ((m.intervals.qrs_ms or 0) < 100 or m.qrs_width_from_retry)
        stemi = findings.by_code("st_elevation")
        if stemi is not None and (qrs_unreliable or not paced_primary_elevation(m, norms, sig.patient)):
            findings.findings = [f for f in findings.findings if f.code != "st_elevation"]
            dropped.append("st_elevation")
            withheld.append(stemi)
            any_el = findings.by_code("st_elevation_any")
            if any_el is not None and qrs_unreliable:
                any_el.label_ru += " — при ЭКС не оценивается: граница стимулированного QRS не найдена"
                any_el.label_uz += " — EKS da baholanmaydi: stimullangan QRS chegarasi topilmadi"
            elif any_el is not None:
                any_el.label_ru += " — дискордантна стимулированному QRS (ожидаемо при ЭКС)"
                any_el.label_uz += " — stimullangan QRS ga diskordant (EKS da kutiladi)"
        audit.append(f"[L4] paced rhythm: spike_ratio={pacing_ratio} coupling={coupling} "
                     f"multilead_coupling={ml_coupling}; withheld {dropped}")
        if said and withheld:      # D406: the doctor sees what was not assessed (with an own rhythm it may be true)
            paced.label_ru += ". Не оценивались при ЭКС: " + "; ".join(f.label_ru for f in withheld)
            paced.label_uz += ". EKS da baholanmadi: " + "; ".join(f.label_uz for f in withheld)
    _st_noise_words(sig, m, findings, audit)     # D440 C
    _af_slow_note(m, norms, findings, audit)    # D383: after the paced rule, which withholds AF under a pacemaker
    _complete_block_by_p(sig, m, norms, findings, audit)   # D391: after the paced rule and every AF rule
    _mobitz1_by_p(sig, m, norms, findings, audit)          # D394: after D392 (never over a named block), before D393
    _af_withdrawn_by_p(sig, m, norms, findings, audit)     # D393: before the pause rule, which reads the AF name
    _af_withdrawn_by_net(sig, m, norms, findings, audit)   # D426: the last look at an AF still named
    _af_doubted_by_net(sig, norms, findings, audit)        # D427: the same look, but the AF stays
    _flutter_doubted_by_net(sig, m, norms, findings, audit)   # D440 B
    # Pause / dropped beat (TZ §7.1, §10) — R-peak based.
    pc = cfg.pause
    irr = findings.by_code("irregular_rhythm")     # D426: an uneven rhythm, no longer AF: a long RR is not yet a pause
    uneven = irr is not None and any(e.feature == AF_NET_EVIDENCE for e in irr.evidence)
    pause = _pause_finding(m, pc, findings.codes(), set(pvc_idx) | set(pac_idx), uneven=uneven)
    if pause is not None:
        findings.findings.append(pause)
        audit.append(f"[L4] pause ({pause.code}): max_rr={m.max_rr_ms} ms ratio={m.pause_ratio}")
    _withhold_rhythm_without_strip(sig, findings, audit)
    _irregular_wording(findings, audit)          # D390: after every rhythm rule and withdrawal
    _possible_wpw(sig, m, norms, findings, audit)          # D429: a line of its own, nothing reads it
    _possible_svt(sig, m, norms, findings, audit)          # D431: likewise
    # Signal-organization gate (§5) — after all finding emission. If the QRS complexes
    # are not self-consistent, R-peaks (hence HR, intervals, rhythm) are unreliable:
    # withhold the findings and report poor quality; mode B escalates.
    # D282-D284: descriptive wave-5 findings, recordings only (a photo's beat amplitudes and P are the digitiser's).
    if not sig.provenance.digitized:
        _codes = findings.codes()
        # short_pr_finding (D283) is not wired: not accepted (NORM 3.7 % on fresh PTB-XL, half right on LUDB).
        for _f in (alternans_finding(sig, m, _codes), ectopic_atrial_finding(sig, m, _codes),
                   avb_2to1_finding(sig, m, _codes, lambda: _two_p_by_detector(sig, m, norms, _codes))):
            if _f is not None:
                findings.findings.append(_f)
                audit.append(f"[L4] {_f.code} (D282-D284, D292)")
        if "probable_av_block_2to1" in findings.codes():
            # D292: the ventricular rate is half the atrial one — the bradycardia is not sinus.
            findings.findings = [f for f in findings.findings if f.code != "sinus_bradycardia"]
    _possible_junctional(sig, m, norms, findings, audit)   # D433: after the blocks above, which silence it
    _wide_runs(raw, sig.sampling_rate_hz, m, findings, audit)      # D454
    tc = m.qrs_template_consistency
    pc = m.qrs_partner_consistency
    # Too few complexes to judge (fewer than 3 away from the edges) is not "consistent":
    # band-limited noise with 3 such "beats" read as AF and HR 32 with SQI 0.8 (D135).
    # A device screen's ~2-s window (D122) holds two beats by design and is read from
    # them; the rule is for records long enough to hold more (merge of the scanner branch).
    page_edges = [0.0, *(sig.provenance.discontinuities_s or []), sig.duration_s]
    longest_page = max(b - a for a, b in itertools.pairwise(page_edges))
    unjudged = tc is None and len(m.r_peaks_samples or []) > 0 and longest_page >= SHORT_WINDOW_S
    if unjudged or (tc is not None and tc < cfg.quality.beat_consistency_min
                    and not (pc is not None and pc >= cfg.quality.beat_partner_min)):
        why = ("too few QRS complexes to check their consistency" if unjudged
               else f"QRS consistency {tc} < {cfg.quality.beat_consistency_min}")
        # D454: a ventricular run named before the gate keeps its alert; failing it, many fast wide beats get one. Recordings of
        # adults only, as the rest of D454: of a photo or a child the gate drops the run as before
        wide_fast = (findings.by_code("ventricular_tachycardia") if _d454_applies(sig, findings.codes() - {"ventricular_tachycardia"})
                     else None) or (None if unjudged else _wide_and_fast_behind_the_gate(sig, m, findings.codes()))
        findings.findings = [Finding(
            code="poor_quality_signal", group="quality",
            label_ru=("Сигнал непригоден для надёжной интерпретации ("
                      + ("слишком мало комплексов QRS для проверки)" if unjudged
                         else f"консистентность QRS {tc} < {cfg.quality.beat_consistency_min})")),
            label_uz=("Signal ishonchli talqin uchun yaroqsiz ("
                      + ("tekshirish uchun QRS komplekslari juda kam)" if unjudged
                         else f"QRS konsistentligi {tc})")),
            evidence=[Evidence(feature="qrs_template_consistency", value=str(tc))],
            confidence=0.9), *([wide_fast] if wide_fast is not None else [])]
        quality_ok = False
        audit.append(f"[L2] signal disorganized ({why}) — R-peak findings withheld")
    # Digitised page: the final beats disagree with the page's column detector (D92 of the
    # scanner branch, now D130).
    if m.page_beat_agreement is False:
        quality_ok = False
        audit.append("[L3] beats disagree with the page columns (D130) — rhythm uncertain")
    # No ECG at all (D108): neither a rhythm nor an alert can be read from a flat line or
    # baseline wander; the disorganisation gate above needs beats to judge.
    hf_uv = _hf_amplitude_uv(sig)
    # D437: a fast even row of waves of half a millivolt and more is a signal, whatever its steepness
    no_ecg = hf_uv < cfg.quality.min_qrs_hf_uv and not (m.no_qrs_s is not None and m.beats_by_repeat)
    # A units error (D119): no ECG reaches 100 mV; every voltage, ST and alert read off
    # such a file is off by the same factor.
    bad_units = hf_uv > cfg.quality.max_qrs_hf_uv
    if bad_units:
        findings.findings = [Finding(
            code="amplitude_implausible", group="quality",
            label_ru=f"Амплитуда сигнала {hf_uv / 1000:.0f} мВ невозможна для ЭКГ — проверьте единицы файла (мкВ / мВ)",
            label_uz=f"Signal amplitudasi {hf_uv / 1000:.0f} mV EKG uchun imkonsiz — fayl birliklarini tekshiring (µV / mV)",
            evidence=[Evidence(feature="hf_peak_to_peak_uv", value=f"{hf_uv:.0f}")],
            confidence=0.95)]
        quality_ok = False
        audit.append(f"[L2] amplitude {hf_uv:.0f} µV is not an ECG (units?) — all findings and alerts withheld")
    # A digitised photo whose page geometry was not recovered (D114): leads shifted in
    # time widen the QRS and break the RR, so nothing read from it is trusted.
    # The grid pitch and the calibration pulses disagree (D128): the time scale is not
    # known, so neither is the rate — Einthoven holds on a uniformly stretched record.
    scale_conflict = sig.provenance.digitized and SCALE_CONFLICT_NOTE in sig.provenance.notes
    # The scanner's own lead checks disagree and the CardioLens readers could not read it
    # better (D181: ECG-Image-Kit pages read with a known scale, rate 124 as 89, no gate).
    leads_inconsistent = sig.provenance.digitized and LEADS_INCONSISTENT_NOTE in sig.provenance.notes
    # Six rows, two layouts possible: whose curve is whose is not known (D423).
    layout_open = sig.provenance.digitized and LAYOUT_OPEN_NOTE in sig.provenance.notes
    # Grid lines stripped out of the trace before a layout was found (D188).
    grid_in_trace = sig.provenance.digitized and GRID_IN_TRACE_NOTE in sig.provenance.notes
    # Read only by the scanner's photo segmenter after the main one refused it (D231, scanner R5).
    seg_fallback = sig.provenance.digitized and SEGMENTER_FALLBACK_NOTE in sig.provenance.notes
    # Below the digital minimum rate (D135: 50 Hz read QRS 178 ms, a false LBBB) a photo is
    # too small to measure; it is gated with the retake hint rather than refused.
    coarse_photo = sig.provenance.digitized and fs_in < cfg.ingestion.min_sampling_rate_hz
    # A QRS narrower than any adult's (D186: ecgdig photos read QRS 12-53 ms, true >= 62 ms,
    # rate off by up to 2x, no gate) means the trace was not followed through the complex.
    qrs_impossible = (sig.provenance.digitized and m.intervals.qrs_ms is not None
                      and m.intervals.qrs_ms < PHOTO_MIN_QRS_MS)
    # The readers' layout disagrees with its own beats (D187: ecgdig photos read as a 6x1
    # screen or a 3x4 page, rate 168 for 86, 115 for 54, no gate; the scanner checks its own). A known page's layout is
    # proven by its marks and grid; the true signals cut to such a page fail the check too (D420: 5 of 6).
    readers_disagree = (sig.provenance.digitized and m.page_beat_agreement is False
                        and not (sig.provenance.notes and sig.provenance.notes[0].startswith("ecgscan")) and not known_page)
    # Tall waves of two rows of a known page run into each other: whose they are the ink does not tell (D420).
    rows_overlap = known_page and ROWS_CROSS_NOTE in sig.provenance.notes
    # ... or something lies on the sheet, or a part of it is torn off: the line was only carried over the gap.
    # ... or a wave hides which lead it is (V4 or V4R), or the rhythm strip is not the lead it stands for.
    unseen, unnamed = (next((n[len(k):] for n in sig.provenance.notes or [] if n.startswith(k)), "") if known_page else ""
                       for k in (HIDDEN_NOTE, NAMES_NOTE))
    other_strip = known_page and TWICE_NOTE in sig.provenance.notes
    if known_page:
        limbs_or_lag = (limb_gap is not None and limb_gap > KNOWN_PAGE_MAX_LIMB_GAP) or page_unreliable(
            photo and {**photo, "einthoven_r": None}, None, cfg.quality.photo_max_panel_lag_ms, 0.0)
    else:
        limbs_or_lag = page_unreliable(photo, photo_aligned, cfg.quality.photo_max_panel_lag_ms,
                                       cfg.quality.photo_min_einthoven_r)
    bad_photo = not no_ecg and not bad_units and (
        scale_conflict or layout_open or leads_inconsistent or grid_in_trace or seg_fallback or qrs_impossible
        or readers_disagree or unseen or other_strip or unnamed or rows_overlap or coarse_photo or limbs_or_lag)
    if bad_photo:
        lag = photo["panel_lag_ms"] if photo else None
        ein = (photo_aligned or photo)["einthoven_r"] if photo else None
        rate = limb_only_rate(sig, m, scale_conflict or grid_in_trace or qrs_impossible or readers_disagree
                              or coarse_photo, lag, cfg.quality.photo_max_panel_lag_ms)
        why_ru, why_uz = (("масштаб не определён: сетка и калибровочный импульс расходятся",
                           "masshtab aniqlanmadi: to'r va kalibrlash impulsi mos emas") if scale_conflict else
                          ("шесть рядов: не ясно, это 6×2 или 3×4 с тремя полосами ритма, от этого зависят имена отведений",
                           "olti qator: 6×2 mi yoki uchta ritm tasmali 3×4 mi — aniq emas, tarmoqlar nomi shunga bog'liq")
                          if layout_open else
                          ("отведения на снимке не согласуются между собой",
                           "suratdagi tarmoqlar o'zaro mos emas") if leads_inconsistent else
                          ("линии сетки пришлось убирать из кривой",
                           "to'r chiziqlarini egri chiziqdan olib tashlashga to'g'ri keldi") if grid_in_trace else
                          ("лист прочитан только запасным способом для фото",
                           "varaq faqat suratlar uchun zaxira usul bilan o'qildi") if seg_fallback else
                          (f"кривая видна не полностью: {unseen}", f"egri chiziq to'liq ko'rinmaydi: {unseen}") if unseen else
                          ("лента ритма не похожа на то же отведение выше",
                           "ritm tasmasi yuqoridagi xuddi shu tarmoqqa o'xshamaydi") if other_strip else
                          ("высокие зубцы соседних рядов заходят друг на друга",
                           "qo'shni qatorlarning baland tishlari bir-biriga kirib ketgan") if rows_overlap else
                          (f"не удалось уверенно прочитать подпись отведения: {unnamed}",
                           f"tarmoq yozuvini ishonchli o'qib bo'lmadi: {unnamed}") if unnamed else
                          (f"QRS {m.intervals.qrs_ms:.0f} мс — уже, чем бывает",
                           f"QRS {m.intervals.qrs_ms:.0f} ms — bo'lishi mumkin bo'lganidan tor") if qrs_impossible else
                          ("комплексы не совпадают со столбцами листа",
                           "komplekslar varaq ustunlariga mos emas") if readers_disagree else
                          ("снимок слишком мелкий для измерения", "surat o'lchash uchun juda kichik")
                          if coarse_photo and not limbs_or_lag else
                          ("отведения не совпадают по времени", "tarmoqlar vaqt bo'yicha mos emas"))
        # A digitised record's rate is the photo's px/mm x 25 mm/s: below ~6 px/mm a QRS
        # is a few pixels wide and the rows cannot be told apart where they cross (D126).
        # Messengers shrink photos to ~1280 px; sent as a file the photo keeps its size.
        px_mm = fs_in / 25.0
        low_res = px_mm < PHOTO_LOW_RES_PX_PER_MM
        on_screen = any(n.startswith("device screen photo") for n in sig.provenance.notes)
        what_ru, what_uz = ("экран", "ekran") if on_screen else ("лист", "varaq")
        # D192: the retake advice follows the reason, not one line for all.
        tip_ru, tip_uz = RETAKE_TIPS["scale" if scale_conflict else "file" if layout_open else "flat" if leads_inconsistent else
                                     "grid" if grid_in_trace else
                                     "whole" if unseen else "names" if other_strip else "rows" if rows_overlap else
                                     "names" if unnamed else
                                     "sharp" if qrs_impossible or readers_disagree else "flat"]
        findings.findings = [Finding(
            code="photo_unreliable", group="quality",
            label_ru=f"Снимок ЭКГ не распознан надёжно ({why_ru}) — "
                     + (f"ЧСС {rate:.0f} /мин по полосе II; ось, вольтаж и интервалы не приводятся — "
                        if rate is not None else "")
                     + (f"снимок мелкий (~{px_mm:.1f} пикс/мм, нужно от {PHOTO_LOW_RES_PX_PER_MM:.0f}): "
                        f"снимите ближе, чтобы {what_ru} занял весь кадр, и отправьте как файл, а не как фото"
                        if low_res else tip_ru),
            label_uz=f"EKG surati ishonchli o'qilmadi ({why_uz}) — "
                     + (f"YuQS {rate:.0f} /daq II tasma bo'yicha; o'q, voltaj va intervallar keltirilmaydi — "
                        if rate is not None else "")
                     + (f"surat kichik (~{px_mm:.1f} piksel/mm, kamida {PHOTO_LOW_RES_PX_PER_MM:.0f} kerak): "
                        f"yaqinroqdan, {what_uz} butun kadrni egallaydigan qilib oling va rasm emas, fayl sifatida yuboring"
                        if low_res else tip_uz),
            evidence=[Evidence(feature="panel_lag_ms", value=f"{lag:.0f}" if lag is not None else "—"),
                      Evidence(feature="einthoven_r", value=f"{ein:.2f}" if ein is not None else "—"),
                      Evidence(feature="px_per_mm", value=f"{px_mm:.1f}"),
                      Evidence(feature="scale_conflict", value="yes" if scale_conflict else "no"),
                      *([Evidence(feature=RATE_RELEASED, value=f"{rate:.0f}")] if rate is not None else [])],
            confidence=0.9)]
        if rate is not None:
            audit.append(f"[L2] rate {rate:.0f} kept from the lead-II strip: only the limb leads disagree (D189)")
        quality_ok = False
        audit.append(f"[L2] digitised page inconsistent (lag {lag} ms, Einthoven r {ein}, scale conflict "
                     f"{scale_conflict}) — findings and alerts withheld")
    # A ~2-s window with one QRS (D122): no RR to measure, but the neighbouring beats lie
    # outside the window (or at its undetected edges), so the rate is below
    # 60 / (the larger gap to an edge - 0.5 s). A severe
    # bradycardia on a device preview would otherwise pass as "no rhythm findings".
    # Pages joined from several photos (D123) are separate windows: the gaps are measured
    # within the beat's own page.
    edges = [0.0, *(sig.provenance.discontinuities_s or []), sig.duration_s]
    pages = list(itertools.pairwise(edges))
    longest = max(b - a for a, b in pages)
    n_rp = len(m.r_peaks_samples or [])
    if not (no_ecg or bad_units or bad_photo) and longest < SHORT_WINDOW_S and n_rp <= 1 and not m.heart_rate_bpm:
        # Beats within ~0.5 s of an edge are not detected (truncated), so the gap is shortened by that.
        if n_rp == 1:
            t_beat = m.r_peaks_samples[0] / sig.sampling_rate_hz
            a, b = next(((a, b) for a, b in pages if a <= t_beat <= b), (0.0, sig.duration_s))
            gap = max(t_beat - a, b - t_beat) - SHORT_WINDOW_EDGE_S
        else:
            gap = longest - 2 * SHORT_WINDOW_EDGE_S
        bound = 60.0 / max(0.5, gap)
        seen = "виден один комплекс" if n_rp == 1 else "нет ни одного комплекса"
        seen_uz = "bitta kompleks" if n_rp == 1 else "birorta ham kompleks yo'q"
        findings.findings.append(Finding(
            code="rate_unmeasurable_short", group="quality",
            label_ru=f"В окне {longest:.1f} с {seen}: ЧСС не измерить, вероятно ниже "
                     f"{bound:.0f}/мин (возможна брадикардия) — запишите не менее 10 с",
            label_uz=f"{longest:.1f} s oynada {seen_uz}: YUT o'lchab bo'lmaydi, ehtimol "
                     f"{bound:.0f}/daq dan past (bradikardiya bo'lishi mumkin) — kamida 10 s yozing",
            evidence=[Evidence(feature="max_rate_bpm", value=f"{bound:.0f}")], confidence=0.8))
    # A messenger-compressed photo read in the scanner's coarse mode (D170): at ~3-4 px/mm
    # one pixel is 10-13 ms, so the rate and the rhythm hold (RR within ~15 ms) while the
    # QRS and QT widths, the ST segments and the voltages do not. They are not measured,
    # the findings that rest on them are withheld, and the report says why.
    coarse = next((n for n in sig.provenance.notes if n.startswith(COARSE_NOTE_PREFIX)), None)
    if coarse and not (no_ecg or bad_units or bad_photo):
        px_mm = coarse.partition("px_per_mm=")[2].split()[0] if "px_per_mm=" in coarse else "?"
        m.intervals, m.voltages, m.sokolow_lyon_uv = Intervals(), Voltages(), None
        dropped = sorted(f.code for f in findings.findings if f.group in COARSE_WITHHELD_GROUPS)
        findings.findings = [f for f in findings.findings if f.group not in COARSE_WITHHELD_GROUPS]
        # ST is re-read with the thresholds raised by one millimetre (~3 px at 3 px/mm): a 2-mm
        # elevation or depression is six pixels and shows; a 1-mm one is noise. What passes is
        # said to be approximate; the alert it raises is marked "check against the record".
        from cardiolens.layer4_findings.rules import _st_findings

        st_fs = FindingSet(findings=list(findings.findings))
        _st_findings(m, {**norms, "st_uv": coarse_st_thresholds(norms.get("st_uv", {}))}, st_fs,
                     patient=sig.patient)
        for f in st_fs.findings:
            if f.group == "ischemia":
                f.label_ru += " — по сжатому снимку, ориентировочно"
                f.label_uz += " — siqilgan surat bo'yicha, taxminiy"
                f.confidence = round(f.confidence * 0.8, 2)
                findings.findings.append(f)
        findings.findings.append(Finding(
            code="photo_coarse", group="quality",
            label_ru=f"Сжатый снимок (~{px_mm} пикс/мм, нужно от 8): ЧСС и ритм ориентировочны, "
                     "интервалы, ST и вольтаж не измеряются — для полного заключения нужен оригинал с камеры",
            label_uz=f"Siqilgan surat (~{px_mm} piksel/mm, kamida 8 kerak): YUT va ritm taxminiy, "
                     "intervallar, ST va voltaj o'lchanmaydi — to'liq xulosa uchun kameradan asl surat kerak",
            evidence=[Evidence(feature="px_per_mm", value=px_mm)], confidence=0.9))
        quality_ok = False       # mode B escalates; any alert is marked "check against the record"
        audit.append(f"[L2] coarse photo ({px_mm} px/mm, D170): intervals, ST and voltages not measured; "
                     f"withheld {dropped}")
    # A device-screen photo (D120): the scale is assumed, only the leads on the screen
    # exist and the window is ~2 s. Findings stay, the limitation is said in the report.
    screen = next((n for n in sig.provenance.notes if n.startswith("device screen photo")), None)
    if screen and not (no_ecg or bad_units or bad_photo):
        findings.findings.append(Finding(
            code="screen_photo_limited", group="quality",
            label_ru="Фото экрана прибора: масштаб принят по умолчанию (25 мм/с, 10 мм/мВ), видны не все отведения, "
                     "запись короткая — амплитуды и ST ориентировочны; для заключения нужна полная запись 12 отведений",
            label_uz="Qurilma ekrani surati: masshtab taxminiy (25 mm/s, 10 mm/mV), barcha tarmoqlar ko'rinmaydi, "
                     "yozuv qisqa — amplituda va ST taxminiy; xulosa uchun to'liq 12 tarmoqli yozuv kerak",
            evidence=[Evidence(feature="screen", value=screen)], confidence=0.9))
    if no_ecg:
        # D437: what raises the alert. Not on a photo, not where the file holds no data or ECGs a thousand times too small;
        # a few living leads may be small in a living patient: there the silence itself must be found
        silent_s = m.no_qrs_s or (sig.duration_s if int(living_leads(sig.signal).sum()) not in range(1, 6) and NO_QRS
                                  and not sig.provenance.digitized
                                  and sig.duration_s - sum(b - a for a, b in blank_s) >= NO_QRS_MIN_S else None)
        if silent_s is not None and _tiny_ecg(sig, hf_uv):
            silent_s = None
        findings.findings = [Finding(
            code="no_ecg_signal", group="quality",
            # D192: on a photo the electrodes are not the problem; the advice is about the shot.
            # D278: on a recording, the patient comes first (fine VF / asystole read as "no signal").
            label_ru=NO_TRACE_ON_PHOTO_RU if sig.provenance.digitized else
                     ("ЭКГ-сигнал не обнаружен (нет комплексов QRS ни в одном отведении). Если пациент без сознания — "
                      "сразу проверьте пульс: возможны асистолия или мелковолновая ФЖ; если в сознании — "
                      "проверьте электроды")
                     + (_UNITS_HINT_RU if sig.source in _FILE_SOURCES else ""),
            label_uz=NO_TRACE_ON_PHOTO_UZ if sig.provenance.digitized else
                     ("EKG signali aniqlanmadi (hech bir tarmoqda QRS yo'q). Bemor hushsiz bo'lsa — darhol pulsni "
                      "tekshiring: asistoliya yoki mayda to'lqinli qorinchalar fibrillyatsiyasi bo'lishi mumkin; "
                      "hushida bo'lsa — elektrodlarni tekshiring")
                     + (_UNITS_HINT_UZ if sig.source in _FILE_SOURCES else ""),
            evidence=[Evidence(feature="hf_peak_to_peak_uv", value=f"{hf_uv:.0f}"),
                      *([] if silent_s is None else _no_qrs_evidence(sig, silent_s))],
            confidence=0.95)]
        quality_ok = False
        audit.append("[L2] no ECG signal (8-40 Hz below threshold in every lead) — all findings and alerts withheld")
    # D281: the strict detector missed it, but half the leads show VF and the window was read as AF / flutter or
    # closed by a quality gate — the alert, not AF and not "no signal" (D277: 59 + 55 + 21 VT / VF windows).
    # D324: the "VF" waves are a 2nd / 3rd harmonic of a regular R train — a regular tachycardia (VT, flutter 2:1).
    # D323: the alarm stays (the same pattern is true VT on VFDB); only its wording says what is seen.
    vf_regular = (vf_on or vf_soft) and vf_is_harmonic(vf_mts, m.r_peaks_samples, sig.sampling_rate_hz)
    vf_regular_finding = Finding(
        code="ventricular_fibrillation", group="rhythm",
        label_ru="Правильная тахикардия: волны похожи на ФЖ, но комплексы идут ровным рядом — возможна ЖТ "
                 "(или трепетание предсердий 2:1). Немедленно оцените пациента (сознание, пульс); если пульса нет — "
                 "реанимация и дефибрилляция",
        label_uz="To'g'ri ritmli taxikardiya: to'lqinlar qorinchalar fibrillyatsiyasiga o'xshaydi, lekin "
                 "komplekslar bir tekis qatorda — JT bo'lishi mumkin (yoki bo'lmachalar titrashi 2:1). Bemorni zudlik "
                 "bilan baholang (hush, puls); puls bo'lmasa — reanimatsiya va defibrillyatsiya",
        evidence=[Evidence(feature="vf_pattern", value="regular_harmonic")],
        confidence=0.7 if vf_on else 0.5, critical=True)
    # D435: with the beats found the quality gate, which opened this one, stays shut: the alert must not go with it
    vf_gate = bool(findings.codes() & _VF_SOFT_GATES) or m.beats_by_repeat or m.no_qrs_s is not None
    if vf_soft and vf_regular and vf_gate:
        findings.findings.insert(0, vf_regular_finding)
        audit.append("[L4] regular tachycardia with VF-like harmonic waves: VT / VF to exclude (D324, soft tier)")
    elif vf_soft and vf_gate:
        findings.findings.insert(0, _possible_vf(f"{vf_soft_share(vf_mts):.2f} of leads"))
        audit.append("[L4] possible VF / polymorphic VT: soft VF tier over an AF / quality-gated window (D281)")
    elif not vf_on and (vf_from_s := _vf_in_a_window(raw, sig.sampling_rate_hz, m, findings)) is not None:
        findings.findings.insert(0, _possible_vf(f"5 s from {vf_from_s:g} s", vf_from_s))
        audit.append("[L4] possible VF / polymorphic VT: VF waves in half of the leads for 5 s, no even row of beats (D454)")
    if vf_on and vf_regular:
        findings.findings.insert(0, vf_regular_finding)
        audit.append("[L4] regular tachycardia with VF-like harmonic waves: VT / VF to exclude (D324)")
    elif vf_on:
        findings.findings.insert(0, Finding(
            code="ventricular_fibrillation", group="rhythm",
            label_ru="Фибрилляция / трепетание желудочков: хаотичные волны без комплексов QRS — немедленно оцените "
                     "пациента (сознание, пульс); если это не артефакт — реанимация и дефибрилляция",
            label_uz="Qorinchalar fibrillyatsiyasi / titrashi: QRS komplekssiz xaotik to'lqinlar — bemorni zudlik "
                     "bilan baholang (hush, puls); artefakt bo'lmasa — reanimatsiya va defibrillyatsiya",
            evidence=[Evidence(feature="vf_detector", value="leakage + spectrum, raw signal")],
            confidence=0.7, critical=True))
        audit.append("[L4] ventricular fibrillation / flutter pattern on the raw signal (D204)")
    if "ventricular_fibrillation" in findings.codes():                  # D454: one name for it, the graver one
        findings.findings = [f for f in findings.findings if f.evidence_map().get("seen_in") != "all_leads"]
    groundless = names_without_ground(m, norms, findings.codes())      # D434: after the VF gate, which some of them open
    if groundless:
        findings.findings = [f for f in findings.findings if f.code not in groundless]
        audit.append(f"[L4] at {m.heart_rate_bpm}/min dropped {sorted(groundless)}: named by arithmetic (D434)")
        named = None if findings.codes() & FAST_RHYTHM_NAMES else name_by_rate(m, norms, sig.patient)
        if named is not None:
            findings.findings.append(named)
    if not (no_ecg or bad_units):
        _child_svt(sig, m, norms, findings, audit)       # D441: after the VF gate, which silences it
        _svt_doubted_by_net(sig, m, norms, findings, audit)          # D445: after the VF gate too: never beside its alert
        _where_the_p_is(findings)
        if not bad_photo:                                # D442: after the SVT, whose own words ask for a VT; no numbers off a refused page
            _child_wide_tachycardia(sig, m, norms, findings, audit)
    if m.beats_by_repeat and not (no_ecg or bad_units):
        _read_by_repeat(sig, m, norms, findings, audit)
        if m.no_qrs_s is not None and not findings.codes() & {"wide_complex_tachycardia", "ventricular_tachycardia", "ventricular_fibrillation"}:
            findings.findings.append(_no_qrs_finding(sig, m))        # D437: fast, but within the norm of the age
    elif UNREAD_ALERT and _unread(sig, m, findings, longest_page) and not (no_ecg or bad_units):
        findings.findings.append(_no_qrs_finding(sig, m) if m.no_qrs_s is not None else Finding(
            code="rhythm_unread", group="quality",
            label_ru="Удары не распознаны, хотя сигнал есть: возможны очень частая тахикардия с широкими QRS, фибрилляция "
                     "желудочков или длинная пауза — сразу оцените пациента (сознание, пульс) и прочитайте ЭКГ сами",
            label_uz="Signal bor, lekin zarbalar aniqlanmadi: keng QRS li juda tez taxikardiya, qorinchalar fibrillyatsiyasi "
                     "yoki uzoq pauza bo'lishi mumkin — bemorni darhol baholang (hush, puls) va EKGni o'zingiz o'qing",
            evidence=[Evidence(feature="beats_found", value=str(len(m.r_peaks_samples or [])))], confidence=0.9, critical=True))
        audit.append("[L4] a signal with hardly a beat found: the reader is told (D435)")
    if "ventricular_fibrillation" in findings.codes():               # D429: no beat to read a delta wave on
        findings.findings = [f for f in findings.findings if f.code not in (POSSIBLE_WPW, POSSIBLE_SVT, POSSIBLE_JUNCTIONAL)]
    if m.unanswered_spikes_s is not None and not (no_ecg or bad_units):
        # what was named by the intervals between beats: the pauses are the pacemaker's, not a rhythm of the atria
        withheld = findings.codes() & _BY_INTERVALS
        findings.findings = [f for f in findings.findings if f.code not in withheld]
        findings.findings.append(Finding(
            code="pacing_without_answer", group="rhythm",
            label_ru=f"Импульсы стимулятора без ответа сердца {m.unanswered_spikes_s:.0f} с: после них нет комплексов QRS — возможна потеря "
                     "захвата; сразу проверьте пульс, затем работу стимулятора; если пациент в порядке — проверьте электроды",
            label_uz=f"{m.unanswered_spikes_s:.0f} s davomida stimulyator impulslariga yurak javobi yo'q: ulardan keyin QRS komplekslari yo'q — "
                     "qamrab olish yo'qolgan bo'lishi mumkin; darhol pulsni, keyin stimulyator ishini tekshiring; bemor yaxshi bo'lsa — "
                     "elektrodlarni tekshiring",
            evidence=[Evidence(feature="unanswered_spikes_s", value=f"{m.unanswered_spikes_s:.1f}")], confidence=0.7, critical=True))
        audit.append(f"[L4] pacing spikes without an answer for {m.unanswered_spikes_s} s (D439); withheld {sorted(withheld)}")
    if not (no_ecg or bad_units or bad_photo):
        _af_missed_by_net(sig, m, norms, findings, audit)        # D446: after all that names a rhythm or says it was not read; nothing reads it
    flat_s = max((b - a for a, b in blank_s), default=0.0)
    if NO_QRS and flat_s >= NO_QRS_MIN_S and not (no_ecg or bad_units):
        # D437: no alert, since a buffer that was not filled looks so; but it may not pass in silence
        findings.findings.append(Finding(
            code="flat_part", group="quality",
            label_ru=f"{flat_s:.0f} с записи — ровная линия во всех отведениях: в файле нет данных или сигнала не было; эта часть не "
                     "прочитана — сверьте с пациентом",
            label_uz=f"Yozuvning {flat_s:.0f} s qismi barcha tarmoqlarda tekis chiziq: faylda ma'lumot yo'q yoki signal bo'lmagan; bu qism "
                     "o'qilmadi — bemor holati bilan solishtiring",
            evidence=[Evidence(feature="flat_s", value=f"{flat_s:.1f}")], confidence=0.9))
        audit.append(f"[L2] {flat_s:.1f} s hold one value in every lead (D437)")
    # The recorder's own printed measurements against ours (scanner S3, TZ 18.6, D183). Advisory:
    # a mis-read digit in the header must not withhold our numbers, so it never gates.
    dev = sig.provenance.device_measurements
    if dev and not (no_ecg or bad_units or bad_photo):
        off = device_mismatches(m, dev)
        if off:
            findings.findings.append(Finding(
                code="device_mismatch", group="quality",
                label_ru="Наши измерения расходятся с распечатанными аппаратом: "
                         + "; ".join(f"{_DEV_RU[k]} {o:.0f} (аппарат {d})" for k, o, d in off)
                         + " — сверьте с записью",
                label_uz="O‘lchovlarimiz apparat chop etganidan farq qiladi: "
                         + "; ".join(f"{_DEV_UZ[k]} {o:.0f} (apparat {d})" for k, o, d in off)
                         + " — yozuv bilan solishtiring",
                evidence=[Evidence(feature=f"device_{k}", value=f"ours {o:.0f} / device {d}") for k, o, d in off],
                confidence=0.6))
            audit.append(f"[L2] device mismatch (D183): {[(k, round(o), d) for k, o, d in off]}")
    # Apply confidence calibration to each finding (TZ §13).
    for f in findings.findings:
        f.confidence = round(calibrator.apply(f.confidence), 3)
    audit.append(
        f"[L4] findings={[f.code for f in findings.findings]} "
        f"(calibrated T={calibrator.temperature})"
    )

    # Serial comparison against a prior ECG (TZ §8.4).
    serial: SerialComparison | None = None
    prior_id = sig.context.prior_ecg_id
    if prior is None and prior_id:
        # D193: the prior lives in memory until a restart; say so rather than skip silently.
        serial = serial_skipped(prior_id, "прошлый анализ не найден на сервере — сравнение не выполнено",
                                "oldingi tahlil serverda topilmadi — taqqoslash bajarilmadi")
    elif prior is not None and (no_ecg or bad_photo or bad_units or findings.codes() & {"rhythm_unread", LIMITED_READING}):
        photo = sig.provenance.digitized
        serial = serial_skipped(
            prior_id, ("текущий снимок распознан" if photo else "текущая ЭКГ прочитана") + " ненадёжно — сравнение не выполнено",
            ("joriy surat" if photo else "joriy EKG") + " ishonchsiz o'qildi — taqqoslash bajarilmadi")
    elif prior is not None and prior.findings.codes() & SERIAL_UNRELIABLE:
        serial = serial_skipped(prior_id, "прошлый снимок был распознан ненадёжно — сравнение не выполнено",
                                "oldingi surat ishonchsiz o'qilgan — taqqoslash bajarilmadi")
    elif prior is not None:
        serial = compare(findings, m, prior.findings, prior.measurements, prior_id=prior_id)
    if serial is not None:
        audit.append(f"[serial] deltas={[d.code for d in serial.deltas]} "
                     f"qtcΔ={serial.qtc_delta_ms} skipped={serial.skipped_ru is not None}")

    # Safety scan (TZ §10) — before interpretation, independent of LLM.
    # Two policies meet here. A record that is not an ECG (D108), off by a units factor
    # (D119) or a photo whose geometry or scale was not recovered (D114, D128) yields no
    # alert: nothing read off it is a measurement. Any other quality failure keeps its
    # alerts (recall first, TZ §10) and says so (scanner branch D97, now D135).
    hard_gate = no_ecg or bad_photo or bad_units
    _approximate_long_qt(sig, findings, audit)
    _photos_not_all_used(sig, findings, audit)
    _column_join(m, findings, audit)                       # D455
    _pr_unstable(sig, findings, audit)
    safety = scan_critical(findings, Measurements() if hard_gate else m)
    if not quality_ok and not hard_gate:
        for a in safety.alerts:
            if a.code in ("rhythm_unread", "pacing_without_answer"):      # their own words say what was not read
                continue
            a.unverified = True
            # D330: the quality caveat goes right after the alert's name, before a D327 hint
            a.label_ru = _before_hint(a.label_ru, " — сигнал низкого качества, проверить по записи", SLOW_HINT[0])
            a.label_uz = _before_hint(a.label_uz, " — signal sifati past, yozuv bo'yicha tekshiring", SLOW_HINT[1])
    if paper_speed_assumed(sig.provenance):
        _speed_assumed_alerts(safety, m)
    # New critical dynamics on serial comparison force escalation (TZ §8.4, §10).
    if serial is not None:
        for d in serial.deltas:
            if d.critical:
                safety.alerts.append(CriticalAlert(
                    code=f"serial_{d.code}", label_ru=d.label_ru, label_uz=d.label_uz,
                    reason="significant serial change", log_id=f"serial-{d.code}"))
                safety.audit_log.append(f"[serial] CRITICAL new/changed {d.code}")
    audit.extend(safety.audit_log)

    # Layer 5 — causal analysis (TZ §8).
    causal = analyze(findings, rule_base, sig.context)
    # Serial dynamics strengthen confidence (TZ §8.4).
    if serial is not None and serial.has_significant_change:
        causal.confidence = round(min(1.0, causal.confidence + 0.05), 3)
    audit.append(
        f"[L5] rules={causal.activated_rules} critical={causal.critical_flags} "
        f"implausible={causal.implausible_flags} conf={causal.confidence}"
    )

    # A signal digitised from a photo is no more certain than its digitisation
    # (ECG scanner SD-015): the overall confidence is capped by the scanner's.
    prov = sig.provenance
    if prov.digitized and prov.confidence is not None and causal.confidence > prov.confidence:
        audit.append(f"[L5] confidence {causal.confidence} capped by digitisation {prov.confidence}")
        causal.confidence = round(float(prov.confidence), 3)

    # Layer 6 — interpretation with mode policy (TZ §9, §2).
    requested_mode = mode or cfg.mode
    data = InterpretationInput(
        findings=findings, causal_graph=causal, measurements=m,
        # D195: the ticked symptoms stay out of the narrative's input.
        patient=sig.patient, context=sig.context.model_copy(update={"symptoms": [], "symptom_onset": None,
                                                                   "clinical_note": None}),
        mode=requested_mode,
        critical_labels=[(a.label_ru, a.label_uz) for a in safety.alerts],
        disclaimer_ru=cfg.disclaimers.ru, disclaimer_uz=cfg.disclaimers.uz,
    )
    report = interpret(
        data, safety, provider=provider or default_provider(llm=cfg.llm),
        min_overall=cfg.confidence.autonomous_min_overall, quality_ok=quality_ok,
        digitized=prov.digitized, screen=bool(screen),
    )
    audit.append(f"[L6] provider={report.mode} escalation={report.escalation_reason}")

    # D195: advice from the ticked symptoms; it only ever raises urgency.
    symptoms = sig.context.symptoms or []
    svt_rate = any(e.feature == "child_svt_rate" for f in findings.findings for e in f.evidence)          # D441
    advice = advise(symptoms, sig.context.symptom_onset, findings.codes() | ({"child_svt_rate"} if svt_rate else set()),
                    {f.code: _short_label(f) for f in findings.findings}) if symptoms else []
    if report.mode == "B" and set(symptoms) & ESCALATING:
        report.mode = "escalate"
        report.escalation_reason = "симптомы (боль в груди или обморок) — нужен просмотр врача"
    # D441: the false "artefact" beside every SVT was what sent it to a doctor; the mean confidence alone may let one through
    if report.mode == "B" and "supraventricular_tachycardia" in findings.codes():
        report.mode = "escalate"
        doubted = SVT_DOUBT_EVIDENCE in findings.by_code("supraventricular_tachycardia").evidence_map()
        report.escalation_reason = ("регулярная тахикардия, синусовая или суправентрикулярная" if doubted else
                                    "суправентрикулярная тахикардия") + " — нужен просмотр врача"
    elif report.mode == "B" and findings.codes() & {"possible_atrial_fibrillation", POSSIBLE_AF_FLUTTER}:   # D446: likewise, no longer "an artefact"
        report.mode = "escalate"
        report.escalation_reason = "возможна фибрилляция или трепетание предсердий — нужен просмотр врача"
    elif report.mode == "B" and svt_rate:
        report.mode = "escalate"
        report.escalation_reason = "частота наджелудочковой тахикардии у ребёнка — нужен просмотр врача"
    elif report.mode == "B" and "wide_qrs_tachycardia" in findings.codes():      # D442: its words say "urgently to a doctor"
        report.mode = "escalate"
        report.escalation_reason = "тахикардия с широкими QRS — нужен просмотр врача"
    if advice:
        audit.append(f"[symptoms] {symptoms} onset={sig.context.symptom_onset} advice={len(advice)}")

    return PipelineResult(
        signal=sig, measurements=m, findings=findings, causal_graph=causal,
        safety=safety, report=report, config=cfg, audit_log=audit, serial=serial,
        symptom_advice=advice,
    )


# D189: a gated photo keeps its rate when only its limb leads disagree and its lead-II
# strip holds together (ecgdig 360 images: 26 released, all within 5 % of the truth).
RATE_MIN_TEMPLATE_CONSISTENCY = 0.95
RATE_MIN_BEATS = 8


def limb_only_rate(sig: SignalRepresentation, m: Measurements, other_gate: bool,
                   lag_ms: float | None, max_lag_ms: float) -> float | None:
    """The rate a gated photo may still state (D189), or None.

    Only for a page the scanner read, gated for its limb leads alone (its own limb check, or Einthoven with the panels
    in time), or one read by its known form with its rows running into each other (D420), whose beats fall on the page's columns, whose
    QRS complexes look alike, with enough of them, and without the scanner's own doubt
    about the rhythm (RHYTHM_INCONSISTENT: rates 7 /min high from one extra beat)."""
    notes = sig.provenance.notes or []
    if other_gate or not (notes and notes[0].startswith(("ecgscan", KNOWN_PAGE_NOTE))):
        return None
    if lag_ms is not None and lag_ms >= max_lag_ms:
        return None
    if TWICE_NOTE in notes or RATES_DIFFER_NOTE in notes or any(n.startswith(HIDDEN_NOTE) for n in notes):       # the strip itself is in doubt
        return None
    warn = next((n for n in notes if n.startswith("warnings: ")), "")
    if "RHYTHM_INCONSISTENT" in warn or m.page_beat_agreement is not True:
        return None
    if (m.qrs_template_consistency or 0.0) < RATE_MIN_TEMPLATE_CONSISTENCY or len(m.r_peaks_samples) < RATE_MIN_BEATS:
        return None
    return m.heart_rate_bpm


# A file in mV read as µV is 1000x too small and looks like no ECG at all (D119).
PHOTO_MIN_QRS_MS = 55.0         # D186: a digitised QRS below this was not traced (true adult QRS >= 60)
# D420: rms of II - (I + III) over the largest of the three; our drawn sheets: read right 0.08-0.44, misread 0.56-1.01.
KNOWN_PAGE_MAX_LIMB_GAP = 0.5
PHOTO_LOW_RES_PX_PER_MM = 6.0   # D126: an unreliable photo below this asks for a closer shot sent as a file
# D192: retake advice by the reason a photo was gated (ru, uz).
RETAKE_TIPS = {
    "scale": (("снимите весь лист строго сверху, чтобы в кадр попали сетка и калибровочный импульс "
               "(прямоугольник в начале строки)"),
              ("varaqni to'liq, tepadan to'g'ri suratga oling: kadrda to'r va kalibrlash impulsi "
               "(qator boshidagi to'rtburchak) bo'lsin")),
    "flat": ("положите лист ровно, без изгибов, и держите камеру параллельно листу",
             "varaqni bukmasdan tekis qo'ying va kamerani varaqqa parallel tuting"),
    "grid": ("снимите при ровном свете, без вспышки и бликов; если есть файл или PDF с аппарата — пришлите его",
             ("bir tekis yorug'likda, chaqnoqsiz va yaltirashsiz suratga oling; apparatdan fayl yoki PDF bo'lsa — "
              "uni yuboring")),
    "rows": ("переснимать не нужно: пришлите файл или PDF с аппарата либо запишите ЭКГ с усилением 5 мм/мВ",
             "qayta suratga olish shart emas: apparatdan fayl yoki PDF yuboring yoki EKGni 5 mm/mV kuchaytirishda yozing"),
    "file": ("переснимать не нужно: пришлите файл или PDF с аппарата",
             "qayta suratga olish shart emas: apparatdan fayl yoki PDF yuboring"),
    "names": ("сверьте подписи отведений на листе: читаются только 12 стандартных",
              "varaqdagi tarmoq yozuvlarini tekshiring: faqat 12 ta standart tarmoq o'qiladi"),
    "whole": ("снимите весь лист так, чтобы ничто не закрывало кривую",
              "varaqni to'liq, egri chiziqni hech narsa to'smaydigan qilib suratga oling"),
    "sharp": ("снимите резко, при хорошем свете, чтобы весь лист был в кадре",
              "varaq butunlay kadrga tushadigan qilib, yaxshi yorug'likda, aniq suratga oling"),
}
NO_TRACE_ON_PHOTO_RU = ("Кривая ЭКГ на снимке не найдена — снимите весь лист резко и при хорошем свете; "
                        "бледная печать и ч/б копия читаются хуже, лучше оригинал или файл с аппарата")
NO_TRACE_ON_PHOTO_UZ = ("Suratda EKG egri chizig'i topilmadi — varaqni to'liq, aniq va yaxshi yorug'likda "
                        "suratga oling; xira bosma va oq-qora nusxa yomonroq o'qiladi, asl nusxa yoki "
                        "apparatdan fayl yaxshiroq")
# The scanner's coarse mode (D170) marks its signal with this provenance note:
# "coarse: px_per_mm=3.1". The finding groups that need a fine time or voltage scale.
COARSE_NOTE_PREFIX = "coarse:"
COARSE_WITHHELD_GROUPS = frozenset({"interval", "ischemia", "hypertrophy"})
COARSE_ST_MARGIN_UV = 100.0      # one millimetre on top of every ST threshold (provisional, D170)


def coarse_st_thresholds(st: dict, margin: float = COARSE_ST_MARGIN_UV) -> dict:
    """The ST thresholds for a compressed photo (D170): every significant level one
    millimetre higher, the 0.5-1 mm descriptor off (below what 3 px/mm resolves)."""
    out = dict(st)
    for key in ("elevation_significant", "depression_significant", "any_elevation_uv",
                "proportional_discordant_min_uv"):
        if out.get(key) is not None:
            out[key] = float(out[key]) + margin
    if isinstance(out.get("elevation_v2_v3"), dict):
        out["elevation_v2_v3"] = {k: float(v) + margin for k, v in out["elevation_v2_v3"].items()}
    out.pop("depression_minor", None)
    out.setdefault("any_elevation_uv", out.get("elevation_significant"))
    return out
RHYTHM_MIN_S = 5.0        # D259: the scanner's validate.rhythm_min_s — no lead this long, no rhythm strip
# D259: findings that rest on RR irregularity; on a page of 2.5-s columns the RR series is
# stitched across column edges and its irregularity is the digitisation's, not the heart's.
_IRREGULARITY_CODES = ("atrial_fibrillation", "possible_atrial_fibrillation", "atrial_flutter",
                       "irregular_rhythm", "sinus_arrhythmia", "sinus_pause", "rr_pause_af", "supraventricular_ectopy",
                       "atrial_bigeminy", "atrial_trigeminy", "ventricular_ectopy", "ventricular_bigeminy",
                       "ventricular_trigeminy", "ventricular_couplets")


IRREGULAR_PLAIN_RU, IRREGULAR_PLAIN_UZ = "Нерегулярный ритм", "Notekis ritm"
_IRREGULAR_DEFAULT_RU, _IRREGULAR_DEFAULT_UZ = "Нерегулярный ритм (исключить ФП)", "Notekis ritm (BF ni istisno qilish)"
# D390: AF / flutter already named — "(rule out AF)" next to them contradicts the report. Ectopy, sinus arrhythmia,
# pauses or AV blocks do NOT rule AF out (review: 20 PTB-XL records with a missed AF lost the hint) — not here.
_IRREGULARITY_EXPLAINED = frozenset({"atrial_fibrillation", "possible_atrial_fibrillation", "atrial_flutter",
                                     "rr_pause_af"})


def _irregular_wording(findings: FindingSet, audit: list[str]) -> None:
    """D390: "Irregular rhythm (rule out AF)" becomes plain "Irregular rhythm" when AF / possible AF / flutter is
    already named. Codes do not change; the D358 text stays."""
    f = findings.by_code("irregular_rhythm")
    if f is None or f.label_ru != _IRREGULAR_DEFAULT_RU or not findings.codes() & _IRREGULARITY_EXPLAINED:
        return
    f.label_ru, f.label_uz = IRREGULAR_PLAIN_RU, IRREGULAR_PLAIN_UZ
    audit.append("[L4] irregular rhythm: AF / flutter already named, '(rule out AF)' dropped (D390)")


def _withhold_rhythm_without_strip(sig: SignalRepresentation, findings: FindingSet, audit: list[str]) -> None:
    """D259: a digitised page with no lead >= RHYTHM_MIN_S (a plain 3x4 with no rhythm strip)
    names no rhythm from RR irregularity. Rate, VT / VF, AV block, pacing and morphology stay;
    a critical pause (the alert) stays."""
    windows = getattr(sig.provenance, "lead_windows", None)
    if not windows:
        return
    longest = max(b - a for a, b in windows.values())
    if longest >= RHYTHM_MIN_S:
        return
    dropped = [f.code for f in findings.findings if f.code in _IRREGULARITY_CODES and not f.critical]
    if dropped:
        # D364's note speaks of AF: it goes with the AF it was added to
        findings.findings = [f for f in findings.findings
                             if (f.code not in _IRREGULARITY_CODES or f.critical)
                             and not any(e.feature == "af_wide_note" for e in f.evidence)]
        audit.append(f"[L4] no lead >= {RHYTHM_MIN_S:.0f} s on the page (longest {longest:.1f} s): "
                     f"rhythm irregularity not assessed, withheld {dropped} (D259)")


def _possible_vf(seen: str, from_s: float | None = None) -> Finding:
    """D281: VF waves in a part of the leads; D454: for a part of the time, from the second ``from_s``."""
    where_ru = "в части отведений" if from_s is None else f"на отрезке {from_s:.0f}–{from_s + 5:.0f} с"
    where_uz = "ayrim tarmoqlarda" if from_s is None else f"{from_s:.0f}–{from_s + 5:.0f} s oralig'ida"
    return Finding(
        code="ventricular_fibrillation", group="rhythm",
        label_ru="Возможна фибрилляция желудочков / полиморфная ЖТ: хаотичные волны " + where_ru + " — немедленно "
                 "оцените пациента (сознание, пульс); если это не артефакт — реанимация и дефибрилляция",
        label_uz="Qorinchalar fibrillyatsiyasi / polimorf JT bo'lishi mumkin: " + where_uz + " xaotik to'lqinlar — "
                 "bemorni zudlik bilan baholang (hush, puls); artefakt bo'lmasa — reanimatsiya va defibrillyatsiya",
        evidence=[Evidence(feature="vf_detector", value=f"soft: {seen}")], confidence=0.5, critical=True)


WIDE_RUNS = VF_WINDOWS = WIDE_BEHIND_GATE = True      # D454: three ways a ventricular rhythm went by without an alert
_D454_MIN_AGE = 15.0
_D454_SILENT = frozenset({"ventricular_tachycardia", "wide_complex_tachycardia", "ventricular_fibrillation", "paced_rhythm", "pacemaker_said",
                           "wpw_preexcitation"})
_GATED_MIN_BEATS, _GATED_MIN_BPM, _GATED_RED_BPM, _GATED_MIN_QRS_MS = 8, 100.0, 140.0, 120.0


def _d454_applies(sig: SignalRepresentation, codes: set[str]) -> bool:
    """A recording of an adult (or of no stated age), not under pacing, no ventricular rhythm named yet."""
    age = sig.patient.age_years
    return not (sig.provenance.digitized or sig.context.pacemaker is True or codes & _D454_SILENT
                or (age is not None and age < _D454_MIN_AGE))


def _wide_runs(raw: SignalRepresentation, fs: float, m: Measurements, findings: FindingSet, audit: list[str]) -> None:
    """``raw``: the record as it came (the measuring band rounds wide and narrow beats alike); the beats are counted at ``fs``."""
    if not WIDE_RUNS or not _d454_applies(raw, findings.codes()):
        return
    beats = [round(r * raw.sampling_rate_hz / fs) for r in m.r_peaks_samples or []]
    runs = wide_runs(raw.signal, beats, raw.sampling_rate_hz, m.intervals.qrs_ms)
    if runs:
        findings.findings.append(wide_run_finding(runs))
        audit.append(f"[L4] run(s) of wide beats seen in all leads (start s, beats, rate): {runs} (D454)")


def _wide_and_fast_behind_the_gate(sig: SignalRepresentation, m: Measurements, codes: set[str]) -> Finding | None:
    """The complexes are too unlike each other to be read, but they are many, fast and wide: a ventricular rhythm until excluded.
    Red from 140 a minute, as everywhere; at 100-139 urgent without the red alert (the owner's word, D252 and D364)."""
    hr, qrs = m.heart_rate_bpm, m.intervals.qrs_ms
    if (not WIDE_BEHIND_GATE or not _d454_applies(sig, codes) or len(m.r_peaks_samples or []) < _GATED_MIN_BEATS
            or hr is None or hr < _GATED_MIN_BPM or qrs is None or qrs < _GATED_MIN_QRS_MS):
        return None
    red = hr >= _GATED_RED_BPM
    return Finding(
        code="wide_complex_tachycardia" if red else "wide_qrs_tachycardia", group="rhythm",
        label_ru=f"Частый ритм с широкими комплексами разной формы (ЧСС около {hr:.0f}/мин, QRS около {qrs:.0f} мс), остальное по "
                 "этой записи не прочитано — сразу оцените пациента и исключите желудочковую тахикардию",
        label_uz=f"Turli shakldagi keng kompleksli tez ritm (YUT taxminan {hr:.0f}/daq, QRS taxminan {qrs:.0f} ms), yozuvning qolgani "
                 "o'qilmadi — bemorni darhol baholang va ventrikulyar taxikardiyani istisno qiling",
        evidence=[Evidence(feature="heart_rate_bpm", value=str(hr)), Evidence(feature="qrs_ms", value=str(qrs)),
                  Evidence(feature="behind_quality_gate", value="1")], confidence=0.5, critical=red)


def _vf_in_a_window(raw: SignalRepresentation, fs: float, m: Measurements, findings: FindingSet) -> float | None:
    codes = {f.code for f in findings.findings if f.evidence_map().get("seen_in") != "all_leads"}     # its own run does not silence it
    if not VF_WINDOWS or not _d454_applies(raw, codes):
        return None
    return vf_window(raw.signal.astype("float64"), [r / fs for r in m.r_peaks_samples or []], raw.sampling_rate_hz)


_VF_SOFT_GATES = frozenset({"atrial_fibrillation", "possible_atrial_fibrillation", "atrial_flutter",
                            "poor_quality_signal", "no_ecg_signal"})   # D281
SHORT_WINDOW_S = 4.0     # D122: below this, one visible QRS bounds the rate instead of measuring it
SHORT_WINDOW_EDGE_S = 0.5
_FILE_SOURCES = {"csv", "edf"}
_UNITS_HINT_RU = "; для файла — проверьте единицы (мВ вместо мкВ)"
_UNITS_HINT_UZ = "; fayl uchun birliklarni tekshiring (µV o'rniga mV)"


BLANK_MIN_S = 1.0        # D437: so long every lead holds one value to the last bit: the file has no data there. A living or a dead
#                          heart is never written so, a buffer that was not filled is


def _blank_stretches(sig: SignalRepresentation) -> list[tuple[float, float]]:
    import numpy as np

    x, fs = np.asarray(sig.signal), sig.sampling_rate_hz
    if x.shape[-1] < 2:
        return []
    held = np.r_[0, (x[:, 1:] == x[:, :-1]).all(axis=0).astype(int), 0]
    turns = np.flatnonzero(np.diff(held))
    return [(i / fs, (j + 1) / fs) for i, j in zip(turns[::2].tolist(), turns[1::2].tolist(), strict=True) if j - i >= BLANK_MIN_S * fs]


TINY_ECG_UV = 8.0        # D437: a file in mV read as µV: complexes a thousand times too small (real ones: 3.7 at most) ...
TINY_ECG_SHARE = 6.0     # ... but they stand out of the rest this many times; the noise of a flat line does not (about 1.5)


def _tiny_ecg(sig: SignalRepresentation, hf_uv: float) -> bool:
    import numpy as np
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    from scipy.signal import butter, filtfilt

    if sig.source not in _FILE_SOURCES or not 0 < hf_uv < TINY_ECG_UV:
        return False
    fs, x = sig.sampling_rate_hz, np.nan_to_num(np.asarray(sig.signal, dtype=np.float64))
    b, a = butter(2, [8.0 / (fs / 2), min(40.0, fs / 2 - 1) / (fs / 2)], btype="band")
    y, w = filtfilt(b, a, x, axis=-1), max(3, int(0.12 * fs))
    size = (maximum_filter1d(y, w, axis=-1) - minimum_filter1d(y, w, axis=-1)).max(axis=0)
    return bool(np.percentile(size, 98) > TINY_ECG_SHARE * max(np.median(size), 1e-9))


def _hf_amplitude_uv(sig: SignalRepresentation) -> float:
    """Largest 8-40 Hz peak-to-peak (0.5-99.5 percentile) over the leads, µV (D108)."""
    import numpy as np
    from scipy.signal import butter, filtfilt

    fs = sig.sampling_rate_hz
    x = np.nan_to_num(np.asarray(sig.signal, dtype=np.float64))
    if x.shape[-1] < int(fs):
        return 0.0
    b, a = butter(2, [8.0 / (fs / 2), min(40.0, fs / 2 - 1) / (fs / 2)], btype="band")
    y = filtfilt(b, a, x, axis=-1)
    return float(np.max(np.percentile(y, 99.5, axis=-1) - np.percentile(y, 0.5, axis=-1)))


AF_PVC_RECHECK = True   # D106: accepted on the held-out check (fold 10 + Georgia g6-g11)

# D374: AF beside a ventricular bigeminy whose cycles are regular (D106 cannot judge it: every RR interval touches a PVC).
AF_BIGEMINY_WITHDRAW = True    # D374: thresholds from even ids; acceptance in DECISIONS D374
AF_BIG_BLOCK_SECOND = True     # D374: a withdrawn AF is not offered back by the AF model's second path
AF_BIG_CYCLE_CV = 0.08
AF_BIG_COUPL_CV = 0.08
AF_BIG_MIN_PAIRS = 4
AF_BIG_FLUTTER_BPM = 240       # D374: an atrial rate in the flutter range keeps the AF (norms: atrial_flutter_bpm low end);
                               # a slower one is the sinus P rate a bigeminy halves, not atrial activity against it


def bigeminy_cycles(rpeaks, pvc_idx) -> tuple[int, float | None, float | None]:
    """D374: over each "normal - PVC - normal" triple, the CV of the N-N cycle through the PVC and of the N-PVC
    coupling interval: (pairs, cycle CV, coupling CV); CVs are None under ``AF_BIG_MIN_PAIRS`` pairs."""
    import numpy as np

    r = np.asarray(rpeaks or [], dtype=float)
    pv = set(pvc_idx or [])
    cyc, cpl = [], []
    for i in sorted(pv):
        if 1 <= i < len(r) - 1 and i - 1 not in pv and i + 1 not in pv:
            cyc.append(r[i + 1] - r[i - 1])
            cpl.append(r[i] - r[i - 1])
    if len(cyc) < AF_BIG_MIN_PAIRS:
        return len(cyc), None, None
    def cv(v): return float(np.std(v) / (np.mean(v) + 1e-9))
    return len(cyc), cv(cyc), cv(cpl)


def _withdraw_af_on_bigeminy(m, findings: FindingSet, audit: list[str], cycles) -> bool:
    """D374: AF / possible AF is withdrawn beside a ventricular bigeminy with a regular cycle and coupling interval,
    unless f-waves (D359's index) or a flutter-range atrial rate are seen. True when it withdrew."""
    codes = findings.codes()
    if (not AF_BIGEMINY_WITHDRAW or "ventricular_bigeminy" not in codes
            or not codes & {"atrial_fibrillation", "possible_atrial_fibrillation"}):
        return False
    if ((m.atrial_rate_bpm is not None and m.atrial_rate_bpm >= AF_BIG_FLUTTER_BPM)
            or (m.fwave_index is not None and m.fwave_index >= AF_SAME_P_FWAVE_MAX)):
        return False
    n, c_cyc, c_cpl = cycles
    if c_cyc is None or c_cyc > AF_BIG_CYCLE_CV or c_cpl > AF_BIG_COUPL_CV:
        return False
    findings.findings = [x for x in findings.findings
                         if x.code not in ("atrial_fibrillation", "possible_atrial_fibrillation")]
    audit.append(f"[L4] AF withdrawn beside a ventricular bigeminy: {n} pairs, cycle CV {c_cyc:.3f}, "
                 f"coupling CV {c_cpl:.3f} (D374)")
    _qt_after_af_withdrawn(findings, audit)
    return True


# D358 / D359 / D361: thresholds chosen on even ids (D357 tuning); see DECISIONS D361 for the acceptance.
AF_SAME_P_WITHDRAW = True     # D361: accepted by the owner (27.11) with criterion 3 not met (3 / 761)
AF_SAME_P_SHARE = 0.60
AF_SAME_P_PR_IQR_S = 0.03
AF_SAME_P_SHAPE_II = 0.75
AF_SAME_P_SHAPE_V1 = 0.70
AF_SAME_P_FWAVE_MAX = 0.8      # D359: visible atrial activity (f-waves or an atrial rate) keeps the AF


SAME_P_RU = ("Нерегулярный ритм; перед большинством комплексов — одинаковый зубец P с постоянным PR: ФП не "
             "подтверждается; вероятны экстрасистолы или синусовая аритмия — проверьте по записи")
SAME_P_UZ = ("Notekis ritm; ko'pchilik komplekslar oldidan bir xil P tishi, PR o'zgarmas: BF tasdiqlanmaydi; "
             "ekstrasistolalar yoki sinus aritmiyasi ehtimoli — yozuv bo'yicha tekshiring")


def _withdraw_af_on_same_p(sig, m, findings: FindingSet, audit: list[str], cache: dict | None = None) -> bool:
    """D358: the same P wave at a constant PR before most QRS is not atrial fibrillation (extrasystoles or sinus
    arrhythmia made the rhythm irregular); AF / possible AF is withdrawn and the irregular rhythm says so.
    True when it withdrew. ``cache`` keeps the conducted-P features between the two calls (D361)."""
    if not AF_SAME_P_WITHDRAW or not findings.codes() & {"atrial_fibrillation", "possible_atrial_fibrillation"}:
        return False
    if m.atrial_rate_bpm is not None or (m.fwave_index is not None and m.fwave_index >= AF_SAME_P_FWAVE_MAX):
        return False               # D359: flutter waves or f-waves are seen — the "P" may be an F wave
    from cardiolens.layer3_measure.atrial_map import LEADS, conducted_p
    from cardiolens.layer3_measure.measure import cut_windows

    cache = {} if cache is None else cache
    if "f" not in cache:
        cache["f"] = conducted_p({ln: sig.lead(ln) for ln in LEADS if ln in sig.lead_names},
                                 m.r_peaks_samples or [], sig.sampling_rate_hz, cut_windows(sig))
    f = cache["f"]
    if (f is None or f["share"] < AF_SAME_P_SHARE or f["pr_iqr_s"] is None or f["pr_iqr_s"] > AF_SAME_P_PR_IQR_S
            or f["shape_ii"] is None or f["shape_ii"] < AF_SAME_P_SHAPE_II
            or f["shape_v1"] is None or f["shape_v1"] < AF_SAME_P_SHAPE_V1):
        return False
    findings.findings = [x for x in findings.findings
                         if x.code not in ("atrial_fibrillation", "possible_atrial_fibrillation")]
    ru, uz = SAME_P_RU, SAME_P_UZ
    irr = findings.by_code("irregular_rhythm")
    if irr is not None:
        irr.label_ru, irr.label_uz = ru, uz
    else:
        findings.findings.append(Finding(
            code="irregular_rhythm", group="rhythm", label_ru=ru, label_uz=uz,
            evidence=[Evidence(feature="conducted_p_share", value=f"{f['share']:.2f}"),
                      Evidence(feature="pr_iqr_ms", value=f"{f['pr_iqr_s'] * 1000:.0f}"),
                      Evidence(feature="p_shape_ii", value=f"{f['shape_ii']:.2f}")], confidence=0.6))
    audit.append(f"[L4] AF withdrawn: same P before {f['share']:.2f} of QRS, PR IQR {f['pr_iqr_s'] * 1000:.0f} ms, "
                 f"shape II {f['shape_ii']:.2f} V1 {f['shape_v1']:.2f} (D358)")
    _qt_after_af_withdrawn(findings, audit)
    _pr_after_af_withdrawn(sig, m, findings, audit)        # D371
    return True


AF_WITHDRAWN_PR = True        # D371


def _pr_after_af_withdrawn(sig, m, findings: FindingSet, audit: list[str], norms: dict | None = None) -> None:
    """D371: the PR rule stayed silent while AF was named — run it again, as for a regular rhythm, once AF is
    withdrawn. Not over a wide-complex tachycardia (its rule drops the AV-block-I name, rules.py)."""
    codes = findings.codes()
    if (not AF_WITHDRAWN_PR or codes & set(_PR_CODES) or codes & _VT_FAMILY
            or codes & {"atrial_fibrillation", "possible_atrial_fibrillation", "atrial_flutter"}):
        return
    if norms is None:
        norms = norms_for_patient(sig.patient.age_years, sig.patient.age_days)
    pr_findings(sig, m, norms, findings)
    added = sorted(findings.codes() & set(_PR_CODES))
    if "first_degree_av_block" in added and "rbbb" in findings.codes():      # D204 wording, as in the regular path
        for f in findings.findings:
            if (f.code in ("left_anterior_fascicular_block", "left_posterior_fascicular_block")
                    and "двухпучковая блокада" in f.label_ru and "трёхпучковая" not in f.label_ru):
                f.label_ru = f.label_ru.replace("двухпучковая блокада", "двухпучковая блокада и АВ-блокада I степени "
                                                "(«трёхпучковая» картина — риск полной блокады)", 1)
                f.label_uz = f.label_uz.replace("ikki tutamli blokada", "ikki tutamli blokada va I darajali AV blokada "
                                                "(«uch tutamli» ko'rinish)", 1)
    if added:
        audit.append(f"[L4] PR {m.intervals.pr_ms} ms assessed after the AF was withdrawn: {added} (D371)")


def _qt_after_af_withdrawn(findings: FindingSet, audit: list[str]) -> None:
    """D365: the QT rules ran while AF was still named — "QTc not assessable in AF" becomes a long QT with the same
    QTc (it was above the upper limit), and a long QT loses "approximate in AF"."""
    for i, f in enumerate(findings.findings):
        if f.code == "qtc_unreliable_af":
            ev = {e.feature: e.value for e in f.evidence}
            qtc, formula = ev.get("qtc_ms"), ev.get("formula")
            adj = "qrs_adjustment" in ev          # the same label as the long-QT rule's (rules.py)
            findings.findings[i] = Finding(
                code="long_qt", group="interval",
                label_ru=f"Удлинение QT (QTc {qtc} мс, {formula}" + (", с поправкой на широкий QRS" if adj else "") + ")",
                label_uz=f"QT uzayishi (QTc {qtc} ms, {formula}" + (", keng QRS uchun tuzatilgan" if adj else "") + ")",
                evidence=[e for e in f.evidence if e.feature != "af_long_min"], confidence=0.85)
            audit.append(f"[L4] QTc {qtc} ms assessed as in a regular rhythm after the AF was withdrawn (D365)")
        elif f.code == "long_qt":
            f.label_ru = f.label_ru.replace(", при ФП ориентировочно)", ")")
            f.label_uz = f.label_uz.replace(", BF da taxminiy)", ")")


AF_WIDE_NOTE = True              # D364
AF_BORDERLINE_NOTE = True        # D389: also at a borderline QRS 110-119 ms (accepted 2.12)
AF_BORDERLINE_QRS_MS = 110.0     # D389: the adult QRS norm's upper limit (intervals_ms.qrs), not tuned
_VT_FAMILY = frozenset({"ventricular_tachycardia", "wide_complex_tachycardia", "wide_qrs_tachycardia",
                        "ventricular_fibrillation"})


def _af_wide_note(m, norms: dict, findings: FindingSet, audit: list[str]) -> None:
    """D364: AF with wide QRS at >= 100/min keeps the AF and adds "urgent: rule out VT" (no red alert, as D252) — a
    wide irregular tachycardia is AF with a bundle-branch block or pre-excitation, or VT, until shown otherwise."""
    codes = findings.codes()
    hr, qrs = m.heart_rate_bpm, m.intervals.qrs_ms
    if (not AF_WIDE_NOTE or not codes & {"atrial_fibrillation", "possible_atrial_fibrillation"} or codes & _VT_FAMILY
            or norms.get("age_group") == "pediatric" or hr is None or qrs is None or hr < 100
            or qrs < (AF_BORDERLINE_QRS_MS if AF_BORDERLINE_NOTE else 120)):
        return
    if qrs >= 120:
        ru = (f"Нерегулярная тахикардия с широкими QRS (ЧСС {hr:.0f}/мин, QRS {qrs:.0f} мс): ФП с блокадой ножки или "
              f"предвозбуждением либо желудочковая тахикардия — срочно покажите врачу, исключите ЖТ")
        uz = (f"Keng QRS li notekis taxikardiya (YUT {hr:.0f}/daq, QRS {qrs:.0f} ms): oyoqcha blokadasi yoki "
              f"preeksitatsiya (WPW) bilan BF yoki qorincha taxikardiyasi — zudlik bilan shifokorga ko'rsating, "
              f"qorincha taxikardiyasini istisno qiling")
        tag = "D364"
    else:   # D389: borderline QRS 110-119 ms (a slow VT measured 110-112 ms was named AF, D384)
        ru = (f"Нерегулярная тахикардия с QRS на границе широкого (ЧСС {hr:.0f}/мин, QRS {qrs:.0f} мс): ФП с нарушением "
              f"внутрижелудочковой проводимости либо желудочковая тахикардия — срочно покажите врачу, исключите ЖТ")
        uz = (f"QRS kengligi chegarada bo'lgan notekis taxikardiya (YUT {hr:.0f}/daq, QRS {qrs:.0f} ms): qorincha ichi "
              f"o'tkazuvchanligi buzilishi bilan BF yoki qorincha taxikardiyasi — zudlik bilan shifokorga ko'rsating, "
              f"qorincha taxikardiyasini istisno qiling")
        tag = "D389"
    findings.findings.append(Finding(
        code="wide_qrs_tachycardia", group="rhythm", label_ru=ru, label_uz=uz,
        evidence=[Evidence(feature="heart_rate_bpm", value=f"{hr:.0f}"), Evidence(feature="qrs_ms", value=f"{qrs:.0f}"),
                  Evidence(feature="urgent", value="yes"), Evidence(feature="af_wide_note", value=tag)],
        confidence=0.6))
    audit.append(f"[L4] AF with QRS {qrs:.0f} ms at {hr:.0f}/min: urgent, rule out VT ({tag})")


AF_SLOW_NOTE = True              # D383


def _af_slow_note(m, norms: dict, findings: FindingSet, audit: list[str]) -> None:
    """D383: the D305 note ("rule out AV block II-III, check the P waves") on every AF / possible AF below the adult
    norm's rate (55/min), not only on the AF of the first rule — the second path and "possible AF" took AV blocks too
    (D382: half of Chapman 2AVB named AF). Same text and threshold as D305, adults only; never twice."""
    from cardiolens.layer4_findings.rules import _AF_SLOW_RU, _AF_SLOW_UZ

    bpm = norms.get("rhythm", {}).get("af_slow_av_block_note_bpm")
    hr = m.heart_rate_bpm
    if not AF_SLOW_NOTE or bpm is None or hr is None or hr >= float(bpm):
        return
    for f in findings.findings:
        if f.code in ("atrial_fibrillation", "possible_atrial_fibrillation") and _AF_SLOW_RU not in f.label_ru:
            f.label_ru += _AF_SLOW_RU
            f.label_uz += _AF_SLOW_UZ
            f.evidence.append(Evidence(feature="slow_af_note", value=f"{hr:.1f}"))
            audit.append(f"[L4] {f.code} at {hr:.1f}/min: D305 note added (D383)")


COMPLETE_BLOCK_P = True          # D392 accepted 3.12 (second lead, HR < 60); D391 alone was not (7 new false blocks)
COMPLETE_BLOCK_P_HR_MAX = 60.0   # D392: the escape rhythm of a complete block (clinical, not tuned)
COMPLETE_BLOCK_P_RATE_TOL = 0.10 # D392: the second lead's P rate within +-10 % of the best lead's
COMPLETE_BLOCK_P_PHOTO = True    # D391 (3): also on a digitised photo
_D391_LEADS = ("II", "V1", "III", "aVF")
# Names the block replaces (review D392: sinus arrhythmia / "irregular rhythm" read the dissociated P against the QRS).
_D391_REPLACED = ("sinus_rhythm", "sinus_bradycardia", "sinus_tachycardia", "sinus_arrhythmia", "irregular_rhythm",
                  "first_degree_av_block", "pr_borderline", "slow_wide_escape_rhythm")


def complete_block_p_features(trains: dict, rp500) -> dict | None:
    """D391 features over the longest P train of II / V1 / III / aVF (samples at 500 Hz): the D368 rule's (ratio, P
    without QRS, PR spread and share) and, between the first and last QRS, the P count, P without QRS and how widely
    those blocked P are spread over the R-R cycle (p90 - p10 of their place as a share of the cycle)."""
    import numpy as np

    fs = 500.0
    rp = np.asarray(rp500, int)
    best = None
    for ln in _D391_LEADS:
        if trains.get(ln) is not None and (best is None or len(trains[ln]) > len(trains[best])):
            best = ln
    if best is None or len(trains[best]) < 4 or len(rp) < 3:
        return None
    p = np.asarray(trains[best], int)
    prs = [(q - p[(p < q - 0.08 * fs) & (p > q - 0.45 * fs)].max()) / fs
           for q in rp if ((p < q - 0.08 * fs) & (p > q - 0.45 * fs)).any()]
    blocked = sum(1 for t in p if t < rp.max() and (rp[rp > t][0] - t) / fs > 0.45)
    ps = p[(p > rp[0]) & (p < rp[-1])]
    rr = np.diff(rp)
    nxt = np.array([(rp[rp > t][0] - t) / fs for t in ps])
    bl = ps[nxt > 0.45] if ps.size else ps
    i = np.searchsorted(rp, bl) - 1
    phase = (bl - rp[i]) / rr[i]
    return {"lead": best, "ratio": float(np.median(np.diff(rp)) / np.median(np.diff(p))),
            "blocked": int(blocked), "pr_share": len(prs) / len(rp),
            "pr_iqr": float(np.subtract(*np.percentile(prs, [75, 25]))) if len(prs) >= 3 else None,
            "n_span": int(ps.size), "blocked_span": int(bl.size),
            "spread": float(np.subtract(*np.percentile(phase, [90, 10]))) if bl.size >= 2 else None,
            "p_rate": 60.0 * fs / float(np.median(np.diff(p)))}


def complete_block_p_fires(f: dict | None) -> bool:
    """D391 thresholds (chosen on even ids, frozen): the D368 "complete" branch, >= 6 P and >= 3 P without QRS
    between the first and last QRS, and the blocked P spread over >= 0.2 of the R-R cycle."""
    if not f or f["blocked"] < 2 or f["ratio"] < 1.1:
        return False
    if not (f["pr_iqr"] is None or f["pr_iqr"] > 0.08 or f["pr_share"] < 0.5):
        return False
    return f["n_span"] >= 6 and f["blocked_span"] >= 3 and (f["spread"] or 0.0) >= 0.2


def complete_block_p_confirmed(trains: dict, rp500, hr: float | None) -> tuple[dict, str] | None:
    """D392: the D391 rule on the best lead, confirmed by a second lead whose P train (>= 4 P) runs at the same rate
    (+-10 %) with >= 2 P without a QRS, at a ventricular rate below 60/min. Returns (features, second lead) or None."""
    if hr is None or hr >= COMPLETE_BLOCK_P_HR_MAX:
        return None
    f = complete_block_p_features(trains, rp500)
    if not complete_block_p_fires(f):
        return None
    for ln in _D391_LEADS:
        t = trains.get(ln)
        if ln == f["lead"] or t is None or len(t) < 4:
            continue
        g = complete_block_p_features({ln: t}, rp500)
        if g and abs(g["p_rate"] / f["p_rate"] - 1.0) <= COMPLETE_BLOCK_P_RATE_TOL and g["blocked_span"] >= 2:
            return f, ln
    return None


def _complete_block_by_p(sig, m, norms: dict, findings: FindingSet, audit: list[str]) -> None:
    """D391: complete AV block when a regular P train runs on its own — P without a QRS that pass through the whole
    R-R cycle (a T / U hump keeps one place). Adults; not under a pacemaker, flutter or a possible AF; under AF only
    below 50/min, and then the AF is withdrawn (the P train is regular)."""
    import numpy as np

    from cardiolens.layer3_measure import p_resid

    codes = findings.codes()
    hr = m.heart_rate_bpm
    if (not COMPLETE_BLOCK_P or "complete_av_block" in codes or norms.get("age_group") == "pediatric"
            or (sig.provenance.digitized and not COMPLETE_BLOCK_P_PHOTO)
            or codes & {"paced_rhythm", "atrial_flutter", "possible_atrial_fibrillation"}
            or ("atrial_fibrillation" in codes and (hr is None or hr >= 50))
            or len(m.r_peaks_samples or []) < 3 or not p_resid.available()):
        return
    fs = float(sig.sampling_rate_hz)
    rp500 = (np.asarray(m.r_peaks_samples, int) * (p_resid.FS / fs)).astype(int)
    trains = {ln: p_resid.p_train(np.asarray(sig.lead(ln), float), fs, rp500)
              for ln in _D391_LEADS if ln in sig.lead_names}
    hit = complete_block_p_confirmed(trains, rp500, hr)
    if hit is None:
        return
    f, second = hit
    dropped = [x.code for x in findings.findings if x.code in _D391_REPLACED + ("atrial_fibrillation",)]
    findings.findings = [x for x in findings.findings if x.code not in _D391_REPLACED + ("atrial_fibrillation",)]
    if "atrial_fibrillation" in dropped:
        _qt_after_af_withdrawn(findings, audit)
    findings.findings.append(Finding(
        code="complete_av_block", group="rhythm",
        label_ru="Полная АВ-блокада (зубцы P идут своим ритмом, не связаны с QRS)",
        label_uz="To'liq AV blokada (P tishchalari o'z ritmida, QRS bilan bog'lanmagan)",
        evidence=[Evidence(feature="p_dissociation", value="D392"),
                  Evidence(feature="atrial_rate_bpm", value=f"{f['p_rate']:.0f}"),
                  Evidence(feature="ventricular_rate_bpm", value=f"{hr:.0f}" if hr is not None else "?"),
                  Evidence(feature="blocked_p_spread", value=f"{f['spread']:.2f}")],
        confidence=0.7))
    audit.append(f"[L4] complete AV block by the P train in {f['lead']} (and {second}): P {f['p_rate']:.0f}/min, "
                 f"{f['blocked_span']} P without QRS over {f['spread']:.2f} of the cycle; replaced {dropped} (D391/D392)")


MOBITZ1_P = True                  # D395: accepted 4.12 with HR < 90 (D394 alone was not: 4 false on fast AF)
MOBITZ1_LEADS = ("II", "V1", "III", "aVF")   # D394: an event in at least two of them
MOBITZ1_MIN_LEADS = 2
MOBITZ1_PAUSE = (1.25, 2.2)       # D394: the pause, in medians of RR
MOBITZ1_PR_S = (0.08, 0.45)       # D394: PR = the latest P this far before the R
MOBITZ1_PR_DROP_S = 0.04          # D394: PR before the pause minus PR after it
MOBITZ1_PP_TOL = 0.2              # D394: the two P-P around the blocked P differ by at most this share of their mean
MOBITZ1_PROG_TOL_S = 0.01         # D394: PR before the pause not shorter than the one before it
MOBITZ1_HR_MAX = 90.0             # D395 (owner): the 4 false Mobitz I on AF in D394 were at HR 95-141
_BLOCK_NAMED = ("complete_av_block", "probable_av_block_2to1")
_D394_REPLACED = ("atrial_fibrillation", "possible_atrial_fibrillation", "irregular_rhythm", "sinus_arrhythmia",
                  "sinus_bradycardia")


def wenckebach_events(det, rp500) -> int:
    """D394: Wenckebach events in one lead. A pause of 1.25-2.2 median RR holding exactly one P with no QRS within
    0.45 s; the PR before the pause longer than the PR after it by >= 40 ms and not shorter than the PR before it;
    the P-P before and after the blocked P within 20 % of their mean. ``det`` and ``rp500``: samples at 500 Hz."""
    import numpy as np

    if det is None or len(det) == 0 or len(rp500) < 4:
        return 0
    rp = np.asarray(rp500, float) / 500.0
    p = np.sort(np.asarray(det, float)) / 500.0
    lo, hi = MOBITZ1_PR_S
    pr = np.full(rp.size, np.nan)
    pt = np.full(rp.size, np.nan)
    for j, r in enumerate(rp):
        c = p[(p <= r - lo) & (p >= r - hi)]
        if c.size:
            pr[j], pt[j] = r - c[-1], c[-1]
    rr = np.diff(rp)
    med = float(np.median(rr))
    n = 0
    for i, d in enumerate(rr):
        if not (MOBITZ1_PAUSE[0] * med <= d <= MOBITZ1_PAUSE[1] * med):
            continue
        if not (np.isfinite(pr[i]) and np.isfinite(pr[i + 1])) or pr[i] - pr[i + 1] < MOBITZ1_PR_DROP_S:
            continue
        blk = p[(p > rp[i] + 0.12) & (p < rp[i + 1] - hi)]
        if blk.size != 1:
            continue
        pp1, pp2 = blk[0] - pt[i], pt[i + 1] - blk[0]
        if abs(pp1 - pp2) > MOBITZ1_PP_TOL * (pp1 + pp2) / 2:
            continue
        if i >= 1 and np.isfinite(pr[i - 1]) and pr[i] < pr[i - 1] - MOBITZ1_PROG_TOL_S:
            continue
        n += 1
    return n


AVB2_BY_P = True                  # D432: accepted 27.12: grouped beats (3:2) and 2:1 seen in V1
GROUPED_PP_TOL = 0.15             # D432: the P-P before the last conducted beat equals the P-P around the blocked P
GROUPED_MIN_EVENTS = 2            # D432: events in the four leads together
TWO_P_MERGE_S = 0.06              # D432: detections of different leads this close are one P
TWO_P_MID_TOL = 0.05              # D432: the extra P lies at 0.5 +- this of the way between two conducted P
TWO_P_PR_TOL_S = 0.03             # D432: the PR of the two beats is the same (else not a fixed 2:1)
TWO_P_SHARE = 0.5                 # D432: share of the RR intervals


def _conducted_p(p, rp):
    """PR and the time of the conducted P (the latest one 80-450 ms before the R) of every beat, s; nan without one."""
    import numpy as np

    lo, hi = MOBITZ1_PR_S
    pr, pt = np.full(rp.size, np.nan), np.full(rp.size, np.nan)
    for j, r in enumerate(rp):
        c = p[(p <= r - lo) & (p >= r - hi)]
        if c.size:
            pr[j], pt[j] = r - c[-1], c[-1]
    return pr, pt


def grouped_events(det, rp500) -> int:
    """D432: Wenckebach events when every second or third P is blocked. There the pause itself is the median RR, so
    it is measured against the short RR; in return the P-P before the last conducted beat must be the same too
    (an early atrial or ventricular beat breaks it). Else as ``wenckebach_events``."""
    import numpy as np

    if det is None or len(det) == 0 or len(rp500) < 4:
        return 0
    rp, p = np.asarray(rp500, float) / 500.0, np.sort(np.asarray(det, float)) / 500.0
    pr, pt = _conducted_p(p, rp)
    rr = np.diff(rp)
    short = float(np.median(rr[rr <= np.median(rr)]))
    n = 0
    for i in range(1, rr.size):
        if not (MOBITZ1_PAUSE[0] * short <= rr[i] <= MOBITZ1_PAUSE[1] * short):
            continue
        if not np.isfinite(pt[i - 1:i + 2]).all() or pr[i] - pr[i + 1] < MOBITZ1_PR_DROP_S:
            continue
        blk = p[(p > rp[i] + 0.12) & (p < rp[i + 1] - MOBITZ1_PR_S[1])]
        if blk.size != 1 or pr[i] < pr[i - 1] - MOBITZ1_PROG_TOL_S:
            continue
        a, b = blk[0] - pt[i], pt[i + 1] - blk[0]
        pp = (a + b) / 2
        if abs(a - b) <= MOBITZ1_PP_TOL * pp and abs(pt[i] - pt[i - 1] - pp) <= GROUPED_PP_TOL * pp:
            n += 1
    return n


def two_p_share_by_detector(dets: dict, rp500) -> float:
    """D432: share of RR intervals with one more P midway between two conducted P. ``dets``: detections by lead. The
    conducted P are seen in two leads; the extra one in V1 (a T taken for a P shows in the limb leads, in several at
    once)."""
    import numpy as np

    rp = np.asarray(rp500, float) / 500.0
    groups: list[tuple[list[float], set[str]]] = []
    for t, ln in sorted((x / 500.0, ln) for ln, d in dets.items() if d is not None for x in d):
        if groups and t - groups[-1][0][-1] <= TWO_P_MERGE_S:
            groups[-1][0].append(t)
            groups[-1][1].add(ln)
        else:
            groups.append(([t], {ln}))
    seen = [(float(np.median(t)), leads) for t, leads in groups]
    pr, pt = _conducted_p(np.array([t for t, leads in seen if len(leads) >= 2]), rp)
    extra = np.array([t for t, leads in seen if "V1" in leads])
    if rp.size < 4 or extra.size == 0:
        return 0.0
    ok = 0
    for i in range(rp.size - 1):
        if not np.isfinite(pt[i:i + 2]).all() or abs(pr[i] - pr[i + 1]) > TWO_P_PR_TOL_S:
            continue
        x = extra[(extra > rp[i] + 0.12) & (extra < pt[i + 1] - 0.2)]
        ok += bool((np.abs((x - pt[i]) / (pt[i + 1] - pt[i]) - 0.5) <= TWO_P_MID_TOL).any())
    return ok / (rp.size - 1)


def _two_p_by_detector(sig, m, norms: dict, codes: set[str]) -> float | None:
    """D432: 2:1 when lead II alone does not show it. Adults, device records, no Mobitz I named, no pacemaker."""
    import numpy as np

    from cardiolens.layer3_measure import p_resid

    if (not AVB2_BY_P or norms.get("age_group") == "pediatric" or sig.provenance.digitized
            or codes & {"second_degree_av_block_mobitz1", "paced_rhythm", "pacemaker_said", "atrial_flutter"}
            or len(m.r_peaks_samples or []) < 4 or not p_resid.available()):
        return None
    fs = float(sig.sampling_rate_hz)
    rp500 = (np.asarray(m.r_peaks_samples, int) * (p_resid.FS / fs)).astype(int)
    share = two_p_share_by_detector({ln: p_resid.p_raw(np.asarray(sig.lead(ln), float), fs, rp500)
                                     for ln in MOBITZ1_LEADS if ln in sig.lead_names}, rp500)
    return share if share >= TWO_P_SHARE else None


def _mobitz1_by_p(sig, m, norms: dict, findings: FindingSet, audit: list[str]) -> None:
    """D394: second-degree AV block Mobitz I when Wenckebach events (see ``wenckebach_events``) are seen in at least
    two of II / V1 / III / aVF. Adults; device records (on a photo these leads are 2.5 s); not under a pacemaker, with
    flutter or a VT-family code; never where a complete or 2:1 block is named (that critical alert stays);
    D395: only below 90/min (faster, AF made the same pattern). D432: else two ``grouped_events`` in the four leads
    together, one lead is enough for them."""
    import numpy as np

    from cardiolens.layer3_measure import p_resid

    codes = findings.codes()
    if (not MOBITZ1_P or norms.get("age_group") == "pediatric" or sig.provenance.digitized
            or codes & {"paced_rhythm", "atrial_flutter"} or codes & _VT_FAMILY or codes & set(_BLOCK_NAMED)
            or len(m.r_peaks_samples or []) < 4 or not p_resid.available()
            or m.heart_rate_bpm is None or m.heart_rate_bpm >= MOBITZ1_HR_MAX):
        return
    fs = float(sig.sampling_rate_hz)
    rp500 = (np.asarray(m.r_peaks_samples, int) * (p_resid.FS / fs)).astype(int)
    dets = {ln: p_resid.p_raw(np.asarray(sig.lead(ln), float), fs, rp500)
            for ln in MOBITZ1_LEADS if ln in sig.lead_names}
    got = {ln: k for ln, d in dets.items() if (k := wenckebach_events(d, rp500))}
    rule = "D394"
    if len(got) < MOBITZ1_MIN_LEADS:
        got = ({ln: k for ln, d in dets.items() if (k := grouped_events(d, rp500))}
               if AVB2_BY_P and "pacemaker_said" not in codes else {})
        rule = "D432"
        if sum(got.values()) < GROUPED_MIN_EVENTS:
            return
    # D432: pairs of beats on an even P-P are no early atrial beats
    replaced = {*_D394_REPLACED, "atrial_bigeminy", "atrial_trigeminy"} if rule == "D432" else set(_D394_REPLACED)
    dropped = [x.code for x in findings.findings if x.code in replaced]
    findings.findings = [x for x in findings.findings if x.code not in replaced]
    if "atrial_fibrillation" in dropped:
        _qt_after_af_withdrawn(findings, audit)
    findings.findings.append(Finding(
        code="second_degree_av_block_mobitz1", group="rhythm",
        # D396: "probably" and "check the strip": Mobitz II (a pacing indication) was named Mobitz I 4 times in 93
        # MIMIC machine labels (review D395).
        label_ru="АВ-блокада II степени, вероятно Мобитц I (Венкебах): PR удлиняется до выпадения QRS — сверьте с "
                 "лентой ритма, исключите Мобитц II",
        label_uz="II darajali AV blokada, ehtimol Mobits I (Venkebax): PR QRS tushib qolguncha uzayadi — ritm lentasi "
                 "bilan solishtiring, Mobits II ni istisno qiling",
        evidence=[Evidence(feature="wenckebach_events", value=rule)]
        + [Evidence(feature=f"wenckebach_events_{ln}", value=str(k)) for ln, k in got.items()],
        confidence=0.6))
    if "atrial_fibrillation" in dropped or "possible_atrial_fibrillation" in dropped:
        _pr_after_af_withdrawn(sig, m, findings, audit, norms)     # D371: the PR rule was silent while AF was named
    audit.append("[L4] Mobitz I: Wenckebach events " + ", ".join(f"{ln} {k}" for ln, k in got.items())
                 + f"; dropped {dropped} ({rule})")


AF_P_BEFORE_QRS = True            # D393
AF_P_LEADS = ("II", "V1")         # D393: both
AF_P_SHARE = 0.8                  # D393: share of QRS (after the first) with a P 80-350 ms before
AF_P_PR_IQR_MS = 25.0             # D393: IQR of those PR
AF_P_WINDOW_S = (0.08, 0.35)
_AF_CODES = ("atrial_fibrillation", "possible_atrial_fibrillation")


def p_before_qrs(det, rp500) -> tuple[float, float] | None:
    """D393: share of QRS (after the first) with a P detection 80-350 ms before the R, and the IQR of those PR (ms;
    inf when fewer than 3). ``det`` and ``rp500``: samples at 500 Hz. None with fewer than 4 QRS or no detections."""
    import numpy as np

    d = np.asarray(det if det is not None else [], int)
    rp = np.asarray(rp500, int)
    if rp.size < 4 or d.size == 0:
        return None
    lo, hi = (v * 500 for v in AF_P_WINDOW_S)
    prs = []
    for q in rp[1:]:
        w = d[(d >= q - hi) & (d <= q - lo)]
        if w.size:
            prs.append((q - w.max()) * 2.0)
    iqr = float(np.subtract(*np.percentile(prs, [75, 25]))) if len(prs) >= 3 else float("inf")
    return len(prs) / (rp.size - 1), iqr


def _af_withdrawn_by_p(sig, m, norms: dict, findings: FindingSet, audit: list[str]) -> None:
    """D393: AF / possible AF is withdrawn when a P with a constant PR precedes nearly every QRS in both II and V1 —
    frequent atrial ectopy or an atrial tachycardia with variable conduction. Adults; device records (on a photo V1
    is 2.5 s); not under a pacemaker or with flutter named."""
    import numpy as np

    from cardiolens.layer3_measure import p_resid

    codes = findings.codes()
    if (not AF_P_BEFORE_QRS or not codes & set(_AF_CODES) or norms.get("age_group") == "pediatric"
            or sig.provenance.digitized or codes & {"paced_rhythm", "atrial_flutter"} or codes & _VT_FAMILY
            or len(m.r_peaks_samples or []) < 4 or not all(ln in sig.lead_names for ln in AF_P_LEADS)
            or not p_resid.available()):
        return
    fs = float(sig.sampling_rate_hz)
    rp500 = (np.asarray(m.r_peaks_samples, int) * (p_resid.FS / fs)).astype(int)
    got = {}
    for ln in AF_P_LEADS:
        v = p_before_qrs(p_resid.p_raw(np.asarray(sig.lead(ln), float), fs, rp500), rp500)
        if v is None or v[0] < AF_P_SHARE or v[1] > AF_P_PR_IQR_MS:
            return
        got[ln] = v
    # The new finding says the rhythm is irregular: "irregular rhythm (rule out AF)" next to it would contradict it.
    gone = _AF_CODES + ("irregular_rhythm",)
    dropped = [x.code for x in findings.findings if x.code in gone]
    findings.findings = [x for x in findings.findings if x.code not in gone]
    if "atrial_fibrillation" in dropped:
        _qt_after_af_withdrawn(findings, audit)
    slow = m.heart_rate_bpm is not None and m.heart_rate_bpm < 60
    findings.findings.append(Finding(
        code="irregular_rhythm_p_before_qrs", group="rhythm",
        label_ru="Ритм нерегулярный, но почти перед каждым QRS есть зубец P с постоянным PR — скорее не ФП: частые "
                 "предсердные экстрасистолы или предсердная тахикардия с переменным проведением"
                 + ("; при редком ритме исключите АВ-блокаду II степени" if slow else ""),
        label_uz="Ritm notekis, lekin deyarli har bir QRS oldidan doimiy PR bilan P tishchasi bor — ehtimol BF emas: "
                 "tez-tez bo'lmacha ekstrasistolalari yoki o'zgaruvchan o'tkazuvchanlikli bo'lmacha taxikardiyasi"
                 + ("; siyrak ritmda II darajali AV blokadani istisno qiling" if slow else ""),
        evidence=[Evidence(feature=f"p_before_qrs_{ln}", value=f"{s_:.2f}") for ln, (s_, _) in got.items()]
        + [Evidence(feature=f"pr_iqr_ms_{ln}", value=f"{i_:.0f}") for ln, (_, i_) in got.items()],
        confidence=0.6))
    _pr_after_af_withdrawn(sig, m, findings, audit, norms)     # D371: the PR rule was silent while AF was named
    audit.append("[L4] AF withdrawn: P before " + ", ".join(f"{ln} {s_:.2f} (PR IQR {i_:.0f} ms)"
                                                           for ln, (s_, i_) in got.items()) + f"; dropped {dropped} (D393)")


AF_NET_WITHDRAW = False         # D426: not accepted (true AF lost: Georgia 1.4 %, PTB-XL 2.4 %; the limit was 1 %)
AF_NET_EVIDENCE = "af_net_p"
AF_NET_MIN_P = 0.08             # D426: below it the AF is withdrawn; chosen on Chapman / PTB-XL records kept for tuning


def _af_withdrawn_by_net(sig, m, norms: dict, findings: FindingSet, audit: list[str]) -> None:
    """D426: AF / possible AF is withdrawn when the network over the 12 leads sees neither AF nor flutter — escape beats,
    AV block II, a sinus arrest or an atrial tachycardia made the rhythm irregular. It names nothing in its place: the
    rhythm stays "irregular, check the P waves". Not for children, under a pacemaker, with flutter, or beside a wide-QRS
    tachycardia (its urgent text speaks of the AF)."""
    from cardiolens.ml.af_check import af_net_probability

    codes = findings.codes()
    if (not AF_NET_WITHDRAW or not codes & set(_AF_CODES) or norms.get("age_group") == "pediatric"
            or codes & {"paced_rhythm", "atrial_flutter"} or codes & _VT_FAMILY):
        return
    p = af_net_probability(sig)
    if p is None or not p < AF_NET_MIN_P:          # NaN keeps the AF too
        return
    dropped = sorted(codes & set(_AF_CODES))
    findings.findings = [x for x in findings.findings if x.code not in _AF_CODES]
    if "atrial_fibrillation" in dropped:
        _qt_after_af_withdrawn(findings, audit)
        if not findings.codes() & {"complete_av_block", "slow_wide_escape_rhythm"}:      # both silent while AF was named
            av_dissociation_findings(m, norms, findings, is_pediatric=False)
    ru = ("Нерегулярный ритм: автоматически фибрилляция предсердий не подтверждена — проверьте зубцы P. Если их нет, "
          "вероятны ФП или трепетание, реже выскальзывающий ритм; если есть — экстрасистолы, предсердная тахикардия, выскальзывающие комплексы; исключите "
          "АВ-блокаду II–III степени")
    uz = ("Notekis ritm: bo'lmachalar fibrillyatsiyasi avtomatik tasdiqlanmadi — P tishchalarini tekshiring. Ular bo'lmasa, "
          "BF yoki bo'lmachalar titrashi, kamroq qutqaruvchi ritm ehtimoli bor; bo'lsa — ekstrasistolalar, bo'lmacha taxikardiyasi, qutqaruvchi "
          "komplekslar; II–III darajali AV blokadani istisno qiling")
    if "complete_av_block" in findings.codes():      # named with its alert: nothing left to search for
        ru, uz = "Нерегулярный ритм", "Notekis ritm"
    ev = Evidence(feature=AF_NET_EVIDENCE, value=f"{p:.3f}")
    irr = findings.by_code("irregular_rhythm")
    if irr is not None:
        irr.label_ru, irr.label_uz = ru, uz
        irr.evidence.append(ev)
    else:
        findings.findings.append(Finding(code="irregular_rhythm", group="rhythm", label_ru=ru, label_uz=uz, evidence=[ev],
                                         confidence=0.6))
    _pr_after_af_withdrawn(sig, m, findings, audit, norms)
    audit.append(f"[L4] AF withdrawn: network P(AF / flutter) {p:.3f} < {AF_NET_MIN_P:g}; dropped {dropped} (D426)")


AF_NET_DOUBT = True             # D427
_AF_SURE_RU = "Фибрилляция предсердий (нерегулярный ритм, отсутствие P)"
_AF_SURE_UZ = "Bo'lmachalar fibrillyatsiyasi (notekis ritm, P yo'q)"


def _af_doubt_label(ru: str, uz: str) -> tuple[str, str]:
    """The AF's label as a possible AF. What the site had added to it is kept in its place: the rate right after the
    name (not after the AV block at the end), the slow-AF note at the end, with the block named once."""
    from cardiolens.layer4_findings.rules import _AF_SLOW_RU, _AF_SLOW_UZ

    slow = _AF_SLOW_RU in ru
    more_ru = ru[len(_AF_SURE_RU):].replace(_AF_SLOW_RU, "")
    more_uz = (uz[len(_AF_SURE_UZ):] if uz.startswith(_AF_SURE_UZ) else "").replace(_AF_SLOW_UZ, "")
    if slow:
        why_ru = "экстрасистолы или предсердная тахикардия; исключите АВ-блокаду II–III степени"
        why_uz = ("ekstrasistolalar yoki bo'lmacha taxikardiyasi ehtimoli ko'proq; II–III darajali AV blokadani istisno "
                  "qiling")
    else:
        why_ru = "экстрасистолы, предсердная тахикардия или АВ-блокада II степени"
        why_uz = "ekstrasistolalar, bo'lmacha taxikardiyasi yoki II darajali AV blokada ehtimoli ko'proq"
    label_ru = (f"Возможна фибрилляция предсердий{more_ru}: ритм нерегулярен, но автоматически ФП не подтверждена; проверьте "
                f"зубцы P — если они есть, вероятнее {why_ru}")
    label_uz = (f"Bo'lmachalar fibrillyatsiyasi{more_uz} bo'lishi mumkin: ritm notekis, lekin BF avtomatik tasdiqlanmadi; P "
                f"tishchalarini tekshiring — ular bo'lsa, {why_uz}")
    return label_ru, label_uz


def _af_doubted_by_net(sig, norms: dict, findings: FindingSet, audit: list[str]) -> None:
    """D427: a confident AF is worded as a possible one when the network over the 12 leads sees neither AF nor flutter.
    Its wording and confidence change (and with them the overall confidence and its place in the differential). The code
    stays, so no alert and no other rule changes: a true AF the network does not recognise (1-2 % of them, D426) is still named."""
    from cardiolens.ml.af_check import af_net_probability

    af = findings.by_code("atrial_fibrillation")
    if (not AF_NET_DOUBT or af is None or not af.label_ru.startswith(_AF_SURE_RU)
            or norms.get("age_group") == "pediatric" or findings.codes() & ({"paced_rhythm", "atrial_flutter"} | _VT_FAMILY)):
        return
    p = af_net_probability(sig)
    if p is None or not p < AF_NET_MIN_P:          # NaN keeps the AF as it is
        return
    af.label_ru, af.label_uz = _af_doubt_label(af.label_ru, af.label_uz)
    af.confidence = min(af.confidence, 0.5)
    af.evidence.append(Evidence(feature=AF_NET_EVIDENCE, value=f"{p:.3f}"))
    audit.append(f"[L4] AF worded as possible: network P(AF / flutter) {p:.3f} < {AF_NET_MIN_P:g} (D427)")


AF_MISSED = True                # D446: on by the owner's decision: on new records 34 of 97 found, 4 false of 3 999; one base short (CODE-15 7 of 40, 8 were asked)
AF_MISSED_MIN_P = 0.6           # seen records outside the training, by the whole site: 97 of 268 missed AF / flutters hinted at, 27 of 13 483 others (D446)
POSSIBLE_AF_FLUTTER = "possible_af_flutter"
AF_MISSED_RU = ("Возможно трепетание или фибрилляция предсердий{hr}: автоматически не подтверждено — проверьте в II, III, aVF и V1, зубцы P это "
                "или волны трепетания; при ровном ритме трепетание вероятнее фибрилляции")
AF_MISSED_UZ = ("Bo'lmachalar titrashi yoki fibrillyatsiyasi bo'lishi mumkin{hr}: avtomatik tasdiqlanmadi — II, III, aVF va V1 da bular P "
                "tishchalarimi yoki titrash to'lqinlarimi, tekshiring; ritm bir tekis bo'lsa, titrash ehtimoli fibrillyatsiyadan ko'proq")
# an AF or a flutter already said; a pacemaker; a named AV block of a higher degree (its P waves are seen); beats that were not read
_AF_MISSED_SILENT = frozenset({"atrial_flutter", "paced_rhythm", "pacemaker_said", "complete_av_block", "second_degree_av_block_mobitz1",
                               "probable_av_block_2to1", "slow_wide_escape_rhythm", "poor_quality_signal", "rhythm_unread",
                               "pacing_without_answer"})


def _af_missed_by_net(sig, m, norms: dict, findings: FindingSet, audit: list[str]) -> None:
    """D446: no AF and no flutter named, but the network over the 12 leads (D426) is sure of one: a line of its own says it is possible. A
    flutter with an even answer of the ventricles was named a sinus rhythm in one of four (SPH). Its own code, added last, as D429: no rule or
    alert reads it, and an AV block, a pause or an ectopy named beside it stays. Only "sinus rhythm" and "sinus arrhythmia" go, their rate
    into the line, and the words "rather not AF" (D361, D393). Below 55 a minute it asks to rule an AV block out, as every AF does (D383)."""
    from cardiolens.layer4_findings.rules import _AF_SLOW_RU, _AF_SLOW_UZ
    from cardiolens.ml.af_check import af_net_probability

    codes = findings.codes()
    if (not AF_MISSED or norms.get("age_group") == "pediatric" or m.beats_by_repeat
            or codes & ({*_AF_CODES} | _VT_FAMILY | _AF_MISSED_SILENT)):
        return
    hr, rhythm = m.heart_rate_bpm, norms.get("rhythm", {})
    if hr is not None and m.rhythm_regular is True and hr > rhythm.get("atrial_flutter_bpm", [240, 350])[1] / 2:
        return                     # D434: an even rhythm over half the fastest flutter is neither a 2:1 flutter nor an AF
    p = af_net_probability(sig)
    if p is None or not p >= AF_MISSED_MIN_P:      # NaN adds nothing
        return
    slow = rhythm.get("af_slow_av_block_note_bpm")
    slow = hr is not None and slow is not None and hr < float(slow)
    findings.findings = [f for f in findings.findings if f.code not in ("sinus_rhythm", "sinus_arrhythmia")]
    for f in findings.findings:
        if f.code == "irregular_rhythm_p_before_qrs" or f.label_ru == SAME_P_RU:
            f.label_ru, f.label_uz = IRREGULAR_PLAIN_RU, IRREGULAR_PLAIN_UZ
    findings.findings.append(Finding(
        code=POSSIBLE_AF_FLUTTER, group="rhythm",
        label_ru=AF_MISSED_RU.format(hr="" if hr is None else f" (ЧСС {hr}/мин)") + (_AF_SLOW_RU if slow else ""),
        label_uz=AF_MISSED_UZ.format(hr="" if hr is None else f" (YUT {hr}/daq)") + (_AF_SLOW_UZ if slow else ""),
        evidence=[Evidence(feature=AF_NET_EVIDENCE, value=f"{p:.3f}")], confidence=0.5))
    audit.append(f"[L4] possible AF / flutter: network P {p:.3f} >= {AF_MISSED_MIN_P:g} (D446)")


ST_NOISE_WORDS = True           # D440 C
ST_NOISE_SHARE = 0.2            # seen records: 54 of 60 STEMI alerts raised by an artefact are over it, 6 of 336 on records as they are


def _st_noise_words(sig, m, findings: FindingSet, audit: list[str]) -> None:
    """D440 C: the STEMI alert stays, but where the ST level jumps from beat to beat it says so and asks for another ECG at once, treatment not delayed. An
    artefact raises false ones and hides true ones alike; the level cannot be measured better there, and to drop the alert would
    lose one true alert in four."""
    from statistics import median

    st = findings.by_code("st_elevation")
    if not ST_NOISE_WORDS or st is None or sig.provenance.digitized:
        return
    leads = set(str(st.evidence_map().get("leads", "")).split(","))
    shares = [s.j_error_uv / s.j_point_uv for s in m.morphology.st if s.lead in leads and s.j_error_uv is not None and (s.j_point_uv or 0) > 0]
    share = median(shares) if shares else 0.0
    if share <= ST_NOISE_SHARE:
        return
    st.label_ru += ("; уровень ST меняется от удара к удару (помехи или экстрасистолы): элевация может быть и истинной, и ложной — сразу "
                    "повторите ЭКГ; при боли в груди или других признаках инфаркта действуйте как при STEMI, не дожидаясь повтора")
    st.label_uz += ("; ST darajasi zarbadan zarbaga o'zgaradi (shovqin yoki ekstrasistolalar): elevatsiya haqiqiy ham, soxta ham bo'lishi "
                    "mumkin — EKGni darhol takrorlang; ko'krak og'rig'i yoki infarktning boshqa belgilari bo'lsa, takrorni kutmasdan "
                    "STEMI kabi harakat qiling")
    st.evidence.append(Evidence(feature="st_noise", value=f"{share:.2f}"))
    audit.append(f"[L4] ST elevation, its level jumps from beat to beat: error {share:.2f} of the elevation > {ST_NOISE_SHARE:g} (D440)")


SVT_DOUBT = False               # D445: not accepted: of fresh sinus tachycardias named SVT 8 of 19 corrected (half of 20 was asked); no true SVT harmed
SVT_DOUBT_MAX_P = 0.3           # the network as shipped, on seen records outside its training, with the age limit: 2 of 127 true SVT
#                                 and 48 of 69 sinus tachycardias named SVT are under it (D445)
SVT_DOUBT_EVIDENCE = "svt_net_p"
_SVT_SURE_RU = "Суправентрикулярная тахикардия (ЧСС"
_SVT_DOUBT_CHECK = " — проверьте зубец P: синусовый положителен в I, II, aVF и отрицателен в aVR; вторая волна P может скрываться в T"


def _svt_doubted_by_net(sig, m, norms: dict, findings: FindingSet, audit: list[str]) -> None:
    """D445: above 140 a minute a regular narrow rhythm is named SVT by the rate alone; where the network over the 12 leads (D431) sees
    a sinus one the line says so and keeps the SVT and the flutter as possible. As D427: wording and confidence change, the code stays,
    so no alert and no other rule changes. The line stays as it is: over 220 - age (hardly a sinus rate; 5 of 477 true SVT doubted, not
    13) and with no age to tell; without lead II (V1 alone: 7 of 127); on a photo (not verified there); beside a flutter, an AF or a ventricular rhythm the site names."""
    from cardiolens.ml.svt_check import svt_probability

    svt, hr, age = findings.by_code("supraventricular_tachycardia"), m.heart_rate_bpm, sig.patient.age_years
    if (not SVT_DOUBT or svt is None or not svt.label_ru.startswith(_SVT_SURE_RU) or norms.get("age_group") == "pediatric"
            or sig.provenance.digitized or hr is None or age is None or hr > 220.0 - age or m.beats_by_repeat or "II" not in {ln.upper() for ln in sig.lead_names}
            or findings.codes() & ({"atrial_flutter", "paced_rhythm", *_AF_CODES} | _VT_FAMILY)):
        return
    p = svt_probability(sig)
    if p is None or not p < SVT_DOUBT_MAX_P:       # NaN keeps the SVT as it is
        return
    svt.label_ru = (f"Регулярная тахикардия с узкими QRS (ЧСС {hr}/мин): вероятнее синусовая, но не исключены суправентрикулярная и "
                    "трепетание предсердий 2:1" + _SVT_DOUBT_CHECK)
    svt.label_uz = (f"Tor QRS li muntazam taxikardiya (YUT {hr}/daq): sinus taxikardiyasi ehtimoli ko'proq, lekin supraventrikulyar "
                    "taxikardiya va 2:1 bo'lmachalar titrashi istisno qilinmagan — P tishchasini tekshiring: sinus P I, II, aVF da musbat, "
                    "aVR da manfiy; ikkinchi P to'lqini T ichida yashiringan bo'lishi mumkin")
    svt.confidence = min(svt.confidence, 0.5)
    svt.evidence.append(Evidence(feature=SVT_DOUBT_EVIDENCE, value=f"{p:.3f}"))
    audit.append(f"[L4] SVT worded as rather sinus: network P(SVT) {p:.3f} < {SVT_DOUBT_MAX_P:g} (D445)")


FLUTTER_NET_DOUBT = False       # D440 B: not accepted (20 of 41 false ones, 21 were needed; "sinus rather" said of 4 true flutters of 121)
FLUTTER_NET_MIN_P = 0.05        # seen records: below it 31 of 49 false flutters, nearly all a sinus tachycardia of 130-135 whose P and T
#                                 make two waves a beat, and 6 of 154 true ones (2 with the limits below)
FLUTTER_SINUS_MAX_BPM = 150.0   # a faster rhythm, or one over 220 - age, is hardly a sinus one: the flutter stays as it is (review: said
#                                 at 163 and 167 a minute of two true ones; no false one the network doubted was that fast)
FLUTTER_NET_MIN_S = 4.9         # of 8 seen false ones of five seconds 4 were doubted; no true one of five was seen, cut to five 7 % are
FLUTTER_LOOK_AT = frozenset({"II", "III", "AVF", "V1"})


def _flutter_doubted_by_net(sig, m, norms: dict, findings: FindingSet, audit: list[str]) -> None:
    """D440 B: a flutter is worded as a possible one when the network over the 12 leads sees neither AF nor flutter. As D427:
    wording and confidence change, the code stays, so nothing else does. Not on photos (not measured there), nor beside an AF.
    The text must not say that one P before each QRS is a sinus rhythm: in a 2:1 flutter the second wave hides in the QRS or the T."""
    from cardiolens.ml.af_check import af_net_probability

    fl = findings.by_code("atrial_flutter")
    if (not FLUTTER_NET_DOUBT or fl is None or sig.provenance.digitized or norms.get("age_group") == "pediatric"
            or findings.codes() & ({"paced_rhythm", *_AF_CODES} | _VT_FAMILY)):
        return
    hr, age = m.heart_rate_bpm, sig.patient.age_years
    if (hr is not None and hr > min(FLUTTER_SINUS_MAX_BPM, 220.0 - (age or 0)) or sig.duration_s < FLUTTER_NET_MIN_S
            or not {ln.upper() for ln in sig.lead_names} >= FLUTTER_LOOK_AT):
        return
    p = af_net_probability(sig)
    if p is None or not p < FLUTTER_NET_MIN_P:     # NaN keeps the flutter as it is
        return
    if hr is not None and hr > 100 and m.rhythm_regular is True:
        fl.label_ru = (f"Возможно трепетание предсердий: регулярная тахикардия {hr:.0f}/мин, синусовая вероятнее, но трепетание 2:1 не "
                       "исключено; в II, III, aVF, V1 ищите вторую волну, скрытую в QRS или на T, — один видимый зубец P трепетание не "
                       "исключает; возможна и предсердная или другая наджелудочковая тахикардия")
        fl.label_uz = (f"Bo'lmachalar titrashi bo'lishi mumkin: muntazam taxikardiya {hr:.0f}/daq, sinus taxikardiyasi ehtimoli ko'proq, "
                       "lekin 2:1 titrash istisno qilinmagan; II, III, aVF, V1 da QRS yoki T ichida yashiringan ikkinchi to'lqinni "
                       "qidiring — bitta ko'ringan P titrashni istisno qilmaydi; bo'lmacha yoki boshqa supraventrikulyar taxikardiya "
                       "ham bo'lishi mumkin")
    else:
        fl.label_ru = ("Возможно трепетание предсердий: автоматически не подтверждено, проверьте волны в II, III, aVF, V1 (при "
                       "проведении 2:1 вторая скрыта в QRS или на T); возможна и предсердная тахикардия")
        fl.label_uz = ("Bo'lmachalar titrashi bo'lishi mumkin: avtomatik tasdiqlanmadi, II, III, aVF, V1 da to'lqinlarni tekshiring (2:1 "
                       "o'tkazilishda ikkinchisi QRS yoki T ichida yashiringan); bo'lmacha taxikardiyasi ham bo'lishi mumkin")
    fl.confidence = min(fl.confidence, 0.5)
    fl.evidence.append(Evidence(feature=AF_NET_EVIDENCE, value=f"{p:.3f}"))
    audit.append(f"[L4] flutter worded as possible: network P(AF / flutter) {p:.3f} < {FLUTTER_NET_MIN_P:g} (D440)")


WPW_NET = True                  # D429: on by the owner's decision: on new records 15 of 27 named (7 without), 60 % were asked
POSSIBLE_WPW = "possible_wpw"
_NO_PR = frozenset({"atrial_fibrillation", "possible_atrial_fibrillation", "atrial_flutter"})
WPW_NET_MIN_P = 0.7             # D429: cross-validation by patient: 109 of 149 with the rule (66), new false 15 of 7370


def _possible_wpw(sig, m, norms: dict, findings: FindingSet, audit: list[str]) -> None:
    """D429: "possible pre-excitation, check" when the network over the median beat sees it and the delta rule does not.
    A code of its own: no rule, alert or ST context reads it, so a wrong call cannot turn an ST elevation into a secondary
    one or take a bundle-branch block away. What it does change: the overall confidence falls (0.5 joins the mean), so mode B
    hands the record to a doctor, and the advice on a faint or palpitations names it. Not for children, under a pacemaker or
    in a ventricular tachycardia: a paced or ventricular QRS is slurred from its start too (VF is known later: dropped there)."""
    from cardiolens.ml.wpw_check import wpw_probability

    if (not WPW_NET or norms.get("age_group") == "pediatric"
            or findings.codes() & ({"wpw_preexcitation", "paced_rhythm"} | _VT_FAMILY)):
        return
    p = wpw_probability(sig, m.r_peaks_samples)
    if p is None or not p >= WPW_NET_MIN_P:
        return
    no_pr = bool(findings.codes() & _NO_PR)              # no PR to look at
    findings.findings.append(Finding(
        code=POSSIBLE_WPW, group="interval",
        label_ru="Возможна преэкзитация (WPW) — проверьте дельта-волну" + ("" if no_pr else " и интервал PR"),
        label_uz="Preeksitatsiya (WPW) ehtimoli bor — delta to'lqin" + ("ni" if no_pr else " va PR intervalini") + " tekshiring",
        evidence=[Evidence(feature="wpw_net_p", value=f"{p:.2f}")], confidence=0.5))
    audit.append(f"[L4] possible WPW: network on the median beat p={p:.2f} >= {WPW_NET_MIN_P:g} (D429)")


SVT_NET = False                 # D431: not accepted: on Georgia 5 of 41 lines right (a third was asked)
POSSIBLE_SVT = "possible_svt"
SVT_NET_MIN_P = 0.35            # D431: held-out folds, 100/min and more: 57 % of the unnamed SVT for 0.5 % of sinus tachycardias
SVT_MIN_HR = 100.0
_SVT_SILENT = frozenset({"supraventricular_tachycardia", "atrial_fibrillation", "possible_atrial_fibrillation",
                         "atrial_flutter", "paced_rhythm", "pacemaker_said", "ventricular_fibrillation"})


def _possible_svt(sig, m, norms: dict, findings: FindingSet, audit: list[str]) -> None:
    """D431: "possible atrial or other supraventricular tachycardia, check the P" at 100/min and more, when no rule named a
    tachycardia of its own. As the possible WPW: a separate code that no rule, alert or ST context reads."""
    from cardiolens.ml.svt_check import svt_probability

    hr = m.heart_rate_bpm
    if (not SVT_NET or hr is None or not hr >= SVT_MIN_HR or norms.get("age_group") == "pediatric"
            or findings.codes() & (_SVT_SILENT | _VT_FAMILY)):
        return
    p = svt_probability(sig)
    if p is None or not p >= SVT_NET_MIN_P:
        return
    findings.findings.append(Finding(
        code=POSSIBLE_SVT, group="rhythm",
        label_ru="Возможна предсердная или другая наджелудочковая тахикардия — проверьте зубцы P",
        label_uz="Bo'lmacha yoki boshqa supraventrikulyar taxikardiya ehtimoli bor — P tishchalarini tekshiring",
        evidence=[Evidence(feature="svt_net_p", value=f"{p:.2f}")], confidence=0.5))
    audit.append(f"[L4] possible SVT / atrial tachycardia: network p={p:.2f} >= {SVT_NET_MIN_P:g} at {hr:g}/min (D431)")


CHILD_SVT = True                # D441, from the rate of the AHA only: an exception by the owner. Slower attacks are not named: there two of
#                                      three names were false (AV block with the P in the T wave, slow ventricular tachycardia)
CHILD_SVT_RATE = (220.0, 180.0)      # under a year and older: from here an even tachycardia is a probable SVT (AHA PALS)
CHILD_SVT_SCORE = -0.5               # log-odds of the two networks, for a rate that already speaks for it. Children not trained on (ZZU-pECG,
#                                      even patients): 17 of 21 SVT of that rate, 5 of 1423 sinus tachycardias, 18 of 27 names true
CHILD_SVT_MAD = 0.1                  # evenness by the median, so that one lost or premature beat does not hide the attack
CHILD_AF_MAD = 0.03                  # an AF named by the rules gives way only to a rhythm as even as that (of 22 children labelled AF one
#                                      was so even, and the rules did not name it); between the two the AF stays, nothing is named. With an accessory pathway an AF
#                                      is the danger, and the first version took one away (review)
CHILD_WIDE_QRS_MS = 90.0             # wide for a child (AHA PALS): a ventricular tachycardia comes first
_CHILD_SVT_SILENT = frozenset({"supraventricular_tachycardia", "paced_rhythm", "pacemaker_said", "poor_quality_signal", "rhythm_unread",
                               "complete_av_block", "probable_av_block_2to1", "second_degree_av_block_mobitz1"})
# read off a P wave that is not one, or named instead of the attack. A flutter stays: half of the fast ones look alike to the networks.
_CHILD_SVT_REPLACES = frozenset({"sinus_tachycardia", "sinus_rhythm", "sinus_arrhythmia", "atrial_fibrillation",
                                 "possible_atrial_fibrillation", "first_degree_av_block", "pr_borderline", "short_pr",
                                 "short_qt", "left_atrial_enlargement", "right_atrial_enlargement", "ectopic_atrial_rhythm",
                                 "qtc_unreliable_af"})
RETROGRADE_P = ("; ищите ретроградный P: r' в конце QRS в V1, ложный S во II, III, aVF или зазубрину на ST",
                "; retrograd P ni qidiring: V1 da QRS oxiridagi r', II, III, aVF da soxta S yoki ST dagi tishcha")
_CHILD_SVT_CHECK = " — проверьте, есть ли P перед каждым QRS"


def _short_label(f: Finding) -> str:
    """The name without what to look for: quoted inside another sentence."""
    return f.label_ru.split(RETROGRADE_P[0])[0].split(_CHILD_SVT_CHECK)[0].split(_SVT_DOUBT_CHECK)[0]


def _where_the_p_is(findings: FindingSet) -> None:
    """D441: the kind of a re-entrant tachycardia is not named (a terminal r' in V1 was seen with a pathway too); where to look is."""
    svt = findings.by_code("supraventricular_tachycardia")
    if CHILD_SVT and svt is not None and RETROGRADE_P[0] not in svt.label_ru and SVT_DOUBT_EVIDENCE not in svt.evidence_map():
        svt.label_ru += RETROGRADE_P[0]
        svt.label_uz += RETROGRADE_P[1]


def _child_svt(sig, m, norms: dict, findings: FindingSet, audit: list[str]) -> None:
    """D441: a child's even tachycardia from the rate of the AHA on is named supraventricular if two networks do not deny it. The rate
    rule of adults had no counterpart: none of 40 attacks of eight children, proven by an electrophysiological study, was named.
    Not on photos (not measured there). There, and where the networks are not sure, the tachycardia of that rate says what to rule
    out. Silent beside any ventricular name; its own words ask to rule a ventricular one out, for a child's may be narrow."""
    from statistics import median

    from cardiolens.ml.child_svt_check import child_svt_score

    age, qrs, uneven, rp = sig.patient.age_years, m.intervals.qrs_ms, m.rr_mad_cv, m.r_peaks_samples or []
    # by the usual interval: a lost beat takes the mean rate below the attack's
    hr = round(60.0 * sig.sampling_rate_hz / max(1.0, median(b - a for a, b in pairwise(rp))), 1) if len(rp) >= 3 else None
    codes = findings.codes()
    if (not CHILD_SVT or norms.get("age_group") != "pediatric" or age is None or hr is None or qrs is None or not qrs < 120
            or uneven is None or uneven > CHILD_SVT_MAD or codes & (_CHILD_SVT_SILENT | _VT_FAMILY)
            or (uneven > CHILD_AF_MAD and codes & set(_AF_CODES)) or hr < CHILD_SVT_RATE[0 if age < 1 else 1]):
        return
    z = None if sig.provenance.digitized else child_svt_score(sig, rp, age, uneven)
    if z is None or z < CHILD_SVT_SCORE:
        plain = findings.by_code("sinus_tachycardia")
        if plain is not None:
            plain.label_ru += ("; для ребёнка это частота наджелудочковой тахикардии — исключите её: есть ли зубец P перед каждым QRS, "
                               "меняется ли частота, не начался ли приступ внезапно")
            plain.label_uz += ("; bola uchun bu supraventrikulyar taxikardiya chastotasi — uni istisno qiling: har bir QRS oldidan P bormi, "
                               "chastota o'zgaradimi, xuruj to'satdan boshlanmaganmi")
            plain.evidence.append(Evidence(feature="child_svt_rate", value="yes"))
            audit.append(f"[L4] tachycardia of {hr:g}/min at {age:g} y: the rate of an SVT, the reader is told; networks "
                         + ("not asked (photo)" if sig.provenance.digitized else "gave no answer" if z is None else f"{z:.2f}") + " (D441)")
        return
    dropped = codes & _CHILD_SVT_REPLACES
    findings.findings = [f for f in findings.findings if f.code not in dropped]
    # the spread by the median does not see a part under half of the record: an AF taken away stays a question (review)
    uneven_line = findings.by_code("irregular_rhythm")
    if dropped & set(_AF_CODES) and uneven_line is not None and "atrial_flutter" not in codes and uneven_line.label_ru == IRREGULAR_PLAIN_RU:
        uneven_line.label_ru, uneven_line.label_uz = _IRREGULAR_DEFAULT_RU, _IRREGULAR_DEFAULT_UZ
    pause = findings.by_code("rr_pause_af")
    if pause is not None and "atrial_flutter" not in codes:      # no AF any more: the pause itself stays, whatever the rhythm
        ms = next((e.value for e in pause.evidence if e.feature == "max_rr_ms"), None)
        pause.code = "sinus_pause"
        pause.label_ru, pause.label_uz = (f"Пауза ритма {ms} мс", f"Ritm pauzasi {ms} ms") if ms else ("Пауза ритма", "Ritm pauzasi")
    mean = m.heart_rate_bpm
    apart = mean is not None and abs(mean - hr) > 0.05 * hr
    if qrs >= CHILD_WIDE_QRS_MS:
        first_ru, first_uz = f" — её в первую очередь: QRS {qrs:.0f} мс для ребёнка широк", f" — avvalo uni: QRS {qrs:.0f} ms bola uchun keng"
    elif codes & {"rbbb", "lbbb", "extreme_axis", "wide_qrs_nonspecific"}:
        first_ru, first_uz = " — её в первую очередь: форма или ось QRS изменена", " — avvalo uni: QRS shakli yoki o'qi o'zgargan"
    else:
        first_ru = first_uz = ""
    findings.findings.append(Finding(
        code="supraventricular_tachycardia", group="rhythm",
        label_ru=(f"Похоже на суправентрикулярную тахикардию у ребёнка ({hr:g}/мин" + (f" по обычному интервалу, средняя ЧСС {mean:g}/мин" if apart else "")
                  + ("; по оценке нейросети не синусовая)" if z >= 0 else "; частота как при ней, нейросеть не уверена)") + _CHILD_SVT_CHECK + ". Возможны АВ-узловая, с дополнительным путём, предсердная "
                  "или из АВ-соединения; исключите трепетание предсердий 2:1 и желудочковую тахикардию" + first_ru + RETROGRADE_P[0]),
        label_uz=(f"Bolada supraventrikulyar taxikardiyaga o'xshaydi ({hr:g}/daq" + (f" odatdagi interval bo'yicha, o'rtacha YUT {mean:g}/daq" if apart else "")
                  + ("; neyrotarmoq bahosiga ko'ra sinus taxikardiyasi emas)" if z >= 0 else "; chastota shundagidek, neyrotarmoq ishonchsiz)") + " — har bir QRS oldidan P borligini tekshiring. AV-tugunli, qo'shimcha yo'lli, "
                  "bo'lmacha yoki AV-birikma taxikardiyasi bo'lishi mumkin; 2:1 bo'lmachalar titrashini va qorincha taxikardiyasini istisno "
                  "qiling" + first_uz + RETROGRADE_P[1]),
        evidence=[Evidence(feature="heart_rate_bpm", value=f"{hr:g}"), Evidence(feature="qrs_ms", value=f"{qrs:.0f}"),
                  Evidence(feature="child_svt_score", value=f"{z:.2f}")], confidence=0.6))
    audit.append(f"[L4] SVT of a child: {hr:g}/min at {age:g} y, networks {z:.2f}; replaced {sorted(dropped)} (D441)")


CHILD_WIDE = True               # D442
_CHILD_WIDE_SILENT = _VT_FAMILY | {"supraventricular_tachycardia", "atrial_flutter", "paced_rhythm", "pacemaker_said",
                                   "poor_quality_signal", "rhythm_unread", "photo_unreliable"}
# read off a P: in a wide tachycardia what stands before the QRS is not known to be one (as _WCT_EXCLUDES, D441)
_CHILD_WIDE_REPLACES = frozenset({"sinus_tachycardia", "sinus_rhythm", "sinus_arrhythmia", "first_degree_av_block", "pr_borderline",
                                  "short_pr", "left_atrial_enlargement", "right_atrial_enlargement", "ectopic_atrial_rhythm"})


def _child_wide_tachycardia(sig, m, norms: dict, findings: FindingSet, audit: list[str]) -> None:
    """D442: D252 and D364 for a child by the child's own norms: a rate above the age's with a QRS of a block is "urgent, rule out
    VT", not a sinus tachycardia, unless a P is seen in most diastoles. At most of these rates the diastole is too short to look
    for one, and that excuses nothing. Beside an AF the same is asked and the AF stays. No red alert is added or taken away.
    Unlike D252 a "conducted P" does not excuse: in 11 of 19 such VT of children a wave passed for one."""
    from statistics import median

    from cardiolens.layer4_findings.rules import _p_in_diastole

    codes, rp, who = findings.codes(), m.r_peaks_samples or [], sig.patient
    if who.age_years is None and who.age_days is not None:      # past the 30 days of the norms' own band
        who = who.model_copy(update={"age_years": who.age_days / 365.25})
    hr, qrs, span = m.heart_rate_bpm, m.intervals.qrs_ms, _hr_range(norms, who)
    if (not CHILD_WIDE or norms.get("age_group") != "pediatric" or who.age_years is None
            or hr is None or qrs is None or span is None or len(rp) < 3 or codes & _CHILD_WIDE_SILENT
            or qrs < (norms.get("intervals_ms", {}).get("qrs_bbb") or 110)
            or not min(hr, 60.0 * sig.sampling_rate_hz / max(1.0, median(b - a for a, b in pairwise(rp)))) > span[1]):
        return
    af = bool(codes & set(_AF_CODES))
    if not af and _p_in_diastole(sig, m):
        return
    if af:
        uneven = m.rhythm_regular is False               # a possible AF may stand beside an even rhythm
        ru = (("Нерегулярная тахикардия" if uneven else "Тахикардия") + f" с широкими для ребёнка QRS (ЧСС {hr:.0f}/мин, QRS {qrs:.0f} мс): ФП с блокадой ножки или "
              f"предвозбуждением либо желудочковая тахикардия — срочно покажите врачу, исключите ЖТ")
        uz = ("Bola uchun keng QRS li " + ("notekis " if uneven else "") + f"taxikardiya (YUT {hr:.0f}/daq, QRS {qrs:.0f} ms): oyoqcha blokadasi yoki preeksitatsiya "
              f"(WPW) bilan BF yoki qorincha taxikardiyasi — zudlik bilan shifokorga ko'rsating, qorincha taxikardiyasini istisno qiling")
    else:
        ru = (f"Тахикардия с широкими для ребёнка QRS (ЧСС {hr:.0f}/мин, QRS {qrs:.0f} мс) — срочно покажите врачу: исключите "
              f"желудочковую тахикардию")
        uz = (f"Bola uchun keng QRS li taxikardiya (YUT {hr:.0f}/daq, QRS {qrs:.0f} ms) — zudlik bilan shifokorga ko'rsating: "
              f"qorincha taxikardiyasini istisno qiling")
    dropped, more = codes & _CHILD_WIDE_REPLACES, []
    asked = findings.by_code("sinus_tachycardia")
    if asked is not None and any(e.feature == "child_svt_rate" for e in asked.evidence):       # what D441 asked there is asked on
        ru += "; для ребёнка это и частота наджелудочковой тахикардии — исключите и её"
        uz += "; bola uchun bu supraventrikulyar taxikardiya chastotasi ham — uni ham istisno qiling"
        more = [Evidence(feature="child_svt_rate", value="yes")]
    findings.findings = [f for f in findings.findings if f.code not in dropped]
    findings.findings.append(Finding(
        code="wide_qrs_tachycardia", group="rhythm", label_ru=ru, label_uz=uz,
        evidence=[Evidence(feature="heart_rate_bpm", value=f"{hr:.0f}"), Evidence(feature="qrs_ms", value=f"{qrs:.0f}"),
                  Evidence(feature="urgent", value="yes"), Evidence(feature="child_wide", value="af" if af else "p_not_seen"), *more], confidence=0.6))
    audit.append(f"[L4] a child's tachycardia of {hr:.0f}/min with QRS {qrs:.0f} ms: urgent, rule out VT; replaced {sorted(dropped)} (D442)")


UNREAD_ALERT = True             # D435
UNREAD_MIN_S = 5.0
REPEAT_TACHY_BPM = 100.0        # above it, and above the norm of the age, the alert to rule a ventricular tachycardia out: with a
                                # pacemaker too (a defibrillator is worn against slow ventricular tachycardias)
_KEPT_BY_REPEAT = frozenset({"ventricular_fibrillation", "ventricular_tachycardia", "paced_rhythm"})
_MEASURED_BY_REPEAT = frozenset({"heart_rate_bpm", "rhythm_regular", "rr_std_ms", "rr_cv", "hrv_sdnn_ms", "rr_mad_cv", "max_rr_ms",
                                 "pause_ratio", "qrs_template_consistency", "qrs_partner_consistency", "n_beats",
                                 "r_peaks_samples", "r_peaks_recovered", "beats_by_repeat", "no_qrs_s", "no_qrs_end_s", "unanswered_spikes_s",
                                 "notes"})
LIMITED_READING = "limited_reading"


_BY_INTERVALS = frozenset({"atrial_fibrillation", "possible_atrial_fibrillation", "atrial_flutter", "irregular_rhythm", "rr_pause_af",
                           "qtc_unreliable_af", "sinus_rhythm", "sinus_bradycardia", "sinus_tachycardia", "sinus_arrhythmia",
                           "first_degree_av_block", "slow_wide_escape_rhythm", "short_qt"})   # D439


def _no_qrs_evidence(sig, seconds: float) -> list[Evidence]:
    """What raises the alert and words it (safety.critical): a file may have been read in the wrong units."""
    return [Evidence(feature="no_qrs_s", value=f"{seconds:.1f}")] + (
        [Evidence(feature="units", value="as given for the file")] if sig.source in _FILE_SOURCES else [])


def _no_qrs_finding(sig, m) -> Finding:
    """D437: hardly a beat, and seconds in which no lead has a wave of the size of a QRS."""
    file = sig.source in _FILE_SOURCES
    return Finding(
        code="rhythm_unread", group="quality",
        label_ru=f"Комплексов QRS не видно {m.no_qrs_s:.0f} с: возможны остановка желудочков, мелковолновая ФЖ или желудочковый ритм "
                 "с низкими широкими волнами — сразу проверьте пульс; если пациент в порядке — проверьте электроды"
                 + (_UNITS_HINT_RU if file else ""),
        label_uz=f"QRS komplekslari {m.no_qrs_s:.0f} s davomida ko'rinmaydi: qorinchalar to'xtashi, mayda to'lqinli fibrillyatsiya "
                 "yoki past keng to'lqinli qorincha ritmi bo'lishi mumkin — darhol pulsni tekshiring; bemor yaxshi bo'lsa — "
                 "elektrodlarni tekshiring" + (_UNITS_HINT_UZ if file else ""),
        evidence=[*_no_qrs_evidence(sig, m.no_qrs_s), Evidence(feature="beats_found", value=str(len(m.r_peaks_samples or [])))],
        confidence=0.9, critical=True)


def _unread(sig, m, findings: FindingSet, longest_page: float) -> bool:
    """D435: a recording long enough, with a signal, in which fewer than three beats were found and nothing says so loudly."""
    slow = (m.heart_rate_bpm is not None and m.heart_rate_bpm < 40) or (m.max_rr_ms or 0) >= 3000      # these alert already
    return (not sig.provenance.digitized and len(m.r_peaks_samples or []) < 3 and not slow
            and (longest_page >= UNREAD_MIN_S or m.no_qrs_s is not None)
            and not findings.codes() & {"ventricular_fibrillation", "ventricular_tachycardia", "no_ecg_signal"})


def _read_by_repeat(sig, m, norms: dict, findings: FindingSet, audit: list[str]) -> None:
    """D435: say only what the repeat of the signal shows, the rate.

    The beat stands within the QRS, but its start, its end and the ST of so broad a wave are not measured well enough: a
    ventricular tachycardia came out as a narrow one, a paced rhythm as sinus, and ST alerts rose from nothing. The width
    itself is not known either (the detector reads one lead, and that lead may be the bad one), so a fast rhythm asks to rule
    a ventricular tachycardia out and says that the QRS was not measured. Everything measured on the beat is emptied."""
    hr, blank = m.heart_rate_bpm, type(m)()
    keep = [f for f in findings.findings if f.code in _KEPT_BY_REPEAT or f.group == "quality"]
    for f in keep:                       # the line of the doctor's word lists what was withheld, with widths not measured here
        if f.code == "paced_rhythm" and any(e.feature == "pacemaker_said_by_doctor" for e in f.evidence):
            f.label_ru, f.label_uz = "Электрокардиостимулятор — со слов врача", "Elektrokardiostimulyator — shifokor so'zi bo'yicha"
    dropped = sorted(findings.codes() - {f.code for f in keep})
    for name in type(m).model_fields:
        if name not in _MEASURED_BY_REPEAT:
            setattr(m, name, getattr(blank, name))
    ev = [Evidence(feature="beats_by_repeat", value=str(len(m.r_peaks_samples or []))),
          Evidence(feature="heart_rate_bpm", value=str(hr))]
    paced = "paced_rhythm" in findings.codes() or sig.context.pacemaker is True
    top = max(REPEAT_TACHY_BPM, (_hr_range(norms, sig.patient) or (0.0, REPEAT_TACHY_BPM))[1])
    if hr is None:
        rhythm = None
    elif hr > top:
        rhythm = Finding(
            code="wide_complex_tachycardia", group="rhythm",
            label_ru=f"Тахикардия, ЧСС {hr}/мин, ширина QRS не измерена — срочно исключите желудочковую тахикардию",
            label_uz=f"Taxikardiya, YUT {hr}/daq, QRS kengligi o'lchanmadi — zudlik bilan ventrikulyar taxikardiyani istisno "
                     "qiling", evidence=ev, confidence=0.7)
    else:
        ask_ru, ask_uz = (("", "") if paced else (" — проверьте, не желудочковый ли это ритм", " — qorincha ritmi emasligini tekshiring")
                          if sig.context.pacemaker is False else
                          (" — проверьте, не ритм ли это стимулятора или желудочковый",
                           " — stimulyator yoki qorincha ritmi emasligini tekshiring"))
        rhythm = Finding(code="wide_rhythm_unclear", group="rhythm",
                         label_ru=f"Ритм с ЧСС {hr}/мин, ширина QRS не измерена{ask_ru}",
                         label_uz=f"Ritm, YUT {hr}/daq, QRS kengligi o'lchanmadi{ask_uz}", evidence=ev, confidence=0.6)
    limited = Finding(
        code=LIMITED_READING, group="quality",
        label_ru="Прочитан только пульс: ширина QRS, интервалы, ось и ST на этой записи не оценивались — прочитайте ЭКГ сами",
        label_uz="Faqat puls o'qildi: QRS kengligi, intervallar, o'q va ST bu yozuvda baholanmadi — EKGni o'zingiz o'qing",
        evidence=ev[:1], confidence=0.9)
    findings.findings = [*([rhythm] if rhythm else []), *keep, limited]
    audit.append(f"[L4] beats by the repeat of the signal: only the rate is stated, dropped {dropped} (D435)")


JUNCTION_NET = False            # D433: not accepted: found 6 of 17 (Chapman) and 2 of 19 (Georgia)
POSSIBLE_JUNCTIONAL = "possible_junctional_rhythm"
JUNCTION_NET_MIN_P = 0.2        # D433: held-out people: 42 % of the junctional rhythms, about 11 false lines in 10,000 records
JUNCTION_MAX_RR_CV = 0.12       # a junctional rhythm is regular; the P of an uneven one is lost for other reasons
_JUNCTION_SILENT = frozenset({"supraventricular_tachycardia", "atrial_fibrillation", "possible_atrial_fibrillation",
                              "atrial_flutter", "paced_rhythm", "pacemaker_said", "ventricular_fibrillation",
                              "complete_av_block", "probable_av_block_2to1", "second_degree_av_block_mobitz1",
                              "slow_wide_escape_rhythm"})     # a wide escape is not junctional, a complete block is asked about


def _possible_junctional(sig, m, norms: dict, findings: FindingSet, audit: list[str]) -> None:
    """D433: "possible junctional rhythm, check the P" from the network over the median beat. As the possible WPW: a separate
    code that no rule, alert or ST context reads, and no other name is taken back. Recordings only: a photo's small waves are
    the digitiser's, and no photographed junctional rhythm was at hand to check it on."""
    import numpy as np

    from cardiolens.ml.junction_check import junctional_probability

    rp = m.r_peaks_samples or []
    if (not JUNCTION_NET or sig.provenance.digitized or len(rp) < 4 or norms.get("age_group") == "pediatric"
            or findings.codes() & (_JUNCTION_SILENT | _VT_FAMILY)):
        return
    rr = np.diff(np.asarray(rp, float))
    if not rr.std() <= JUNCTION_MAX_RR_CV * rr.mean():
        return
    p = junctional_probability(sig, rp)
    if p is None or not p >= JUNCTION_NET_MIN_P:
        return
    findings.findings.append(Finding(
        code=POSSIBLE_JUNCTIONAL, group="rhythm",
        label_ru=("Возможен узловой ритм (из АВ-соединения) — проверьте P: при узловом ритме его перед QRS "
                  "нет или он отрицательный во II, III, aVF; если P идут независимо от QRS — исключите полную АВ-блокаду"),
        label_uz=("Tugun ritmi (AV-birikmadan) ehtimoli bor — P ni tekshiring: tugun ritmida u QRS oldida yo'q "
                  "yoki II, III, aVF da manfiy bo'ladi; P tishchalari QRS ga bog'liq bo'lmasa — to'liq AV-blokadani istisno qiling"),
        evidence=[Evidence(feature="junction_net_p", value=f"{p:.2f}")], confidence=0.5))
    audit.append(f"[L4] possible junctional rhythm: network on the median beat p={p:.2f} >= {JUNCTION_NET_MIN_P:g} (D433)")


def _rr_cv_without(rpeaks, pvc_idx) -> float | None:
    """RR coefficient of variation leaving out the intervals into and out of each PVC."""
    import numpy as np

    rr = np.diff(np.asarray(rpeaks, dtype=float))
    drop = {k for i in pvc_idx for k in (i - 1, i)}
    keep = np.array([v for k, v in enumerate(rr) if k not in drop])
    if keep.size < 4:
        return None
    return float(np.std(keep) / (np.mean(keep) + 1e-9))


# A paced QRS is wide with secondary ST-T and a left axis by construction: these are not
# separate diagnoses under a pacemaker (ported from claude/vibrant-curie-ro1zsz).
# Nor is AF by the P/RR rule (D91): paced beats have no P and the pacer sets the RR;
# on 294 PTB-XL paced records it fired 55 times, once with AF in the report.
# AF second path (D205): names that contradict a possible AF and are taken back when it is raised.
_AF_CONTRADICTED = {"sinus_rhythm", "supraventricular_ectopy", "atrial_bigeminy", "atrial_trigeminy",
                    "sinus_arrhythmia"}


_PR_CODES = ("first_degree_av_block", "pr_borderline")


def _pr_unstable(sig, findings: FindingSet, audit: list[str]) -> None:
    """D263: the ECG scanner flags a read whose PR rests on fallback P onsets (PR_UNSTABLE, R7): the
    findings that rest on PR are withheld and PR is said to be approximate."""
    notes = list(getattr(sig.provenance, "notes", None) or [])
    warned = {w.strip() for n in notes if n.startswith("warnings:") for w in n[len("warnings:"):].split(",")}
    if "PR_UNSTABLE" not in warned:
        return
    dropped = [f.code for f in findings.findings if f.code in _PR_CODES]
    findings.findings = [f for f in findings.findings if f.code not in _PR_CODES]
    findings.findings.append(Finding(
        code="pr_approximate", group="quality",
        label_ru="PR ориентировочно: начало зубца P на снимке определено неуверенно — АВ-проведение по этой записи "
                 "не оценивается",
        label_uz="PR taxminiy: suratda P tishining boshlanishi ishonchsiz aniqlangan — bu yozuv bo'yicha AV o'tkazuvchanlik "
                 "baholanmaydi",
        confidence=0.9))
    audit.append(f"[L4] PR_UNSTABLE from the scanner: withheld {dropped} (D263)")


def _column_join(m: Measurements, findings: FindingSet, audit: list[str]) -> None:
    """D455: where the columns of a page meet and no lead runs through, a beat may be cut in two. The doctor is told of a beat put
    back there, and of an interval of two usual ones over the join that was left as it is."""
    if not (m.join_beats_s or m.join_doubts_s):
        return
    at = ", ".join(f"{t:.1f}".replace(".", ",") for t in (m.join_beats_s or m.join_doubts_s))
    if m.join_beats_s:
        ru = (f"На стыке колонок листа (около {at} с) один удар виден не целиком и восстановлен по остаткам линии и зубцу T — "
              "проверьте это место по листу")
        uz = (f"Varaq ustunlari tutashgan joyda ({at} s atrofida) bitta zarba to'liq ko'rinmaydi, chiziq qoldig'i va T tishi bo'yicha "
              "tiklandi — shu joyni varaqdan tekshiring")
    else:
        ru = (f"Длинный промежуток приходится на стык колонок листа (около {at} с): там мог потеряться удар, но это может быть и "
              "настоящая пауза — проверьте по листу")
        uz = (f"Uzun oraliq varaq ustunlari tutashgan joyga to'g'ri keladi ({at} s atrofida): u yerda zarba yo'qolgan yoki haqiqiy "
              "pauza bo'lishi mumkin — varaqdan tekshiring")
    findings.findings.append(Finding(code=COLUMN_JOIN, group="quality", label_ru=ru, label_uz=uz, confidence=0.9,
                                     evidence=[Evidence(feature="put_back_s" if m.join_beats_s else "doubtful_s", value=at)]))
    audit.append(f"[L3] columns join: beats put back {m.join_beats_s}, doubtful {m.join_doubts_s} (D455)")


COLUMN_JOIN = "column_join"


def _photos_not_all_used(sig, findings: FindingSet, audit: list[str]) -> None:
    """D351: of several photos sent as one ECG, not all went into the record — some repeat the same leads (a record by
    time is not joined yet), some could not be read. The doctor is told, not left to think all of them were read.
    A note on how the record was read («quality»): nothing in the heart explains it (review: «other» made it an
    implausible finding with a false «artefact or swapped electrodes» line)."""
    import re

    note = next((n for n in (sig.provenance.notes or []) if n.startswith("photos used: ")), None)
    m = re.fullmatch(r"photos used: (\d+) of (\d+)(?:; unread: (\d+))?", note or "")
    if not m or int(m.group(1)) >= int(m.group(2)):
        return
    k, n, unread = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
    repeat = n - k - unread
    ru, uz = [f"Разобрано {k} фото из {n}"], [f"{n} ta suratdan {k} tasi tahlil qilindi"]
    if unread:
        ru.append(f"не прочитано: {unread}")
        uz.append(f"o'qilmadi: {unread}")
    if repeat > 0:
        ru.append(f"повторяют уже прочитанные отведения: {repeat} — длинная запись по времени пока не склеивается")
        uz.append(f"allaqachon o'qilgan tarmoqlarni takrorlaydi: {repeat} — uzun yozuv vaqt bo'yicha hali birlashtirilmaydi")
    if k == 1:
        ru.append("разбор сделан по одному фото")
        uz.append("tahlil bitta surat bo'yicha")
    findings.findings.append(Finding(
        code="photos_not_all_used", group="quality",
        label_ru="; ".join(ru), label_uz="; ".join(uz),
        evidence=[Evidence(feature="photos_used", value=f"{k}/{n}")], confidence=1.0))
    audit.append(f"[L4] photos used {k} of {n}, unread {unread} (D351)")


def _approximate_long_qt(sig, findings: FindingSet, audit: list[str]) -> None:
    """D219: a record read off an enlarged small picture says so (``photo_low_resolution``), and its QT
    is approximate (bench: 10-70 ms off): a long QT within ENLARGED_QTC_MARGIN_MS of the limit is reported
    as approximate, not as the critical alert."""
    from cardiolens.layer1_ingestion.image_prep import ENLARGED_NOTE, ENLARGED_QTC_MARGIN_MS

    f = findings.by_code("long_qt")
    enlarged = ENLARGED_NOTE in (sig.provenance.notes or [])
    if enlarged and findings.by_code("photo_low_resolution") is None:
        # The doctor still hears that the picture was small: the bench vouches for rate and QRS, not for
        # the ST levels or voltages of an enlarged picture.
        findings.findings.append(Finding(
            code="photo_low_resolution", group="other",
            label_ru="Сжатый снимок низкого разрешения увеличен перед чтением: ЧСС и ритм надёжны, интервалы, "
                     "ST и вольтаж ориентировочны — для точного заключения пришлите оригинал с камеры",
            label_uz="Past aniqlikdagi siqilgan surat o'qishdan oldin kattalashtirildi: YUT va ritm ishonchli, "
                     "intervallar, ST va voltaj taxminiy — aniq xulosa uchun kameradan asl nusxani yuboring",
            evidence=[Evidence(feature="enlarged", value="x2")], confidence=0.9))
    if f is None or not enlarged:
        return
    ev = {e.feature: e.value for e in f.evidence}
    try:
        qtc, upper = float(ev["qtc_ms"]), float(ev["upper"])
    except (KeyError, ValueError):
        return
    if qtc < upper + ENLARGED_QTC_MARGIN_MS:
        f.code = "long_qt_approximate"
        f.label_ru += " — ориентировочно: снимок низкого разрешения, проверьте QT по оригиналу"
        f.label_uz += " — taxminiy: past aniqlikdagi surat, QT ni asl nusxada tekshiring"
        audit.append(f"[L4] long QT from an enlarged picture within {ENLARGED_QTC_MARGIN_MS:g} ms: approximate (D219)")


def _af_second_path(sig, m, findings: FindingSet, audit: list[str]) -> None:
    """A model trained on Chapman/Ningbo (ml/af.py) where the AF rule is silent: at P(AF) >= its
    threshold it adds "possible AF — check" and withdraws the sinus / ectopy names that say otherwise.
    It never sets the AF finding itself, and does nothing without its model file."""
    from cardiolens.ml.af import af_features, af_probability, load_af_model

    codes = findings.codes()
    model = load_af_model()
    if model is None or codes & {"atrial_fibrillation", "atrial_flutter", "ventricular_tachycardia"}:
        return
    if len(m.r_peaks_samples or []) < 7:
        return
    p = af_probability(af_features(sig, m), model)
    if p < float(model["threshold"]):
        return
    dropped = sorted(codes & _AF_CONTRADICTED)
    findings.findings = [f for f in findings.findings if f.code not in _AF_CONTRADICTED]
    findings.findings.append(Finding(
        code="possible_atrial_fibrillation", group="rhythm",
        label_ru="Возможна фибрилляция предсердий — проверьте по записи (ритм нерегулярен, волна перед QRS "
                 "не повторяется)",
        label_uz="Bo'lmachalar fibrillyatsiyasi bo'lishi mumkin — yozuv bo'yicha tekshiring",
        evidence=[Evidence(feature="af_model_p", value=f"{p:.2f}")], confidence=round(min(0.7, p), 2)))
    audit.append(f"[L4] AF second path (D205): p={p:.2f}; withdrew {dropped}")



def _speed_assumed_alerts(safety: SafetyResult, m) -> None:
    """D403: a photo read at the assumed 25 mm/s. The rate and pause alerts stay (same code, same escalation) and
    name the value a 50 mm/s strip would give, with what to do: a 64/min strip at 50 mm/s reads 32/min at 25."""
    for a in safety.alerts:
        if a.code == "severe_bradycardia" and m.heart_rate_bpm:
            hr = round(m.heart_rate_bpm)        # rounded first, so the two values read as x and 2x
            ru = (f"; ЧСС {hr}/мин при 25 мм/с, если на ленте 50 мм/с — {2 * hr}/мин: проверьте скорость "
                  "на ленте и повторите анализ, указав её")
            uz = (f"; 25 mm/s da YuQS {hr}/daq, lentada 50 mm/s bo'lsa — {2 * hr}/daq: lentadagi tezlikni "
                  "tekshiring va uni ko'rsatib tahlilni takrorlang")
        elif a.code == "ventricular_pause" and m.max_rr_ms:
            s = m.max_rr_ms / 1000.0
            ru = (f"; пауза {s:.1f} с при 25 мм/с, если на ленте 50 мм/с — {s / 2:.1f} с: проверьте скорость на "
                  "ленте и повторите анализ, указав её")
            uz = (f"; 25 mm/s da pauza {s:.1f} s, lentada 50 mm/s bo'lsa — {s / 2:.1f} s: lentadagi tezlikni "
                  "tekshiring va uni ko'rsatib tahlilni takrorlang")
        else:
            continue
        a.label_ru = _before_hint(a.label_ru, ru, SLOW_HINT[0])
        a.label_uz = _before_hint(a.label_uz, uz, SLOW_HINT[1])
        safety.audit_log.append(f"[{a.log_id}] paper speed assumed 25 mm/s: the 50 mm/s value named (D403)")


def _before_hint(label: str, note: str, hint: str) -> str:
    """``label`` + ``note``, with ``note`` placed before a trailing ``hint`` (D330)."""
    return label[: -len(hint)] + note + hint if hint and label.endswith(hint) else label + note


def _pause_finding(m, pc, codes: set[str], ectopic: set[int], uneven: bool = False):
    """The pause finding (D258). AF / flutter: a long RR is a pause of the ventricular response, not a sinus pause
    (named from finding_ms). Sinus: a long RR right after a premature beat is its compensatory pause (not named
    below critical_ms); the ratio trigger (RR < finding_ms) not where sinus arrhythmia is named. The >= 3 s alert
    is raised by the safety layer whatever the rhythm."""
    if m.max_rr_ms is None:
        return None
    rp = list(m.r_peaks_samples or [])
    long_after = None
    if len(rp) >= 2:
        rr = [b - a for a, b in pairwise(rp)]
        long_after = int(max(range(len(rr)), key=rr.__getitem__))   # the beat before the longest RR
    ev = [Evidence(feature="max_rr_ms", value=f"{m.max_rr_ms:.0f}"),
          Evidence(feature="pause_ratio", value=str(m.pause_ratio))]
    if codes & {"atrial_fibrillation", "possible_atrial_fibrillation", "atrial_flutter"}:
        if m.max_rr_ms < pc.finding_ms:
            return None
        return Finding(code="rr_pause_af", group="rhythm",
                       label_ru=f"Пауза желудочкового ритма {m.max_rr_ms:.0f} мс при фибрилляции / трепетании предсердий",
                       label_uz=f"BF / bo'lmachalar titrashida qorincha ritmi pauzasi {m.max_rr_ms:.0f} ms",
                       evidence=ev, confidence=0.7, critical=m.max_rr_ms >= pc.critical_ms)
    if long_after is not None and long_after in ectopic and m.max_rr_ms < pc.critical_ms:
        return None
    # The ratio trigger (RR < finding_ms): not where sinus arrhythmia explains the long cycle (PTB-XL NORM SARRH
    # at 1.82-1.87); the compensatory pause is excluded above.
    # D394: nor where Mobitz I is named — its pause is the dropped beat.
    # D426: nor in an uneven rhythm whose AF was withdrawn.
    if m.max_rr_ms < pc.finding_ms and (uneven or (m.pause_ratio or 0) < pc.ratio
                                        or codes & {"sinus_arrhythmia", "second_degree_av_block_mobitz1"}):
        return None
    return Finding(code="sinus_pause", group="rhythm",
                   label_ru=f"Пауза ритма {m.max_rr_ms:.0f} мс (RR ×{m.pause_ratio})",
                   label_uz=f"Ritm pauzasi {m.max_rr_ms:.0f} ms (RR ×{m.pause_ratio})",
                   evidence=ev, confidence=0.8, critical=m.max_rr_ms >= pc.critical_ms)

SAID_PACED_QRS_MIN_MS = 120.0   # D406, D424: a ventricular-paced QRS is wide; narrower — the patient's own beats
_PACED_EXCLUDES = ("lbbb", "rbbb", "wide_qrs_nonspecific", "lvh", "lvh_probable",
                   "first_degree_av_block", "sinus_rhythm", "left_axis_deviation", "st_depression",
                   "t_inversion", "secondary_st_t_change", "pathological_q_waves", "brugada_pattern",
                   "atrial_fibrillation", "left_anterior_fascicular_block",
                   "left_posterior_fascicular_block", "incomplete_rbbb", "supraventricular_ectopy",
                   "atrial_bigeminy", "atrial_trigeminy", "sinus_arrhythmia", "possible_atrial_fibrillation",
                   "wpw_preexcitation",   # D234: a paced QRS slurs every lead like a delta wave
                   "wide_qrs_tachycardia",   # D252: a paced QRS is wide by design
                   "pr_borderline")          # D390: the pacer sets the AV delay, as for first_degree_av_block


@functools.lru_cache(maxsize=2)
def _load_ml(path: str):
    from cardiolens.ml.model import load_model

    return load_model(path)


def _ml_path(cfg: AppConfig) -> Path:
    p = Path(cfg.ml.model_path)
    return p if p.is_absolute() else configs_dir().parent / p


def _ml_model(cfg: AppConfig):
    """The learnable-layer model named in the config, or None (rules-only)."""
    return _load_ml(str(_ml_path(cfg)))


def ml_status(cfg: AppConfig) -> dict:
    """What /health reports about the learnable layer (D167): ``loaded`` when the model file
    is present and usable, ``absent`` when the pipeline runs on rules alone."""
    p = _ml_path(cfg)
    model = _ml_model(cfg) if cfg.ml.enabled else None
    return {"enabled": cfg.ml.enabled, "model": "loaded" if model is not None else "absent",
            "path": str(p), "file_present": p.exists(),
            "classes": sorted(model.classes) if model is not None and hasattr(model, "classes") else []}


def _quality_ok(quality, threshold: float) -> bool:
    sqi = quality.per_lead_sqi
    if not sqi:
        return False
    good = sum(1 for s in sqi if s >= threshold)
    return good >= 0.7 * len(sqi)  # >=70% of leads acceptable
