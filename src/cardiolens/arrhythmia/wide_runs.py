"""D454: runs of wide, unlike beats seen in all the leads together.

The run rule of D40 rests on the beats of the rhythm lead and on a run faster than the rhythm. On twelve leads it missed runs a
reader sees at once: wide complexes that are small in II were never found as beats, and a run of 105 a minute beside a sinus
rhythm of 97 was not "faster". Here every lead is read in the height of its own beats, a beat is strange when most of the leads
say so, and a run is three and more strange wide beats in a row at 100 a minute and more, whatever the rhythm beside it."""

from __future__ import annotations

import numpy as np

VOTE_MIN = 0.58            # share of the leads in which the beat is not the usual one
VOTE_SURE = 0.90           # ... so many of them need no width of its own (a fusion beat inside the run)
WIDER_MS = 15.0            # wider than the usual beat by this much, in the same measure
RUN_MIN_BEATS = 3
RUN_MAX_RR_MS = 600.0      # >= 100/min
RUN_WIDE_SHARE = 0.67      # of the run's beats that are wide themselves
MIN_LEADS = 6
LIVING_UV = 50.0
NARROW_QRS_MS = 110.0      # under it the usual beat of the record is the sample, not the narrowest one
_SIDE_S, _WIDTH_S, _SHIFT_S, _BASE_S = 0.09, 0.12, 0.03, 0.3
_PEAK_MIN, _PEAK_APART_S, _NEW_APART_S = 0.45, 0.20, 0.24
_T_WAVE_S, _T_WAVE_STEEP = 0.46, 0.70      # a wave so close behind a beat and so much flatter is its T, in a bundle branch block too
_ALIKE, _TALLER, _LOWER = 0.70, 2.2, 0.3
QUIET_MAX = 0.29           # the quiet quarter of the run itself against a usual beat; shaking for a part of the strip leaves the rest quiet
SAMPLE_MIN = 3             # beats the usual one is made of: two ectopic beats of a wide rhythm are not its sample


def _flat(x: np.ndarray, fs: float) -> np.ndarray:
    """Each lead less its running mean of 0.6 s."""
    b = int(_BASE_S * fs)
    kernel = np.ones(2 * b + 1) / (2 * b + 1)
    return x - np.stack([np.convolve(np.pad(row, (b, b), "edge"), kernel, "valid") for row in x])


def _steepness(x: np.ndarray, rp: np.ndarray, fs: float) -> np.ndarray:
    """The median over the leads of the change in 40 ms, each lead in the height of its own beats: wide complexes count as much as
    narrow ones, and the noise of a lead or two does not count at all."""
    d, w, k = max(1, int(0.02 * fs)), int(_WIDTH_S * fs), int(0.04 * fs)
    step = np.zeros_like(x)
    step[:, d:-d] = np.abs(x[:, 2 * d:] - x[:, :-2 * d])
    height = np.array([np.median([np.ptp(row[max(0, r - w):r + w]) for r in rp]) for row in x]) + 1e-9
    return np.convolve(np.median(step / height[:, None], axis=0), np.ones(k) / k, mode="same")


def _width_ms(env: np.ndarray, at: int, w: int, fs: float) -> float:
    """The unbroken steep stretch around the steepest moment. Bridging a notch of 30-50 ms found no more runs on the seen records and
    five more false ones, most of them paced (D454)."""
    part = env[at - w:at + w]
    level, a = 0.35 * part.max(), int(np.argmax(part))
    b = a
    while a > 0 and part[a - 1] > level:
        a -= 1
    while b < len(part) - 1 and part[b + 1] > level:
        b += 1
    return (b - a) / fs * 1000.0


def _centred(x: np.ndarray) -> np.ndarray:
    return x - x.mean(axis=-1, keepdims=True)


def wide_runs(signal: np.ndarray, r_peaks, fs: float, qrs_ms: float | None = None) -> list[tuple[float, int, int]]:
    """``(start, s; beats; rate per minute)`` of every run; ``signal``: leads x samples, µV."""
    x = np.nan_to_num(np.asarray(signal, dtype=np.float64))
    x = x[np.ptp(x, axis=1) > LIVING_UV] if x.ndim == 2 and x.size else x
    rp = np.asarray(r_peaks if r_peaks is not None else [], dtype=int)
    half, w, shift = int(_SIDE_S * fs), int(_WIDTH_S * fs), int(_SHIFT_S * fs)
    edge = half + w + shift
    if x.ndim != 2 or len(x) < MIN_LEADS or len(rp) < 4 or x.shape[1] <= 2 * edge:
        return []
    from scipy.signal import find_peaks

    x = _flat(x, fs)
    env = _steepness(x, rp, fs)
    peak = lambda r: float(env[max(0, r - w):r + w].max())
    usual = float(np.median([peak(r) for r in rp]))
    found, _ = find_peaks(env, height=_PEAK_MIN * usual, distance=max(1, int(_PEAK_APART_S * fs)))
    new = {int(p) for p in found if np.min(np.abs(rp - p)) > _NEW_APART_S * fs}
    beats = np.unique(np.r_[rp, sorted(new)]).astype(int)
    steep = {int(u): peak(int(u)) for u in beats}
    kept: list[int] = []
    for u in map(int, beats):
        if not (u in new and kept and u - kept[-1] < _T_WAVE_S * fs and steep[u] < _T_WAVE_STEEP * steep[kept[-1]]):
            kept.append(u)
    beats = np.array(kept, dtype=int)
    beats = beats[(beats >= edge) & (beats + edge < x.shape[1])]
    if len(beats) < 5:
        return []
    width = np.array([_width_ms(env, u, w, fs) for u in beats])
    narrow = float(np.sort(width)[:max(3, len(width) // 4)].mean())
    sample = np.flatnonzero(width <= narrow + WIDER_MS)
    shape = np.stack([x[:, u - half:u + half] for u in beats])
    if qrs_ms and qrs_ms < NARROW_QRS_MS:
        flat = _centred(shape)
        middle = np.median(flat, axis=0)
        alike = (flat * middle).sum(axis=(1, 2)) / (np.sqrt((flat * flat).sum(axis=(1, 2)) * (middle * middle).sum()) + 1e-9)
        if (alike >= 0.8).sum() >= 3:
            sample = np.flatnonzero(alike >= 0.8)
            narrow = float(np.median(width[sample]))
    if len(sample) < SAMPLE_MIN:
        return []
    own = _centred(np.median(shape[sample], axis=0))
    size = np.sqrt((own * own).sum(axis=1)) + 1e-9
    vote = np.empty(len(beats))
    for i, u in enumerate(beats):
        best = 1.0
        for d in range(-shift, shift + 1, max(1, shift // 5)):
            s = _centred(x[:, u + d - half:u + d + half])
            n = np.sqrt((s * s).sum(axis=1)) + 1e-9
            strange = ((s * own).sum(axis=1) / (n * size) <= _ALIKE) | (n / size > _TALLER) | (n / size < _LOWER)
            best = min(best, float(strange.mean()))
        vote[i] = best
    wide = width >= narrow + WIDER_MS
    bad = (np.round(vote, 2) >= VOTE_MIN) & (wide | (vote >= VOTE_SURE))
    rr = np.diff(beats) / fs * 1000.0
    out, i = [], 0
    while i < len(beats):
        j = i
        while j < len(beats) and bad[j]:
            j += 1
        if (j - i >= RUN_MIN_BEATS and wide[i:j].mean() >= RUN_WIDE_SHARE and rr[i:j - 1].mean() <= RUN_MAX_RR_MS
                and np.percentile(env[beats[i] - w:beats[j - 1] + w], 25) <= QUIET_MAX * usual):
            out.append((round(float(beats[i] / fs), 1), j - i, round(60000.0 / float(rr[i:j - 1].mean()))))
        i = max(j, i + 1)
    return out


def wide_run_finding(runs: list[tuple[float, int, int]]):
    from cardiolens.contracts.findings import Evidence, Finding

    start, n, rate = max(runs, key=lambda r: r[1])
    slow = rate < 120
    return Finding(
        code="ventricular_tachycardia", group="rhythm",
        label_ru=(f"Похоже на пробежку широких комплексов ({n} подряд, ~{rate}/мин, с {start:.0f}-й секунды): вероятна "
                  f"{'желудочковая тахикардия или ускоренный желудочковый ритм' if slow else 'неустойчивая ЖТ'}, аберрация не "
                  "исключена — проверьте это место во всех отведениях"),
        label_uz=(f"Keng komplekslar yugurishiga o'xshaydi ({n} ta ketma-ket, ~{rate}/daq, {start:.0f}-soniyadan): ehtimoliy "
                  f"{'qorincha taxikardiyasi yoki tezlashgan qorincha ritmi' if slow else 'beqaror JT'}, aberratsiya istisno "
                  "qilinmagan — shu joyni barcha tarmoqlarda tekshiring"),
        evidence=[Evidence(feature="run_beats", value=str(n)), Evidence(feature="run_rate_per_min", value=str(rate)),
                  Evidence(feature="runs", value=str(len(runs))), Evidence(feature="seen_in", value="all_leads")],
        confidence=0.6, critical=True)
