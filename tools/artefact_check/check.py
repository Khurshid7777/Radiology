"""D440: check.py <k>/<n> <what> <list.json> <out> [<folder of NSTDB> first|last]: the pipeline with the change ("new") and without ("old").

what: real    every record as it is; the old answer where the change took part and on every tenth record (nothing else can differ)
      noise   sinus rhythms and atrial fibrillations of the list with recorded artefacts of the MIT-BIH Noise Stress Test (em: an
              electrode that moves, ma: muscles, bw: wander) put on single electrodes; "first" half of the recordings for tuning,
              "last" for the acceptance. The rate and the names are compared with the answer to the clean record
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("no_qrs_check", Path(__file__).resolve().parents[1] / "no_qrs_check" / "check.py")
N = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(N)
M, H, P = N.M, N.H, N.P
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
ELECTRODES = ["RA", "LA", "LL", "V1", "V2", "V3", "V4", "V5", "V6"]
WHERE = ("arm", "leg", "chest", "all")
KINDS = ("em", "ma", "bw")
SIZES_UV = (120.0, 240.0)
SINUS = {"426783006", "427084000", "426177001", "427393009", "NORM", "SR", "SBRAD", "STACH", "SARRH", "1", "21", "22", "23"}
AF = {"164889003", "AFIB", "50"}
FLUTTER = {"164890007", "AFLT", "51"}


def run(sig, on: bool):
    M.NOISY_BEATS = on
    return P.run_pipeline(sig, mode="A")


def took_part(r) -> bool:
    return any("(D440)" in t for t in r.measurements.notes or [])


def beats(r) -> list[int]:
    return [int(i) for i in r.measurements.r_peaks_samples or []]


def real(i: int, q: dict) -> dict:
    on = run(H.load(q), True)
    out = {"new": N.answer(on), "changed": took_part(on)}
    if out["changed"] or i % 10 == 0:
        off = run(H.load(q), False)
        out.update(old=N.answer(off), same=N.whole(on) == N.whole(off), beats_old=beats(off), beats_new=beats(on))
    return out


def recordings(folder: str, half: str) -> dict[str, np.ndarray]:
    """uV at 500 a second; format 212, two channels, 360 a second, 200 a mV."""
    from scipy.signal import resample_poly

    out = {}
    for kind in KINDS:
        b = np.fromfile(Path(folder) / f"{kind}.dat", dtype=np.uint8).astype(int)
        b = b[:len(b) // 3 * 3].reshape(-1, 3)
        x = np.stack([b[:, 0] | (b[:, 1] & 15) << 8, b[:, 2] | (b[:, 1] >> 4) << 8]).astype(float)
        x = resample_poly(np.where(x > 2047, x - 4096, x) * 5.0, 25, 18, axis=1)
        m = x.shape[1] // 2
        out[kind] = x[:, :m] if half == "first" else x[:, m:]
    return out


def on_electrodes(rec: np.ndarray, where: str, uv: float, n: int, r) -> np.ndarray:
    """Twelve leads of an artefact of ``uv`` (rms over 0.5 Hz) that enters by one arm, the leg, one chest electrode or all nine."""
    from scipy.signal import butter, sosfiltfilt

    which = {"arm": [["RA", "LA"][r.integers(2)]], "leg": ["LL"], "chest": [f"V{r.integers(1, 7)}"], "all": ELECTRODES}[where]
    e = {k: np.zeros(n) for k in ELECTRODES}
    for k in which:
        i = r.integers(0, rec.shape[1] - n - 1000)
        s = sosfiltfilt(butter(2, 0.5, "high", fs=500, output="sos"), rec[r.integers(2)][i:i + n + 1000])[500:500 + n]
        e[k] = s / max(s.std(), 1.0) * uv
    ra, la, ll = e["RA"], e["LA"], e["LL"]
    w = (ra + la + ll) / 3
    return np.stack([la - ra, ll - ra, ll - la, ra - (la + ll) / 2, la - (ra + ll) / 2, ll - (ra + la) / 2, *(e[f"V{j}"] - w for j in range(1, 7))])


NOISE: dict[str, np.ndarray] = {}


def noise(i: int, q: dict) -> dict:
    dx = set(q["dx"])
    what = "AF" if dx & AF else "sinus" if q.get("sinus") or dx and dx <= SINUS else None
    sig = H.load(q)
    if what is None or [ln for ln in sig.lead_names] != LEADS or sig.sampling_rate_hz != 500:
        return {"skipped": True}
    base, r, out = run(H.load(q), False), np.random.default_rng(i), []
    clean = np.nan_to_num(np.asarray(sig.signal, float))
    for kind in KINDS:
        where, uv = WHERE[r.integers(len(WHERE))], float(r.choice(SIZES_UV))
        x = (clean + on_electrodes(NOISE[kind], where, uv, clean.shape[1], r)).astype(np.float32)
        row = {"kind": kind, "where": where, "uv": uv}
        for on in (False, True):
            s = H.load(q)
            s.signal = x.copy()
            row["new" if on else "old"] = N.answer(run(s, on))
        out.append(row)
    return {"what": what, "base": N.answer(base), "runs": out}


if __name__ == "__main__":
    k, n = map(int, sys.argv[1].split("/"))
    one = {"real": real, "noise": noise}[sys.argv[2]]
    if sys.argv[2] == "noise":
        NOISE.update(recordings(sys.argv[5], sys.argv[6]))
    todo = list(enumerate(json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))))
    with open(f"{sys.argv[4]}.{k}.jsonl", "w", encoding="utf-8") as f:
        for i, q in todo[k::n]:
            row = {a: b for a, b in q.items() if a != "path"}
            try:
                row.update(one(i, q))
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {str(e)[:90]}"
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
