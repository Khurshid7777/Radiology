"""D381: the D370 rule (k 0.6, r 0.7, unchanged) and the current core on the MIMIC-IV-ECG even-subject sets.

    python tools/avb_bench/d381.py <dump dir>          # rows f_mimic_*.jsonl from resid_feats.py mimic

Prints, per set (avb2 / sb / norm): n, core names any AV block, rule finds a block (complete / second), alerts.
Then, for the rule's hits, where the "blocked" P sits: share of the R-R interval after the previous R, and whether it is
before the estimated end of T (R + QT - QRS/2). Numbers only.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d370

CORE_AVB = {"complete_av_block", "probable_av_block_2to1", "second_degree_av_block", "av_dissociation"}
K, R = 0.6, 0.7


def blocked_pos(r):
    """Positions of the rule's counted 'P without QRS' in the best lead: (fraction of R-R, before T end)."""
    rp = np.array(r.get("rp") or [], int)
    best = max((ln for ln in ("II", "V1", "III", "aVF") if ln in r), key=lambda ln: len(r[ln]["grid"]), default=None)
    if best is None or len(rp) < 3:
        return []
    L, out = r[best], []
    shape = L.get("shape") or [None] * len(L["grid"])
    t_end = ((r.get("qt") or 400) - (r.get("qrs") or 90) / 2) / 1000 * d370.FS
    for i, t in enumerate(L["grid"]):
        nxt, prv = rp[rp > t], rp[rp <= t]
        if not len(prv) or (len(nxt) and (nxt[0] - t) / d370.FS <= 0.45):
            continue
        s = shape[i]
        if not s or (L.get("cond_amp") and s[0] < K * L["cond_amp"]) or (s[1] is not None and s[1] < R):
            continue
        rr = (nxt[0] - prv[-1]) if len(nxt) else np.median(np.diff(rp))
        out.append((float((t - prv[-1]) / rr), bool(t - prv[-1] < t_end)))
    return out


def main():
    rows = [json.loads(x) for f in sorted(Path(sys.argv[1]).glob("f_mimic_*.jsonl")) for x in f.read_text().splitlines()]
    rows = [r for r in rows if "error" not in r]
    for s in ("avb2", "sb", "norm"):
        g = [r for r in rows if r["labels"] == [s]]
        hit = [d370.rule(r, K, R) for r in g]
        pos = [p for r, h in zip(g, hit, strict=True) if h for p in blocked_pos(r)]
        print(json.dumps({
            "set": s, "n": len(g),
            "core_avb": d370.pct(g, lambda r: bool(CORE_AVB & set(r["codes"]))),
            "core_af": d370.pct(g, lambda r: bool({"atrial_fibrillation", "possible_atrial_fibrillation"} & set(r["codes"]))),
            "rule_any": round(100 * sum(h is not None for h in hit) / max(1, len(g)), 2),
            "rule_complete": round(100 * sum(h == "complete" for h in hit) / max(1, len(g)), 2),
            "rule_or_core": d370.pct(g, lambda r: d370.rule(r, K, R) is not None or bool(CORE_AVB & set(r["codes"]))),
            "alerts": d370.pct(g, lambda r: bool(r["alerts"])),
            "hr_med": float(np.median([r["hr"] for r in g if r.get("hr")])) if g else None,
            "blocked_p_frac_rr_med": round(float(np.median([p[0] for p in pos])), 2) if pos else None,
            "blocked_p_in_T": round(float(np.mean([p[1] for p in pos])), 2) if pos else None,
        }))


if __name__ == "__main__":
    main()
