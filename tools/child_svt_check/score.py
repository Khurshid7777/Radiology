"""D441: score.py <zzu list> <leipzig list> <adults list> <zzu rows,...> <leipzig rows,...> <adults rows,...>    the conditions 1-5"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

SVT = "supraventricular_tachycardia"
IS_SVT, NEAR = "Supraventricular tachycardia", {"Junctional tachycardia", "Ectopic atrial tachycardia, unifocal"}
AF_FL, AF = {"Atrial fibrillation", "Atrial flutter"}, {"atrial_fibrillation", "possible_atrial_fibrillation"}
SINUS, NORMAL = "Sinus tachycardia", "Normal ECG"
RECORDS, WINDOWS, ADULTS = 7089, 104, 1000
UNREAD = 0.01            # of the children: more unread ones and the shares say little


def named(r: dict) -> bool:
    return "error" not in r and SVT in r["new"]["codes"]


def share(rows: list[dict]) -> float | None:
    """Not rounded: one of 960 is over 0.1 %."""
    return sum(map(named, rows)) / len(rows) if rows else None


def score(zzu: list[dict], leipzig: list[dict], adults: list[dict], n_zzu: int = RECORDS, n_adults: int = ADULTS,
          n_leipzig: int = WINDOWS) -> dict:
    rows = [*zzu, *leipzig, *adults]
    failed = [r for r in rows if "error" in r]
    svt = [r for r in zzu if IS_SVT in r["dx"]]
    # by the site's own rate, which the rule does not touch; one that could not be read counts as missed in both shares
    fast = [r for r in svt if "error" in r or (r["new"]["hr"] or 0) >= (220 if r["age"] < 1 else 180)]
    read_ok = [r for r in zzu if "error" not in r]             # an unread one is no right answer either
    sinus = [r for r in read_ok if SINUS in r["dx"] and IS_SVT not in r["dx"] and not NEAR & set(r["dx"])]
    normal = [r for r in read_ok if NORMAL in r["dx"]]
    new = [r for r in zzu if named(r)]
    true = [r for r in new if IS_SVT in r["dx"] or NEAR & set(r["dx"])]
    by, rest = defaultdict(list), defaultdict(list)
    for r in leipzig:
        kind = r["kind"].upper().split("+")[0]          # aberrant ones are written small
        if kind in ("AVRT", "AVNRT") and r["age"] <= 15:
            by[r["rec"]].append(named(r))
        elif r["age"] <= 15:
            rest[kind].append(named(r))
    mean = sum(sum(v) / len(v) for v in by.values()) / len(by) if by else 0.0
    alerts = [r for r in [*zzu, *leipzig] if "old" in r and "new" in r and r["old"]["al"] != r["new"]["al"]]
    other = [r for r in [*zzu, *leipzig] if "old" in r and "new" in r and not named(r) and r["old"]["codes"] != r["new"]["codes"]]
    compared = sum("old" in r for r in zzu)
    adult = [r for r in adults if "error" in r or r["old"]["codes"] != r["new"]["codes"] or r["old"]["al"] != r["new"]["al"]]
    ok = {
        "the lists are whole": len(zzu) == n_zzu and len(adults) == n_adults and len(leipzig) == n_leipzig and bool(by)
        and len({r["file"] for r in zzu}) == len(zzu) and len({r["file"] for r in leipzig}) == len(leipzig),
        "1: SVT named in >= 50 %": (share(svt) or 0) >= 0.5,
        "1: of the fast ones >= 80 %": (share(fast) or 0) >= 0.8,
        "2: Leipzig, >= 60 % of the attacks, mean over patients": mean >= 0.6,
        "3: sinus tachycardia <= 1 %": bool(sinus) and share(sinus) <= 0.01,
        "3: normal <= 0.1 %": bool(normal) and share(normal) <= 0.001,
        "4: at least half of the new lines true": bool(new) and len(true) >= len(new) / 2,
        "5: no adult answer differs": not adult,
        "5: no alert of a child differs, nothing without the line": not alerts and not other,
        "5: compared with the site on at least a fifth": compared >= len(zzu) / 5,
        "few unread": sum("error" in r for r in [*zzu, *leipzig]) <= UNREAD * (len(zzu) + len(leipzig)),
        "5: no failure that is new": not [r for r in failed if r.get("answered before", True)],
    }
    return {"SVT": f"{sum(map(named, svt))} of {len(svt)}, patients {len({r['pt'] for r in svt if named(r)})} of {len({r['pt'] for r in svt})}",
            "fast SVT": f"{sum(map(named, fast))} of {len(fast)}",
            "Leipzig": {k: f"{sum(v)} of {len(v)}" for k, v in sorted(by.items())}, "Leipzig mean": round(mean, 3),
            "Leipzig, no attack of SVT": {k: f"{sum(v)} of {len(v)}" for k, v in sorted(rest.items())},
            "an AF or flutter label, named": f"{sum(named(r) for r in zzu if AF_FL & set(r['dx']))} of {sum(bool(AF_FL & set(r['dx'])) for r in zzu)}",
            "a VT label, named": f"{sum(named(r) for r in zzu if 'Ventricular tachycardia' in r['dx'])} of {sum('Ventricular tachycardia' in r['dx'] for r in zzu)}",
            "an AF of the site taken away": [r["file"] for r in [*zzu, *leipzig] if "old" in r and AF & set(r["old"]["codes"]) - set(r["new"]["codes"])],
            "sinus tachycardia": f"{sum(map(named, sinus))} of {len(sinus)}", "normal": f"{sum(map(named, normal))} of {len(normal)}",
            "new lines": f"{len(new)}, true {len(true)}",
            "false": [f"{r['file'][-10:]} {r['age']:.1f} y {r['new']['hr']} {r['new']['score']} {r['dx'][:3]}" for r in new if r not in true],
            "missed": [f"{r['file'][-10:]} {r['age']:.1f} y {r.get('new', {}).get('hr')} {r.get('new', {}).get('codes', [])[:3]}" for r in svt if not named(r)],
            "told to rule it out": sum(r.get("new", {}).get("note", False) for r in zzu),
            "adults differ": [r["name"] for r in adult], "alerts differ": len(alerts), "others differ": len(other),
            "failed": [f"{r.get('file') or r.get('name')} {r['error']}" for r in failed], "conditions": ok, "accepted": all(ok.values())}


def read(files: str) -> list[dict]:
    return [json.loads(s) for f in files.split(",") for s in Path(f).read_text().splitlines()]


def main() -> None:
    key = {0: "file", 1: "file", 2: "name"}
    rows = []
    for i in range(3):
        want = [(r.get("db"), r[key[i]]) for r in json.loads(Path(sys.argv[1 + i]).read_text())]
        got = read(sys.argv[4 + i])
        assert sorted(map(str, want)) == sorted(str((r.get("db"), r[key[i]])) for r in got), f"rows of list {i} are not the list"
        rows.append(got)
    print(json.dumps(score(*rows), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
