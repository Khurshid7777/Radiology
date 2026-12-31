"""D400: ask MedGemma (local llama-server, OpenAI API) about each rendered sheet; one JSON line per record, resumable.

    python tools/medgemma_d400/ask.py data/ptbxl PNG_DIR OUT.jsonl --split tune [--url http://127.0.0.1:8899]
"""
import argparse
import base64
import json
import re
import time
import urllib.request
from pathlib import Path

KEYS = {"AF": "atrial_fibrillation_or_flutter", "AVB1": "first_degree_av_block", "LBBB": "left_bundle_branch_block",
        "RBBB": "right_bundle_branch_block", "LVH": "left_ventricular_hypertrophy", "PACED": "paced_rhythm",
        "MI": "old_myocardial_infarction"}
PROMPT = ("This is a standard 12-lead ECG printed at 25 mm/s and 10 mm/mV: a 3x4 layout (I, II, III | aVR, aVL, aVF | "
          "V1-V3 | V4-V6, 2.5 s each) with a 10 s lead II rhythm strip at the bottom. Read it as a cardiologist. For each "
          "finding answer true or false. Reply with JSON only, no other text: {"
          + ", ".join(f'"{k}": false' for k in KEYS.values()) + "}")

SCHEMA = {"type": "object", "properties": {k: {"type": "boolean"} for k in KEYS.values()},
          "required": list(KEYS.values()), "additionalProperties": False}
# v3 (tune): a short reading first (rhythm, PR, QRS width and shape, voltage, Q waves), then the answers
PROMPT_V3 = ("This is a standard 12-lead ECG printed at 25 mm/s and 10 mm/mV: a 3x4 layout (I, II, III | aVR, aVL, aVF | "
             "V1-V3 | V4-V6, 2.5 s each) with a 10 s lead II rhythm strip at the bottom. Read it as a cardiologist: first "
             "write a short reading in \"reading\" (rhythm and regularity, P waves, PR interval, QRS width and shape in V1 "
             "and V6, voltage, pacing spikes, pathological Q waves), then answer each finding true or false.")
SCHEMA_V3 = {"type": "object", "properties": {"reading": {"type": "string", "maxLength": 600},
                                              **{k: {"type": "boolean"} for k in KEYS.values()}},
             "required": ["reading", *KEYS.values()], "additionalProperties": False}


def parse(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    out = {}
    for cat, k in KEYS.items():
        v = d.get(k)
        if isinstance(v, str):
            v = v.strip().lower() in ("true", "yes")
        if not isinstance(v, bool):
            return None
        out[cat] = v
    return out


def ask(url: str, png: Path, v3: bool = False) -> tuple[str, float]:
    b64 = base64.b64encode(png.read_bytes()).decode()
    body = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        {"type": "text", "text": PROMPT_V3 if v3 else PROMPT}]}], "temperature": 0, "max_tokens": 600 if v3 else 200,
        "response_format": {"type": "json_schema", "json_schema": {"name": "findings", "schema": SCHEMA_V3 if v3 else SCHEMA}}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        res = json.load(r)
    return res["choices"][0]["message"]["content"], time.time() - t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("png", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--split", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8899")
    ap.add_argument("--v3", action="store_true")
    a = ap.parse_args()
    done = {json.loads(x)["ecg_id"] for x in a.out.read_text().splitlines()} if a.out.exists() else set()
    for r in json.load((a.root / "d400_records.json").open()):
        if r["split"] != a.split or r["ecg_id"] in done:
            continue
        text, sec = ask(a.url, a.png / f"{r['ecg_id']}.png", a.v3)
        row = {"ecg_id": r["ecg_id"], "sec": round(sec, 1), "answer": parse(text), "raw": text[:900]}
        with a.out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(r["ecg_id"], row["sec"], row["answer"], flush=True)


if __name__ == "__main__":
    main()
