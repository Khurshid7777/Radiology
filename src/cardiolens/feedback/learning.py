"""D430: a doctor's answer "WPW / no WPW" kept as a learning example (the owner's consent of 26.12).

One example is the median beat of the 12 leads (what the WPW network reads), the answer and a few flags. No photo, no file
name, no name or age, no analysis id, no user, no comment; the month only. Lines are encrypted with the server's storage key
(as the analyses, D199): without a key nothing is written. The network on the site does not learn by itself: the examples are
exported by the clinic's key, a part is put aside for the acceptance, and a new model goes the usual way.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import time
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

PATH_ENV = "CARDIOLENS_LEARNING_PATH"
DEFAULT_PATH = "data/feedback/wpw_examples.jsonl"
ANSWERS = ("yes", "no")
MAX_BYTES = 50_000_000                       # ~5 000 examples; a full file takes no more, it is never cut
UNREADABLE = frozenset({"photo_unreliable", "poor_quality_signal", "no_ecg_signal", "amplitude_implausible"})
UV_LIMIT = 32_000


def path() -> Path:
    return Path(os.environ.get(PATH_ENV) or DEFAULT_PATH)


def example(result, answer: str) -> tuple[dict | None, str]:
    """(the example, "") or (None, why not: "answer", "unreadable", "child", "beats")."""
    from cardiolens.ml.wpw_check import MIN_CHEST, MIN_LEADS, median_beats, wpw_probability
    from cardiolens.pipeline import norms_for_patient

    if answer not in ANSWERS:
        return None, "answer"
    codes = result.findings.codes()
    if codes & UNREADABLE:
        return None, "unreadable"
    sig = result.signal
    if norms_for_patient(sig.patient.age_years, sig.patient.age_days).get("age_group") == "pediatric":
        return None, "child"
    peaks = result.measurements.r_peaks_samples or []
    if len(peaks) < 2:
        return None, "beats"
    x, mask = median_beats(sig, peaks)
    if mask.sum() < MIN_LEADS or mask[6:].sum() < MIN_CHEST:
        return None, "beats"
    p = wpw_probability(sig, peaks)
    beat = np.clip(np.round(x), -UV_LIMIT, UV_LIMIT).astype("<i2")
    return {"v": 1, "beat": base64.b64encode(beat.tobytes()).decode(), "leads": [int(k) for k in mask], "answer": answer,
            "p": None if p is None else round(p, 3), "named": "wpw_preexcitation" in codes, "shown": "possible_wpw" in codes,
            "photo": bool(sig.provenance.digitized), "month": time.strftime("%Y-%m", time.gmtime())}, ""


def record(result, answer: str) -> str:
    """Keep the answer; "" when kept, else why not ("no_key", "full", "disk" or a reason of ``example``)."""
    from cardiolens.api.persist import _fernet

    row, why = example(result, answer)
    if row is None:
        return why
    f = _fernet()
    if f is None:
        return "no_key"
    p = path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists() and p.stat().st_size > MAX_BYTES:
            return "full"
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "ab") as fh:
            fh.write(f.encrypt(json.dumps(row, separators=(",", ":")).encode()) + b"\n")
    except OSError as exc:
        log.warning("a WPW example was not kept: %s", type(exc).__name__)
        return "disk"
    return ""


def examples() -> list[dict]:
    """Every readable example; the last answer on the same ECG wins (it is known by the beat itself)."""
    from cardiolens.api.persist import _fernet

    f, p = _fernet(), path()
    if f is None or not p.exists():
        return []
    out: dict[str, dict] = {}
    for line in p.read_bytes().splitlines():
        try:
            row = json.loads(f.decrypt(line.strip()))
            key = row["beat"]
        except Exception as exc:     # a torn or foreign line
            log.warning("a WPW example cannot be read: %s", type(exc).__name__)
            continue
        out.pop(key, None)
        out[key] = row
    return list(out.values())


def counts() -> dict:
    rows = examples()
    return {a: sum(r["answer"] == a for r in rows) for a in ANSWERS}
