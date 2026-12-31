"""D430: a doctor's answer "WPW / no WPW" kept as a learning example (the owner's consent of 26.12).

One example is the median beat of the 12 leads (what the WPW network reads), the answer and a few flags. No photo, no file
name, no name or age, no analysis id, no user, no comment; the month only. Lines are encrypted with the server's storage key
(as the analyses, D199): without a key nothing is written. The network on the site does not learn by itself: the examples are
exported by the owner's key, a part is put aside for the acceptance, and a new model goes the usual way.
"""
from __future__ import annotations

import base64
import contextlib
import fcntl
import json
import logging
import os
import time
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

PATH_ENV = "CARDIOLENS_LEARNING_PATH"
DEFAULT_PATH = "data/feedback/wpw_examples.jsonl"
ANSWERS = ("yes", "no", "undo")            # "undo" deletes a mistaken answer from the file
MAX_BYTES = 50_000_000                       # ~5 000 examples; a full file takes no more, it is never cut
UNREADABLE = frozenset({"photo_unreliable", "poor_quality_signal", "rhythm_unread", "limited_reading", "no_ecg_signal", "amplitude_implausible"})
UV_LIMIT = 32_000


def path() -> Path:
    return Path(os.environ.get(PATH_ENV) or DEFAULT_PATH)


def example(result, answer: str) -> tuple[dict | None, str]:
    """(the example, "") or (None, why not: "answer", "demo", "unreadable", "child", "beats")."""
    from cardiolens.ml.wpw_check import MIN_CHEST, MIN_LEADS, median_beats, wpw_probability
    from cardiolens.pipeline import norms_for_patient

    if answer not in ANSWERS:
        return None, "answer"
    codes = result.findings.codes()
    if codes & UNREADABLE:
        return None, "unreadable"
    sig = result.signal
    if sig.source == "synthetic":
        return None, "demo"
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
            "photo": bool(sig.provenance.digitized),
            "age_known": sig.patient.age_years is not None or sig.patient.age_days is not None, "month": time.strftime("%Y-%m", time.gmtime())}, ""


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
        with _locked(p):
            if answer == "undo":
                _remove(p, f, row["beat"])
                return ""
            size, torn = p.stat().st_size if p.exists() else 0, False
            if size > MAX_BYTES:
                return "full"
            if size:
                with p.open("rb") as fh:
                    fh.seek(-1, os.SEEK_END)
                    torn = fh.read(1) != b"\n"       # a line cut by a crash must not swallow this one
            # A Fernet token shows its time without the key, and a second would tie the line to the feedback log: time 0.
            line = f.encrypt_at_time(json.dumps(row, separators=(",", ":")).encode(), 0)
            fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "ab") as fh:
                fh.write(b"\n" * torn + line + b"\n")
    except OSError as exc:
        log.warning("a WPW example was not kept: %s", type(exc).__name__)
        return "disk"
    return ""


@contextlib.contextmanager
def _locked(p: Path):
    """One writer at a time, across threads and processes (taking an answer back rewrites the file)."""
    fd = os.open(p.with_name(p.name + ".lock"), os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _row(f, line: bytes) -> dict | None:
    """One example, or None for a line that is torn, foreign or written with another server key."""
    try:
        row = json.loads(f.decrypt(line.strip()))
        return row if isinstance(row["beat"], str) else None
    except Exception:
        return None


def _remove(p: Path, f, beat: str) -> None:
    """Delete every line of this ECG; the others stay byte for byte."""
    if not p.exists():
        return
    lines = [x for x in p.read_bytes().splitlines() if x.strip()]
    keep = [x for x in lines if (_row(f, x) or {}).get("beat") != beat]
    if len(keep) == len(lines):
        return
    tmp = p.with_name(p.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(b"".join(x + b"\n" for x in keep))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)


def read() -> tuple[list[dict], int]:
    """(the examples, how many lines cannot be read; -1 when the file itself cannot). Never raises.

    The last answer on the same reading of an ECG wins (known by the beat itself). Sorted by the beat, so the order says
    nothing about when an answer came."""
    from cardiolens.api.persist import _fernet

    f, p, out, bad = _fernet(), path(), {}, 0
    try:
        lines = [x for x in p.read_bytes().splitlines() if x.strip()] if p.exists() else []
    except OSError as exc:
        log.warning("the WPW examples cannot be read: %s", type(exc).__name__)
        return [], -1
    for line in lines:
        row = _row(f, line) if f else None
        if row is None or row.get("answer") not in ("yes", "no"):
            bad += 1
        else:
            out[row["beat"]] = row
    if bad:
        log.warning("%d of %d WPW examples cannot be read", bad, len(lines))
    return [out[k] for k in sorted(out)], bad


def counts() -> dict:
    rows, bad = read()
    return {"yes": sum(r["answer"] == "yes" for r in rows), "no": sum(r["answer"] == "no" for r in rows), "unreadable": bad}


def may_export(who: str) -> bool:
    """The examples of every clinic lie in one file, so only the first key of the server's list (the owner's) takes them.

    Keep the owner's entry first in ECGSCAN_API_KEYS when keys are added (deploy/server_env.sh does)."""
    first = (os.environ.get("ECGSCAN_API_KEYS") or "").split(",")[0]
    return ":" in first and who == first.split(":")[0].strip()
