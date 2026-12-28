"""Real-use quality log (D190): one line per analysis, derived numbers only.

What the site and the bot actually receive is measured here, not on a benchmark: the route
a photo took, why it was gated or refused, our rate and intervals, and — when the recorder
printed them in its header (D183) — the recorder's own values, a free reference.

No image, no file name, no patient field, no conclusion text and no user goes into a line.
Writing never breaks an analysis.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from pathlib import Path

log = logging.getLogger(__name__)

GATE_CODES = ("photo_unreliable", "photo_coarse", "no_ecg_signal", "amplitude_implausible",
              "poor_quality_signal", "screen_photo_limited", "rhythm_unread", "limited_reading")
# A refusal is kept as a kind, never as its text (a message may quote an upload's name).
REFUSAL_KINDS = (("разрешение", "low_resolution"), ("resolution", "low_resolution"),
                 ("вертикальн", "portrait"), ("кусок", "strip_piece"), ("too large", "too_large"),
                 ("не найден", "no_ecg"), ("not an ecg", "no_ecg"), ("формат", "format"))


# D369: the scanner's fields in a line pass this allow-list only — known keys, short codes, numbers, short lists.
# Never a picture, a file name, a scan id, a hash, a chat or user id, header text, a name or a doctor's words.
_CODE = re.compile(r"^[A-Za-z0-9_+.x-]{1,40}$")
SCAN_SCHEMA = {"scanner_status": "code", "scanner_reasons": "codes", "scanner_warnings": "codes",
               "scan_px_per_mm": "num", "speed_source": "code", "gain_source": "code", "layout": "code",
               "layout_conf": "num", "layout_by_doctor": "bool", "megapixels": "num", "seconds": "num"}
# What the client sends is held to closed vocabularies (review D369: a free code could carry a file name or an id).
CAPTURE_VIA = frozenset({"miniapp_live", "miniapp_camera", "miniapp_gallery", "miniapp_mixed", "miniapp",
                         "telegram_photo", "telegram_file", "web"})   # SD-173: mixed parts; the old page (way unknown)
RECALC_WHAT = frozenset({"speed", "gain", "gain_chest"})
SCALE_VALUES = frozenset({2.5, 5.0, 10.0, 12.5, 20.0, 25.0, 40.0, 50.0, 100.0})
_HINT = re.compile(r"^[a-z_]{1,30}$")
CAPTURE_SCHEMA = {"via": "via", "parts": "count", "turned": "bool", "hints": "hints",
                  "recalc": {"changed": "what", "from": "scale", "to": "scale"}}
_NUM_MAX = 1e6


def _num(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    if isinstance(v, int) and abs(v) > _NUM_MAX:      # before float(): a 400-digit int overflows (review D369)
        return None
    return round(float(v), 2) if math.isfinite(v) and abs(v) <= _NUM_MAX else None


def _clean_value(v, kind):
    if isinstance(kind, dict):
        return clean_fields(v, kind) or None if isinstance(v, dict) else None
    if kind == "code":
        return v if isinstance(v, str) and _CODE.match(v) else None
    if kind == "via":
        return v if isinstance(v, str) and v in CAPTURE_VIA else None
    if kind == "what":
        return v if isinstance(v, str) and v in RECALC_WHAT else None
    if kind == "scale":
        if v is None:
            return "auto"       # SD-173: null = the doctor set it back to auto, or no scale was given before
        n = _num(v)
        return n if n in SCALE_VALUES else None
    if kind == "count":
        n = _num(v)
        return int(n) if n is not None and 0 <= n <= 20 and n == int(n) else None
    if kind == "hints":
        h = sorted({x for x in v if isinstance(x, str) and _HINT.match(x)})[:10] if isinstance(v, (list, tuple)) else []
        return h or None
    if kind == "codes":
        if not isinstance(v, (list, tuple)):
            return None
        out = [x for x in v if isinstance(x, str) and _CODE.match(x)][:20]
        return sorted(set(out))
    if kind == "num":
        return _num(v)
    if kind == "bool":
        return v if isinstance(v, bool) else None
    return None


def clean_fields(d, schema: dict) -> dict:
    """Only the allowed keys with values of the allowed shape; everything else is dropped (D369)."""
    if not isinstance(d, dict):
        return {}
    out = {}
    for k, kind in schema.items():
        if k in d:
            try:
                v = _clean_value(d[k], kind)
                if v == "auto" and kind != "scale":
                    v = None
            except Exception:       # a log field never breaks an analysis (D190)
                v = None
            if v is not None:
                out[k] = v
    return out


def _min_scan_fields(result) -> dict:
    """The core's own minimal reading of a scan result, until the scanner's ``scan_fields`` is there."""
    cal, lay = getattr(result, "calibration", None), getattr(result, "layout", None)
    px = getattr(cal, "px_per_mm_x", None)
    return {"scanner_status": getattr(result, "status", None),
            "scanner_reasons": list(getattr(result, "reject_reasons", None) or []),
            "scanner_warnings": list(getattr(result, "warnings", None) or []),
            "scan_px_per_mm": round(px, 1) if isinstance(px, (int, float)) else None,
            "speed_source": getattr(cal, "speed_source", None), "gain_source": getattr(cal, "gain_source", None),
            "layout": getattr(lay, "name", None), "layout_conf": getattr(lay, "confidence", None)}


def scanner_fields(result) -> dict:
    """D369: the scanner's derived fields for the quality line — its ``scan_fields`` when it has one, else the core's
    minimal reading; always through the core's allow-list. Never raises."""
    try:
        try:
            from ecgscan.contract.journal import scan_fields
        except ImportError:
            raw = _min_scan_fields(result)
        else:
            raw = scan_fields(result)
        return clean_fields(raw, SCAN_SCHEMA)
    except Exception:
        log.exception("scanner fields not read")
        return {}


def journal_of(exc: BaseException | None) -> dict:
    """The scanner's fields carried by a refusal (or by the error it was re-raised from)."""
    for _ in range(8):
        if exc is None:
            return {}
        j = getattr(exc, "scan_journal", None)
        if isinstance(j, dict):
            return j
        exc = exc.__cause__ or exc.__context__
    return {}


def capture_fields(raw: str | None) -> dict:
    """D369: how the photo was taken (Mini App / bot), a JSON form field, through the allow-list."""
    if not raw or len(raw) > 2000:
        return {}
    try:
        return clean_fields(json.loads(raw), CAPTURE_SCHEMA)
    except Exception:           # bad or hostile JSON is dropped, never a 500 (review D369)
        return {}


def refusal_kind(message: str) -> str:
    low = (message or "").lower()
    return next((kind for key, kind in REFUSAL_KINDS if key in low), "other")


def quality_row(result, client: str | None = None, capture: dict | None = None) -> dict:
    """The derived-only line for one finished analysis."""
    from cardiolens.contracts.findings import released_rate
    from cardiolens.layer1_ingestion.known_page import NOTE as KNOWN_PAGE_NOTE
    from cardiolens.pipeline import device_mismatches

    sig, m = result.signal, result.measurements
    prov = sig.provenance
    notes = prov.notes or []
    scanner = next((n for n in notes if n.startswith("ecgscan scan_id=")), None)
    warn = next((n[10:] for n in notes if n.startswith("warnings: ")), "")
    codes = sorted(result.findings.codes())
    dev = {k: v for k, v in (prov.device_measurements or {}).items() if isinstance(v, (int, float))}
    journal = clean_fields(getattr(prov, "scan_journal", None), SCAN_SCHEMA)   # D369
    row = {
        "ts": int(time.time()),
        "client": client or "web",
        "source": sig.source,
        "digitized": bool(prov.digitized),
        "route": "scanner" if scanner else "file" if not prov.digitized
                 else "known_page" if notes and notes[0].startswith(KNOWN_PAGE_NOTE) else "readers",
        "scanner_status": scanner.split("status=")[1].split()[0] if scanner and "status=" in scanner else None,
        "scanner_warnings": sorted(set(warn.replace(",", " ").split())),
        "px_per_mm": round(sig.sampling_rate_hz / 25.0, 1) if prov.digitized else None,
        "leads": len(sig.lead_names),
        "duration_s": round(sig.duration_s, 1),
        "gates": [c for c in codes if c in GATE_CODES],
        "hr_bpm": m.heart_rate_bpm, "pr_ms": m.intervals.pr_ms,
        "qrs_ms": m.intervals.qrs_ms, "qt_ms": m.intervals.qt_ms,
        "device": dev or None,
        "device_mismatch": [k for k, _, _ in device_mismatches(m, dev)] if dev else None,
        "findings": [c for c in codes if c not in GATE_CODES],
        "rate_released": released_rate(result.findings) is not None,     # D189: the rate is shown
    }
    if journal:
        row.update(journal)
        if row["route"] == "scanner" and journal.get("scan_px_per_mm") is not None:
            row["px_per_mm"] = journal["scan_px_per_mm"]     # the picture's own scale, not the rate / 25
    if capture:
        row["capture"] = capture
    return row


def refusal_row(message: str, client: str | None = None, journal: dict | None = None,
                capture: dict | None = None) -> dict:
    row = {"ts": int(time.time()), "client": client or "web", "refused": refusal_kind(message)}
    row.update(clean_fields(journal, SCAN_SCHEMA))         # D369: the scanner's codes, not its words
    if capture:
        row["capture"] = capture
    return row


def append(path: str | Path | None, row: dict) -> None:
    """Append one line; any failure is logged and swallowed."""
    if not path:
        return
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:          # the log is a by-product; the analysis has already succeeded
        log.exception("quality log not written")


DEVICE_KEYS = ("hr_bpm", "pr_ms", "qrs_ms", "qt_ms")
# Gates under which no number is shown (the page, the PDF and the bot hide them, D178).
HIDING = frozenset({"photo_unreliable", "no_ecg_signal", "amplitude_implausible"})


def shown(row: dict, key: str) -> bool:
    """Was this number shown to the user (D198)? Not under a hiding gate — except the rate a
    gated page still states from its lead-II strip (D189)."""
    hiding = set(row.get("gates") or []) & HIDING
    return not hiding or (key == "hr_bpm" and bool(row.get("rate_released")) and hiding == {"photo_unreliable"})


def read(path: str | Path | None) -> list[dict]:
    p = Path(path) if path else None
    if not p or not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def summarize(rows: list[dict], since_ts: int = 0) -> dict:
    """Counts per route (read / gated / refused) and agreement with the recorder's printed
    values where it printed them — the real-use counterpart of the ecgdig table (D185)."""
    rows = [r for r in rows if r.get("ts", 0) >= since_ts]
    out: dict = {"analyses": len(rows), "refused": {}, "routes": {}, "gates": {}, "device": {}}
    for r in rows:
        if "refused" in r:
            out["refused"][r["refused"]] = out["refused"].get(r["refused"], 0) + 1
            continue
        d = out["routes"].setdefault(r.get("route", "?"), {"read": 0, "gated": 0})
        d["read"] += 1
        d["gated"] += bool(r.get("gates") and set(r["gates"]) & {"photo_unreliable", "photo_coarse", "no_ecg_signal"})
        for g in r.get("gates") or []:
            out["gates"][g] = out["gates"].get(g, 0) + 1
        dev = r.get("device") or {}
        for k in DEVICE_KEYS:
            if dev.get(k) is None or r.get(k) is None:
                continue
            s = out["device"].setdefault(k, {"n": 0, "agree": 0, "gated": 0, "shown_mismatch": 0, "abs_err": []})
            s["n"] += 1
            mismatch = k in (r.get("device_mismatch") or [])
            s["agree"] += not mismatch
            # D198: shown to the user and off the recorder's printed value — a silent error in real use.
            s["shown_mismatch"] += mismatch and shown(r, k)
            s["gated"] += bool(r.get("gates"))
            s["abs_err"].append(abs(r[k] - dev[k]))
    for s in out["device"].values():
        errs = sorted(s.pop("abs_err"))
        s["median_abs_err"] = errs[len(errs) // 2] if errs else None
    out["scanner"] = scanner_section(rows)
    return out


SCALE_BINS = ((6.0, "<6"), (8.0, "6-8"), (12.0, "8-12"), (float("inf"), ">=12"))   # px per mm of the picture


def _count(d: dict, key) -> None:
    d[key] = d.get(key, 0) + 1


def scanner_section(rows: list[dict]) -> dict:
    """D369: how the scanner did on real pictures — the lines that carry its status (read, refused, or read by the
    CardioLens readers after it). Counts only."""
    rows = [r for r in rows if r.get("scanner_status")]
    out: dict = {"photos": len(rows), "read": 0, "status": {}, "readers_after_scanner": 0, "reasons": {},
                 "warnings_top": [], "by_capture": {}, "by_scale": {}, "speed_source": {}, "gain_source": {},
                 "layout": {}, "recalc": {}, "median_seconds": None}
    warns: dict = {}
    secs = []
    for r in rows:
        read = "refused" not in r
        out["read"] += read
        _count(out["status"], r["scanner_status"])
        out["readers_after_scanner"] += r.get("route") == "readers"
        for c in r.get("scanner_reasons") or []:
            _count(out["reasons"], c)
        for c in r.get("scanner_warnings") or []:
            _count(warns, c)
        cap = r.get("capture") or {}
        b = out["by_capture"].setdefault(cap.get("via") or "unknown", {"n": 0, "read": 0})
        b["n"] += 1
        b["read"] += read
        px = r.get("scan_px_per_mm")
        if isinstance(px, (int, float)):
            b = out["by_scale"].setdefault(next(n for hi, n in SCALE_BINS if px < hi), {"n": 0, "read": 0})
            b["n"] += 1
            b["read"] += read
        for k in ("speed_source", "gain_source", "layout"):
            if r.get(k):
                _count(out[k], r[k])
        rc = cap.get("recalc") or {}
        if rc.get("changed"):
            _count(out["recalc"], f"{rc['changed']}:{rc.get('from')}>{rc.get('to')}")
        if isinstance(r.get("seconds"), (int, float)):
            secs.append(r["seconds"])
    out["warnings_top"] = sorted(warns.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    out["median_seconds"] = sorted(secs)[len(secs) // 2] if secs else None
    return out
