"""SD-173: what the scanner contributes to the core's real-use quality log (D190), and the scanner part of its summary.

Derived values only, so that the log can say how real photos fare without holding anything of them: never an image, a
file name, a scan id, a hash, a size in pixels, the recorder's name or its header's text, a patient field or a user.
``capture`` and ``recalc`` come from the bot and the Mini App: only the keys and values listed here pass.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from typing import Any

VIA = ("miniapp", "miniapp_live", "miniapp_camera", "miniapp_gallery", "miniapp_mixed", "telegram_photo", "telegram_file", "web",
       "app")
RECALC_FIELDS = {"speed": (25.0, 50.0), "gain": (5.0, 10.0, 20.0), "gain_chest": (2.5, 5.0, 10.0)}   # the core's D369 names
PPM_BUCKETS = ((6.0, "<6"), (8.0, "6-8"), (12.0, "8-12"), (float("inf"), ">=12"))
MAX_PARTS = 20
HINT_CODE = re.compile(r"[a-z_]{1,20}")    # SD-175: the frame check's codes (closer, glare, frame, grid...)
MAX_HINTS = 8


def capture_fields(raw: Any) -> dict | None:
    """How the photo was taken, as the bot says it: ``via`` from VIA, ``parts`` 1..20, ``turned`` bool and, for a
    doctor's re-run, ``recalc`` (the core's D369 schema keeps it inside ``capture``); anything else dropped."""
    if not isinstance(raw, dict) or raw.get("via") not in VIA:
        return None
    out: dict = {"via": raw["via"]}
    given = raw.get("hints") if isinstance(raw.get("hints"), list) else []
    hints = list(dict.fromkeys(h for h in given if isinstance(h, str) and HINT_CODE.fullmatch(h)))[:MAX_HINTS]
    rec = recalc_fields(raw.get("recalc"))
    if hints:
        out["hints"] = hints
    if rec:
        out["recalc"] = rec
    parts = raw.get("parts")
    if isinstance(parts, int) and not isinstance(parts, bool) and 1 <= parts <= MAX_PARTS:
        out["parts"] = parts
    if isinstance(raw.get("turned"), bool):
        out["turned"] = raw["turned"]
    return out


def _num(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def recalc_fields(raw: Any) -> dict | None:
    """A doctor's re-run with another scale: which one (speed / gain / gain_chest) and from / to (known values or None = auto)."""
    if not isinstance(raw, dict) or raw.get("changed") not in RECALC_FIELDS:
        return None
    allowed = RECALC_FIELDS[raw["changed"]]
    out: dict = {"changed": raw["changed"]}
    for k in ("from", "to"):
        v = _num(raw.get(k))
        out[k] = v if v in allowed else None
    return out


def _short(v: Any) -> str | None:
    """A short plain string (a commit or a configuration hash) or None; never anything longer or odd."""
    return v if isinstance(v, str) and re.fullmatch(r"[0-9a-z._-]{1,40}", v) else None


def scan_fields(result, capture: Any = None) -> dict:
    """The scanner's derived values for one log line (any status, a refusal included)."""
    cal, lay, src, q = result.calibration, result.layout, result.source, result.quality
    ppm = cal.px_per_mm_x if cal.px_per_mm_x else q.px_per_mm
    mp = None
    if src.width_px and src.height_px:
        mp = int(round(src.width_px * src.height_px / 1e6))
    return {
        "scanner_status": result.status,
        "scanner_reasons": sorted(set(result.reject_reasons or [])),
        "scanner_warnings": sorted(set(result.warnings or [])),
        "scan_px_per_mm": None if not ppm else round(float(ppm), 1),
        "speed_source": cal.speed_source,
        "gain_source": cal.gain_source,
        "layout": lay.name,
        "layout_conf": round(float(lay.confidence), 2) if lay.name else None,
        "layout_by_doctor": bool(lay.confirmed_by_user),
        "megapixels": mp,
        "seconds": None if q.processing_ms is None else int(round(q.processing_ms / 1000)),
        "capture": capture_fields(capture),
        "scanner_build": _short(getattr(getattr(result, "build", None), "build", None)),       # SD-202: which scanner
        "config_sha": _short(getattr(getattr(result, "build", None), "config_sha", None)),
    }


def ppm_bucket(ppm: float | None) -> str | None:
    if ppm is None:
        return None
    return next(name for top, name in PPM_BUCKETS if ppm < top)


def _counts(values, small: int) -> dict:
    c = Counter(v for v in values if v is not None)
    if small > 1:
        rare = [k for k, n in c.items() if n < small]
        if rare:
            c["прочее"] = c.get("прочее", 0) + sum(c.pop(k) for k in rare)
    return dict(c.most_common())


def _read(row: dict) -> bool:
    return row.get("scanner_status") in ("ok", "needs_confirmation")


def _share(rows: list[dict], key, small: int) -> dict:
    """Per group: photos and the share read (ok or confirmation)."""
    groups: dict = {}
    for r in rows:
        g = key(r)
        if g is None:
            continue
        d = groups.setdefault(g, [0, 0])
        d[0] += 1
        d[1] += _read(r)
    out = {}
    other = [0, 0]
    for g, (n, ok) in sorted(groups.items(), key=lambda kv: -kv[1][0]):
        if small > 1 and n < small:
            other[0] += n
            other[1] += ok
            continue
        out[g] = {"n": n, "read_share": round(ok / n, 2)}
    if other[0]:
        out["прочее"] = {"n": other[0], "read_share": round(other[1] / other[0], 2)}
    return out


def scanner_section(rows: list[dict], small: int = 0) -> dict:
    """The scanner part of the quality summary over log lines (those without scanner fields are skipped). ``small``: a
    category with fewer cases goes into "прочее" (the owner's copy; 0 keeps everything, for the scanner's work)."""
    scans = [r for r in rows if r.get("scanner_status")]
    recalcs = [r for r in rows if r.get("action") == "recalc" and r.get("changed")]
    secs = [r["seconds"] for r in scans if isinstance(r.get("seconds"), int)]
    return {
        "photos": len(scans),
        "statuses": _counts((r["scanner_status"] for r in scans), small),
        "to_readers": sum(1 for r in scans if r.get("route") == "readers" and r["scanner_status"] == "rejected"),
        "reasons": _counts((c for r in scans for c in r.get("scanner_reasons") or []), small),
        "warnings_top": dict(list(_counts((c for r in scans for c in r.get("scanner_warnings") or []), small).items())[:10]),
        "by_capture": _share(scans, lambda r: (r.get("capture") or {}).get("via"), small),
        "by_scale": _share(scans, lambda r: ppm_bucket(r.get("scan_px_per_mm")), small),
        "speed_source": _counts((r.get("speed_source") for r in scans), small),
        "gain_source": _counts((r.get("gain_source") for r in scans), small),
        "layouts": _counts((r.get("layout") for r in scans), small),
        "recalc": _counts((f"{r['changed']}: {_fmt(r.get('from'))} -> {_fmt(r.get('to'))}" for r in recalcs), small),
        "seconds_median": statistics.median(secs) if secs else None,
    }


def _fmt(v) -> str:
    return "авто" if v is None else f"{v:g}"
