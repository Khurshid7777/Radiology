"""Whether a digitised photo's time scale is the 25 mm/s default rather than read or given (D180, D403)."""
from __future__ import annotations

import re

SPEED_KNOWN = ("(header_ocr)", "(user)", "(known_page)")     # where the scanner's calibration note says the speed came from
USER_SCALE_NOTE = "scale given by the user"   # the readers' record rescaled by apply_paper_scale (D179)
PAGE_SCALE_NOTE = "scale read off the sheet"  # the same by what the scanner read in the settings and the pulse (D443)


def paper_speed_assumed(prov) -> bool:
    """A photo whose paper speed was neither read from the strip nor given by the user."""
    if not prov.digitized:
        return False
    notes = prov.notes or []
    if any((n.startswith(USER_SCALE_NOTE) and " mm/s" in n) or (n.startswith(PAGE_SCALE_NOTE) and " speed=" in n) for n in notes):
        return False
    cal = next((n for n in notes if n.startswith("calibration: speed=")), None)
    return not (cal is not None and any(k in cal.split(" gain=")[0] for k in SPEED_KNOWN))


def _note_value(part: str) -> tuple[float | None, str | None]:
    """'speed=50 (header_ocr)' → (50.0, 'header_ocr'); None values and sources stay None."""
    try:
        _, rest = part.split("=", 1)
        val, src = rest.strip().split(" ", 1)
    except ValueError:
        return None, None
    src = src.strip().strip("()") or None
    try:
        v = float(val)
    except ValueError:
        v = None
    return (v, src if v is not None and src not in (None, "None") else None)


def scale_info(prov, speed_given: float | None, gain_given: float | None,
               chest_given: float | None = None) -> dict:
    """The paper speed and gain a result was read at, and where each came from (D404): ``user``
    when given, else the scanner's own source (``header_ocr``, ``calibration_pulse``,
    ``format_registry``), else None — not found, the 25 mm/s and 10 mm/mV defaults were used.
    Numbers only: no header text."""
    speed = gain = s_src = g_src = None
    if prov is not None and prov.digitized:
        cal = next((n for n in (prov.notes or []) if n.startswith("calibration: speed=")), None)
        if cal is not None:
            s_part, _, g_part = cal[len("calibration: "):].partition(" gain=")
            speed, s_src = _note_value(s_part)
            gain, g_src = _note_value("gain=" + g_part.split(" px/mm=")[0])
        page = next((n for n in (prov.notes or []) if n.startswith(PAGE_SCALE_NOTE)), None)
        for name, value in re.findall(r"(speed|gain)=([\d.]+)", page or ""):        # D443: the second reader's record
            if name == "speed":
                speed, s_src = float(value), "header_ocr"
            else:
                gain, g_src = float(value), "calibration_pulse"
    if speed_given:
        speed, s_src = float(speed_given), "user"
    if gain_given:
        gain, g_src = float(gain_given), "user"
    if s_src is None:
        speed = None
    if g_src is None:
        gain = None
    return {"photo": bool(prov is not None and prov.digitized),
            "paper_speed_mm_s": speed, "speed_source": s_src,
            "gain_mm_mv": gain, "gain_source": g_src,
            "gain_chest_mm_mv": float(chest_given) if chest_given else None}
