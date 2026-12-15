"""Whether a digitised photo's time scale is the 25 mm/s default rather than read or given (D180, D403)."""
from __future__ import annotations

SPEED_KNOWN = ("(header_ocr)", "(user)")     # where the scanner's calibration note says the speed came from
USER_SCALE_NOTE = "scale given by the user"   # the readers' record rescaled by apply_paper_scale (D179)


def paper_speed_assumed(prov) -> bool:
    """A photo whose paper speed was neither read from the strip nor given by the user."""
    if not prov.digitized:
        return False
    notes = prov.notes or []
    if any(n.startswith(USER_SCALE_NOTE) for n in notes):
        return False
    cal = next((n for n in notes if n.startswith("calibration: speed=")), None)
    return not (cal is not None and any(k in cal.split(" gain=")[0] for k in SPEED_KNOWN))
