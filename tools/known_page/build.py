"""D420: build a page passport from several sheets of ONE recorder (different patients).

    python tools/known_page/build.py --id edan_se301_3x4 --out configs/pages --px-per-mm 8 \\
        --personal 60,40,1100,110 --sheets sheet1.png sheet2.png ...

The first sheet must be flat and clean (a scan); the others are laid on it. What is the same on every sheet (frame, labels,
pulses, grid) stays, the trace and the patient's data differ and vanish. LOOK AT THE RESULT before it is
committed: nothing personal may be left on it. The rest of the passport is then written into <id>.yaml by hand (px of the .png):

    id: edan_se301_3x4
    px_per_mm: 8
    speed_mm_s: 25
    gain_mm_mv: 10
    windows:                         # the baseline and the ends of every lead, its start time; the rhythm strip last
    - {lead: I, y: 352, x0: 128, x1: 628, t0: 0.0, label: [142, 297, 154, 325]}
    personal: [[60, 40, 1100, 110]]  # as given here
    settings: [[64, 95, 106, 124], [224, 95, 266, 124]]      # the digits of the printed speed and of EVERY printed gain

A recorder that prints a gain of its own for the chest leads ("V: 5 mm/mV") needs a box there too: the program compares only
what is boxed. Look for a beat, a name or a number left from the sheets: the program does not see it.
Then look once more: ``build.py --check configs/pages/<id>.yaml`` draws every lead's name beside its printed label.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from cardiolens.layer1_ingestion import known_page as kp


def build(paths: list[Path], personal: list[tuple[int, int, int, int]], px_per_mm: float) -> np.ndarray:
    first = cv2.imread(str(paths[0]))
    h, w = first.shape[:2]
    flat, stack = kp._flat, [first]
    sift = kp._sift()
    k0, d0 = sift.detectAndCompute(flat(cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)), None)
    for p in paths[1:]:
        im = cv2.imread(str(p))
        if im.shape == first.shape and np.mean(np.abs(im.astype(int) - first)) < 12:      # the same raster (an export)
            stack.append(im)
            continue
        k1, d1 = sift.detectAndCompute(flat(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)), None)
        good = [m for m, n in cv2.BFMatcher().knnMatch(d0, d1, k=2) if m.distance < 0.75 * n.distance]
        hom, _ = cv2.findHomography(np.float32([k1[m.trainIdx].pt for m in good]), np.float32([k0[m.queryIdx].pt for m in good]),
                                    cv2.USAC_MAGSAC, 5.0) if len(good) >= 20 else (None, None)
        if hom is None:
            print("not laid on the first sheet, left out:", p.name)
            continue
        stack.append(cv2.warpPerspective(im, hom, (w, h), borderMode=cv2.BORDER_REPLICATE))
    if len(stack) < 5:
        raise SystemExit(f"{len(stack)} sheets: at least 5 are needed, each of ANOTHER patient, for the trace and names to vanish")
    print("sheets used:", len(stack))
    # dark on four sheets of five, or it is not the form's: a flat trace along the baseline is dark on half of them
    form = np.percentile(np.stack(stack), 80, axis=0).astype(np.uint8)
    for x0, y0, x1, y1 in personal:                    # names and numbers: nothing of them, not even a shadow
        form[y0:y1, x0:x1] = 255
    ink = (kp._ink(form) > 0.3).astype(np.uint8)       # crumbs of a trace: flat dark specks standing alone
    k = max(3, int(round(1.2 * px_per_mm)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(ink, np.ones((k, k), np.uint8)))
    crumbs = np.isin(lab, [i for i in range(1, n) if st[i, 3] - k < 1.0 * px_per_mm and st[i, 2] - k < 25 * px_per_mm]) & (
        cv2.dilate(ink, np.ones((3, 3), np.uint8)) > 0)
    form[crumbs] = cv2.medianBlur(form, 2 * (k // 2) + 5)[crumbs]
    return form


def check(yaml_path: Path) -> Path:
    """The passport drawn for the eye: every lead's name beside its own printed label, its band, the boxes."""
    page = kp.load_page(yaml_path)
    im = page.image.copy()
    for w in page.windows:
        x0, y0, x1, y1 = w["label"]
        cv2.rectangle(im, (x0, y0), (x1, y1), (0, 140, 0), 1)
        cv2.line(im, (w["x0"], w["y"]), (w["x1"], w["y"]), (200, 60, 0), 1)
        cv2.putText(im, f"{w['lead']} {w['t0']:g}s", (x1 + 12, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.09 * page.px_per_mm, (200, 60, 0), 2)
    typed = f"typed: {page.speed_mm_s:g} mm/s, {page.gain_mm_mv:g} mm/mV"
    for (x0, y0, x1, y1), what in [(b, typed) for b in page.settings] + [(b, "personal") for b in page.personal]:
        cv2.rectangle(im, (x0, y0), (x1, y1), (0, 0, 220), 1)
        cv2.putText(im, what, (x0, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.05 * page.px_per_mm, (0, 0, 220), 1)
    out = yaml_path.with_suffix(".check.jpg")
    cv2.imwrite(str(out), im)
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["--check"]:
        print("look at", check(Path(sys.argv[2])))
        sys.exit()
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--px-per-mm", type=float, required=True, help="of the first sheet: 25.4 mm = its dpi")
    ap.add_argument("--personal", required=True, nargs="+", metavar="X0,Y0,X1,Y1",
                    help="boxes on the first sheet where a name, a number or a date is printed: blanked")
    ap.add_argument("--sheets", type=Path, nargs="+", required=True)
    a = ap.parse_args()
    cv2.imwrite(str(a.out / f"{a.id}.png"), build(a.sheets, [tuple(int(v) for v in b.split(",")) for b in a.personal], a.px_per_mm), [cv2.IMWRITE_PNG_COMPRESSION, 9])
