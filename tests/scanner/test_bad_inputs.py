"""SD-202: corrupted inputs end in a refusal with a code, never an exception; the deadline refuses."""
from __future__ import annotations

import copy
import io
import struct
import time
import zlib

import numpy as np
import pytest
from PIL import Image

from ecgscan.pipeline import pipeline_config, scan


def _png(img: Image.Image) -> bytes:
    b = io.BytesIO()
    img.save(b, "PNG")
    return b.getvalue()


def _huge_png_header() -> bytes:
    def chunk(t: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", 32000, 32000, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"\x00" * 10))


def _tiff_cmyk(img: Image.Image) -> bytes:
    b = io.BytesIO()
    img.convert("CMYK").save(b, "TIFF")
    return b.getvalue()


def _cases() -> dict[str, bytes]:
    rng = np.random.default_rng(0)
    rgb = Image.fromarray(rng.integers(0, 255, (400, 600, 3), dtype=np.uint8))
    good = _png(rgb)
    jpg = io.BytesIO()
    rgb.save(jpg, "JPEG")
    out = {
        "empty": b"", "garbage": rng.bytes(5000), "text": b"not an image " * 100,
        "trunc_png": good[: len(good) // 2], "trunc_jpg": jpg.getvalue()[:300],
        "huge_header": _huge_png_header(), "px1": _png(Image.new("RGB", (1, 1))),
        "px8": _png(Image.new("RGB", (8, 8), "white")), "svg": b"<svg xmlns='http://www.w3.org/2000/svg'/>",
        "pdf": b"%PDF-1.4\n" + b"0" * 200,
        "cmyk": _tiff_cmyk(rgb),
        "palette": _png(rgb.convert("P")), "rgba": _png(rgb.convert("RGBA")), "gray": _png(rgb.convert("L")),
        "int16": _png(Image.fromarray(rng.integers(0, 65535, (300, 300), dtype=np.uint16))),
    }
    for o in (1, 3, 6, 8):
        ex = Image.Exif()
        ex[274] = o
        b = io.BytesIO()
        rgb.save(b, "JPEG", exif=ex)
        out[f"exif{o}"] = b.getvalue()
    return out


@pytest.mark.parametrize("name", sorted(_cases()))
def test_a_bad_input_is_refused_not_raised(name):
    data = _cases()[name]
    t = time.perf_counter()
    res = scan(data)
    assert time.perf_counter() - t < 20
    assert res.status == "rejected" and res.reject_reasons, name


def test_the_deadline_refuses_with_processing_error():
    cfg = copy.deepcopy(pipeline_config())
    cfg["limits"] = {"max_scan_s": 0.0001}
    rng = np.random.default_rng(1)
    data = _png(Image.fromarray(rng.integers(0, 255, (900, 1200, 3), dtype=np.uint8)))
    res = scan(data, config=cfg)
    assert res.status == "rejected" and res.reject_reasons == ["PROCESSING_ERROR"]
    assert res.build is not None
