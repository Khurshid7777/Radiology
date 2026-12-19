"""SD-202: which scanner made this result — version, build, a hash of the effective configuration, the models by hash.

A number that moved (a weekly summary, a report) can then be tied to the code, the settings or the model that produced it.
Nothing here reads a photo or touches the scan: derived from the configuration the scan runs with and from the checkout.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from ecgscan import PIPELINE_VERSION

SHORT = 12


def config_sha(cfg: dict) -> str:
    """The first 12 hex digits of the SHA-256 of the configuration as canonical JSON (sorted keys): any changed value changes it."""
    blob = json.dumps(cfg, sort_keys=True, default=str, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:SHORT]


def model_shas(cfg: dict) -> dict[str, str]:
    """The models the configuration declares, by the 12 first digits of the sha256 it pins (``null`` pins are left out)."""
    seg = cfg.get("segmentation") or {}
    found = {
        "segmenter": (seg.get("onnx") or {}).get("sha256"),
        "segmenter_fallback": ((seg.get("fallback") or {}).get("onnx") or {}).get("sha256") or (seg.get("fallback") or {}).get("sha256"),
        "ocr": ((cfg.get("calibration") or {}).get("ocr") or {}).get("rec_sha256"),
        "grid_net": ((cfg.get("geometry") or {}).get("grid_net") or {}).get("sha256"),
    }
    return {k: str(v)[:SHORT] for k, v in found.items() if v}


@functools.lru_cache(maxsize=1)
def build_id() -> str:
    """``$ECGSCAN_BUILD`` if set (the deploy puts the commit there), else the checkout's short commit, else ``dev``."""
    env = os.environ.get("ECGSCAN_BUILD", "").strip()
    if env:
        return env[:40]
    try:
        root = Path(__file__).resolve().parents[2]
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True, timeout=2, check=False)
        sha = out.stdout.strip()
        if out.returncode == 0 and sha and all(c in "0123456789abcdef" for c in sha):
            return sha
    except Exception:  # no git, no checkout (an installed package): not an error  # noqa: S110
        pass
    return "dev"


def build_info(cfg: dict) -> dict[str, Any]:
    """``{"version", "build", "config_sha", "models"}`` for the scan configuration ``cfg``."""
    return {"version": PIPELINE_VERSION, "build": build_id(), "config_sha": config_sha(cfg), "models": model_shas(cfg)}
