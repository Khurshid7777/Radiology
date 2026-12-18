"""Standalone scanner API: ``uvicorn ecgscan_service.app:app`` (deployment without interpretation)."""

import functools
import hashlib
import time

from fastapi import FastAPI

from cardiolens.api.guard import RequestGuard
from ecgscan import PIPELINE_VERSION
from ecgscan.buildinfo import build_info
from ecgscan.config import load_yaml, repo_root
from ecgscan_service.router import public_router, router

app = FastAPI(title="ECG Scanner", version=PIPELINE_VERSION)
# Key check and body cap before multipart parsing (D136): the upload limit (per photo, times
# the photos of one page in parts, SD-066) plus form fields.
_up = load_yaml("service")["upload"]
app.add_middleware(RequestGuard,
                   max_body_bytes=int(_up["max_mb"] * 1024 * 1024) * int(_up.get("max_parts", 1)) + 1024 * 1024)
app.include_router(router)
app.include_router(public_router)     # SD-136: the Mini App probe page, open and static


_STARTED = time.monotonic()


@functools.lru_cache(maxsize=1)
def _models_ok() -> bool:
    """SD-202: the segmentation models named in the configuration exist and match the hash the configuration pins (checked once)."""
    seg = load_yaml("pipeline").get("segmentation") or {}
    pairs = [(seg.get("onnx_model"), (seg.get("onnx") or {}).get("sha256"))]
    if (seg.get("fallback") or {}).get("enabled"):
        pairs.append(((seg["fallback"]).get("onnx_model"), (seg["fallback"]).get("sha256")))
    for path, sha in pairs:
        if not path:
            continue
        p = repo_root() / path
        if not p.exists() or (sha and hashlib.sha256(p.read_bytes()).hexdigest() != sha):
            return False
    return True


@app.get("/health")
def health() -> dict:
    """Open, no patient data: liveness, which scanner this is (version, build, configuration hash), models in place, uptime."""
    info = build_info(load_yaml("pipeline"))
    return {"status": "ok" if _models_ok() else "degraded", "pipeline_version": PIPELINE_VERSION, "build": info["build"],
            "config_sha": info["config_sha"], "models_ok": _models_ok(), "uptime_s": int(time.monotonic() - _STARTED)}
