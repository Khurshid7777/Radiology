"""SD-202: which scanner made a result, in the result, the journal and /health."""

import json

import pytest

pytest.importorskip("cv2")

from conftest import make_result
from ecgscan import PIPELINE_VERSION
from ecgscan.buildinfo import build_id, build_info, config_sha, model_shas
from ecgscan.config import load_yaml
from ecgscan.contract import ScanResult
from ecgscan.contract.journal import scan_fields


def test_the_configuration_hash_is_stable_and_follows_any_change():
    cfg = load_yaml("pipeline")
    assert config_sha(cfg) == config_sha(json.loads(json.dumps(cfg)))
    assert len(config_sha(cfg)) == 12
    changed = json.loads(json.dumps(cfg))
    changed["quality"]["min_grid_confidence"] = 0.31
    assert config_sha(changed) != config_sha(cfg)


def test_the_models_are_named_by_their_pinned_hash_and_missing_pins_are_left_out():
    cfg = load_yaml("pipeline")
    m = model_shas(cfg)
    assert m["segmenter"] == cfg["segmentation"]["onnx"]["sha256"][:12]
    assert m["ocr"] == cfg["calibration"]["ocr"]["rec_sha256"][:12]
    assert "grid_net" not in m                              # not pinned (off): nothing is claimed


def test_without_git_or_a_variable_the_build_is_dev_or_a_short_commit(monkeypatch):
    build_id.cache_clear()
    monkeypatch.setenv("ECGSCAN_BUILD", "abc1234")
    assert build_id() == "abc1234"
    build_id.cache_clear()
    monkeypatch.delenv("ECGSCAN_BUILD")
    monkeypatch.setattr("subprocess.run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("no git")))
    assert build_id() == "dev"
    build_id.cache_clear()


def test_a_result_carries_it_and_an_old_result_without_it_still_reads():
    info = build_info(load_yaml("pipeline"))
    res = make_result(build=info)
    assert res.build.version == PIPELINE_VERSION and len(res.build.config_sha) == 12
    data = json.loads(res.model_dump_json())
    assert data["build"]["config_sha"] == info["config_sha"]
    data.pop("build")
    assert ScanResult.model_validate(data).build is None


def test_the_journal_line_gets_two_short_strings_and_nothing_else_of_it():
    res = make_result(build=build_info(load_yaml("pipeline")))
    f = scan_fields(res)
    assert set(f) >= {"scanner_build", "config_sha"} and len(f["config_sha"]) == 12
    assert f["scanner_build"] and len(f["scanner_build"]) <= 40
    assert scan_fields(make_result())["config_sha"] is None


def test_health_says_which_scanner_it_is_and_whether_the_models_are_in_place():
    from fastapi.testclient import TestClient

    from ecgscan_service.app import app
    r = TestClient(app).get("/health").json()
    assert r["status"] in ("ok", "degraded") and r["pipeline_version"] == PIPELINE_VERSION
    assert len(r["config_sha"]) == 12 and isinstance(r["models_ok"], bool) and r["uptime_s"] >= 0
    assert "models" not in r and "path" not in json.dumps(r)


def test_a_result_with_a_build_and_every_warning_validates_against_the_shipped_schema():
    jsonschema = pytest.importorskip("jsonschema")
    from ecgscan.contract import SCHEMA_PATH
    from ecgscan.contract.models import WARNING_CODES

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    res = make_result(build=build_info(load_yaml("pipeline")), warnings=sorted(WARNING_CODES))
    jsonschema.Draft202012Validator(schema).validate(json.loads(res.model_dump_json()))
