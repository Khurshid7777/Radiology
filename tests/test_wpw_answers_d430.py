"""D430: a doctor's answer on WPW is kept with the median beat only, encrypted; agents see the numbers, not the examples."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from cardiolens.api import service
from cardiolens.api.app import app
from cardiolens.contracts.findings import Finding
from cardiolens.feedback import learning
from ecgscan_bot import logic
from ecgscan_bot.texts import tr

FIELDS = {"v", "beat", "leads", "answer", "p", "named", "shown", "photo", "month"}


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setenv("ECGSCAN_API_KEYS", "clinic:key-a,other:key-b,agents:agent-key")
    monkeypatch.setenv("ECGSCAN_STORAGE_KEY", Fernet.generate_key().decode())
    monkeypatch.setenv("CARDIOLENS_ANALYSES_DIR", str(tmp_path / "an"))
    monkeypatch.setenv("CARDIOLENS_LEARNING_PATH", str(tmp_path / "fb" / "wpw.jsonl"))
    monkeypatch.setenv("CARDIOLENS_FEEDBACK_PATH", str(tmp_path / "fb" / "f.jsonl"))
    monkeypatch.setenv("CARDIOLENS_QUALITY_PATH", str(tmp_path / "fb" / "q.jsonl"))
    return {k: TestClient(app, headers={"X-API-Key": k}) for k in ("key-a", "key-b", "agent-key")}


def _analyse(client, **more):
    data = {"case": "normal", "mode": "A", "age_years": "61", "sex": "male", **more}
    return client.post("/api/analyze", data=data).json()["analysis_id"]


def test_only_the_beat_and_the_answer_are_kept(site, tmp_path):
    a = site["key-a"]
    aid = _analyse(a)
    assert a.post(f"/api/analysis/{aid}/wpw", json={"answer": "yes"}).json() == {"status": "recorded"}
    raw = (tmp_path / "fb" / "wpw.jsonl").read_bytes()
    assert b"beat" not in raw and b"yes" not in raw                      # encrypted on the disk
    r = a.get("/api/learning/wpw")
    assert r.headers["cache-control"] == "no-store"
    rows = [json.loads(x) for x in r.text.splitlines()]
    assert len(rows) == 1 and set(rows[0]) == FIELDS
    assert aid not in r.text and "clinic" not in r.text and "61" not in str({k: v for k, v in rows[0].items() if k != "beat" and k != "p"})
    beat = np.frombuffer(base64.b64decode(rows[0]["beat"]), "<i2").reshape(12, 190)
    assert np.ptp(beat[1]) > 100 and rows[0]["answer"] == "yes" and rows[0]["photo"] is False
    assert len(rows[0]["month"]) == 7


def test_the_last_answer_on_the_same_ecg_wins(site):
    a = site["key-a"]
    aid = _analyse(a)
    for ans in ("yes", "no"):
        a.post(f"/api/analysis/{aid}/wpw", json={"answer": ans})
    assert [r["answer"] for r in learning.examples()] == ["no"] and learning.counts() == {"yes": 0, "no": 1}


def test_agents_get_numbers_only_and_nobody_answers_on_another_clinics_ecg(site):
    a, agent = site["key-a"], site["agent-key"]
    aid = _analyse(a)
    assert site["key-b"].post(f"/api/analysis/{aid}/wpw", json={"answer": "yes"}).status_code == 404
    assert agent.post(f"/api/analysis/{aid}/wpw", json={"answer": "yes"}).status_code == 403
    assert agent.get("/api/learning/wpw").status_code == 403
    a.post(f"/api/analysis/{aid}/wpw", json={"answer": "yes"})
    assert agent.get("/api/quality/summary").json()["wpw_examples"] == {"yes": 1, "no": 0}
    assert TestClient(app).get("/api/learning/wpw").status_code == 401


def test_without_the_servers_key_nothing_is_written(site, tmp_path, monkeypatch):
    a = site["key-a"]
    aid = _analyse(a)
    monkeypatch.delenv("ECGSCAN_STORAGE_KEY")
    assert a.post(f"/api/analysis/{aid}/wpw", json={"answer": "yes"}).json() == {"status": "not_recorded", "reason": "no_key"}
    assert not (tmp_path / "fb" / "wpw.jsonl").exists() and learning.examples() == []


@pytest.mark.parametrize(("spoil", "why"), [
    (lambda r: r.findings.findings.append(Finding(code="photo_unreliable", group="quality", label_ru="-", label_uz="-",
                                                  confidence=0.9)), "unreadable"),
    (lambda r: setattr(r.signal.patient, "age_years", 7), "child"),
    (lambda r: setattr(r.measurements, "r_peaks_samples", []), "beats")])
def test_what_is_not_kept_is_said(site, spoil, why):
    a = site["key-a"]
    aid = _analyse(a)
    result = service.get_analysis(aid)
    spoil(result)
    assert a.post(f"/api/analysis/{aid}/wpw", json={"answer": "yes"}).json() == {"status": "not_recorded", "reason": why}
    assert learning.examples() == []


def test_a_wrong_answer_a_torn_line_and_a_full_file(site, tmp_path, monkeypatch):
    a = site["key-a"]
    aid = _analyse(a)
    assert a.post(f"/api/analysis/{aid}/wpw", json={"answer": "maybe"}).status_code == 422
    a.post(f"/api/analysis/{aid}/wpw", json={"answer": "no"})
    with (tmp_path / "fb" / "wpw.jsonl").open("ab") as fh:
        fh.write(b"torn line\n")
    assert len(learning.examples()) == 1
    monkeypatch.setattr(learning, "MAX_BYTES", 10)
    assert a.post(f"/api/analysis/{aid}/wpw", json={"answer": "no"}).json()["reason"] == "full"


def test_the_answer_changes_nothing_in_the_conclusion(site):
    a = site["key-a"]
    aid = _analyse(a)
    before = a.get(f"/api/analysis/{aid}/conclusion").text
    a.post(f"/api/analysis/{aid}/wpw", json={"answer": "yes"})
    assert a.get(f"/api/analysis/{aid}/conclusion").text == before


def test_the_bots_buttons_and_answers():
    def body(*codes):
        return {"findings": [{"code": c} for c in codes]}
    for named in ("possible_wpw", "wpw_preexcitation"):
        assert [d for _, d in logic.wpw_buttons("ab12", body(named), "ru")] == ["wp:yes:ab12", "wp:no:ab12"]
    assert [d for _, d in logic.wpw_buttons("ab12", body("rbbb"), "uz")] == ["wp:yes:ab12"]
    assert logic.wpw_buttons("ab12", body("photo_unreliable"), "ru") == [] and logic.wpw_buttons("ab12", None, "ru") == []
    assert logic.parse_wpw("wp:no:ab12") == ("ab12", "no")
    for bad in (None, "", "wp:yes", "wp:maybe:ab12", "wp:yes:../x", "fb:ok:ab12", "wp:yes:ab12:g"):
        assert logic.parse_wpw(bad) is None
    for key in ("btn_wpw_yes", "btn_wpw_no", "btn_wpw_missed", "wpw_kept", "wpw_not_kept"):
        assert tr(key, "ru") and tr(key, "uz") and tr(key, "ru") != tr(key, "uz")


def test_the_deploy_keeps_the_file_on_the_servers_volume():
    text = (Path(__file__).resolve().parents[1] / "deploy" / "docker-compose.yml").read_text(encoding="utf-8")
    assert "CARDIOLENS_LEARNING_PATH: /data/" in text
