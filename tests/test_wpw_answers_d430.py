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

FIELDS = {"v", "beat", "leads", "answer", "p", "named", "shown", "photo", "age_known", "month"}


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
    aid = client.post("/api/analyze", data=data).json()["analysis_id"]
    service.get_analysis(aid).signal.source = "csv"          # the demo cases themselves are refused
    return aid


def test_only_the_beat_and_the_answer_are_kept(site, tmp_path):
    a = site["key-a"]
    aid = _analyse(a)
    assert a.post(f"/api/analysis/{aid}/wpw", json={"answer": "yes"}).json() == {"status": "recorded"}
    raw = (tmp_path / "fb" / "wpw.jsonl").read_bytes()
    # Encrypted on the disk. With the quotes: the bare letters turn up in the random text of a token now and then (3 % of the
    # runs; one of them stopped a release), a quote never does.
    assert raw.startswith(b"gAAAA") and b'"beat"' not in raw and b'"yes"' not in raw and b'"' not in raw
    r = a.get("/api/learning/wpw")
    assert r.headers["cache-control"] == "no-store"
    rows = [json.loads(x) for x in r.text.splitlines()]
    assert len(rows) == 1 and set(rows[0]) == FIELDS
    assert aid not in r.text and "clinic" not in r.text and "61" not in str({k: v for k, v in rows[0].items() if k != "beat" and k != "p"})
    beat = np.frombuffer(base64.b64decode(rows[0]["beat"]), "<i2").reshape(12, 190)
    assert np.ptp(beat[1]) > 100 and rows[0]["answer"] == "yes" and rows[0]["photo"] is False
    assert len(rows[0]["month"]) == 7 and rows[0]["age_known"] is True


def test_the_line_shows_no_time_without_the_key(site, tmp_path):
    a = site["key-a"]
    a.post(f"/api/analysis/{_analyse(a)}/wpw", json={"answer": "yes"})
    token = base64.urlsafe_b64decode((tmp_path / "fb" / "wpw.jsonl").read_bytes().strip())
    assert int.from_bytes(token[1:9], "big") == 0                        # Fernet writes its time in clear text


def test_a_demo_case_is_not_an_example(site):
    a = site["key-a"]
    aid = a.post("/api/analyze", data={"case": "normal", "mode": "A"}).json()["analysis_id"]
    assert a.post(f"/api/analysis/{aid}/wpw", json={"answer": "yes"}).json() == {"status": "not_recorded", "reason": "demo"}


def test_a_mistaken_answer_is_deleted_and_the_others_stay(site, tmp_path, monkeypatch):
    a, f = site["key-a"], tmp_path / "fb" / "wpw.jsonl"
    other = _analyse(a, case="stemi")
    a.post(f"/api/analysis/{other}/wpw", json={"answer": "no"})
    before = f.read_bytes()
    aid = _analyse(a)
    a.post(f"/api/analysis/{aid}/wpw", json={"answer": "yes"})
    monkeypatch.setattr(learning, "MAX_BYTES", 10)                       # a full file still lets an answer go
    assert a.post(f"/api/analysis/{aid}/wpw", json={"answer": "undo"}).json() == {"status": "recorded"}
    assert f.read_bytes() == before and learning.counts() == {"yes": 0, "no": 1, "unreadable": 0}


def test_answers_from_many_threads_are_all_kept(site):
    from concurrent.futures import ThreadPoolExecutor
    a = site["key-a"]
    ids = [_analyse(a, case=c) for c in ("normal", "stemi")]
    results = [service.get_analysis(i) for i in ids]
    learning.record(results[1], "yes")
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda k: learning.record(results[0], ("yes", "undo")[k % 2]), range(30)))
    assert learning.record(results[0], "no") == ""
    assert learning.counts() == {"yes": 1, "no": 1, "unreadable": 0}


def test_an_uploaded_file_is_an_example(site):
    t = np.arange(5000) / 500
    beat = sum(1000 * np.exp(-((t - c) / 0.012) ** 2) + 150 * np.exp(-((t - c - 0.25) / 0.04) ** 2) for c in np.arange(0.5, 10, 0.8))
    names = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    csv = ",".join(names) + "\n" + "\n".join(",".join(f"{v * (0.5 + k / 12):.1f}" for k in range(12)) for v in beat)
    a = site["key-a"]
    r = a.post("/api/analyze", data={"sampling_rate_hz": "500", "unit": "uv", "mode": "A", "age_years": "50"},
               files={"files": ("x.csv", csv.encode(), "text/csv")}).json()
    assert a.post(f"/api/analysis/{r['analysis_id']}/wpw", json={"answer": "no"}).json() == {"status": "recorded"}


def test_the_site_starts_without_the_encryption_package():
    import subprocess
    import sys
    code = "import sys; sys.modules['cryptography'] = None; from cardiolens.feedback import learning; print(learning.read())"
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], check=False, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and out.stdout.strip() == "([], 0)", out.stderr


def test_taking_back_the_only_answer(site):
    a = site["key-a"]
    aid = _analyse(a)
    for ans in ("yes", "undo"):
        assert a.post(f"/api/analysis/{aid}/wpw", json={"answer": ans}).json() == {"status": "recorded"}
    assert learning.read() == ([], 0) and a.get("/api/learning/wpw").text == ""


def test_the_example_is_what_the_network_read(site):
    from cardiolens.ml.wpw_check import median_beats, wpw_probability
    a = site["key-a"]
    aid = _analyse(a)
    a.post(f"/api/analysis/{aid}/wpw", json={"answer": "no"})
    result, row = service.get_analysis(aid), learning.read()[0][0]
    peaks = result.measurements.r_peaks_samples
    beat = np.frombuffer(base64.b64decode(row["beat"]), "<i2").reshape(12, 190)
    assert np.abs(beat - median_beats(result.signal, peaks)[0]).max() <= 0.51
    p = wpw_probability(result.signal, peaks)
    assert row["p"] == (None if p is None else round(p, 3))


def test_the_last_answer_on_the_same_ecg_wins(site):
    a = site["key-a"]
    aid = _analyse(a)
    for ans in ("yes", "no"):
        a.post(f"/api/analysis/{aid}/wpw", json={"answer": ans})
    assert [r["answer"] for r in learning.read()[0]] == ["no"] and learning.counts() == {"yes": 0, "no": 1, "unreadable": 0}


def test_agents_get_numbers_only_and_nobody_answers_on_another_clinics_ecg(site):
    a, agent = site["key-a"], site["agent-key"]
    aid = _analyse(a)
    assert site["key-b"].post(f"/api/analysis/{aid}/wpw", json={"answer": "yes"}).status_code == 404
    assert agent.post(f"/api/analysis/{aid}/wpw", json={"answer": "yes"}).status_code == 403
    assert agent.get("/api/learning/wpw").status_code == 403
    a.post(f"/api/analysis/{aid}/wpw", json={"answer": "yes"})
    assert agent.get("/api/quality/summary").json()["wpw_examples"] == {"yes": 1, "no": 0, "unreadable": 0}
    assert site["key-b"].get("/api/learning/wpw").status_code == 403      # the second clinic's key
    assert TestClient(app, headers={"X-Telegram-Init-Data": "user=1&hash=0"}).get("/api/learning/wpw").status_code == 401
    assert TestClient(app).get("/api/learning/wpw").status_code == 401


def test_without_the_servers_key_nothing_is_written(site, tmp_path, monkeypatch):
    a = site["key-a"]
    aid = _analyse(a)
    monkeypatch.delenv("ECGSCAN_STORAGE_KEY")
    assert a.post(f"/api/analysis/{aid}/wpw", json={"answer": "yes"}).json() == {"status": "not_recorded", "reason": "no_key"}
    assert not (tmp_path / "fb" / "wpw.jsonl").exists() and learning.read() == ([], 0)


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
    assert learning.read() == ([], 0)


def test_a_wrong_answer_a_torn_line_and_a_full_file(site, tmp_path, monkeypatch):
    a = site["key-a"]
    aid = _analyse(a)
    assert a.post(f"/api/analysis/{aid}/wpw", json={"answer": "maybe"}).status_code == 422
    a.post(f"/api/analysis/{aid}/wpw", json={"answer": "no"})
    with (tmp_path / "fb" / "wpw.jsonl").open("ab") as fh:
        fh.write(b"torn line")                                           # no end of line: the next answer is not glued to it
    second = _analyse(a, case="stemi")
    assert a.post(f"/api/analysis/{second}/wpw", json={"answer": "yes"}).json() == {"status": "recorded"}
    assert learning.counts() == {"yes": 1, "no": 1, "unreadable": 1}
    monkeypatch.setattr(learning, "MAX_BYTES", 10)
    assert a.post(f"/api/analysis/{aid}/wpw", json={"answer": "no"}).json()["reason"] == "full"


def test_a_changed_key_and_an_unreadable_file_do_not_break_the_summary(site, tmp_path, monkeypatch):
    a = site["key-a"]
    a.post(f"/api/analysis/{_analyse(a)}/wpw", json={"answer": "yes"})
    monkeypatch.setenv("ECGSCAN_STORAGE_KEY", Fernet.generate_key().decode())
    assert a.get("/api/quality/summary").json()["wpw_examples"] == {"yes": 0, "no": 0, "unreadable": 1}
    monkeypatch.setenv("CARDIOLENS_LEARNING_PATH", str(tmp_path))         # a directory
    r = a.get("/api/quality/summary")
    assert r.status_code == 200 and r.json()["wpw_examples"] == {"yes": 0, "no": 0, "unreadable": -1}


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
    assert logic.parse_wpw("wp:undo:ab12") == ("ab12", "undo")
    for ans, why in (("yes", ""), ("no", ""), ("undo", ""), ("yes", "child"), ("yes", "gone"), ("yes", "beats"), ("yes", "disk")):
        key = logic.wpw_reply(ans, why)
        assert tr(key, "ru") != tr(key, "uz")
    assert logic.wpw_reply("yes", "child") == "wpw_child" and logic.wpw_reply("yes", "no_key") == "wpw_failed"


def test_the_deploy_keeps_the_file_on_the_servers_volume():
    text = (Path(__file__).resolve().parents[1] / "deploy" / "docker-compose.yml").read_text(encoding="utf-8")
    assert "CARDIOLENS_LEARNING_PATH: /data/" in text
