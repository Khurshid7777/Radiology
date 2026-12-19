"""D408: the scanner's desk-agent endpoints (SD-152), as mounted on the core's site, refuse a request without a key."""
from fastapi.testclient import TestClient

from cardiolens.api.app import app

client = TestClient(app)


def test_agent_upload_without_a_key_is_refused():
    r = client.post("/miniapp/agent/upload", content=b"%PDF-1.4 x", headers={"Content-Length": "10"})
    assert r.status_code == 401


def test_agent_upload_with_a_forged_key_is_refused():
    r = client.post("/miniapp/agent/upload", content=b"%PDF-1.4 x",
                    headers={"X-Agent-Key": "a1.9999999999.deadbeef", "Content-Length": "10"})
    assert r.status_code == 401


def test_agent_inbox_without_a_key_is_refused():
    assert client.get("/scans/agent/inbox").status_code == 401
