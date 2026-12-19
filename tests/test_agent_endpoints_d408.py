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


def test_d411_revoke_needs_a_site_key_and_then_refuses_the_agent_at_once(monkeypatch):
    """D411 (SD-206 (3)): the bot's revoke is closed to strangers and to the agents' read-only key (D260); after it the
    agent's still valid key is refused at once."""
    from ecgscan_service import router
    from ecgscan_service.agent import issue_agent_key, new_agent_id

    monkeypatch.setenv(router.KEYS_ENV, "bot:site-bot-key-d411,agent-ro:agent-read-key-d411")
    router.get_agent_queue.cache_clear()
    aid = new_agent_id()
    akey, _ = issue_agent_key("site-bot-key-d411", aid, days=30)
    pdf = b"%PDF-1.4 x"

    def upload():
        return client.post("/miniapp/agent/upload", content=pdf, headers={"X-Agent-Key": akey, "Content-Length": "10"})

    assert upload().status_code == 200                                                    # a valid key is heard
    body = {"ids": [aid]}
    assert client.post("/scans/agent/revoke", json=body).status_code == 401                # no key
    assert client.post("/scans/agent/revoke", json=body,
                       headers={"X-API-Key": "agent-read-key-d411"}).status_code == 403  # D260: agents only read
    assert upload().status_code in (200, 429)                                             # not revoked yet
    r = client.post("/scans/agent/revoke", json=body, headers={"X-API-Key": "site-bot-key-d411"})
    assert r.status_code == 200 and r.json() == {"revoked": 1}
    assert upload().status_code == 401                                                    # at once, not at expiry
    assert client.get("/scans/agent/inbox", headers={"X-API-Key": "site-bot-key-d411"}).status_code == 204  # dropped
    router.get_agent_queue.cache_clear()
