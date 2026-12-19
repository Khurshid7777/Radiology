"""SD-202: the health watcher — state changes only, secrets never printed, templates are valid YAML."""
from __future__ import annotations

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("health_watch", ROOT / "tools/scanner/health_watch.py")
hw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hw)

TOKEN = "123456:SECRET-TOKEN-VALUE"


class _Srv:
    def __init__(self, health_ok=True):
        outer = self
        self.health_ok, self.sent = health_ok, []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if outer.health_ok:
                    body = json.dumps({"status": "ok", "build": "abc1234"}).encode()
                    self.send_response(200)
                else:
                    body = b"{}"
                    self.send_response(503)
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                outer.sent.append((self.path, json.loads(self.rfile.read(n))))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def test_state_machine_alerts_only_on_change():
    st, ev = {}, []
    for ok in (True, False, False, False, True, True):
        st, e = hw.step(st, ok, 2)
        ev.append(e)
    assert ev == [None, None, "down", None, "up", None]


def test_one_failure_is_not_an_alert():
    st, e = hw.step({"state": "up", "fails": 0}, False, 2)
    assert e is None and st["fails"] == 1
    st, e = hw.step(st, True, 2)
    assert e is None and st == {"state": "up", "fails": 0}


def test_check_reads_health():
    s = _Srv()
    try:
        assert hw.check(s.url + "/health")[0] is True
        s.health_ok = False
        assert hw.check(s.url + "/health")[0] is False
    finally:
        s.close()
    assert hw.check("http://127.0.0.1:9/health", 1)[0] is False


def test_down_then_up_sends_and_never_prints_the_token(tmp_path, monkeypatch, capsys):
    tg, svc = _Srv(), _Srv(health_ok=False)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("TELEGRAM_BOT_ALLOWED", "111,222")
    monkeypatch.setenv("TELEGRAM_API_BASE", tg.url)
    state = str(tmp_path / "s.json")
    try:
        for _ in range(3):
            hw.main([svc.url + "/health", "--state", state])
        assert len(tg.sent) == 2                      # one "down" alert, two ids, not one per failed check
        svc.health_ok = True
        assert hw.main([svc.url + "/health", "--state", state]) == 0
        assert len(tg.sent) == 4                      # "up"
    finally:
        tg.close()
        svc.close()
    out = capsys.readouterr()
    assert TOKEN not in out.out + out.err and "111" not in out.out + out.err
    assert all(TOKEN in p for p, _ in tg.sent)       # it is only in the request path to Telegram
    assert all("pation" not in str(b).lower() for _, b in tg.sent)


def test_a_failed_send_does_not_leak_the_token(capsys):
    assert hw.notify("x", TOKEN, ["1"], "http://127.0.0.1:9") == 0
    c = capsys.readouterr()
    assert TOKEN not in c.out + c.err


def test_without_secrets_nothing_is_sent_and_it_does_not_crash(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_BOT_ALLOWED", raising=False)
    state = str(tmp_path / "s.json")
    for _ in range(2):
        hw.main(["http://127.0.0.1:9/health", "--state", state, "--timeout", "1"])
    assert "not sent" in capsys.readouterr().out


def test_ci_templates_are_valid_yaml():
    for name in ("nightly_gate.yml", "health_watch.yml"):
        doc = yaml.safe_load((ROOT / "tools/scanner/ci" / name).read_text())
        assert doc["jobs"] and (doc.get("on") or doc.get(True))
