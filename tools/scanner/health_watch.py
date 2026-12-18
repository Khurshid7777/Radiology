#!/usr/bin/env python3
"""Watch the scanner service's /health and tell the owner in Telegram when it goes down or comes back (SD-202).

    python tools/scanner/health_watch.py https://host/health [--state FILE] [--timeout 10] [--fails 2]

The alert is sent only when the state CHANGES: ``--fails`` failures in a row (default 2) turn the state
to "down", the first success afterwards to "up". The bot token and the chat ids come only from the
environment (``TELEGRAM_BOT_TOKEN``, ``TELEGRAM_BOT_ALLOWED``: ids separated by commas) and are never
printed; the text carries no patient data. Exit code 0 when healthy, 1 when the check failed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

TELEGRAM_BASE = "https://api.telegram.org"


def check(url: str, timeout: float = 10.0) -> tuple[bool, str]:
    """(healthy, short reason). Healthy = HTTP 200 and ``status`` ``ok``; no body is kept beyond that."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            body = json.loads(r.read(65536).decode("utf-8", "replace"))
        if body.get("status") == "ok":
            return True, f"build {str(body.get('build', '?'))[:12]}"
        return False, f"status {str(body.get('status'))[:20]}"
    except Exception as exc:  # never let the watcher itself crash on a bad answer
        return False, type(exc).__name__


def step(state: dict, healthy: bool, fails_needed: int = 2) -> tuple[dict, str | None]:
    """The state machine: returns (new state, event) with event in {None, "down", "up"}."""
    st = {"state": state.get("state", "up"), "fails": int(state.get("fails", 0))}
    if healthy:
        event = "up" if st["state"] == "down" else None
        return {"state": "up", "fails": 0}, event
    st["fails"] += 1
    if st["state"] == "up" and st["fails"] >= fails_needed:
        st["state"] = "down"
        return st, "down"
    return st, None


def notify(text: str, token: str, chat_ids: list[str], base: str = TELEGRAM_BASE) -> int:
    """Send ``text`` to every id; returns how many were accepted. The token never reaches output or errors."""
    sent = 0
    for cid in chat_ids:
        data = json.dumps({"chat_id": cid, "text": text}).encode()
        req = urllib.request.Request(f"{base}/bot{token}/sendMessage", data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                sent += 1 if r.status == 200 else 0
        except Exception as exc:
            print(f"telegram send failed: {type(exc).__name__}", file=sys.stderr)
    return sent


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("url")
    ap.add_argument("--state", default=".health_watch_state.json")
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--fails", type=int, default=2)
    a = ap.parse_args(argv)
    path = Path(a.state)
    try:
        state = json.loads(path.read_text())
    except Exception:
        state = {}
    healthy, why = check(a.url, a.timeout)
    state, event = step(state, healthy, a.fails)
    path.write_text(json.dumps(state))
    print(f"health: {'ok' if healthy else 'FAIL'} ({why}); state {state['state']}, fails {state['fails']}")
    if event:
        token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
        ids = [x.strip() for x in os.environ.get("TELEGRAM_BOT_ALLOWED", "").split(",") if x.strip()]
        text = ("Сканер ЭКГ не отвечает (проверка /health): " + why) if event == "down" \
            else "Сканер ЭКГ снова отвечает: " + why
        if token and ids:
            print(f"alert {event}: sent to {notify(text, token, ids, os.environ.get('TELEGRAM_API_BASE', TELEGRAM_BASE))}")
        else:
            print(f"alert {event}: not sent (no TELEGRAM_BOT_TOKEN / TELEGRAM_BOT_ALLOWED in the environment)")
    return 0 if healthy else 1


if __name__ == "__main__":
    sys.exit(main())
