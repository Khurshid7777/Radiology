"""Runs one agent turn: Claude Code headless as the unprivileged user `agent`, with a clean environment (D279).

The bot's tokens live only in the bot's own environment (root); the agent's process gets HOME, PATH and LANG and
nothing else, so a command the agent runs cannot read them (/proc/<pid>/environ of root is closed to it).
"""
from __future__ import annotations

import asyncio
import json
import os
import re

from .logic import (
    FALLBACK_MODEL,
    HELPER_TOOLS,
    LIMIT_HINT,
    MODEL_HINT,
    MODEL_LIMIT_HINT,
    Role,
    denied_tools,
    helper_agents,
    redact,
)

AGENT_USER = os.environ.get("AGENTS_RUN_AS", "agent")
WORKDIR = os.environ.get("AGENTS_WORKDIR", "/work/repo")     # the old shared clone (D279); now the base for per-role clones
WORK_BASE = os.environ.get("AGENTS_WORK_BASE", "/work")


def workdir_for(role: Role) -> str:
    """D300: every agent has its own clone, so several can work at the same time."""
    return f"{WORK_BASE}/{role.key}/repo"
# D346 (owner, 23.11): an agent works until the task is done; six hours is only a guard against a hung run.
TIMEOUT_S = int(os.environ.get("AGENTS_TIMEOUT_S", "21600"))


def limit_text(seconds: int | None = None) -> str:
    seconds = TIMEOUT_S if seconds is None else seconds
    return f"{seconds // 3600} ч" if seconds >= 3600 and seconds % 3600 == 0 else f"{seconds // 60} мин"
CLEAN_ENV = {"HOME": f"/home/{AGENT_USER}", "PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8",
             "OMP_NUM_THREADS": "2"}


def model_for(role: Role) -> str:
    """The role's model; AGENTS_MODEL_<KEY> overrides it (e.g. AGENTS_MODEL_NEWS=haiku)."""
    return os.environ.get(f"AGENTS_MODEL_{role.key.upper()}", "") or role.model


def command(role: Role, prompt: str, session: str | None, model: str | None = None) -> list[str]:
    cmd = ["setpriv", f"--reuid={AGENT_USER}", f"--regid={AGENT_USER}", "--init-groups", "--",
           "nice", "-n", "10", "claude", "-p", prompt, "--output-format", "json",
           "--model", model or model_for(role),
           "--agents", json.dumps(helper_agents(role), ensure_ascii=False),
           "--allowedTools", ",".join(role.tools + HELPER_TOOLS)]
    if denied_tools(role):
        cmd += ["--disallowedTools", ",".join(denied_tools(role))]
    if session:
        cmd += ["--resume", session]
    return cmd


KILLED: set = set()           # runs «стоп агенты» killed: never retried, never reported as the agent's answer
RUNNING: set = set()          # D346: the agents' live runs, so «стоп агенты» really stops a run that may last hours


def stop_all() -> int:
    n = 0
    for proc in list(RUNNING):
        KILLED.add(proc)
        try:
            proc.kill()
            n += 1
        except ProcessLookupError:
            pass
    return n


async def _once(role: Role, prompt: str, session: str | None, cwd: str, model: str | None = None) -> tuple[int, dict, str]:
    proc = await asyncio.create_subprocess_exec(*command(role, prompt, session, model), cwd=cwd, env=CLEAN_ENV,
                                                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    RUNNING.add(proc)
    try:
        out, err = await asyncio.wait_for(proc.communicate(), TIMEOUT_S)
    except TimeoutError:
        proc.kill()
        return -9, {}, "timeout"
    finally:
        RUNNING.discard(proc)
    if proc in KILLED:
        KILLED.discard(proc)
        return -9, {}, "stopped"
    try:
        res = json.loads(out.decode() or "{}")
    except json.JSONDecodeError:
        res = {}
    res = res if isinstance(res, dict) else {}
    tail = (err.decode(errors="replace") or out.decode(errors="replace"))[-600:]
    if res.get("is_error") and res.get("result"):
        tail = str(res["result"])[-600:] + " " + tail
        res = {k: v for k, v in res.items() if k != "result"}
    return proc.returncode, res, tail


# D409: an error tail goes to the owner as it is, so key-shaped strings are masked first (on top of the bot's redact).
_TAIL_MASKS = (re.compile(r"(?i)\b(bearer|basic)\s+\S+"),
               re.compile(r"(?i)\b([\w-]*(?:key|token|secret|password|authorization))(\s*[:=]\s*)\S+"),
               re.compile(r"[A-Za-z0-9_\-+/=]{32,}"))


def error_tail(tail: str, limit: int = 300) -> str:
    """The last ``limit`` characters of an error, one line, with anything shaped like a key replaced by ***."""
    text = redact(" ".join((tail or "").split()))
    text = _TAIL_MASKS[0].sub("***", text)
    text = _TAIL_MASKS[1].sub(lambda m: m.group(1) + m.group(2) + "***", text)
    text = _TAIL_MASKS[2].sub("***", text)
    text = text.replace("[скрыто]", "***")
    return text[-limit:] or "(пусто)"


def _meta(res: dict, model: str, **extra) -> dict:
    u = res.get("usage") or {}
    return {"model": model, "cost_usd": res.get("total_cost_usd"), "ms": res.get("duration_ms"),
            "turns": res.get("num_turns"), "in": u.get("input_tokens"), "out": u.get("output_tokens"), **extra}


def report_model_for(role: Role) -> str:
    """D308: a planned report runs on the helper's (cheaper) model; AGENTS_REPORT_MODEL_<KEY> overrides it."""
    return os.environ.get(f"AGENTS_REPORT_MODEL_{role.key.upper()}", "") or role.helper


async def run(role: Role, prompt: str, session: str | None = None, cwd: str | None = None,
              model: str | None = None) -> tuple[str, str | None, dict]:
    """(answer text, Claude session id, meta). Errors come back as text, never as an exception. ``meta``: model,
    cost_usd, ms, turns, tokens, ``ok``, ``limit`` (the subscription limit was hit), ``fallback`` (model replaced)."""
    cwd = cwd or workdir_for(role)
    model = model or model_for(role)
    extra: dict = {}
    code, res, tail = await _once(role, prompt, session, cwd, model)
    bad = code != 0 or not res.get("result")
    # D346: a run the owner stopped («стоп агенты») is not tried again in any form
    if bad and tail != "stopped" and model != FALLBACK_MODEL and (MODEL_HINT.search(tail) or MODEL_LIMIT_HINT.search(tail)):
        # the subscription does not serve this model, or this model's own limit is spent: the work goes on on Opus
        model, extra["fallback"] = FALLBACK_MODEL, True
        code, res, tail = await _once(role, prompt, session, cwd, model)
        bad = code != 0 or not res.get("result")
    if bad and session and tail not in ("timeout", "stopped") and not LIMIT_HINT.search(tail):
        # a session kept from another working directory (or expired) cannot be resumed: start a new conversation
        session = None
        code, res, tail = await _once(role, prompt, None, cwd, model)
        bad = code != 0 or not res.get("result")
    if tail == "stopped":
        return "Запуск прерван: «стоп агенты».", session, _meta(res, model, ok=False, stopped=True, **extra)
    if tail == "timeout":
        return f"Агент не уложился в {limit_text()} и остановлен.", session, _meta(res, model, ok=False, **extra)
    if bad:
        if LIMIT_HINT.search(tail):
            return "Лимит подписки исчерпан.", session, _meta(res, model, ok=False, limit=True, **extra)
        if "login" in tail.lower() or "auth" in tail.lower():
            return ("Claude Code на сервере не вошёл в подписку. Владельцу: один раз выполнить на сервере "
                    "`cd /opt/cardiolens && sudo docker compose -f deploy/docker-compose.yml --profile agents exec -u agent agents claude` "
                    "и войти (/login).\n"
                    f"Ошибка (последние строки): {error_tail(tail)}"), \
                session, _meta(res, model, ok=False, **extra)
        return f"Агент завершился с ошибкой (код {code}): {error_tail(tail, 600)}", session, _meta(res, model, ok=False, **extra)
    return res["result"], res.get("session_id") or session, _meta(res, model, ok=True, **extra)
