"""Bot behaviour without Telegram: whitelist, intake rules, API calls, the RU/UZ verdict.

Two modes (``bot.yaml`` ``mode`` or ``ECGSCAN_BOT_MODE``): ``analyze`` (D161, the default)
answers with the CardioVision conclusion and the PDF through ``/api/analyze`` — the same
route as the web page, the scanner first and then the CardioLens readers; ``scan``
(SD-041) answers with the scanner's own verdict through ``/scans``.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field, replace

from ecgscan.config import load_yaml
from ecgscan.contract.journal import capture_fields
from ecgscan.i18n import t

ALLOWED_ENV = "ECGSCAN_BOT_ALLOWED"
API_KEY_ENV = "ECGSCAN_BOT_API_KEY"
API_URL_ENV = "ECGSCAN_BOT_API_URL"
MODE_ENV = "ECGSCAN_BOT_MODE"
PUBLIC_URL_ENV = "ECGSCAN_BOT_PUBLIC_URL"   # the site, for links sent to colleagues (D208)
GROUPS_ENV = "ECGSCAN_BOT_GROUPS"           # SD-107: chat ids of the groups the bot reads (also switched on by a button)
GROUP_RECIPIENTS_ENV = "ECGSCAN_BOT_GROUP_RECIPIENTS"   # who gets the group's results in private; default: every administrator
GROUP_CHAT_TYPES = ("group", "supergroup")
IMAGE_MIME = ("image/jpeg", "image/png", "image/tiff")                     # what /scans takes
ANALYZE_MIME = IMAGE_MIME + ("image/heic", "image/heif", "application/pdf")  # /api/analyze reads these too (D158)


def _ids(text: str) -> set[int]:
    """Comma-separated Telegram ids (a group's id is negative)."""
    out = set()
    for x in text.replace(" ", "").split(","):
        try:
            out.add(int(x))
        except ValueError:
            continue
    return out


def miniapp_url(cfg: BotConfig, page: str) -> str | None:
    """The address of a Mini App page on the site (SD-136); Telegram opens only ``https://`` pages."""
    base = (os.environ.get(PUBLIC_URL_ENV) or cfg.public_url or "").rstrip("/")
    return f"{base}/miniapp/{page}" if base.startswith("https://") else None


def command_list(lang: str) -> list[tuple[str, str]]:
    """SD-146: (command, description) shown by Telegram in private chats."""
    from ecgscan_bot.texts import tr

    return [(c, tr(f"cmd_{c}", lang)) for c in ("scan", "app", "probe")]


def site_url(cfg: BotConfig) -> str | None:
    """The site's root as a Mini App (SD-142, the core's D349): no key, no ticket, no id in the address."""
    base = (os.environ.get(PUBLIC_URL_ENV) or cfg.public_url or "").rstrip("/")
    return f"{base}/" if base.startswith("https://") else None


@dataclass
class BotConfig:
    api_url: str
    max_mb: float
    poll_interval_s: float
    poll_timeout_s: float
    send_overlay: bool
    public_url: str | None
    allowed: set[int] = field(default_factory=set)
    api_key: str | None = None
    mode: str = "analyze"
    groups: set[int] = field(default_factory=set)
    group_recipients: set[int] = field(default_factory=set)
    group_notify_refusals: bool = True
    group_max_per_hour: int = 60
    report_weekly: bool = True
    report_weekday: int = 0
    report_hour: int = 9
    report_tz: str = "Asia/Tashkent"
    report_days: int = 7
    miniapp_ticket_minutes: float = 10.0     # SD-137
    miniapp_poll_s: float = 2.0
    miniapp_max_buttons: int = 5
    agent_key_days: float = 180.0    # SD-152
    agent_poll_s: float = 3.0

    @classmethod
    def load(cls) -> BotConfig:
        c = load_yaml("bot")
        g = c.get("group") or {}
        rep = c.get("report") or {}
        mini = c.get("miniapp") or {}
        allowed = _ids(os.environ.get(ALLOWED_ENV, ""))
        return cls(api_url=os.environ.get(API_URL_ENV, c["api_url"]).rstrip("/"), max_mb=float(c["max_mb"]),
                   poll_interval_s=float(c["poll_interval_s"]), poll_timeout_s=float(c["poll_timeout_s"]),
                   send_overlay=bool(c["send_overlay"]), public_url=load_yaml("service").get("public_url"),
                   allowed=allowed, api_key=os.environ.get(API_KEY_ENV),
                   mode=os.environ.get(MODE_ENV, c.get("mode", "analyze")),
                   groups=_ids(os.environ.get(GROUPS_ENV, "")),
                   # Results of a group go to administrators only: an id outside the whitelist is dropped.
                   group_recipients=(_ids(os.environ.get(GROUP_RECIPIENTS_ENV, "")) & allowed) or allowed,
                   group_notify_refusals=bool(g.get("notify_refusals", True)),
                   group_max_per_hour=int(g.get("max_per_hour", 60)),
                   report_weekly=bool(rep.get("weekly", True)), report_weekday=int(rep.get("weekday", 0)),
                   report_hour=int(rep.get("hour", 9)), report_tz=str(rep.get("tz", "Asia/Tashkent")),
                   report_days=int(rep.get("days", 7)),
                   miniapp_ticket_minutes=float(mini.get("ticket_minutes", 10)),
                   miniapp_poll_s=float(mini.get("poll_s", 2.0)),
                   miniapp_max_buttons=int(mini.get("max_buttons", 5)),
                   agent_key_days=float((c.get("agent") or {}).get("key_days", 180)),
                   agent_poll_s=float((c.get("agent") or {}).get("poll_s", 3.0)))


# The photo's caption names the patient: "54 м", "ж 7", "erkak 63" (D161).
_SEX_WORDS = {"male": ("м", "муж", "мужской", "мужчина", "male", "m", "erkak", "e"),
              "female": ("ж", "жен", "женский", "женщина", "female", "f", "ayol", "a")}


_MONTH_WORDS = ("мес", "месяц", "месяца", "месяцев", "oy", "oylik", "month", "months", "mo")
_DAY_WORDS = ("дн", "дней", "дня", "день", "kun", "kunlik", "day", "days", "d")


@dataclass(frozen=True)
class Patient:
    age_years: float | None = None
    age_days: float | None = None      # infants: "3 мес", "10 дней" (the norms differ by days)
    sex: str | None = None

    @property
    def given(self) -> bool:
        return (self.age_years is not None or self.age_days is not None) and self.sex is not None


READ_SPEEDS_MM_S = (25.0, 50.0)          # D418: a photo is read at these only
SPEEDS_MM_S = (5.0, 6.25, 10.0, 12.5, 25.0, 50.0, 100.0)     # what a recorder may print: the rest is refused in words
GAINS_MM_MV = (5.0, 10.0, 20.0)
CHEST_GAINS_MM_MV = (2.5, 5.0, 10.0)          # SD-154 = the scanner's contract (gain_chest_mm_mv)
_MIXED_RE = re.compile(r"(?<![\d.,])(\d+(?:[.,]\d)?)\s*/\s*(\d+(?:[.,]\d)?)\s*(?:мм|mm)\s*/\s*(?:мв|mv)")
# D418: 6.25 and 12.5 are the only fractions ("12,50" is not 50), so "м,50 мм/с" and "45,25 мм/с" stay 50 and 25;
# a bare "с" only after the slash: "стент 10 мм в с/3" (the middle third) is no speed.
_SEC = r"(?:секунду|сек|soniya|sekund|sek|sec)"
_SPEED_RE = re.compile(rf"(?<!\d)(6[.,]25|12[.,]5|\d{{1,3}})(?:(?<=[.,]5)0|[.,]0)?\s*(?:мм|mm)\s*(?:/\s*(?:{_SEC}|с|s)|в\s+{_SEC})(?!\w)",
                       re.IGNORECASE)
_GAIN_RE = re.compile(r"(\d{1,2})\s*(?:мм|mm)\s*/\s*(?:мв|mv)(?![\w])", re.IGNORECASE)


@dataclass(frozen=True)
class PaperScale:
    """The paper speed and gain the doctor gave (the caption or a button); None: read from
    the photo. Only the standard values are taken."""

    paper_speed_mm_s: float | None = None
    gain_mm_mv: float | None = None
    gain_chest_mm_mv: float | None = None     # SD-154: chest leads at their own gain (mixed 10/5)
    pacemaker: bool | None = None             # D406: the doctor's answer (photo only); None — not answered


def parse_scale(text: str | None) -> PaperScale:
    """"50 мм/с", "20 мм/мВ", "25 mm/s 10 mm/mV" in a caption; a number needs its unit."""
    if not text:
        return PaperScale()
    low = text.lower()
    speeds = [float(v.replace(",", ".")) for v in _SPEED_RE.findall(low)]
    limb = chest = None
    for a, b in _MIXED_RE.findall(low):            # "10/5 мм/мВ": limb leads, then chest leads at half (SD-154)
        a, b = float(a.replace(",", ".")), float(b.replace(",", "."))
        if a in GAINS_MM_MV and b in CHEST_GAINS_MM_MV and abs(a - 2 * b) < 1e-6:
            limb, chest = a, b
            break
    low = _MIXED_RE.sub(" ", low)
    gains = [float(v) for v in _GAIN_RE.findall(low)]
    gain = limb if limb is not None else next((v for v in gains if v in GAINS_MM_MV), None)
    # D418: two different speeds (Cardipia 800H prints the leads at 25 and the rhythm strip at 12.5; "12.5, not 25"):
    # the bot does not pick one, the speed question (D404) asks
    named = {v for v in speeds if v in SPEEDS_MM_S}
    speed = named.pop() if len(named) == 1 or (named and not named & set(READ_SPEEDS_MM_S)) else None
    return PaperScale(speed, gain, chest)


def is_signal_file(name: str, data: bytes) -> bool:
    """A digital record (the desk agent's DICOM or XML): it carries its own time, the paper speed is not its."""
    return (data[128:132] == b"DICM" or data[:64].lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"<")
            or name.lower().endswith((".dcm", ".xml")))


def speed_refusal(scale: PaperScale | None, lang: str, files: list[tuple[str, bytes]] | None = None,
                  open_question: bool = False) -> str | None:
    """D418: what to say when the doctor gives a paper speed no photo is read at (12.5 mm/s), else None.
    ``files``: digital records are not refused. ``open_question``: the bot keeps the photo and waits for the answer."""
    from ecgscan_bot.texts import tr

    v = scale.paper_speed_mm_s if scale is not None else None
    if v is None or v in READ_SPEEDS_MM_S or (files and all(is_signal_file(*f) for f in files)):
        return None
    return tr("speed_unsupported", lang, v=f"{v:g}".replace(".", ",")) + " " + \
        tr("speed_answer_again" if open_question else "speed_send_again", lang)


def parse_caption(text: str | None) -> Patient:
    """The patient from a caption: the first number 0–120 is the age in years, unless a
    month/day word follows it ("3 мес", "10 kun"); the first sex word is the sex. Anything
    else is ignored, anything missing stays None. Speed and gain ("50 мм/с") are not ages."""
    if not text:
        return Patient()
    low = _GAIN_RE.sub(" ", _SPEED_RE.sub(" ", _MIXED_RE.sub(" ", text.lower()))).replace(",", ".")
    age_years = age_days = None
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*([^\W\d_]*)", low):
        value, unit = float(m.group(1)), m.group(2)
        if unit in _MONTH_WORDS and age_days is None:
            age_days = value * 30.4
        elif unit in _DAY_WORDS and age_days is None:
            age_days = value
        elif age_years is None and age_days is None and 0 <= value <= 120:
            age_years = value
    words = re.findall(r"[^\W\d_]+", low)
    sex = next((s for w in words for s, forms in _SEX_WORDS.items() if w in forms), None)
    return Patient(age_years=None if age_days is not None else age_years, age_days=age_days, sex=sex)


def lang_of(language_code: str | None) -> str:
    """Uzbek for Telegram clients set to Uzbek, Russian otherwise."""
    return "uz" if (language_code or "").lower().startswith("uz") else "ru"


def allowed(cfg: BotConfig, user_id: int | None, chat_type: str | None = "private", store=None) -> bool:
    """A whitelisted user (an administrator) or one who joined with a live invite code (D208), in a
    private chat: in a group the verdict (and the overlay) would reach every member (D136)."""
    if user_id is None or chat_type != "private":
        return False
    return user_id in cfg.allowed or (store is not None and store.is_member(user_id))


def is_admin(cfg: BotConfig, user_id: int | None) -> bool:
    return user_id is not None and user_id in cfg.allowed


def watched_group(cfg: BotConfig, chat_id: int | None, chat_type: str | None, store=None) -> bool:
    """SD-107: a group whose ECG photos the bot reads — named in the environment, or switched on by
    an administrator's button. The bot never writes there: the result goes to administrators in private."""
    if chat_id is None or chat_type not in GROUP_CHAT_TYPES:
        return False
    return chat_id in cfg.groups or (store is not None and store.group_on(chat_id))


def message_link(chat_id: int, message_id: int | None, username: str | None = None) -> str | None:
    """A link to the group's message, for the administrator to find the photo: public groups by
    name, private supergroups by ``t.me/c``; a basic group has no message links."""
    if message_id is None:
        return None
    if username:
        return f"https://t.me/{username}/{message_id}"
    s = str(chat_id)
    return f"https://t.me/c/{s[4:]}/{message_id}" if s.startswith("-100") else None


def group_head(title: str | None, link_: str | None, lang: str) -> str:
    from ecgscan_bot.texts import tr

    head = tr("group_head", lang, title=(title or "—")[:80])
    return f"{head}\n{link_}" if link_ else head


COMMENT_MAX = 300


def clean_comment(text: str | None) -> str | None:
    """What a doctor wrote after "wrong": one line, printable, at most ``COMMENT_MAX`` characters."""
    line = " ".join("".join(ch if ch.isprintable() else " " for ch in (text or "")).split())
    return line[:COMMENT_MAX] or None


def feedback_buttons(aid: str, lang: str, group: bool = False) -> list[tuple[str, str]]:
    """(label, callback data): the verdict buttons carry the analysis id, so they work for as long as
    the server keeps the analysis — the reply's other buttons live 15 minutes. ``group``: the photo
    came from a group (SD-107), kept as the feedback's source."""
    from ecgscan_bot.texts import tr

    tail = ":g" if group else ""
    return [(tr("btn_fb_ok", lang), f"fb:ok:{aid}{tail}"), (tr("btn_fb_no", lang), f"fb:no:{aid}{tail}")]


def parse_feedback(data: str | None) -> tuple[str, bool, str] | None:
    """``fb:<ok|no>:<analysis id>[:g]`` -> (analysis id, agree, source); None for anything else."""
    parts = (data or "").split(":")
    if len(parts) not in (3, 4) or parts[0] != "fb" or parts[1] not in ("ok", "no") or not parts[2].isalnum():
        return None
    if len(parts) == 4 and parts[3] != "g":
        return None
    return parts[2], parts[1] == "ok", "bot-group" if len(parts) == 4 else "bot"


def wpw_buttons(aid: str, body: dict | None, lang: str) -> list[tuple[str, str]]:
    """D430: "WPW: yes / no" under a reply that names or suspects it, "there is a WPW here" under any other; none under an
    unread photo. The callback carries the analysis id, as the verdict buttons do."""
    from ecgscan_bot.texts import tr

    codes = {f.get("code") for f in (body or {}).get("findings") or []}
    if not aid or not body or codes & {"photo_unreliable", "poor_quality_signal", "no_ecg_signal", "amplitude_implausible", "rhythm_unread",
                                         "limited_reading"}:
        return []
    if codes & {"wpw_preexcitation", "possible_wpw"}:
        return [(tr("btn_wpw_yes", lang), f"wp:yes:{aid}"), (tr("btn_wpw_no", lang), f"wp:no:{aid}")]
    return [(tr("btn_wpw_missed", lang), f"wp:yes:{aid}")]


def wpw_reply(answer: str, why: str) -> str:
    """The text key of the bot's reply to an answer on WPW."""
    if why and answer == "undo":
        return "wpw_not_undone"
    if why:
        return {"child": "wpw_child", "gone": "wpw_gone", "unreadable": "wpw_unfit", "beats": "wpw_unfit",
                "demo": "wpw_unfit"}.get(why, "wpw_failed")
    return {"yes": "wpw_kept_yes", "no": "wpw_kept_no"}.get(answer, "wpw_undone")


def parse_wpw(data: str | None) -> tuple[str, str] | None:
    """``wp:<yes|no|undo>:<analysis id>`` -> (analysis id, answer); None for anything else."""
    parts = (data or "").split(":")
    if len(parts) != 3 or parts[0] != "wp" or parts[1] not in ("yes", "no", "undo") or not parts[2].isalnum():
        return None
    return parts[2], parts[1]


def report_text(summary: dict, days: int, lang: str) -> str:
    """SD-109: the weekly report an administrator reads in the bot — how many ECGs came, how many were
    read, gated or refused and why, where the recorder's printed values disagree with ours, and what
    the doctors said. Counts only."""
    from ecgscan_bot.texts import DEVICE_NAMES, GATE_NAMES, REFUSAL_NAMES, tr

    i = 1 if lang == "uz" else 0

    def name(table: dict, key: str) -> str:
        return table[key][i] if key in table else key

    total = int(summary.get("analyses") or 0)
    lines = [tr("rep_head", lang, days=days, n=total)]
    if not total:
        return lines[0] + "\n" + tr("rep_empty", lang)
    routes = summary.get("routes") or {}
    read = sum(int(r.get("read", 0)) for r in routes.values())
    gated = sum(int(r.get("gated", 0)) for r in routes.values())
    refused = summary.get("refused") or {}
    n_ref = sum(int(v) for v in refused.values())
    lines.append(tr("rep_counts", lang, clean=read - gated, gated=gated, refused=n_ref))
    if refused:
        lines.append(tr("rep_refused", lang) + " " + ", ".join(
            f"{name(REFUSAL_NAMES, k)} — {v}" for k, v in sorted(refused.items(), key=lambda kv: -kv[1])))
    gates = summary.get("gates") or {}
    if gates:
        lines.append(tr("rep_gates", lang) + " " + ", ".join(
            f"{name(GATE_NAMES, k)} — {v}" for k, v in sorted(gates.items(), key=lambda kv: -kv[1])))
    for key, d in (summary.get("device") or {}).items():
        if d.get("n"):
            lines.append(tr("rep_device", lang, what=name(DEVICE_NAMES, key), n=d["n"], agree=d.get("agree", 0),
                            silent=d.get("shown_mismatch", 0)))
    fb = summary.get("feedback") or {}       # the server's block (CardioLens D260): n, agree, disagree, disagreed
    if fb.get("n"):
        lines.append(tr("rep_feedback", lang, n=fb["n"], agree=fb.get("agree", 0),
                        disagree=fb.get("disagree", 0)))
        for row in (fb.get("disagreed") or [])[:10]:
            if row.get("comment"):
                lines.append(f"  • {row.get('analysis_id', '?')}: {row['comment']}")
    else:
        lines.append(tr("rep_no_feedback", lang))
    return "\n".join(lines)


def next_weekly(now, weekday: int, hour: int):
    """The next ``weekday`` (0 = Monday) at ``hour``:00 strictly after ``now`` (an aware datetime)."""
    import datetime as dt

    at = now.replace(hour=hour, minute=0, second=0, microsecond=0) + dt.timedelta(days=(weekday - now.weekday()) % 7)
    return at if at > now else at + dt.timedelta(days=7)


class HourlyLimit:
    """At most ``n`` analyses an hour per group: a flood in a chat must not queue hours of work."""

    def __init__(self, n: int):
        self.n = n
        self._at: dict[int, list[float]] = {}

    def allow(self, key: int, now: float) -> bool:
        at = [x for x in self._at.get(key, []) if now - x < 3600.0]
        ok = len(at) < self.n
        if ok:
            at.append(now)
        self._at[key] = at
        return ok


# Symptoms in a caption (D208 -> D195 codes): words a doctor or a patient writes.
_SYMPTOM_WORDS = {
    "chest_pain": ("боль в груди", "боли в груди", "загрудинн", "давит в груди", "ko'krakda og'riq",
                   "ko‘krakda og‘riq", "chest pain"),
    "dyspnea": ("одышк", "задыха", "hansira", "nafas qis", "dyspn", "short of breath"),
    "syncope": ("обморок", "потеря сознания", "потерял сознание", "hushdan", "syncope", "faint"),
    "palpitations": ("сердцебиени", "перебои", "yurak urishi", "yurak tez", "palpitat"),
}
_ONSET_RE = re.compile(r"(\d{1,3})\s*(?:ч|час|часа|часов|soat|h|hours?)(?![\w])", re.IGNORECASE)


def parse_symptoms(text: str | None) -> tuple[list[str], str | None]:
    """D195 symptom codes and the onset band from a caption ("боль в груди 3 ч"); empty when none.
    The onset is read only next to a symptom: a lone number is the age (parse_caption)."""
    if not text:
        return [], None
    low = text.lower()
    found = [code for code, words in _SYMPTOM_WORDS.items() if any(w in low for w in words)]
    onset = None
    m = _ONSET_RE.search(low)
    if found and m:
        h = int(m.group(1))
        onset = "lt12h" if h < 12 else "12to48h" if h <= 48 else "gt48h"
    return found, onset


def intake(cfg: BotConfig, *, kind: str, mime: str | None, size: int | None, lang: str) -> str | None:
    """What to answer *instead of* scanning: ``kind`` is 'photo' (compressed by Telegram),
    'document' or 'other'. ``None`` means: download the file and scan it."""
    if kind == "photo":
        # D209: Telegram's photo (~1280 px, ~3-4 px/mm) is read in the coarse mode of D170 — rate and
        # rhythm, no intervals or ST, said in the reply — as the web page does. The scanner-only mode
        # still needs the original file.
        return None if cfg.mode == "analyze" else t("bot.send_as_document", lang)
    if kind != "document" or mime not in (ANALYZE_MIME if cfg.mode == "analyze" else IMAGE_MIME):
        return t("bot.not_an_image", lang)
    if size is not None and size > cfg.max_mb * 1024 * 1024:
        return t("bot.too_large", lang, max_mb=int(cfg.max_mb))
    return None


def miniapp_button_url(cfg: BotConfig, lang: str, now: float | None = None) -> tuple[str, str, int] | None:
    """SD-137: (the capture page's address with a fresh one-time ticket, the ticket's id, its expiry);
    None without an ``https://`` site address or the bot's API key."""
    from ecgscan_service.miniapp import issue_ticket

    base = miniapp_url(cfg, "capture")
    if base is None or not cfg.api_key:
        return None
    ticket, tid, expiry = issue_ticket(cfg.api_key, cfg.miniapp_ticket_minutes, now)
    return f"{base}?lang={lang}&t={ticket}", tid, expiry


def miniapp_take(api, ticket_id: str, meta: dict | None = None) -> list[bytes] | None | bool:
    """Ask the server for the photos of a ticket: their bytes in order (SD-147: a record shot in parts); None: not
    there yet (or the server did not answer: try again); False: they were already taken. ``meta`` (SD-173), when
    given, gets what took each photo ("via": [...]) and whether the doctor turned any ("turned")."""
    try:
        r = api.http.get(f"/scans/miniapp/inbox/{ticket_id}", headers=api.headers)
    except Exception:
        return None
    if r.status_code == 200:
        headers = getattr(r, "headers", None) or {}
        if meta is not None:
            meta["via"] = [v.strip() for v in (headers.get("X-Miniapp-Via") or "").split(",") if v.strip()]
            meta["turned"] = "1" in (headers.get("X-Miniapp-Turned") or "").split(",")
            codes: list[str] = []                       # SD-175: the frame check's codes over the parts, in order, once each
            for part in (headers.get("X-Miniapp-Hints") or "").split(","):
                codes += [c for c in part.split("+") if c and c != "-" and c not in codes]
            meta["hints"] = codes
        return split_parts(r.content, headers.get("X-Miniapp-Sizes"))
    return False if r.status_code == 404 else None


def split_parts(body: bytes, sizes: str | None) -> list[bytes]:
    """The photos of the server's answer by ``X-Miniapp-Sizes``; one photo when the header is absent or does not add up."""
    try:
        n = [int(x) for x in (sizes or "").split(",") if x.strip()]
    except ValueError:
        n = []
    if not n or sum(n) != len(body) or min(n) <= 0:
        return [body]
    out, at = [], 0
    for k in n:
        out.append(body[at:at + k])
        at += k
    return out


def agent_take(api) -> tuple[str, str, bytes] | None:
    """SD-152: the oldest record the desk agents sent: (agent id, kind, bytes); None when none (or no answer)."""
    try:
        r = api.http.get("/scans/agent/inbox", headers=api.headers)
    except Exception:
        return None
    if r.status_code != 200:
        return None
    h = getattr(r, "headers", None) or {}
    aid, kind = h.get("X-Agent-Id"), h.get("X-Agent-Kind")
    return (aid, kind, r.content) if aid and kind else None


def agent_revoke(api, ids: list[str]) -> bool:
    """SD-206 (3): tell the server these agents are no longer heard, so it refuses them at once; False when it did not answer."""
    if not ids:
        return True
    try:
        r = api.http.post("/scans/agent/revoke", json={"ids": ids[:1000]}, headers=api.headers)
    except Exception:
        return False
    return r.status_code == 200


AGENT_NAMES = {"pdf": "ecg.pdf", "xml": "ecg.xml", "dicom": "ecg.dcm", "jpeg": "ecg.jpg", "png": "ecg.png", "tiff": "ecg.tiff"}


def photo_name(data: bytes) -> str:
    """A file name by what the bytes are (the analysis tells formats apart by the name too)."""
    if data[:3] == b"\xff\xd8\xff":
        return "ecg.jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "ecg.png"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "ecg.tiff"
    if data[4:12] in (b"ftypheic", b"ftypheix", b"ftypmif1", b"ftyphevc"):
        return "ecg.heic"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "ecg.webp"
    return "ecg.jpg"


class ScanApi:
    """The /scans calls the bot makes. ``http`` is an ``httpx.Client`` (or a FastAPI TestClient)."""

    def __init__(self, cfg: BotConfig, http=None):
        import httpx

        self.cfg = cfg
        self.http = http or httpx.Client(base_url=cfg.api_url, timeout=30.0)
        self.headers = {"X-API-Key": cfg.api_key or ""}

    def submit(self, data: bytes, filename: str) -> str:
        r = self.http.post("/scans", files={"file": (filename, data)}, data={"client": "telegram_bot"},
                           headers=self.headers)
        r.raise_for_status()
        return r.json()["scan_id"]

    def wait(self, scan_id: str) -> dict | None:
        """The scan once it is done, or None after ``poll_timeout_s``."""
        end = time.monotonic() + self.cfg.poll_timeout_s
        while time.monotonic() < end:
            r = self.http.get(f"/scans/{scan_id}", headers=self.headers)
            r.raise_for_status()
            body = r.json()
            if body["status"] not in ("queued", "processing"):
                return body
            time.sleep(self.cfg.poll_interval_s)
        return None

    def overlay(self, scan_id: str) -> bytes | None:
        r = self.http.get(f"/scans/{scan_id}/artifacts/trace_overlay_preview", headers=self.headers)
        return r.content if r.status_code == 200 else None


def link(cfg: BotConfig, scan_id: str) -> str:
    return f"{cfg.public_url.rstrip('/')}/scans/{scan_id}" if cfg.public_url else f"scan_id: {scan_id}"


def verdict(cfg: BotConfig, body: dict, lang: str) -> str:
    """The reply: status, calibration, layout, reasons or warnings, the link, the disclaimer."""
    msg = body["messages"][lang]
    lines = [msg["status"]]
    res = body.get("result") or {}
    if res.get("status") in ("ok", "needs_confirmation"):
        cal = res["calibration"]
        if cal.get("paper_speed_mm_s") and cal.get("gain_mm_mv"):
            lines.append(t("result.calibration", lang, speed=f"{cal['paper_speed_mm_s']:g}",
                           gain=f"{cal['gain_mm_mv']:g}"))
        else:
            lines.append(t("result.calibration_unknown", lang))
        if res.get("layout", {}).get("name"):
            lines.append(t("result.layout", lang, layout=res["layout"]["name"]))
        lines.append(t("result.quality", lang, quality=f"{res['quality']['overall']:.2f}"))
        lines.append(t("result.digitized_note", lang))
    if msg["reasons"]:
        lines += ["", t("bot.reasons", lang)] + [f"• {x}" for x in msg["reasons"]]
    if msg["warnings"]:
        lines += ["", t("bot.warnings", lang)] + [f"• {x}" for x in msg["warnings"]]
    if body["status"] != "rejected":
        lines += ["", t("result.link", lang, url=link(cfg, body["scan_id"]))]
    lines += ["", t("bot.disclaimer", lang)]
    return "\n".join(lines)


class AnalyzeRefused(Exception):
    """The analysis said no in words (HTTP 400): the text is the reply."""


class AnalyzeApi:
    """The CardioVision calls the bot makes in ``analyze`` mode (D161): ``/api/analyze`` with
    ``client=telegram`` (the refusals keep their Telegram wording) and the PDF report."""

    def __init__(self, cfg: BotConfig, http=None):
        import httpx

        self.cfg = cfg
        self.http = http or httpx.Client(base_url=cfg.api_url, timeout=180.0)
        self.headers = {"X-API-Key": cfg.api_key or ""}

    def analyze(self, files: list[tuple[str, bytes]], *, patient: Patient = Patient(),
                scale: PaperScale = PaperScale(), symptoms: list[str] | None = None,
                onset: str | None = None, note: str | None = None, capture: dict | None = None,
                recalc: dict | None = None) -> dict:
        """One analysis of one or several files (an album is one record: pages of a device,
        parts of a strip, parts of a page on the capture board — D155)."""
        form = {"mode": "A", "client": "telegram"}
        if scale.paper_speed_mm_s is not None:
            form["paper_speed_mm_s"] = f"{scale.paper_speed_mm_s:g}"
        if scale.gain_mm_mv is not None:
            form["gain_mm_mv"] = f"{scale.gain_mm_mv:g}"
        if scale.gain_chest_mm_mv is not None:
            form["gain_chest_mm_mv"] = f"{scale.gain_chest_mm_mv:g}"
        if scale.pacemaker is not None:            # D406
            form["pacemaker"] = "yes" if scale.pacemaker else "no"
        if patient.age_years is not None:
            form["age_years"] = str(patient.age_years)
        if patient.age_days is not None:
            form["age_days"] = str(patient.age_days)
        if patient.sex:
            form["sex"] = patient.sex
        if symptoms:                               # D208 -> D195: the server keeps the known codes only
            form["symptoms"] = ",".join(symptoms)
        if onset:
            form["symptom_onset"] = onset
        if note:                                   # D209: the doctor's diagnosis / description
            form["clinical_note"] = note
        # SD-173: how the photo was taken and a re-run's change, for the quality log (derived values only); the
        # core's schema (D369) takes the re-run inside ``capture``
        cap = capture_fields({**(capture or {}), "recalc": recalc}) if capture else None
        if cap:
            form["capture"] = json.dumps(cap, separators=(",", ":"))
        r = self.http.post("/api/analyze", files=[("files", (name, data)) for name, data in files],
                           data=form, headers=self.headers)
        if r.status_code == 400:
            raise AnalyzeRefused(r.json().get("detail", r.text))
        r.raise_for_status()
        return r.json()

    def pdf(self, analysis_id: str) -> bytes | None:
        r = self.http.get(f"/api/analysis/{analysis_id}/report.pdf", headers=self.headers)
        return r.content if r.status_code == 200 else None

    def share(self, analysis_id: str) -> str | None:
        """A signed 7-day link to the PDF without the photo (D197), absolute when the site's address
        is known (D208); None when the analysis is gone or the server says no."""
        try:
            r = self.http.post(f"/api/analysis/{analysis_id}/share", headers=self.headers)
        except Exception:
            return None
        if r.status_code != 200:
            return None
        url = r.json().get("url")
        base = os.environ.get(PUBLIC_URL_ENV) or self.cfg.public_url
        return f"{base.rstrip('/')}{url}" if base and url and url.startswith("/") else url

    def feedback(self, analysis_id: str, agree: bool, reviewer: str, comment: str | None = None,
                 source: str | None = None) -> bool:
        """SD-108: the doctor's verdict on a conclusion, into the server's feedback log (TZ §13).
        False: the analysis is no longer kept, or the server said no."""
        body = {"analysis_id": analysis_id, "reviewer": reviewer, "overall_agreement": bool(agree), "findings": []}
        if comment:
            body["comment"] = comment
        if source:
            body["source"] = source
        try:
            r = self.http.post(f"/api/analysis/{analysis_id}/feedback", json=body, headers=self.headers)
        except Exception:
            return False
        return r.status_code == 200

    def wpw(self, analysis_id: str, answer: str) -> str:
        """D430: the doctor's answer on WPW; "" when kept, else why not ("gone": no analysis, "server": no answer from the server)."""
        try:
            r = self.http.post(f"/api/analysis/{analysis_id}/wpw", json={"answer": answer}, headers=self.headers)
            if r.status_code != 200:
                return "gone" if r.status_code == 404 else "server"
            d = r.json()
        except Exception:
            return "server"
        return "" if d.get("status") == "recorded" else str(d.get("reason") or "server")

    def quality(self, days: int = 7) -> dict | None:
        """SD-109: the server's real-use summary for the last ``days`` (counts only, no patient data)."""
        try:
            r = self.http.get("/api/quality/summary", params={"days": int(days)}, headers=self.headers)
        except Exception:
            return None
        return r.json() if r.status_code == 200 else None

    def overlay(self, analysis_id: str) -> bytes | None:
        """The scanner's confirmation overlay of the photo (D163): the traces it read, drawn
        over the page. None for a photo the CardioLens readers read, or a signal file."""
        r = self.http.get(f"/api/analysis/{analysis_id}/overlay.jpg", headers=self.headers)
        return r.content if r.status_code == 200 else None


def scale_line(body: dict, scale: PaperScale, lang: str) -> str | None:
    """What the reply says about the time and amplitude scale: the values the doctor gave,
    or, when the speed was neither read nor given, that 25 mm/s was assumed (D180)."""
    parts = []
    if scale.paper_speed_mm_s is not None:
        parts.append(t("bot.scale_speed", lang, speed=f"{scale.paper_speed_mm_s:g}"))
    if scale.gain_mm_mv is not None:
        parts.append(t("bot.scale_gain", lang, gain=f"{scale.gain_mm_mv:g}"))
    if scale.gain_chest_mm_mv is not None:
        parts.append(t("bot.scale_chest", lang, gain=f"{scale.gain_chest_mm_mv:g}"))
    if parts:
        return t("bot.scale_given", lang, values=", ".join(parts))
    if body.get("speed_note_ru"):
        return t("bot.speed_assumed", lang)
    return None


def scale_buttons(scale: PaperScale, lang: str = "ru") -> list[list[tuple[str, str]]]:
    """Rows of (label, choice) under a reply: re-run with another speed or gain. The value in
    use is marked; "auto" returns the choice to what the photo shows."""
    auto, speed_unit, gain_unit = ("avto", "mm/s", "mm/mV") if lang == "uz" else ("авто", "мм/с", "мм/мВ")

    def row(values, current, unit, key):
        out = [(("✓ " if current is None else "") + auto, f"{key}=")]
        out += [(("✓ " if current == v else "") + f"{v:g} {unit}", f"{key}={v:g}") for v in values]
        return out

    chest = row((5.0, 10.0), scale.gain_chest_mm_mv, gain_unit, "c")
    chest[0] = (("✓ " if scale.gain_chest_mm_mv is None else "") + ("ko‘krak: avto" if lang == "uz" else "грудные: авто"), "c=")
    return [row((25.0, 50.0), scale.paper_speed_mm_s, speed_unit, "s"), row((10.0, 20.0), scale.gain_mm_mv, gain_unit, "g"),
            chest]


def apply_choice(scale: PaperScale, choice: str) -> PaperScale:
    """A button's choice ("s=50", "g=", ...) applied to the scale in use."""
    key, _, value = choice.partition("=")
    if key == "p" and value in ("yes", "no"):        # D406: the pacemaker row
        return replace(scale, pacemaker=value == "yes")
    if key not in ("s", "g", "c"):
        return scale
    try:
        v = float(value) if value else None
    except ValueError:                                # a forged button: nothing changes
        return scale
    if key == "s" and (v is None or v in READ_SPEEDS_MM_S):
        return replace(scale, paper_speed_mm_s=v)
    if key == "g" and (v is None or v in GAINS_MM_MV):
        return replace(scale, gain_mm_mv=v)
    if key == "c" and (v is None or v in CHEST_GAINS_MM_MV):
        return replace(scale, gain_chest_mm_mv=v)
    return scale


_SOURCE_TEXT = {"user": "scale_src_user", "header_ocr": "scale_src_print", "calibration_pulse": "scale_src_pulse",
                "format_registry": "scale_src_print", "known_page": "scale_src_print"}


def found_scale(body: dict | None) -> tuple[float | None, float | None]:
    """D404: the speed and gain the server read the photo at, each None when not found (or given)."""
    sc = (body or {}).get("scale") or {}
    speed = sc.get("paper_speed_mm_s") if sc.get("speed_source") else None
    gain = sc.get("gain_mm_mv") if sc.get("gain_source") else None
    return (float(speed) if speed in READ_SPEEDS_MM_S else None, float(gain) if gain in GAINS_MM_MV else None)


def needs_scale_confirm(body: dict | None) -> bool:
    """D404: a photo's result is shown only once the user gave or confirmed both the paper speed
    and the gain. A server without the ``scale`` field (older) is not asked."""
    sc = (body or {}).get("scale") or {}
    # D406: and whether the patient has a pacemaker (spikes are not read on a photo); a server without
    # the field (older) is asked as before.
    pace_asked = "pacemaker" not in sc or sc.get("pacemaker") is not None
    return bool(sc.get("photo")) and not (sc.get("speed_source") == "user" and sc.get("gain_source") == "user"
                                          and pace_asked)


def scale_question(body: dict, lang: str) -> str:
    """The question before a photo's result: what was found and where, or that it was not."""
    from ecgscan_bot.texts import tr

    sc = body.get("scale") or {}
    speed, gain = found_scale(body)

    def value(v, src, unit):
        if v is None:
            return tr("scale_not_found", lang)
        return f"{v:g} {unit} ({tr(_SOURCE_TEXT.get(src, 'scale_src_print'), lang)})"

    s_unit, g_unit = ("mm/s", "mm/mV") if lang == "uz" else ("мм/с", "мм/мВ")
    rows = [tr("scale_speed_line", lang, value=value(speed, sc.get("speed_source"), s_unit)),
            tr("scale_gain_line", lang, value=value(gain, sc.get("gain_source"), g_unit))]
    if "pacemaker" in sc:          # D406: a server that asks it
        rows.append(tr("scale_pace_line", lang))
    lines = "\n".join(rows)
    tail = tr("scale_tail_ok" if speed is not None and gain is not None else "scale_tail_pick", lang)
    if "pacemaker" in sc:          # D406 (review): "correct?" alone read as if nothing else was asked
        tail = tr("scale_tail_pace", lang)
    return tr("scale_ask", lang, lines=lines, tail=tail)


def confirm_buttons(chosen: PaperScale, found: tuple[float | None, float | None],
                    lang: str = "ru", ask_pace: bool = False) -> list[list[tuple[str, str]]]:
    """Rows of (label, choice) under the question: speed 25 / 50, gain 5 / 10 / 20 (the chosen
    value marked), with ``ask_pace`` the pacemaker no / yes (D406), then "correct" when the choice
    is what was found (and no pacemaker), else "analyse" once all are chosen."""
    from ecgscan_bot.texts import tr

    s_unit, g_unit = ("mm/s", "mm/mV") if lang == "uz" else ("мм/с", "мм/мВ")
    rows = [[(("✓ " if chosen.paper_speed_mm_s == v else "") + f"{v:g} {s_unit}", f"s={v:g}") for v in (25.0, 50.0)],
            [(("✓ " if chosen.gain_mm_mv == v else "") + f"{v:g} {g_unit}", f"g={v:g}") for v in (5.0, 10.0, 20.0)]]
    if ask_pace:
        rows.append([(("✓ " if chosen.pacemaker is v else "") + tr(k, lang), f"p={a}")
                     for v, k, a in ((False, "btn_pace_no", "no"), (True, "btn_pace_yes", "yes"))])
    if scale_ready(chosen, ask_pace):
        rows.append([(tr("btn_scale_ok" if reuse_result(chosen, found) else "btn_scale_go", lang), "go")])
    return rows


def scale_ready(chosen: PaperScale, ask_pace: bool) -> bool:
    """Every row of the question answered."""
    return None not in (chosen.paper_speed_mm_s, chosen.gain_mm_mv) and not (ask_pace and chosen.pacemaker is None)


def reuse_result(chosen: PaperScale, found: tuple[float | None, float | None]) -> bool:
    """The result already read stands: the values found, and no pacemaker (an answered "no" changes
    nothing in the analysis; "yes" is analysed again — D406)."""
    return (chosen.paper_speed_mm_s, chosen.gain_mm_mv) == found and chosen.pacemaker is not True


def conclusion_reply(body: dict, lang: str, *, patient_given: bool = True) -> str:
    """The reply in ``analyze`` mode: the critical alerts first, then the conclusion as the
    web page prints it (it ends with the disclaimer), why a doctor must look, if so, and a
    reminder when the caption named no age or sex (the norms then are an adult's)."""
    lines = []
    alerts = body.get("critical_alerts") or []
    if alerts:
        lines.append(t("bot.alerts", lang))
        lines += [f"⚠ {a['label_' + lang]}" for a in alerts]
        lines.append("")
    lines.append(body["conclusion_uz" if lang == "uz" else "conclusion_ru"])
    if body.get("mode") == "escalate" and body.get("escalation_reason"):
        lines += ["", t("bot.escalate", lang, reason=body["escalation_reason"])]
    if not patient_given:
        lines += ["", t("bot.no_patient", lang)]
    return "\n".join(lines)


def handle_analysis(cfg: BotConfig, api: AnalyzeApi, files: list[tuple[str, bytes]], lang: str,
                    caption: str | None = None, scale: PaperScale | None = None) -> tuple[str, str | None]:
    """Analyse through ``/api/analyze``: (reply text, analysis id). A refusal is said in the
    readers' words; server trouble is answered, never raised. ``scale``: speed and gain
    chosen by a button; otherwise those written in the caption, if any."""
    text, aid, _ = analyse(cfg, api, files, lang, caption, scale)
    return text, aid


def analyse(cfg: BotConfig, api: AnalyzeApi, files: list[tuple[str, bytes]], lang: str,
            caption: str | None = None, scale: PaperScale | None = None,
            symptoms: list[str] | None = None, onset: str | None = None,
            note: str | None = None, capture: dict | None = None,
            recalc: dict | None = None) -> tuple[str, str | None, dict | None]:
    """``handle_analysis`` plus the response body (to answer again in the other language, D208).
    Symptoms: those given by the buttons, else those written in the caption."""
    patient = parse_caption(caption)
    scale = scale if scale is not None else parse_scale(caption)
    if files and all(is_signal_file(*f) for f in files):
        scale = PaperScale(pacemaker=scale.pacemaker)     # D418: a digital record has no paper: no speed or gain goes with it
    refusal = speed_refusal(scale, lang, files)
    if refusal:                                    # D418: nothing is sent, the answer is in the doctor's language
        return refusal, None, None
    if symptoms is None:
        symptoms, onset = parse_symptoms(caption)
    try:
        extra = {"symptoms": symptoms, "onset": onset} if symptoms else {}   # no symptoms: the call as before
        if note:
            extra["note"] = note
        if capture:                                # SD-173
            extra["capture"] = capture
        if recalc:
            extra["recalc"] = recalc
        body = api.analyze(files, patient=patient, scale=scale, **extra)
    except AnalyzeRefused as e:
        return str(e), None, None
    except Exception:  # network, HTTP error: the user gets a plain answer
        return t("bot.server_error", lang), None, None
    return render(body, lang, scale, patient.given), body.get("analysis_id"), body


def render(body: dict, lang: str, scale: PaperScale, patient_given: bool) -> str:
    text = conclusion_reply(body, lang, patient_given=patient_given)
    line = scale_line(body, scale, lang)
    return f"{text}\n\n{line}" if line else text


def symptom_buttons(selected: list[str], onset: str | None, lang: str) -> list[list[tuple[str, str]]]:
    """Rows of (label, choice): four symptom toggles, the onset, and "re-run" (D208)."""
    from ecgscan_bot.texts import ONSET_BTN, SYMPTOM_BTN, tr

    i = 1 if lang == "uz" else 0
    sym = [(("✓ " if c in selected else "") + names[i], f"y={c}") for c, names in SYMPTOM_BTN.items()]
    ons = [(("✓ " if c == onset else "") + names[i], f"o={c}") for c, names in ONSET_BTN.items()]
    return [sym[:2], sym[2:], ons, [(tr("btn_recalc_sym", lang), "go")]]


def toggle_symptom(selected: list[str], onset: str | None, choice: str) -> tuple[list[str], str | None]:
    from ecgscan_bot.texts import ONSET_BTN, SYMPTOM_BTN

    key, _, value = choice.partition("=")
    if key == "y" and value in SYMPTOM_BTN:
        selected = [c for c in selected if c != value] if value in selected else [*selected, value]
    elif key == "o" and value in ONSET_BTN:
        onset = None if onset == value else value
    return selected, onset


def handle_file(cfg: BotConfig, api: ScanApi, data: bytes, filename: str, lang: str) -> tuple[str, str | None]:
    """Submit and wait: (reply text, scan id). Server trouble is answered, never raised."""
    try:
        scan_id = api.submit(data, filename)
        body = api.wait(scan_id)
    except Exception:  # network, HTTP error: the user gets a plain answer
        return t("bot.server_error", lang), None
    if body is None:
        return t("bot.timeout", lang, url=link(cfg, scan_id)), scan_id
    return verdict(cfg, body, lang), scan_id


# --- D209: questions after the file -------------------------------------------------------------------

def patient_answer(text: str | None) -> Patient | None:
    """The doctor's answer to "sex and age": a Patient when it names an age or a sex, else None."""
    p = parse_caption(text)
    return p if (p.age_years is not None or p.age_days is not None or p.sex is not None) else None


def first_question(caption: str | None) -> str:
    """'patient' when the caption does not give both age and sex, else 'note'."""
    return "note" if parse_caption(caption).given else "patient"


MINIAPP_VIA = {"live": "miniapp_live", "camera": "miniapp_camera", "gallery": "miniapp_gallery"}


def miniapp_capture(meta: dict | None, parts: int) -> dict:
    """SD-173: the capture path of a record from the Mini App: one kind for all its parts, else "mixed"."""
    vias = {MINIAPP_VIA.get(v) for v in (meta or {}).get("via") or []}
    vias.discard(None)
    via = vias.pop() if len(vias) == 1 else "miniapp_mixed" if vias else "miniapp"     # "miniapp": the page did not say
    out = {"via": via, "parts": parts, "turned": bool((meta or {}).get("turned"))}
    if (meta or {}).get("hints"):
        out["hints"] = list(meta["hints"])
    return out


def recalc_of(before: PaperScale, after: PaperScale) -> dict | None:
    """SD-173: which scale the doctor's button changed, from what to what (None = auto); None when nothing changed."""
    for key, attr in (("speed", "paper_speed_mm_s"), ("gain", "gain_mm_mv"), ("gain_chest", "gain_chest_mm_mv")):
        a, b = getattr(before, attr), getattr(after, attr)
        if a != b:
            return {"changed": key, "from": a, "to": b}
    return None
