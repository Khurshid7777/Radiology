"""``python -m ecgscan_bot``: the aiogram adapter (aiogram 3, MIT licence; SD-040).

Needs ``pip install aiogram`` and the environment described in
``configs/scanner/bot.yaml``. Each message is handled in a worker thread (the API
calls block); the photo bytes live only in memory for the upload. In ``analyze``
mode (D161) the reply is the CardioVision conclusion, the traces read drawn over the
photo (D163) and the PDF; several files sent together (a Telegram album) are one record;
in ``scan`` mode the scanner's verdict (SD-041).
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import os
import types

from ecgscan.i18n import t
from ecgscan_bot.access import AccessStore
from ecgscan_bot.logic import (
    AGENT_NAMES,
    GROUP_CHAT_TYPES,
    AnalyzeApi,
    BotConfig,
    HourlyLimit,
    PaperScale,
    ScanApi,
    agent_revoke,
    agent_take,
    allowed,
    analyse,
    apply_choice,
    clean_comment,
    command_list,
    confirm_buttons,
    feedback_buttons,
    first_question,
    found_scale,
    group_head,
    handle_file,
    intake,
    is_admin,
    lang_of,
    message_link,
    miniapp_button_url,
    miniapp_capture,
    miniapp_take,
    miniapp_url,
    needs_scale_confirm,
    next_weekly,
    parse_caption,
    parse_feedback,
    parse_scale,
    parse_symptoms,
    parse_wpw,
    patient_answer,
    photo_name,
    recalc_of,
    render,
    report_text,
    reuse_result,
    scale_buttons,
    scale_question,
    scale_ready,
    site_url,
    speed_refusal,
    symptom_buttons,
    toggle_symptom,
    watched_group,
    wpw_buttons,
    wpw_reply,
)
from ecgscan_bot.texts import tr
from ecgscan_service.agent import issue_agent_key, new_agent_id

TOKEN_ENV = "ECGSCAN_BOT_TOKEN"
ALBUM_WAIT_S = 2.0          # Telegram delivers an album's files one by one; wait this long after the last
RECALC_KEEP_S = 15 * 60     # a record's files are kept in memory this long for the speed / gain buttons
AGENT_REVOKE_EVERY = 100   # loop cycles between repeats of the revocation list to the site
AGENT_HOLD_MAX = 5        # SD-206 (1): agent records held per chat while it answers a question
RECALC_MAX = 20             # ... and no more records than this (the oldest go first)
log = logging.getLogger("ecgscan_bot")


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    # httpx prints every request with its address at INFO: while a capture button waits (SD-137) that is a line
    # every poll, with the ticket's number in it. The bot's own lines say what was done.
    logging.getLogger("httpx").setLevel(logging.WARNING)


async def main() -> None:
    from aiogram import Bot

    cfg = BotConfig.load()
    token = os.environ.get(TOKEN_ENV)
    if not token or not cfg.api_key or not cfg.allowed:
        raise SystemExit(f"set {TOKEN_ENV}, ECGSCAN_BOT_API_KEY and ECGSCAN_BOT_ALLOWED")
    bot = Bot(token)
    api = AnalyzeApi(cfg) if cfg.mode == "analyze" else ScanApi(cfg)
    log.info("bot mode %s, api %s, %d allowed users", cfg.mode, cfg.api_url, len(cfg.allowed))
    dp = build(cfg, bot, api, AccessStore())
    await set_commands(bot)
    await dp.start_polling(bot)


START_SCAN = "scan"      # SD-146: t.me/<bot>?start=scan opens the capture button at once


async def set_commands(bot) -> None:
    """SD-146: the command list Telegram shows in private chats, in Russian (default) and Uzbek; never fatal."""
    from aiogram.types import BotCommand, BotCommandScopeAllPrivateChats

    for lang, code in (("ru", None), ("uz", "uz")):
        try:
            await bot.set_my_commands([BotCommand(command=c, description=d) for c, d in command_list(lang)],
                                      scope=BotCommandScopeAllPrivateChats(), language_code=code)
        except Exception:
            log.warning("the command list (%s) was not set", lang)


def build(cfg: BotConfig, bot, api, store: AccessStore):
    """The dispatcher with every handler; the bot, the API client and the access store are given
    (the tests pass a bot that talks to no one)."""
    from aiogram import Dispatcher, F
    from aiogram.enums import ChatAction
    from aiogram.filters import Command, CommandObject, CommandStart
    from aiogram.types import (
        BufferedInputFile,
        CallbackQuery,
        ChatMemberUpdated,
        InlineKeyboardButton,
        InlineKeyboardMarkup,
        MenuButtonWebApp,
        Message,
        WebAppInfo,
    )

    dp = Dispatcher()
    pending: dict[int, dict] = {}   # D209: chat -> the files waiting for the answers to the questions
    albums: dict[str, dict] = {}     # media_group_id -> {"files", "captions", "message", "lang", "task"}
    group_limit = HourlyLimit(cfg.group_max_per_hour)
    # The last records' files, in memory only, for re-running with another speed / gain.
    recent: dict[str, dict] = {}     # token -> {"files", "caption", "scale", "lang", "chat", "at"}
    wrong: dict[int, dict] = {}      # SD-108: chat -> {"aid", "at"}: "wrong" was pressed, the next text says why
    answered: set[str] = set()       # D404: tokens of scale questions already answered (a second tap stays quiet)
    waiting: dict[int, list[asyncio.Task]] = {}   # SD-137: chat -> the tasks waiting for a photo from the capture page

    def keep(rec: dict) -> str:
        now = asyncio.get_running_loop().time()
        for k in [k for k, v in recent.items() if now - v["at"] > RECALC_KEEP_S]:
            del recent[k]
        # D404 (review): a held result (the scale question) is its only way out — the re-run records go first.
        while len(recent) >= RECALC_MAX:
            others = [k for k, v in recent.items() if v.get("kind") != "confirm"]
            if not others:
                break
            del recent[min(others, key=lambda k: recent[k]["at"])]
        token = os.urandom(6).hex()
        recent[token] = {**rec, "at": now}
        return token

    def actions(token: str, rec: dict, lang: str) -> InlineKeyboardMarkup:
        """Under a reply: the doctor's verdict (SD-108), speed / gain (D180), then symptoms, a link for
        a colleague, the language (D208)."""
        rows = []
        if rec.get("aid") and cfg.mode == "analyze":
            rows.append([InlineKeyboardButton(text=label, callback_data=data)
                         for label, data in feedback_buttons(rec["aid"], lang, bool(rec.get("group")))])
            wpw = wpw_buttons(rec["aid"], rec.get("body"), lang)             # D430
            if wpw:
                rows.append([InlineKeyboardButton(text=label, callback_data=data) for label, data in wpw])
        rows += [[InlineKeyboardButton(text=label, callback_data=f"re:{token}:{choice}") for label, choice in row]
                 for row in scale_buttons(rec["scale"], lang)]
        rows.append([InlineKeyboardButton(text=tr("btn_symptoms", lang), callback_data=f"sy:{token}"),
                     InlineKeyboardButton(text=tr("btn_share", lang), callback_data=f"sh:{token}")])
        rows.append([InlineKeyboardButton(text=tr("btn_lang", lang), callback_data=f"lg:{token}")])
        return InlineKeyboardMarkup(inline_keyboard=rows)

    def confirm_keyboard(token: str, rec: dict) -> InlineKeyboardMarkup:
        return InlineKeyboardMarkup(inline_keyboard=[
            [InlineKeyboardButton(text=label, callback_data=f"cf:{token}:{choice}") for label, choice in row]
            for row in confirm_buttons(rec["chosen"], rec["found"], rec["lang"], rec.get("ask_pace", False))])

    def symptom_keyboard(token: str, rec: dict, lang: str) -> InlineKeyboardMarkup:
        return InlineKeyboardMarkup(inline_keyboard=[
            [InlineKeyboardButton(text=label, callback_data=f"yt:{token}:{choice}") for label, choice in row]
            for row in symptom_buttons(rec["symptoms"], rec["onset"], lang)])

    def user_lang(user) -> str:
        return store.lang(user.id) or lang_of(user.language_code)

    def guard(message: Message) -> str | None:
        user = message.from_user
        ok = user is not None and allowed(cfg, user.id, message.chat.type, store)
        return user_lang(user) if ok else None

    def not_allowed(message: Message) -> str:
        user = message.from_user
        lang = lang_of(user.language_code) if user else "ru"
        if message.chat.type != "private":
            return tr("group", lang)
        return tr("need_code", lang, user_id=user.id if user else "?")

    async def keep_busy(chat_id: int) -> None:
        """"Sending a document…" in the chat while the analysis runs (Telegram shows it ~5 s)."""
        with contextlib.suppress(Exception):
            while True:
                await bot.send_chat_action(chat_id, ChatAction.UPLOAD_DOCUMENT)
                await asyncio.sleep(4)

    async def send_result(chat_id: int, text: str, aid: str | None, body: dict | None,
                          files: list[tuple[str, bytes]], caption: str | None, lang: str, scale: PaperScale,
                          symptoms: list[str] | None, onset: str | None, note: str | None,
                          head: str | None = None, overlay: bytes | None = None, pdf: bytes | None = None,
                          confirmed: bool = False, capture: dict | None = None) -> None:
        """The reply to one chat: the conclusion, what was read drawn over the page (D163 — the doctor
        checks that the coloured lines lie on the curves before trusting it), the PDF, the buttons.
        ``head`` names the group a photo came from (SD-107). D404: a photo's result waits until the
        user gave or confirmed the paper speed and gain."""
        if aid and not confirmed and needs_scale_confirm(body):
            found = found_scale(body)
            rec = {"kind": "confirm", "files": files, "caption": caption, "lang": lang, "chat": chat_id,
                   "aid": aid, "body": body, "text": text, "symptoms": symptoms, "onset": onset, "note": note,
                   "head": head, "overlay": overlay, "pdf": pdf, "found": found, "scale": scale,
                   "chosen": PaperScale(found[0], found[1], scale.gain_chest_mm_mv, scale.pacemaker),
                   "ask_pace": "pacemaker" in (body.get("scale") or {}),     # D406: a server that asks it
                   "capture": capture}                                         # SD-173: kept for the re-read
            token = keep(rec)
            await bot.send_message(chat_id, (f"{head}\n\n" if head else "") + scale_question(body, lang),
                                   reply_markup=confirm_keyboard(token, rec))
            return
        await bot.send_message(chat_id, f"{head}\n\n{text}" if head else text)
        if not aid:
            return
        if overlay is None:
            overlay = await asyncio.to_thread(api.overlay, aid)
        if overlay:
            await bot.send_photo(chat_id, BufferedInputFile(overlay, "overlay.jpg"),
                                 caption=t("app.overlay_hint", lang))
        if pdf is None:
            pdf = await asyncio.to_thread(api.pdf, aid)
        if pdf:
            await bot.send_document(chat_id, BufferedInputFile(pdf, f"cardiovision_{aid}.pdf"))
        sym, ons = (symptoms, onset) if symptoms is not None else parse_symptoms(caption)
        rec = {"files": files, "caption": caption, "scale": scale, "lang": lang, "chat": chat_id,
               "aid": aid, "body": body, "symptoms": list(sym), "onset": ons, "note": note,
               "patient_given": parse_caption(caption).given, "group": head is not None, "capture": capture}
        token = keep(rec)
        await bot.send_message(chat_id, t("bot.recalc", lang) + "\n" + tr("actions", lang),
                               reply_markup=actions(token, rec, lang))

    async def answer_analysis(message: Message, files: list[tuple[str, bytes]], caption: str | None,
                              lang: str, scale: PaperScale | None = None, symptoms: list[str] | None = None,
                              onset: str | None = None, note: str | None = None, head: str | None = None,
                              capture: dict | None = None, recalc: dict | None = None) -> None:
        busy = asyncio.create_task(keep_busy(message.chat.id))
        scale = scale if scale is not None else parse_scale(caption)
        try:
            text, aid, body = await asyncio.to_thread(analyse, cfg, api, files, lang, caption, scale,
                                                      symptoms, onset, note, capture=capture, recalc=recalc)
            log.info("analysis %s answered (%d file(s))", aid, len(files))
            await send_result(message.chat.id, text, aid, body, files, caption, lang, scale, symptoms, onset, note,
                              head=head, capture=capture)
            # SD-176: a refusal to read the photo: the capture page with live hints is one tap away (not when the
            # server was down: there is nothing to retake)
            # nor when the paper speed is the reason: a new photo of the same print is refused again (D418)
            if (aid is None and body is None and text not in (t("bot.server_error", lang), speed_refusal(scale, lang, files))
                    and cfg.mode == "analyze"):
                await offer_capture(message, lang, t("bot.retake", lang), own_message=False, button="bot.retake_btn")
        finally:
            busy.cancel()

    # --- SD-107: ECG photos posted in a group -> the result to administrators in private ---
    async def to_admins(send) -> None:
        """``send(user_id, lang)`` for every recipient; one who never started the bot is skipped."""
        for uid in sorted(cfg.group_recipients):
            try:
                await send(uid, store.lang(uid) or "ru")
            except Exception:
                log.warning("group result not delivered to one recipient (did they start the bot?)")

    async def group_analyse(chat, message_id: int | None, files: list[tuple[str, bytes]],
                            caption: str | None) -> None:
        if not group_limit.allow(chat.id, asyncio.get_running_loop().time()):
            log.warning("group %s: over %d analyses an hour, a photo skipped", chat.id, cfg.group_max_per_hour)
            return
        scale = parse_scale(caption)
        text, aid, body = await asyncio.to_thread(analyse, cfg, api, files, "ru", caption, scale)
        log.info("group %s: analysis %s (%d file(s))", chat.id, aid, len(files))
        if aid is None and not cfg.group_notify_refusals:
            return
        overlay = await asyncio.to_thread(api.overlay, aid) if aid else None
        pdf = await asyncio.to_thread(api.pdf, aid) if aid else None
        url = message_link(chat.id, message_id, getattr(chat, "username", None))
        given = parse_caption(caption).given

        async def send(uid: int, lang: str) -> None:
            mine = render(body, lang, scale, given) if body else (speed_refusal(scale, lang, files) or text)     # D418
            await send_result(uid, mine, aid, body, files, caption, lang, scale, None, None, None,
                              head=group_head(chat.title, url, lang), overlay=overlay, pdf=pdf)

        await to_admins(send)

    async def flush_group_album(key: str) -> None:
        await asyncio.sleep(ALBUM_WAIT_S)
        album = albums.pop(key, None)
        if album:
            caption = " ".join(c for c in album["captions"] if c) or None
            await group_analyse(album["message"].chat, album["message"].message_id, album["files"], caption)

    def group_card(chat_id: int, title: str | None, lang: str) -> InlineKeyboardMarkup:
        return InlineKeyboardMarkup(inline_keyboard=[[
            InlineKeyboardButton(text=tr("btn_group_on", lang), callback_data=f"gr:{chat_id}:on"),
            InlineKeyboardButton(text=tr("btn_group_off", lang), callback_data=f"gr:{chat_id}:off")]])

    async def offer_group(chat) -> None:
        """Tell the administrators, in private, that the bot is in a group, with the switch."""
        store.set_group(chat.id, chat.title, store.group_on(chat.id))

        async def send(uid: int, lang: str) -> None:
            await bot.send_message(uid, tr("group_added", lang, title=(chat.title or "—")[:80]),
                                   reply_markup=group_card(chat.id, chat.title, lang))

        await to_admins(send)

    async def flush_album(group_id: str) -> None:
        await asyncio.sleep(ALBUM_WAIT_S)
        album = albums.pop(group_id, None)
        if album:
            caption = " ".join(c for c in album["captions"] if c) or None
            await begin(album["message"], album["files"], caption, album["lang"],
                        capture={"via": album.get("via") or "telegram_file", "parts": len(album["files"])})

    async def begin(message: Message, files: list[tuple[str, bytes]], caption: str | None, lang: str,
                    capture: dict | None = None, agent: tuple | None = None) -> None:
        """D209: before the analysis, ask what the caption did not say — sex and age, then the
        doctor's diagnosis or description (both optional: "skip" / "no"). ``capture`` (SD-173): how it was taken.
        ``agent`` (D412): the desk agent's record (id, kind, bytes) this question is about."""
        refusal = speed_refusal(parse_scale(caption), lang, files)
        if refusal:                      # D418: said at once, before the questions; an open question stays as it is
            await message.answer(refusal)
            return
        now = asyncio.get_running_loop().time()
        stage = first_question(caption)
        chat = message.chat.id
        before = live_pending(chat)
        # D412: the doctor's own photo over an agent record's question: the record waits, first in line. The new
        # question is set BEFORE any await, so a second photo at the same moment never puts the record back twice.
        back = before.get("agent") if before is not None and agent is None else None
        pending[chat] = {"files": files, "caption": caption, "lang": lang, "stage": stage,
                         "at": now, "message": message, "capture": capture, "agent": agent}
        if back and store.agent_chat(back[0]) == chat:       # an agent switched off meanwhile: nothing to come back to
            held.setdefault(chat, []).insert(0, back)
            await message.answer(tr("agent_later", lang))
        await ask(message, stage, lang)

    async def ask(message: Message, stage: str, lang: str, again: bool = False) -> None:
        if stage == "patient":
            kb = InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text=tr("btn_skip", lang),
                                                                             callback_data="q:skip")]])
            await message.answer(tr("ask_patient_again" if again else "ask_patient", lang), reply_markup=kb)
        else:
            kb = InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text=tr("btn_no", lang),
                                                                             callback_data="q:no")]])
            await message.answer(tr("ask_note", lang), reply_markup=kb)

    async def run_pending(chat_id: int, note: str | None) -> None:
        p = pending.pop(chat_id, None)
        if p is None:
            return
        await p["message"].answer(tr("analysing", p["lang"]))
        await answer_analysis(p["message"], p["files"], p["caption"], p["lang"], note=note, capture=p.get("capture"))

    def live_pending(chat_id: int) -> dict | None:
        p = pending.get(chat_id)
        if p and asyncio.get_running_loop().time() - p["at"] > RECALC_KEEP_S:
            pending.pop(chat_id, None)
            return None
        return p

    async def join(message: Message, code: str | None) -> None:
        user = message.from_user
        lang = lang_of(user.language_code) if user else "ru"
        if message.chat.type != "private" or user is None:
            await message.answer(tr("group", lang))
            return
        if code and store.join(user.id, code):
            log.info("user joined with an invite code")
            await message.answer(tr("code_ok", lang) + "\n\n" + t("bot.welcome", lang))
            await menu_button(message, lang)      # SD-142: also for one who came in by /start <code> or /code
        else:
            await message.answer(tr("code_bad", lang))

    in_group = F.chat.type.in_(set(GROUP_CHAT_TYPES))

    @dp.my_chat_member()
    async def membership(event: ChatMemberUpdated) -> None:
        if event.chat.type not in GROUP_CHAT_TYPES:
            return
        status = event.new_chat_member.status
        if status in ("member", "administrator") and event.old_chat_member.status in ("left", "kicked"):
            log.info("added to group %s", event.chat.id)
            await offer_group(event.chat)
        elif status in ("left", "kicked"):
            log.info("removed from group %s", event.chat.id)
            store.set_group(event.chat.id, event.chat.title, False)

    @dp.message(in_group, Command("watch"))
    async def watch(message: Message) -> None:
        # An administrator asks in the group; the answer (the switch) goes to private chats only.
        if message.from_user and is_admin(cfg, message.from_user.id):
            await offer_group(message.chat)

    @dp.message(in_group, F.photo | F.document)
    async def group_upload(message: Message) -> None:
        chat = message.chat
        if cfg.mode != "analyze" or not watched_group(cfg, chat.id, chat.type, store):
            return
        try:
            doc = message.document
            if intake(cfg, kind="photo" if message.photo else "document", mime=doc.mime_type if doc else None,
                      size=doc.file_size if doc else None, lang="ru"):
                return                      # not an image, too large: nothing is said in a group
            buf = io.BytesIO()
            if message.photo:
                await bot.download(message.photo[-1], destination=buf)
                name = "photo.jpg"
            else:
                await bot.download(doc, destination=buf)
                name = doc.file_name or "ecg"
            if message.media_group_id:
                key = f"g:{chat.id}:{message.media_group_id}"
                album = albums.setdefault(key, {"files": [], "captions": [], "message": message, "task": None})
                album["files"].append((name, buf.getvalue()))
                album["captions"].append(message.caption)
                if album["task"]:
                    album["task"].cancel()
                album["task"] = asyncio.create_task(flush_group_album(key))
                return
            await group_analyse(chat, message.message_id, [(name, buf.getvalue())], message.caption)
        except Exception:
            log.exception("group upload failed")

    @dp.message(in_group)
    async def group_silence(message: Message) -> None:
        """Everything else in a group: the bot never writes there (D136, SD-107)."""

    @dp.callback_query(F.data.startswith("gr:"))
    async def group_switch(query: CallbackQuery) -> None:
        await query.answer()
        user, msg = query.from_user, query.message
        if msg is None or msg.chat.type != "private" or not is_admin(cfg, user.id):
            return
        _, chat_id, choice = (query.data or "").split(":", 2)
        known = {g["chat_id"]: g for g in store.groups()}
        if not chat_id.lstrip("-").isdigit() or int(chat_id) not in known:
            return
        on = choice == "on"
        store.set_group(int(chat_id), None, on, by=user.id)
        log.info("group %s reading %s", chat_id, "on" if on else "off")
        await msg.answer(tr("group_on" if on else "group_off", user_lang(user),
                            title=known[int(chat_id)].get("title") or chat_id))

    @dp.message(Command("groups"))
    async def groups(message: Message) -> None:
        user = message.from_user
        lang = user_lang(user) if user else "ru"
        if not (user and is_admin(cfg, user.id) and message.chat.type == "private"):
            await message.answer(tr("admin_only", lang))
            return
        rows = store.groups()
        if not rows:
            await message.answer(tr("groups_none", lang))
            return
        kb = [[InlineKeyboardButton(text=f"{'✓' if g.get('on') else '✗'} {g.get('title') or g['chat_id']}",
                                    callback_data=f"gr:{g['chat_id']}:{'off' if g.get('on') else 'on'}")]
              for g in rows]
        await message.answer(tr("groups_list", lang), reply_markup=InlineKeyboardMarkup(inline_keyboard=kb))

    @dp.message(Command("admins"))
    async def admins(message: Message) -> None:
        user = message.from_user
        lang = user_lang(user) if user else "ru"
        if not (user and is_admin(cfg, user.id) and message.chat.type == "private"):
            await message.answer(tr("admin_only", lang))
            return
        await message.answer(tr("admins", lang, ids=", ".join(str(i) for i in sorted(cfg.allowed)),
                                group_ids=", ".join(str(i) for i in sorted(cfg.group_recipients))))

    async def send_report(chat_id: int, lang: str, days: int) -> None:
        summary = await asyncio.to_thread(api.quality, days) if cfg.mode == "analyze" else None
        await bot.send_message(chat_id, report_text(summary, days, lang) if summary is not None
                               else tr("rep_fail", lang))

    @dp.message(Command("report"))
    async def report(message: Message, command: CommandObject) -> None:
        user = message.from_user
        lang = user_lang(user) if user else "ru"
        if not (user and is_admin(cfg, user.id) and message.chat.type == "private"):
            await message.answer(tr("admin_only", lang))
            return
        arg = (command.args or "").strip()
        days = min(365, max(1, int(arg))) if arg.isdigit() else cfg.report_days
        await send_report(message.chat.id, lang, days)

    async def weekly_reports() -> None:
        """SD-109: once a week the summary goes to the administrators by itself."""
        import datetime as dt
        from zoneinfo import ZoneInfo

        try:
            tz = ZoneInfo(cfg.report_tz)
        except Exception:        # an image without the time-zone database: Tashkent is UTC+5 all year
            tz = dt.timezone(dt.timedelta(hours=5))
        while True:
            now = dt.datetime.now(tz)
            await asyncio.sleep((next_weekly(now, cfg.report_weekday, cfg.report_hour) - now).total_seconds())
            log.info("weekly report")
            for uid in sorted(cfg.allowed):
                with contextlib.suppress(Exception):
                    await send_report(uid, store.lang(uid) or "ru", cfg.report_days)

    class _Chat:
        """What begin() needs of a message, for a record that came with no message (SD-152: the desk agent)."""

        def __init__(self, chat_id: int):
            self.chat = types.SimpleNamespace(id=chat_id, type="private")

        async def answer(self, text: str, **kw):
            return await bot.send_message(self.chat.id, text, **kw)

    held: dict[int, list[tuple[str, str, bytes]]] = {}      # SD-206 (1): agent records waiting for a chat's open question

    async def agent_start(aid: str, kind: str, data: bytes) -> bool:
        """Begin one agent record in its doctor's chat; False when the chat is busy with a question (the record is held)."""
        chat = store.agent_chat(aid)
        if chat is None or not allowed(cfg, chat, "private", store):
            log.warning("agent: a record from an agent no chat takes now, dropped")
            return True
        if live_pending(chat) is not None:
            queue = held.setdefault(chat, [])
            if len(queue) < AGENT_HOLD_MAX:
                queue.append((aid, kind, data))
            else:
                log.warning("agent: too many records held for a busy chat, one dropped")
                await _Chat(chat).answer(tr("agent_dropped", store.lang(chat) or "ru", n=AGENT_HOLD_MAX))  # D412
            return False
        lang = store.lang(chat) or "ru"
        log.info("agent: a %s record of %d bytes", kind, len(data))
        shim = _Chat(chat)
        await shim.answer(tr("agent_got", lang))
        if live_pending(chat) is not None:
            # D412 (review): the doctor's photo came while "agent_got" was being sent: never over it - wait first in line
            held.setdefault(chat, []).insert(0, (aid, kind, data))
            return False
        if cfg.mode == "analyze":
            await begin(shim, [(AGENT_NAMES.get(kind, "ecg.bin"), data)], None, lang, agent=(aid, kind, data))
        return True

    async def agent_pull() -> bool:
        """SD-152: take one record the desk agents sent and answer it in its doctor's chat; False when none.
        SD-206 (1): a record never replaces the photo the bot is asking sex / age of: it waits for that answer."""
        for chat in list(held):
            if live_pending(chat) is None:
                queue = held.pop(chat)
                aid, kind, data = queue.pop(0)
                if queue:
                    held[chat] = queue
                await agent_start(aid, kind, data)
                return True
        got = await asyncio.to_thread(agent_take, api)
        if got is None:
            return False
        await agent_start(*got)
        return True

    dp["agent_pull"] = agent_pull
    dp["agent_held"], dp["pending"], dp["begin"] = held, pending, begin     # D412: begin for tests

    async def agent_loop() -> None:
        cycle = 0
        while True:
            cycle += 1
            try:
                if cycle % AGENT_REVOKE_EVERY == 0:      # the site forgets revocations when it restarts alone
                    await asyncio.to_thread(agent_revoke, api, store.revoked_agent_ids())
                while await agent_pull():
                    pass
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("agent: a record was not handled")
            await asyncio.sleep(cfg.agent_poll_s)

    @dp.message(Command("agent"))
    async def agent_cmd(message: Message, command: CommandObject) -> None:
        """SD-152: a key for the desk agent (one per call), or ``/agent off`` to stop hearing this chat's agents."""
        lang = guard(message)             # None outside a private chat too (in a group the bot is silent, SD-107)
        if lang is None:
            await message.answer(not_allowed(message))
            return
        if (command.args or "").strip().lower() == "off":
            n = store.revoke_agents(message.chat.id)
            for chat in [c for c, q in held.items() if c == message.chat.id and q]:
                held.pop(chat, None)
            await asyncio.to_thread(agent_revoke, api, store.revoked_agent_ids(message.chat.id))      # SD-206 (3)
            await message.answer(tr("agent_off", lang, n=n) if n else tr("agent_none", lang))
            return
        if not cfg.api_key:
            await message.answer(tr("agent_unset", lang))
            return
        aid = new_agent_id()
        key, _ = issue_agent_key(cfg.api_key, aid, cfg.agent_key_days)
        store.add_agent(message.chat.id, aid)
        await message.answer(tr("agent_key", lang, days=f"{cfg.agent_key_days:g}", agent_key=key), parse_mode="HTML")

    @dp.startup()
    async def on_startup() -> None:
        if cfg.report_weekly and cfg.mode == "analyze":
            dp["weekly_reports"] = asyncio.create_task(weekly_reports())
        if cfg.api_key:
            await asyncio.to_thread(agent_revoke, api, store.revoked_agent_ids())      # SD-206 (3): after a restart too
            dp["agent_loop"] = asyncio.create_task(agent_loop())

    async def menu_button(message: Message, lang: str) -> None:
        """SD-142: the chat's menu button opens the site as a Mini App (a private chat of one let in)."""
        url = site_url(cfg)
        if url is None:
            return
        try:
            await bot.set_chat_menu_button(chat_id=message.chat.id, menu_button=MenuButtonWebApp(
                text=tr("app_btn", lang), web_app=WebAppInfo(url=url)))
        except Exception:
            log.warning("the chat's menu button was not set")

    @dp.message(CommandStart())
    async def start(message: Message, command: CommandObject) -> None:
        if (command.args or "").strip().lower() == START_SCAN:  # SD-146: t.me/<bot>?start=scan
            lang = guard(message)
            if lang is None:
                await message.answer(not_allowed(message))
            elif not await offer_capture(message, lang, t("bot.scan", lang, minutes=f"{cfg.miniapp_ticket_minutes:g}")):
                await message.answer(t("bot.scan_off", lang))
            return
        if command.args and not guard(message):          # t.me/<bot>?start=<code> (D208)
            await join(message, command.args)
            return
        lang = guard(message)
        await message.answer(t("bot.welcome", lang) if lang else not_allowed(message))
        if lang:
            await menu_button(message, lang)

    @dp.message(Command("app"))
    async def app(message: Message) -> None:
        """SD-142: the whole site as a Mini App; the clinic key is asked for by the site, as in a browser."""
        lang = guard(message)             # None outside a private chat too (in a group the bot is silent, SD-107)
        if lang is None:
            await message.answer(not_allowed(message))
            return
        url = site_url(cfg)
        if url is None:
            await message.answer(tr("app_off", lang))
            return
        await message.answer(tr("app", lang), reply_markup=InlineKeyboardMarkup(inline_keyboard=[[
            InlineKeyboardButton(text=tr("app_btn", lang), web_app=WebAppInfo(url=url))]]))
        await menu_button(message, lang)

    @dp.message(Command("probe"))
    async def probe(message: Message) -> None:
        """SD-136: the phone probe page as a Mini App."""
        lang = guard(message)             # None outside a private chat too (in a group the bot is silent, SD-107)
        if lang is None:
            await message.answer(not_allowed(message))
            return
        url = miniapp_url(cfg, "probe")
        if url is None:
            await message.answer(tr("probe_off", lang))
            return
        await message.answer(tr("probe", lang), reply_markup=InlineKeyboardMarkup(inline_keyboard=[[
            InlineKeyboardButton(text=tr("probe_btn", lang), web_app=WebAppInfo(url=url))]]))

    async def wait_miniapp(message: Message, button_id: int, ticket_id: str, expiry: int, lang: str,
                           own_message: bool = True) -> None:
        """SD-137: ask the server for the photo taken on the capture page until the ticket runs out,
        then go on as with a file sent to the chat. The button's message says when the button is dead
        (``own_message``: the message is the button's alone; otherwise, SD-144, only the button goes)."""
        import time

        async def retire(text: str | None) -> None:
            with contextlib.suppress(Exception):
                if text is None:
                    await bot.edit_message_reply_markup(chat_id=message.chat.id, message_id=button_id)
                else:
                    await bot.edit_message_text(text, chat_id=message.chat.id, message_id=button_id)

        try:
            while time.time() < expiry + cfg.miniapp_poll_s:
                meta: dict = {}
                got = await asyncio.to_thread(miniapp_take, api, ticket_id, meta)
                if got is False:
                    break
                if got:
                    log.info("capture page: %d photo(s), %d bytes", len(got), sum(len(b) for b in got))
                    files = [(photo_name(b) if len(got) == 1 else photo_name(b).replace("ecg.", f"ecg_{i + 1:02d}."), b)
                             for i, b in enumerate(got)]
                    await retire(None)
                    await message.answer(t("bot.scan_got", lang) if len(got) == 1
                                         else t("bot.scan_got_many", lang, n=len(got)))
                    if cfg.mode == "analyze":
                        await begin(message, files, None, lang, capture=miniapp_capture(meta, len(files)))
                    else:
                        name, data = files[0]
                        text, scan_id = await asyncio.to_thread(handle_file, cfg, api, data, name, lang)
                        log.info("scan %s answered", scan_id)
                        await message.answer(text)
                    return
                await asyncio.sleep(cfg.miniapp_poll_s)
            await retire(t("bot.scan_expired", lang) if own_message else None)
        except asyncio.CancelledError:
            await retire(t("bot.scan_expired", lang) if own_message else None)
            raise
        except Exception:
            log.exception("capture page: the photo was not handled")
            with contextlib.suppress(Exception):
                await message.answer(t("bot.server_error", lang))
        finally:
            tasks = waiting.get(message.chat.id, [])
            if asyncio.current_task() in tasks:
                tasks.remove(asyncio.current_task())
            if not tasks:
                waiting.pop(message.chat.id, None)

    async def offer_capture(message: Message, lang: str, text: str, own_message: bool = True,
                            button: str | None = None) -> bool:
        """SD-137/144: ``text`` with the capture page's button (a fresh ticket) and the wait for its photo; False when
        the page is not set up (no https address or no API key) and nothing was sent."""
        made = miniapp_button_url(cfg, lang)
        if made is None:
            return False
        url, ticket_id, expiry = made
        tasks = waiting.setdefault(message.chat.id, [])
        if not own_message and len(tasks) >= cfg.miniapp_max_buttons:
            return False                  # a compressed photo never ends a live wait (/scan); the warning goes plain
        while len(tasks) >= cfg.miniapp_max_buttons:      # earlier buttons keep working; only the oldest gives way
            tasks.pop(0).cancel()
        sent = await message.answer(text, reply_markup=InlineKeyboardMarkup(inline_keyboard=[[
            InlineKeyboardButton(text=t(button or ("bot.scan_btn" if own_message else "bot.recapture_btn"), lang),
                                 web_app=WebAppInfo(url=url))]]))
        tasks.append(asyncio.create_task(wait_miniapp(message, sent.message_id, ticket_id, expiry, lang, own_message)))
        return True

    @dp.message(Command("scan"))
    async def scan(message: Message) -> None:
        """SD-137: the capture page as a Mini App: the photo goes to the server as the original."""
        lang = guard(message)             # None outside a private chat too (in a group the bot is silent, SD-107)
        if lang is None:
            await message.answer(not_allowed(message))
            return
        if not await offer_capture(message, lang, t("bot.scan", lang, minutes=f"{cfg.miniapp_ticket_minutes:g}")):
            await message.answer(t("bot.scan_off", lang))

    @dp.message(Command("code"))
    async def code(message: Message, command: CommandObject) -> None:
        await join(message, command.args)

    @dp.message(Command("invite"))
    async def invite(message: Message, command: CommandObject) -> None:
        user = message.from_user
        lang = lang_of(user.language_code) if user else "ru"
        if not (user and is_admin(cfg, user.id) and message.chat.type == "private"):
            await message.answer(tr("admin_only", lang))
            return
        label = (command.args or "").strip() or "—"
        new_code = store.new_code(label, user.id)
        me = await bot.get_me()
        await message.answer(tr("invite", lang, code=new_code, label=label,
                                link=f"https://t.me/{me.username}?start={new_code}"))

    @dp.message(Command("codes"))
    async def codes(message: Message) -> None:
        user = message.from_user
        lang = lang_of(user.language_code) if user else "ru"
        if not (user and is_admin(cfg, user.id) and message.chat.type == "private"):
            await message.answer(tr("admin_only", lang))
            return
        rows = store.codes()
        if not rows:
            await message.answer(tr("codes_none", lang))
            return
        await message.answer("\n".join(
            f"{'✗' if c['revoked'] else '✓'} {c['code']} — {c['label']} — {c['users']}" for c in rows))

    @dp.message(Command("revoke"))
    async def revoke(message: Message, command: CommandObject) -> None:
        user = message.from_user
        lang = lang_of(user.language_code) if user else "ru"
        if not (user and is_admin(cfg, user.id) and message.chat.type == "private"):
            await message.answer(tr("admin_only", lang))
            return
        c = (command.args or "").strip().upper()
        await message.answer(tr("revoked", lang, code=c) if store.revoke(c) else tr("revoke_unknown", lang))

    @dp.message(F.photo | F.document)
    async def upload(message: Message) -> None:
        lang = guard(message)
        if lang is None:
            await message.answer(not_allowed(message))
            return
        try:
            doc = message.document
            refusal = intake(cfg, kind="photo" if message.photo else "document",
                             mime=doc.mime_type if doc else None, size=doc.file_size if doc else None,
                             lang=lang)
            if refusal:
                await message.answer(refusal)
                return
            # D418: a speed no photo is read at: said at once (an album waits for all its captions, then begin() says it)
            bad_speed = speed_refusal(parse_scale(message.caption), lang) if cfg.mode == "analyze" else None
            if bad_speed and not message.media_group_id:
                await message.answer(bad_speed)
                return
            buf = io.BytesIO()
            if message.photo:     # D209: the largest size Telegram kept, read in the coarse mode (D170)
                await bot.download(message.photo[-1], destination=buf)
                name = "photo.jpg"
                # D228: say at once that this is a compressed copy and how to send the original
                # (once per album: only with its first photo).
                # SD-144: with the capture page's button, the original is one tap away.
                first = not message.media_group_id or message.media_group_id not in albums
                if cfg.mode == "analyze" and first and not bad_speed and not await offer_capture(
                        message, lang, tr("compressed", lang) + "\n\n" + t("bot.recapture", lang), own_message=False):
                    await message.answer(tr("compressed", lang))
            else:
                await bot.download(doc, destination=buf)
                name = doc.file_name or "ecg"
            if cfg.mode != "analyze":
                await message.answer(t("bot.received", lang))
                text, scan_id = await asyncio.to_thread(handle_file, cfg, api, buf.getvalue(), name, lang)
                log.info("scan %s answered", scan_id)
                await message.answer(text)
                if cfg.send_overlay and scan_id:
                    png = await asyncio.to_thread(api.overlay, scan_id)
                    if png:
                        await message.answer_photo(BufferedInputFile(png, "overlay.jpg"))
                return
            group = message.media_group_id
            if group:
                # The files of one album arrive as separate messages: gather them, answer once.
                album = albums.setdefault(group, {"files": [], "captions": [], "message": message,
                                                   "lang": lang, "task": None,
                                                   "via": "telegram_photo" if message.photo else "telegram_file"})
                album["files"].append((name, buf.getvalue()))
                album["captions"].append(message.caption)
                if album["task"]:
                    album["task"].cancel()
                if len(album["files"]) == 1:
                    await message.answer(t("bot.received", lang))
                album["task"] = asyncio.create_task(flush_album(group))
                return
            await message.answer(t("bot.received", lang))
            await begin(message, [(name, buf.getvalue())], message.caption, lang,
                        capture={"via": "telegram_photo" if message.photo else "telegram_file", "parts": 1})
        except Exception:  # Telegram download, a bug: the doctor still gets an answer
            log.exception("upload failed")
            with contextlib.suppress(Exception):
                await message.answer(t("bot.server_error", lang))

    def own(query: CallbackQuery) -> tuple[dict | None, str, str]:
        """The record a button belongs to, if this user in this chat may use it; (rec, token, rest)."""
        user = query.from_user
        parts = (query.data or "").split(":", 2)
        token, rest = (parts + ["", ""])[1], (parts + ["", "", ""])[2]
        if not allowed(cfg, user.id, query.message.chat.type if query.message else None, store):
            return None, token, rest
        rec = recent.get(token)
        if rec is None or query.message is None or rec["chat"] != query.message.chat.id:
            return None, token, rest
        return rec, token, rest

    async def expired(query: CallbackQuery) -> None:
        await query.answer()
        if query.message:
            await query.message.answer(tr("expired", user_lang(query.from_user)))

    @dp.callback_query(F.data.startswith("re:"))
    async def recalc(query: CallbackQuery) -> None:
        rec, token, choice = own(query)
        if rec is None:
            await expired(query)
            return
        scale = apply_choice(rec["scale"], choice)
        await query.answer()
        if scale == rec["scale"]:
            return
        with contextlib.suppress(Exception):
            await query.message.edit_reply_markup(reply_markup=None)
        del recent[token]
        await answer_analysis(query.message, rec["files"], rec["caption"], rec["lang"], scale,
                              rec["symptoms"], rec["onset"], rec.get("note"), capture=rec.get("capture"),
                              recalc=recalc_of(rec["scale"], scale))

    @dp.callback_query(F.data.startswith("cf:"))
    async def scale_confirm(query: CallbackQuery) -> None:
        """D404: the speed / gain buttons under the question, then "correct" (the result already read
        at these values is shown) or "analyse" (read again at the user's values)."""
        rec, token, choice = own(query)
        if rec is None and token in answered:      # a second tap on a question already answered: quiet
            await query.answer()
            return
        if rec is None or rec.get("kind") != "confirm":
            await expired(query)
            return
        lang = rec["lang"]
        if choice != "go":
            await query.answer()
            chosen = apply_choice(rec["chosen"], choice)
            if chosen != rec["chosen"]:
                rec["chosen"] = chosen
                with contextlib.suppress(Exception):
                    await query.message.edit_reply_markup(reply_markup=confirm_keyboard(token, rec))
            return
        chosen = rec["chosen"]
        if not scale_ready(chosen, rec.get("ask_pace", False)):
            await query.answer(tr("scale_pick_all" if rec.get("ask_pace") else "scale_pick_both", lang),
                               show_alert=True)
            return
        del recent[token]
        if len(answered) > 500:
            answered.clear()
        answered.add(token)
        await query.answer()
        with contextlib.suppress(Exception):
            await query.message.edit_reply_markup(reply_markup=None)
        if reuse_result(chosen, rec["found"]):
            # The result already read at these values, as it was (its own scale line, its own buttons).
            await send_result(rec["chat"], rec["text"], rec["aid"], rec["body"], rec["files"], rec["caption"], lang,
                              rec["scale"], rec["symptoms"], rec["onset"], rec["note"], head=rec["head"],
                              overlay=rec["overlay"], pdf=rec["pdf"], confirmed=True, capture=rec.get("capture"))
            return
        await query.message.answer(tr("analysing", lang))
        await answer_analysis(query.message, rec["files"], rec["caption"], lang, chosen,
                              rec["symptoms"], rec["onset"], rec["note"], head=rec["head"], capture=rec.get("capture"),
                              recalc=recalc_of(rec["scale"], chosen))

    @dp.callback_query(F.data.startswith("sy:"))
    async def symptoms_open(query: CallbackQuery) -> None:
        rec, token, _ = own(query)
        if rec is None:
            await expired(query)
            return
        await query.answer()
        await query.message.answer(tr("symptoms_pick", rec["lang"]),
                                   reply_markup=symptom_keyboard(token, rec, rec["lang"]))

    @dp.callback_query(F.data.startswith("yt:"))
    async def symptoms_toggle(query: CallbackQuery) -> None:
        rec, token, choice = own(query)
        if rec is None:
            await expired(query)
            return
        await query.answer()
        if choice == "go":
            with contextlib.suppress(Exception):
                await query.message.edit_reply_markup(reply_markup=None)
            del recent[token]
            await answer_analysis(query.message, rec["files"], rec["caption"], rec["lang"], rec["scale"],
                                  rec["symptoms"], rec["onset"], rec.get("note"), capture=rec.get("capture"))
            return
        rec["symptoms"], rec["onset"] = toggle_symptom(rec["symptoms"], rec["onset"], choice)
        with contextlib.suppress(Exception):
            await query.message.edit_reply_markup(reply_markup=symptom_keyboard(token, rec, rec["lang"]))

    @dp.callback_query(F.data.startswith("sh:"))
    async def share(query: CallbackQuery) -> None:
        rec, _, _ = own(query)
        if rec is None or not rec.get("aid"):
            await expired(query)
            return
        await query.answer()
        url = await asyncio.to_thread(api.share, rec["aid"])
        await query.message.answer(tr("share", rec["lang"], url=url) if url else tr("share_fail", rec["lang"]))

    @dp.callback_query(F.data.startswith("lg:"))
    async def language(query: CallbackQuery) -> None:
        rec, token, _ = own(query)
        if rec is None or rec.get("body") is None:
            await expired(query)
            return
        await query.answer()
        rec["lang"] = "ru" if rec["lang"] == "uz" else "uz"
        store.set_lang(query.from_user.id, rec["lang"])
        await query.message.answer(render(rec["body"], rec["lang"], rec["scale"], rec["patient_given"]),
                                   reply_markup=actions(token, rec, rec["lang"]))

    @dp.callback_query(F.data.startswith("fb:"))
    async def verdict_button(query: CallbackQuery) -> None:
        """SD-108: the doctor says whether the conclusion is right; the answer goes to the server's
        feedback log (no photo, no patient field: the analysis id, the verdict, who reviewed)."""
        await query.answer()
        user, msg = query.from_user, query.message
        if msg is None or not allowed(cfg, user.id, msg.chat.type, store):
            return
        parsed = parse_feedback(query.data)
        if parsed is None or cfg.mode != "analyze":
            return
        aid, agree, source = parsed
        lang = user_lang(user)
        done = await asyncio.to_thread(api.feedback, aid, agree, f"tg:{user.id}", None, source)
        log.info("feedback on %s: %s (%s)", aid, "right" if agree else "wrong", "recorded" if done else "not recorded")
        if not done:
            await msg.answer(tr("fb_gone", lang))
            return
        if agree:
            wrong.pop(msg.chat.id, None)
            await msg.answer(tr("fb_ok", lang))
        else:
            wrong[msg.chat.id] = {"aid": aid, "source": source, "at": asyncio.get_running_loop().time()}
            await msg.answer(tr("fb_no", lang))

    @dp.callback_query(F.data.startswith("wp:"))
    async def wpw_button(query: CallbackQuery) -> None:
        """D430: the doctor's answer on WPW, kept by the server with the median beat only."""
        await query.answer()
        user, msg = query.from_user, query.message
        if msg is None or not allowed(cfg, user.id, msg.chat.type, store):
            return
        parsed = parse_wpw(query.data)
        if parsed is None or cfg.mode != "analyze":
            return
        why = await asyncio.to_thread(api.wpw, *parsed)
        log.info("wpw answer: %s (%s)", parsed[1], why or "recorded")
        lang = user_lang(user)
        undo = None if why or parsed[1] == "undo" else InlineKeyboardMarkup(inline_keyboard=[[
            InlineKeyboardButton(text=tr("btn_wpw_undo", lang), callback_data=f"wp:undo:{parsed[0]}")]])
        await msg.answer(tr(wpw_reply(parsed[1], why), lang), reply_markup=undo)

    @dp.callback_query(F.data.startswith("q:"))
    async def question_button(query: CallbackQuery) -> None:
        await query.answer()
        if query.message is None:
            return
        chat = query.message.chat.id
        p = live_pending(chat)
        if p is None or not allowed(cfg, query.from_user.id, query.message.chat.type, store):
            await query.message.answer(tr("pending_expired", user_lang(query.from_user)))
            return
        with contextlib.suppress(Exception):
            await query.message.edit_reply_markup(reply_markup=None)
        if query.data == "q:skip" and p["stage"] == "patient":
            p["stage"] = "note"
            await ask(p["message"], "note", p["lang"])
        elif query.data == "q:no" and p["stage"] == "note":
            await run_pending(chat, None)

    @dp.message(F.text)
    async def text_answer(message: Message) -> None:
        lang = guard(message)
        if lang is None:
            await message.answer(not_allowed(message))
            return
        p = live_pending(message.chat.id)
        w = wrong.get(message.chat.id)
        if p is None and w and asyncio.get_running_loop().time() - w["at"] <= RECALC_KEEP_S:
            # SD-108: what the doctor wrote after "wrong" — the real diagnosis, in the feedback log.
            wrong.pop(message.chat.id, None)
            note = clean_comment(message.text)
            done = note and await asyncio.to_thread(api.feedback, w["aid"], False, f"tg:{message.from_user.id}", note,
                                                   w.get("source"))
            await message.answer(tr("fb_comment" if done else "fb_gone", lang))
            return
        if p is None:
            await message.answer(t("bot.welcome", lang))
            return
        # D418: an unreadable speed named in the answer: said, and the photo and the question stay
        refusal = speed_refusal(parse_scale(message.text), p["lang"], p["files"], open_question=True)
        if refusal:
            await message.answer(refusal)
            return
        if p["stage"] == "patient":
            if patient_answer(message.text) is None:
                await ask(message, "patient", p["lang"], again=True)
                return
            # The answer joins the caption: parse_caption reads age and sex from it.
            p["caption"] = f"{p['caption'] or ''} {message.text}".strip()
            p["stage"] = "note"
            await ask(message, "note", p["lang"])
        else:
            await run_pending(message.chat.id, message.text)

    @dp.message()
    async def other(message: Message) -> None:
        lang = guard(message)
        await message.answer(t("bot.welcome", lang) if lang else not_allowed(message))

    return dp


if __name__ == "__main__":
    setup_logging()
    asyncio.run(main())
