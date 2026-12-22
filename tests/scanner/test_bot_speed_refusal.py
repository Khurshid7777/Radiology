"""D418: a paper speed no photo is read at (12.5 mm/s) — the bot says so at once, in the doctor's language, sends nothing
to the server and loses nothing; a digital record does not mind the paper speed."""

import pytest

pytest.importorskip("aiogram")

from aiogram.methods import SendMessage
from aiogram.types import Update
from test_bot_group import ADMINS, NOW, photo_update, text_update
from test_bot_scan import Api, Server, run, scan_cfg

from ecgscan.i18n import t
from ecgscan_bot.logic import (
    PUBLIC_URL_ENV,
    PaperScale,
    analyse,
    parse_caption,
    parse_scale,
    speed_refusal,
)
from ecgscan_bot.texts import tr

ADMIN = min(ADMINS)
NO = {"ru": "программа не читает", "uz": "o‘qimaydi"}
JPG, DICOM, XML = ("ecg.jpg", b"\xff\xd8\xff" + b"0" * 200), ("ecg.dcm", b"\0" * 128 + b"DICM" + b"0" * 60), ("ecg.xml", b"<?xml ?><a/>")


def doc(caption, lang="ru", uid=1, group=None):
    return Update.model_validate({"update_id": uid, "message": {
        "message_id": 40 + uid, "date": NOW, "chat": {"id": ADMIN, "type": "private"}, "caption": caption, "media_group_id": group,
        "from": {"id": ADMIN, "is_bot": False, "first_name": "D", "language_code": lang},
        "document": {"file_id": "d", "file_unique_id": "du", "file_name": "ecg.jpg", "mime_type": "image/jpeg",
                     "file_size": 3000}}})


def text(words, uid):
    return text_update(ADMIN, "private", ADMIN, words, uid)


class Seen(Api):
    def __init__(self):
        super().__init__(Server())
        self.scales = []

    def analyze(self, files, **kw):
        self.scales.append(kw["scale"].paper_speed_mm_s)
        return super().analyze(files, **kw)


def _sent(tmp_path, monkeypatch, *updates, **kw):
    monkeypatch.delenv(PUBLIC_URL_ENV, raising=False)
    from ecgscan_bot.access import AccessStore

    api = Seen()
    return api, [m for m in run(scan_cfg(), api, AccessStore(tmp_path / "a.json"), *updates, **kw) if isinstance(m, SendMessage)]


@pytest.mark.parametrize("lang", ["ru", "uz"])
def test_one_answer_at_once_and_nothing_sent(tmp_path, monkeypatch, lang):
    api, sent = _sent(tmp_path, monkeypatch, doc("54 м 12,5 мм/с", lang))
    (said,) = sent
    assert api.calls == 0 and NO[lang] in said.text and "12,5" in said.text and "{" not in said.text and said.reply_markup is None


def test_a_compressed_photo_gets_no_capture_button_either(tmp_path, monkeypatch):
    up = photo_update(ADMIN, "private", ADMIN, 1).model_dump()
    up["message"]["caption"] = "12,5 мм/с"
    api, sent = _sent(tmp_path, monkeypatch, Update.model_validate(up))
    assert api.calls == 0 and len(sent) == 1 and NO["ru"] in sent[0].text and sent[0].reply_markup is None


def test_an_album_is_refused_once_without_a_question_or_a_capture_button(tmp_path, monkeypatch):
    monkeypatch.setattr("ecgscan_bot.__main__.ALBUM_WAIT_S", 0.6)     # longer than the 0.4 s between two updates
    photos = []
    for uid, caption in ((1, "12,5 мм/с"), (2, None)):
        up = photo_update(ADMIN, "private", ADMIN, uid).model_dump()
        up["message"].update(caption=caption, media_group_id="alb")
        photos.append(Update.model_validate(up))
    api, sent = _sent(tmp_path, monkeypatch, *photos, text("/none", 3), settle=0.4)
    sent = [m for m in sent if m.text != t("bot.welcome", "ru")]       # the answer to the last text, which only gives time
    got, said = sent
    assert api.calls == 0 and got.text == t("bot.received", "ru") and NO["ru"] in said.text
    assert got.reply_markup is None and said.reply_markup is None


def test_a_refusal_leaves_an_open_question_alone(tmp_path, monkeypatch):
    api, sent = _sent(tmp_path, monkeypatch, doc(None), doc("12,5 мм/с", uid=2), text("54 м", 3), text("-", 4))
    assert api.calls == 1 and sum(NO["ru"] in m.text for m in sent) == 1


@pytest.mark.parametrize("answers", [("54 м 12,5 мм/с", "54 м", "-"), ("54 м", "лента 12,5 мм/с", "-")])
def test_the_speed_in_an_answer_is_refused_and_the_photo_is_kept(tmp_path, monkeypatch, answers):
    api, sent = _sent(tmp_path, monkeypatch, doc(None), *(text(a, i) for i, a in enumerate(answers, 2)))
    (no,) = [m for m in sent if NO["ru"] in m.text]
    assert tr("speed_answer_again", "ru") in no.text and tr("speed_send_again", "ru") not in no.text
    assert api.calls == 1 and api.scales == [None]


@pytest.mark.parametrize("record", [DICOM, XML])
@pytest.mark.parametrize("speed", ["12,5", "10", "6,25", "25"])
def test_a_digital_record_goes_without_a_paper_speed(record, speed):
    """Review: the desk agent's DICOM was dropped when the doctor's answer named a speed the server does not take."""
    api = Seen()
    analyse(scan_cfg(), api, [record], "ru", f"54 м {speed} мм/с 20 мм/мВ")
    assert api.calls == 1 and api.scales == [None]
    said, _, body = analyse(scan_cfg(), api, [JPG], "ru", "54 м 12,5 мм/с")
    assert api.calls == 1 and body is None and NO["ru"] in said


def test_the_agents_dicom_survives_the_speed_in_the_answer(tmp_path, monkeypatch):
    import asyncio

    from aiogram import Bot
    from test_bot_group import Silent

    from ecgscan_bot.__main__ import build
    from ecgscan_bot.access import AccessStore

    monkeypatch.delenv(PUBLIC_URL_ENV, raising=False)
    api, session = Seen(), Silent()

    async def go():
        bot = Bot("42:TEST", session=session)
        dp = build(scan_cfg(), bot, api, AccessStore(tmp_path / "a.json"))

        class Msg:
            chat = type("C", (), {"id": ADMIN, "type": "private"})()

            async def answer(self, words, **kw):
                return await bot.send_message(ADMIN, words, **kw)

        await dp["begin"](Msg(), [DICOM], None, "ru", agent=("a1", "dicom", DICOM[1]))
        for u in (text("54 м 12,5 мм/с", 2), text("-", 3)):
            await dp.feed_update(bot, u)
        await asyncio.sleep(0.05)

    asyncio.run(go())
    assert api.calls == 1 and not any(NO["ru"] in getattr(m, "text", "") for m in session.sent if isinstance(m, SendMessage))


@pytest.mark.parametrize("caption,speed", [
    ("25 мм/с", 25.0), ("50 мм/с", 50.0), ("25 мм/с 10 мм/мВ, 25 мм/с", 25.0), ("25,0 мм/с", 25.0), ("12,5 мм/с", 12.5),
    ("12,50 мм/с", 12.5), ("6,25 мм/с", 6.25), ("100 мм/с", 100.0), ("12.5 mm/sek", 12.5), ("12,5 mm/soniya", 12.5),
    ("12,5 мм в сек", 12.5), ("25 мм/с, полоса 12,5 мм/с", None), ("12,5 мм/с, не 25 мм/с", None),
    ("25 мм/с или 50 мм/с", None), ("33 мм/с", None), ("125 мм/с", None)])
def test_what_is_understood_and_two_speeds_are_asked_about(caption, speed):
    assert parse_scale(caption).paper_speed_mm_s == speed
    assert parse_caption(caption).age_years is None, "a speed is not an age"
    assert parse_caption("54 м " + caption).age_years == 54


@pytest.mark.parametrize("caption,speed,age", [
    ("м,50 мм/с,10 мм/мВ", 50.0, None), ("ж,25 мм/с", 25.0, None), ("лента.50 мм/с м", 50.0, None), ("54 м,50 мм/с", 50.0, 54),
    ("муж 45,25 мм/с", 25.0, 45), ("56,25 мм/с", 25.0, 56)])
def test_a_comma_without_a_space_does_not_make_the_speed_an_age(caption, speed, age):
    """Review 2: "ж,25 мм/с" became a 25-year-old and the age was not asked."""
    assert (parse_scale(caption).paper_speed_mm_s, parse_caption(caption).age_years) == (speed, age)


@pytest.mark.parametrize("words", ["стент 10 мм в с/3 ПКА", "стент 3,0х25 мм в с/3 ПМЖВ", "ST 5 мм в с V2", "СОЭ 10 мм/ч",
                                   "ST 2 мм в V2 и с болью", "аорта 38 мм, с 2019 года"])
def test_clinical_words_are_no_speed(words):
    assert parse_scale(words).paper_speed_mm_s is None


def test_only_an_unreadable_speed_is_refused():
    assert [bool(speed_refusal(PaperScale(v), "ru")) for v in (None, 6.25, 12.5, 25.0, 50.0, 100.0)] == [
        False, True, True, False, False, True]
    assert speed_refusal(None, "ru") is None


def test_the_speed_question_says_what_is_not_read():
    for lang, word in (("ru", "Лента 12,5 мм/с не читается"), ("uz", "12,5 mm/s tezlikdagi lenta o‘qilmaydi")):
        assert word in tr("scale_ask", lang, lines="", tail="") and t("bot.received", lang)


def test_a_group_photo_is_refused_to_each_administrator_in_their_language(tmp_path):
    import test_bot_group as G

    from ecgscan_bot.access import AccessStore

    store = AccessStore(tmp_path / "a.json")
    store.set_group(G.GROUP, "ЭКГ клуб", True)
    store.set_lang(222, "uz")
    up = photo_update(G.GROUP, "supergroup", 999).model_dump()
    up["message"]["caption"] = "12,5 мм/с"
    api = G.FakeApi()
    words = {m.chat_id: m.text for m in G.run(G.cfg(), api, store, Update.model_validate(up)) if isinstance(m, SendMessage)}
    assert api.calls == 0 and NO["ru"] in words[111] and NO["uz"] in words[222]
