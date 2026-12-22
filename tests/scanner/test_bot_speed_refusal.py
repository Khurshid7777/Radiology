"""D418: "12,5 мм/с" in the caption — the bot answers at once in the doctor's language and sends nothing to the server."""

import pytest

pytest.importorskip("aiogram")

from aiogram.methods import SendMessage
from aiogram.types import Update
from test_bot_group import ADMINS, NOW, text_update
from test_bot_scan import Api, Server, run, scan_cfg

from ecgscan.i18n import t
from ecgscan_bot.logic import PUBLIC_URL_ENV, PaperScale, parse_scale, speed_refusal

ADMIN = min(ADMINS)


def doc(caption, lang="ru", uid=1):
    return Update.model_validate({"update_id": uid, "message": {
        "message_id": 40 + uid, "date": NOW, "chat": {"id": ADMIN, "type": "private"}, "caption": caption,
        "from": {"id": ADMIN, "is_bot": False, "first_name": "D", "language_code": lang},
        "document": {"file_id": "d", "file_unique_id": "du", "file_name": "ecg.jpg", "mime_type": "image/jpeg",
                     "file_size": 3000}}})


def _sent(tmp_path, monkeypatch, *updates):
    monkeypatch.delenv(PUBLIC_URL_ENV, raising=False)
    from ecgscan_bot.access import AccessStore

    api = Api(Server())
    return api, [m for m in run(scan_cfg(), api, AccessStore(tmp_path / "a.json"), *updates) if isinstance(m, SendMessage)]


@pytest.mark.parametrize("lang,word", [("ru", "программа не читает"), ("uz", "o‘qimaydi")])
def test_one_answer_at_once_no_questions_no_retake_nothing_sent(tmp_path, monkeypatch, lang, word):
    api, sent = _sent(tmp_path, monkeypatch, doc("54 м 12,5 мм/с", lang))
    got, said = sent                                  # "the photo is received", then the refusal: no question between
    assert api.calls == 0 and got.text == t("bot.received", lang)
    assert word in said.text and "12,5" in said.text and "{" not in said.text and said.reply_markup is None


def test_a_refusal_leaves_an_open_question_alone(tmp_path, monkeypatch):
    """The first photo waits for sex / age; the second one's caption is refused; the answer still goes to the first."""
    api, sent = _sent(tmp_path, monkeypatch, doc(None), doc("12,5 мм/с", uid=2), text_update(ADMIN, "private", ADMIN, "54 м", 3),
                      text_update(ADMIN, "private", ADMIN, "-", 4))
    assert api.calls == 1 and sum("программа не читает" in m.text for m in sent) == 1


def test_a_readable_speed_is_asked_about_as_before(tmp_path, monkeypatch):
    api, sent = _sent(tmp_path, monkeypatch, doc("54 м 25 мм/с"), text_update(ADMIN, "private", ADMIN, "-", 2))
    assert api.calls == 1 and not any("программа не читает" in m.text for m in sent)


@pytest.mark.parametrize("caption,speed", [
    ("25 мм/с, полоса 12,5 мм/с", 25.0), ("полоса 12,5 мм/с, лист 25 мм/с", 25.0), ("12,5 мм/с", 12.5), ("50 мм/с", 50.0)])
def test_the_readable_speed_of_two_counts(caption, speed):
    assert parse_scale(caption).paper_speed_mm_s == speed


def test_only_an_unreadable_speed_is_refused():
    assert [bool(speed_refusal(PaperScale(v), "ru")) for v in (None, 12.5, 25.0, 50.0)] == [False, True, False, False]
    assert speed_refusal(None, "ru") is None
