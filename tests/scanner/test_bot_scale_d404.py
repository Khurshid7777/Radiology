"""D404: the bot holds a photo's result behind the speed / gain question (fed Telegram updates, as SD-107)."""

import asyncio

import pytest

pytest.importorskip("aiogram")

from aiogram import Bot
from aiogram.methods import SendDocument, SendMessage, SendPhoto
from aiogram.types import Update
from test_bot_group import GROUP, NOW, Silent, cfg, photo_update

from ecgscan_bot.__main__ import build
from ecgscan_bot.access import AccessStore


class ScaleApi:
    """The server: a photo read at 50 mm/s from the strip and 10 mm/mV from the pulse, unless the user gave values."""

    def __init__(self):
        self.scales = []

    def analyze(self, files, *, scale, **kw):
        self.scales.append((scale.paper_speed_mm_s, scale.gain_mm_mv))
        given = scale.paper_speed_mm_s is not None and scale.gain_mm_mv is not None
        sc = ({"photo": True, "paper_speed_mm_s": scale.paper_speed_mm_s, "speed_source": "user",
               "gain_mm_mv": scale.gain_mm_mv, "gain_source": "user"} if given else
              {"photo": True, "paper_speed_mm_s": 50, "speed_source": "header_ocr",
               "gain_mm_mv": 10, "gain_source": "calibration_pulse"})
        hr = 64 if (scale.paper_speed_mm_s in (None, 50)) else 32
        return {"analysis_id": f"a{len(self.scales)}", "conclusion_ru": f"Синусовый ритм, ЧСС {hr}.",
                "conclusion_uz": f"Sinus ritmi, YUCH {hr}.", "critical_alerts": [], "scale": sc}

    def overlay(self, aid):
        return b"jpg"

    def pdf(self, aid):
        return b"%PDF"

    def share(self, aid):
        return None


def press(user_id: int, data: str, uid: int) -> Update:
    return Update.model_validate({"update_id": uid, "callback_query": {
        "id": str(uid), "chat_instance": "x", "data": data, "from": {"id": user_id, "is_bot": False, "first_name": "A"},
        "message": {"message_id": 5, "date": NOW, "chat": {"id": user_id, "type": "private"}}}})


def question_token(sent, chat_id: int) -> str:
    q = next(m for m in sent if isinstance(m, SendMessage) and m.chat_id == chat_id and m.reply_markup
             and any(b.callback_data.startswith("cf:") for row in m.reply_markup.inline_keyboard for b in row))
    data = next(b.callback_data for row in q.reply_markup.inline_keyboard for b in row if b.callback_data.startswith("cf:"))
    return data.split(":")[1]


def scenario(*steps):
    """steps: callables (sent) -> Update, fed one after the other into one dispatcher."""
    session, api = Silent(), ScaleApi()
    bot = Bot("42:TEST", session=session)

    async def go(store):
        dp = build(cfg(), bot, api, store)
        for step in steps:
            await dp.feed_update(bot, step(session.sent))
    return session, api, go


def _results(sent, chat_id):
    return [m for m in sent if isinstance(m, SendMessage) and m.chat_id == chat_id and "Синусовый" in (m.text or "")]


def test_the_result_waits_for_the_question_then_correct_shows_it(tmp_path):
    store = AccessStore(tmp_path / "a.json")
    store.set_group(GROUP, "ЭКГ клуб", True)
    session, api, go = scenario(lambda s: photo_update(GROUP, "supergroup", 999),
                                lambda s: press(111, f"cf:{question_token(s, 111)}:go", 50))
    # step 1 alone: the question, no result, no picture, no PDF
    s1, _, go1 = scenario(lambda s: photo_update(GROUP, "supergroup", 999))
    asyncio.run(go1(store))
    assert not _results(s1.sent, 111) and not _results(s1.sent, 222)
    assert not [m for m in s1.sent if isinstance(m, (SendPhoto, SendDocument))]
    q = next(m for m in s1.sent if isinstance(m, SendMessage) and m.chat_id == 111)
    assert "50 мм/с (напечатано на ленте)" in q.text and "ЭКГ клуб" in q.text
    # with "correct": the same result, no second analysis, the group named
    asyncio.run(go(store))
    assert api.scales == [(None, None)]
    res = _results(session.sent, 111)
    assert len(res) == 1 and "ЧСС 64" in res[0].text and "ЭКГ клуб" in res[0].text
    assert [m.chat_id for m in session.sent if isinstance(m, SendDocument)] == [111]
    assert not _results(session.sent, 222)                     # the other administrator has not answered yet


def test_other_values_read_the_photo_again_at_them(tmp_path):
    store = AccessStore(tmp_path / "a.json")
    store.set_group(GROUP, "ЭКГ клуб", True)
    tok = {}

    def pick(s):
        tok["t"] = question_token(s, 111)
        return press(111, f"cf:{tok['t']}:s=25", 50)

    session, api, go = scenario(lambda s: photo_update(GROUP, "supergroup", 999), pick,
                                lambda s: press(111, f"cf:{tok['t']}:go", 51),
                                lambda s: press(111, f"cf:{tok['t']}:go", 52))      # a second press: nothing more
    asyncio.run(go(store))
    assert api.scales == [(None, None), (25.0, 10.0)]
    res = _results(session.sent, 111)
    assert len(res) == 1 and "ЧСС 32" in res[0].text and "ЭКГ клуб" in res[0].text   # asked once, group kept
    assert not [m for m in session.sent if isinstance(m, SendMessage) and "устарел" in (m.text or "")]   # second tap quiet


def test_nothing_chosen_no_analysis(tmp_path):
    store = AccessStore(tmp_path / "a.json")
    store.set_group(GROUP, "ЭКГ клуб", True)

    class Unfound(ScaleApi):
        def analyze(self, files, *, scale, **kw):
            body = super().analyze(files, scale=scale, **kw)
            if body["scale"]["speed_source"] != "user":
                body["scale"] = {"photo": True, "paper_speed_mm_s": None, "speed_source": None,
                                 "gain_mm_mv": None, "gain_source": None}
            return body

    session = Silent()
    bot = Bot("42:TEST", session=session)
    api = Unfound()

    async def go():
        dp = build(cfg(), bot, api, store)
        await dp.feed_update(bot, photo_update(GROUP, "supergroup", 999))
        t = question_token(session.sent, 111)
        await dp.feed_update(bot, press(111, f"cf:{t}:go", 60))        # neither chosen: an alert, no analysis
        assert api.scales == [(None, None)] and not _results(session.sent, 111)
        await dp.feed_update(bot, press(111, f"cf:{t}:s=50", 61))
        await dp.feed_update(bot, press(111, f"cf:{t}:g=20", 62))
        await dp.feed_update(bot, press(111, f"cf:{t}:go", 63))

    asyncio.run(go())
    assert api.scales == [(None, None), (50.0, 20.0)]
    assert len(_results(session.sent, 111)) == 1
