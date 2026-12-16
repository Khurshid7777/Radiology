"""D406: the bot's question before a photo's result also asks whether the patient has a pacemaker."""

import asyncio

import pytest

pytest.importorskip("aiogram")

from aiogram import Bot
from test_bot_group import GROUP, Silent, cfg, photo_update
from test_bot_scale_d404 import ScaleApi, _results, press, question_token

from ecgscan_bot.__main__ import build
from ecgscan_bot.access import AccessStore


class PaceApi(ScaleApi):
    """A server that asks the pacemaker (D406): it echoes the answer it was sent."""

    def __init__(self):
        super().__init__()
        self.paced = []

    def analyze(self, files, *, scale, **kw):
        self.paced.append(scale.pacemaker)
        body = super().analyze(files, scale=scale, **kw)
        body["scale"]["pacemaker"] = scale.pacemaker
        return body


def run(store, steps):
    session, api = Silent(), PaceApi()
    bot = Bot("42:TEST", session=session)

    async def go():
        dp = build(cfg(), bot, api, store)
        tok = None
        for step in steps:
            if tok is None and step != "photo":
                tok = question_token(session.sent, 111)
            upd = photo_update(GROUP, "supergroup", 999) if step == "photo" else press(111, f"cf:{tok}:{step[0]}", step[1])
            await dp.feed_update(bot, upd)
    asyncio.run(go())
    return session, api


def _store(tmp_path):
    store = AccessStore(tmp_path / "a.json")
    store.set_group(GROUP, "ЭКГ клуб", True)
    return store


def test_no_pacemaker_with_the_values_found_shows_the_result_without_a_second_analysis(tmp_path):
    session, api = run(_store(tmp_path), ["photo", ("go", 70), ("p=no", 71), ("go", 72)])
    q = next(m for m in session.sent if m.__class__.__name__ == "SendMessage" and m.chat_id == 111)
    assert "кардиостимулятор" in q.text
    assert api.paced == [None]                        # "go" before the pacemaker row was answered: nothing ran
    assert len(_results(session.sent, 111)) == 1


def test_a_pacemaker_reads_the_photo_again_with_the_answer(tmp_path):
    session, api = run(_store(tmp_path), ["photo", ("p=yes", 80), ("go", 81)])
    assert api.paced == [None, True] and api.scales[-1] == (50.0, 10.0)
    assert len(_results(session.sent, 111)) == 1
