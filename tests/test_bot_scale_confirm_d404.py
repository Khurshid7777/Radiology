"""D404: the bot shows a photo's result only after the user gave or confirmed the speed and gain."""
from ecgscan_bot.logic import (
    PaperScale,
    apply_choice,
    confirm_buttons,
    found_scale,
    needs_scale_confirm,
    scale_question,
)


def _body(speed=None, s_src=None, gain=None, g_src=None, photo=True):
    return {"scale": {"photo": photo, "paper_speed_mm_s": speed, "speed_source": s_src,
                      "gain_mm_mv": gain, "gain_source": g_src, "gain_chest_mm_mv": None}}


def test_asked_unless_the_user_gave_both():
    assert needs_scale_confirm(_body(50, "header_ocr", 10, "calibration_pulse"))
    assert needs_scale_confirm(_body())
    assert needs_scale_confirm(_body(50, "user"))                       # speed given, gain not
    assert not needs_scale_confirm(_body(50, "user", 10, "user"))
    assert not needs_scale_confirm(_body(photo=False))                  # a signal file carries its scale
    assert not needs_scale_confirm({"measurements": {}})                # an older server: no "scale"
    assert not needs_scale_confirm(None)


def test_the_question_names_what_was_found_and_where():
    q = scale_question(_body(50, "header_ocr", 10, "calibration_pulse"), "ru")
    assert "50 мм/с (напечатано на ленте)" in q and "10 мм/мВ (по калибровочному импульсу)" in q and "Верно?" in q
    q = scale_question(_body(), "ru")
    assert q.count("не найдено") == 2 and "Анализировать" in q
    assert "50 mm/s" in scale_question(_body(50, "header_ocr", 10, "calibration_pulse"), "uz")


def test_buttons_say_correct_for_what_was_found_and_analyse_for_a_change():
    body = _body(50, "header_ocr", 10, "calibration_pulse")
    found = found_scale(body)
    assert found == (50.0, 10.0)
    chosen = PaperScale(*found)
    rows = confirm_buttons(chosen, found)
    assert [c for _, c in rows[0]] == ["s=25", "s=50"] and [c for _, c in rows[1]] == ["g=5", "g=10", "g=20"]
    assert rows[0][1][0].startswith("✓") and rows[1][1][0].startswith("✓")
    assert rows[-1] == [("✅ Верно", "go")]
    changed = apply_choice(chosen, "s=25")
    assert confirm_buttons(changed, found)[-1] == [("▶️ Анализировать", "go")]


def test_nothing_found_no_go_until_both_are_chosen():
    found = found_scale(_body())
    assert found == (None, None)
    chosen = PaperScale(None, None)
    assert len(confirm_buttons(chosen, found)) == 2                     # no "go" row yet
    chosen = apply_choice(apply_choice(chosen, "s=50"), "g=10")
    assert confirm_buttons(chosen, found)[-1] == [("▶️ Анализировать", "go")]


def test_a_value_outside_the_buttons_is_not_taken_as_found():
    assert found_scale(_body(100, "header_ocr", 40, "header_ocr")) == (None, None)


def test_the_bot_holds_the_result_behind_the_question():
    """The reply path asks first (source check: the handlers are closures inside main())."""
    src = (__import__("pathlib").Path(__file__).parents[1] / "src/ecgscan_bot/__main__.py").read_text()
    head = src.split("async def send_result(", 1)[1].split("await bot.send_message(chat_id, f\"{head}", 1)[0]
    assert "needs_scale_confirm(body)" in head and "return" in head
    assert 'F.data.startswith("cf:")' in src
