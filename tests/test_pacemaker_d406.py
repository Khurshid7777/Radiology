"""D406: on a photo the pacemaker is the doctor's answer (spikes are not read there, D114)."""
from pathlib import Path

from fastapi.testclient import TestClient

from cardiolens.api.app import app
from ecgscan_bot.logic import (
    PaperScale,
    apply_choice,
    confirm_buttons,
    needs_scale_confirm,
    reuse_result,
    scale_question,
)

client = TestClient(app, headers={"X-API-Key": "test-key"})


def _body(speed=50, s_src="header_ocr", gain=10, g_src="calibration_pulse", pace=None, asks=True):
    sc = {"photo": True, "paper_speed_mm_s": speed, "speed_source": s_src, "gain_mm_mv": gain, "gain_source": g_src}
    if asks:
        sc["pacemaker"] = pace
    return {"scale": sc}


def test_api_rejects_an_odd_answer_before_reading_anything():
    r = client.post("/api/analyze", data={"case": "normal", "mode": "A", "pacemaker": "maybe"})
    assert r.status_code == 400 and "pacemaker" in r.json()["detail"]


def test_api_yes_names_the_pacemaker_from_the_doctor_and_no_changes_nothing():
    def run(**form):
        r = client.post("/api/analyze", data={"case": "stemi", "mode": "A", **form})
        assert r.status_code == 200, r.text
        return r.json()

    plain, no, yes = run(), run(pacemaker="no"), run(pacemaker="yes")
    assert plain["scale"]["pacemaker"] is None and no["scale"]["pacemaker"] is False and yes["scale"]["pacemaker"] is True
    codes = lambda d: sorted(f["code"] for f in d["findings"])
    assert codes(plain) == codes(no) and plain["critical_alerts"] == no["critical_alerts"]
    paced = next(f for f in yes["findings"] if f["code"] == "paced_rhythm")
    assert "со слов врача" in paced["label_ru"]
    if "st_elevation" in codes(plain) and "st_elevation" not in codes(yes):
        assert "Не оценивались при ЭКС" in paced["label_ru"]                 # what was withheld is named


def test_the_bot_asks_until_the_pacemaker_is_answered():
    assert needs_scale_confirm(_body(50, "user", 10, "user", pace=None))       # speed and gain given, pacemaker not
    assert not needs_scale_confirm(_body(50, "user", 10, "user", pace=False))
    assert not needs_scale_confirm(_body(50, "user", 10, "user", asks=False))  # an older server: as D404
    assert "кардиостимулятор" in scale_question(_body(), "ru")
    assert "kardiostimulyator" in scale_question(_body(), "uz")
    assert "кардиостимулятор" not in scale_question(_body(asks=False), "ru")


def test_go_only_with_all_three_and_correct_only_without_a_pacemaker():
    found = (50.0, 10.0)
    chosen = PaperScale(*found)
    rows = confirm_buttons(chosen, found, "ru", ask_pace=True)
    assert [c for _, c in rows[2]] == ["p=no", "p=yes"] and rows[-1] == rows[2]      # no "go" yet
    no = apply_choice(chosen, "p=no")
    assert confirm_buttons(no, found, "ru", True)[-1] == [("✅ Верно", "go")] and reuse_result(no, found)
    yes = apply_choice(chosen, "p=yes")
    assert confirm_buttons(yes, found, "ru", True)[-1] == [("▶️ Анализировать", "go")] and not reuse_result(yes, found)
    assert confirm_buttons(yes, found, "ru", True)[2][1][0].startswith("✓")
    assert apply_choice(yes, "s=25").pacemaker is True                              # a speed change keeps the answer
    assert apply_choice(chosen, "p=maybe") == chosen and apply_choice(chosen, "s=abc") == chosen   # forged buttons


def test_the_answer_is_sent_to_the_server():
    from ecgscan_bot.logic import AnalyzeApi, BotConfig

    class Http:
        def post(self, url, files, data, headers):
            self.data = data

            class R:
                status_code = 200

                def raise_for_status(self):
                    pass

                def json(self):
                    return {}
            return R()

    api = AnalyzeApi(BotConfig(api_url="http://x", max_mb=10, poll_interval_s=1, poll_timeout_s=1,
                               send_overlay=False, public_url=None, api_key="k"), http=Http())
    api.analyze([("a.jpg", b"x")], scale=PaperScale(50, 10, None, True))
    assert api.http.data["pacemaker"] == "yes"
    api.analyze([("a.jpg", b"x")], scale=PaperScale(50, 10))
    assert "pacemaker" not in api.http.data


def test_the_page_asks_and_sends_the_answer():
    page = (Path(__file__).resolve().parents[1] / "src/cardiolens/api/static/index.html").read_text()
    assert "if (pacedAnswer) fd.append('pacemaker', pacedAnswer);" in page
    assert "pacedAnswer = '';" in page and "cp !== 'yes'" in page and "'pacemaker' in sc" in page
