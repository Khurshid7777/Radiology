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


def test_api_yes_on_a_photo_names_the_pacemaker_and_no_changes_nothing(tmp_path):
    from test_api import _page_png

    png = _page_png(tmp_path).read_bytes()

    def run(**form):
        r = client.post("/api/analyze", data={"mode": "A", **form}, files={"files": ("page.png", png, "image/png")})
        assert r.status_code == 200, r.text
        return r.json()

    plain, no, yes = run(), run(pacemaker="no"), run(pacemaker="yes")
    assert plain["scale"]["pacemaker"] is None and no["scale"]["pacemaker"] is False and yes["scale"]["pacemaker"] is True
    codes = lambda d: sorted(f["code"] for f in d["findings"])
    assert codes(plain) == codes(no) and plain["critical_alerts"] == no["critical_alerts"]
    paced = next(f for f in yes["findings"] if f["code"] in ("paced_rhythm", "pacemaker_said"))
    assert "со слов врача" in paced["label_ru"]


def test_api_a_signal_reads_its_own_spikes_the_answer_is_not_used():
    r = client.post("/api/analyze", data={"case": "normal", "mode": "A", "pacemaker": "yes"})
    assert r.status_code == 200
    assert not any(f["code"] in ("paced_rhythm", "pacemaker_said") for f in r.json()["findings"])


def _run(case, pacemaker):
    from cardiolens.api import service
    from cardiolens.pipeline import run_pipeline

    sig = service.signal_from_case(case)
    sig.context.pacemaker = pacemaker
    return run_pipeline(sig, mode="A")


def test_a_narrow_qrs_is_the_patients_own_beat_the_stemi_alert_stays():
    """Review of D406: most pacemakers pace on demand; a doctor's honest "yes" must not hide a STEMI."""
    plain, yes = _run("stemi", None), _run("stemi", True)
    alerts = lambda r: sorted(a.code for a in r.safety.alerts)
    assert "st_elevation" in alerts(plain) and alerts(yes) == alerts(plain)
    assert yes.findings.by_code("paced_rhythm") is None          # the block / brady rules keyed on it stay on
    said = yes.findings.by_code("pacemaker_said")
    assert said is not None and "узкий" in said.label_ru and "не снимались" in said.label_ru
    others = lambda r: sorted(f.code for f in r.findings.findings if f.code != "pacemaker_said")
    assert others(yes) == others(plain)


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


def test_a_pacemaker_by_word_does_not_switch_off_the_complete_block_rule(monkeypatch):
    """Review 2 of D406: a pacemaker not pacing over a complete block (narrow escape) must still be named (D391)."""
    from test_complete_block_p_d391 import _run as block_run

    fs, _ = block_run(monkeypatch, ["sinus_bradycardia", "pacemaker_said"], digitized=True)
    assert "complete_av_block" in fs.codes()
    fs, _ = block_run(monkeypatch, ["sinus_bradycardia", "paced_rhythm"], digitized=True)
    assert "complete_av_block" not in fs.codes()          # a detected pacemaker keeps its own rule, as before


def _page(pacemaker, digitized):
    import numpy as np

    from cardiolens.contracts.signal import Provenance, SignalRepresentation

    fs, n = 500.0, 5000
    tt = np.arange(n) / fs
    x = np.zeros((3, n))
    for t in np.arange(0.5, 9.6, 0.8):
        x += 1000 * np.exp(-((tt - t) / 0.04) ** 2) + 250 * np.exp(-((tt - t - 0.36) / 0.06) ** 2)
    sig = SignalRepresentation(signal=x.astype(np.float32), sampling_rate_hz=fs, lead_names=["II", "V1", "V5"],
                               duration_s=n / fs, source="synthetic", provenance=Provenance(digitized=digitized))
    sig.context.pacemaker = pacemaker
    return sig


def test_d407_the_qrs_search_widens_only_on_a_photo_with_the_doctors_yes(monkeypatch):
    """D407: a paced QRS (~200 ms) does not fit the +-150 ms envelope search; with no spikes on a photo (D114)
    the doctor's "yes" widens it as D220 does. No answer, "no", or a recorded signal: the search is unchanged."""
    from cardiolens.layer3_measure import delineation
    m_mod = __import__("cardiolens.layer3_measure.measure", fromlist=["measure"])

    calls = []
    real = delineation.qrs_bounds_envelope

    def spy(*a, **kw):
        calls.append((kw.get("search_ms"), kw.get("median_ms")))
        return real(*a, **kw)

    monkeypatch.setattr(m_mod, "qrs_bounds_envelope", spy)
    for pace, photo, wide in ((True, True, True), (None, True, False), (False, True, False), (True, False, False)):
        calls.clear()
        m = m_mod.measure(_page(pace, photo))
        assert (calls[0][0] == m_mod.PACED_QRS_SEARCH_MS) is wide, (pace, photo, calls)
        assert (calls[0][1] == m_mod.PACED_PHOTO_MEDIAN_MS) is wide, (pace, photo, calls)   # D413: the same cases
        assert any("D407" in n for n in m.notes) is wide


def test_d407_a_stemi_photo_with_yes_keeps_its_width_and_alert(tmp_path):
    """Review of D407: on the photo route (where the widened search runs) a narrow own-rhythm STEMI
    with the doctor's "yes" keeps its QRS, ST and alert, and is not put under the paced rules."""
    from cardiolens.layer1_ingestion import generate_synthetic_ecg
    from cardiolens.layer1_ingestion.digitize import render_ecg_page
    from cardiolens.layer6_interpret.stub import StubProvider
    from cardiolens.pipeline import run_pipeline
    from cardiolens.telegram.analyze import digitize_photos

    sig = generate_synthetic_ecg(heart_rate_bpm=70, st_elevation_uv=250, st_leads=["II", "III", "aVF"], seed=0)
    png = tmp_path / "stemi.png"
    render_ecg_page(sig, png, px_per_mm=8)
    photo = digitize_photos([png])
    out = []
    for answer in (None, True):
        ph = photo.model_copy(deep=True)
        ph.context.pacemaker = answer
        r = run_pipeline(ph, mode="A", provider=StubProvider())
        m = r.measurements
        out.append((m.intervals.qrs_ms, sorted(a.code for a in r.safety.alerts),
                    {s.lead: s.j60_uv for s in m.morphology.st}, r.findings.by_code("paced_rhythm") is None))
    assert "st_elevation" in out[0][1]
    assert out[1] == out[0]


def test_d413_a_drawn_pacing_spike_no_longer_cuts_the_paced_qrs_short():
    """D413: a 2-sample spike, far taller than the slow paced QRS behind it, set the envelope threshold, so the
    bounds hugged the spike (70-84 ms on PTB-XL sheets for ~190 ms). The running median removes it."""
    import numpy as np

    from cardiolens.layer3_measure.delineation import qrs_bounds_envelope

    fs, n = 500.0, 5000
    t = np.arange(n) / fs
    beats = [1.0 + k for k in range(4)]
    lead = np.zeros(n)
    for b in beats:
        lead += 1.2 * np.exp(-0.5 * ((t - b - 0.09) / 0.035) ** 2)        # a slow paced QRS, ~190 ms at the base
        lead += -0.8 * np.exp(-0.5 * ((t - b - 0.15) / 0.03) ** 2)
        s0 = int(b * fs)
        lead[s0:s0 + 2] += 6.0                                               # the drawn spike: 2 samples, tall
    sig = np.vstack([lead, 0.6 * lead])
    rp = np.asarray([int((b + 0.09) * fs) for b in beats])
    w = lambda on, off: float(np.nanmedian((off - on) / fs * 1000))
    narrow = w(*qrs_bounds_envelope(sig, rp, fs, search_ms=250.0, max_ms=260.0))
    wide = w(*qrs_bounds_envelope(sig, rp, fs, search_ms=250.0, max_ms=260.0, median_ms=30.0))
    assert narrow < 120 <= wide, (narrow, wide)


def test_d413_a_narrow_beat_keeps_its_bounds_with_the_median():
    """Review of D413: what sets C apart from A - a narrow own beat with an ordinary T and some noise keeps its
    own bounds when median_ms is asked for (the spike-free bounds are taken only for a paced-wide QRS)."""
    import numpy as np

    from cardiolens.layer3_measure.delineation import qrs_bounds_envelope

    fs, n = 500.0, 5000
    t = np.arange(n) / fs
    rng = np.random.default_rng(0)
    beats = [0.8 + 0.85 * k for k in range(5)]
    lead = rng.normal(0, 0.015, n)
    for b in beats:
        lead += 1.0 * np.exp(-0.5 * ((t - b) / 0.012) ** 2)                  # a narrow QRS
        lead += 0.3 * np.exp(-0.5 * ((t - b - 0.28) / 0.05) ** 2)            # an ordinary T
    sig = np.vstack([lead, 0.7 * lead])
    rp = np.asarray([int(b * fs) for b in beats])
    plain = qrs_bounds_envelope(sig, rp, fs, search_ms=250.0, max_ms=260.0)
    with_median = qrs_bounds_envelope(sig, rp, fs, search_ms=250.0, max_ms=260.0, median_ms=30.0)
    assert np.allclose(plain[0], with_median[0], equal_nan=True)
    assert np.allclose(plain[1], with_median[1], equal_nan=True)
    assert float(np.nanmedian((plain[1] - plain[0]) / fs * 1000)) < 120
