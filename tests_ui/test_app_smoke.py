"""Click every button in every tab, with the API up and with it down. The app must never crash."""
from pathlib import Path

import fake_trioformer
import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "ui" / "app.py")
BUTTONS = ("enc_btn", "bert_btn", "gpt_btn", "t5_btn", "cmp_btn", "api_bench_btn")


@pytest.mark.parametrize("mode", ["ok", "down"])
def test_every_tab_runs(mode):
    fake_trioformer.Handler.mode = mode
    srv, url = fake_trioformer.start()
    try:
        at = AppTest.from_file(APP, default_timeout=30)
        at.secrets["API_BASE_URL"] = url
        at.secrets["SUPABASE_URL"] = url
        at.secrets["SUPABASE_ANON_KEY"] = "sb_publishable_test"
        at.run()
        for key in BUTTONS:
            at.button(key=key).click().run()
            assert not at.exception, (key, at.exception)
        at.sidebar.button[0].click().run()
        assert not at.exception
        if mode == "ok":
            assert len(at.metric) >= 12          # both latencies shown for every model
        else:
            assert len(at.metric) == 0           # no numbers or outputs invented when the API is down
            assert any("503" in w.value for w in at.warning)
    finally:
        srv.shutdown()
