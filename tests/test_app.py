"""Every app page runs. Needs only the committed models and reports, so it runs in CI too."""

import pytest

from credit_risk.config import ROOT, path

pytestmark = pytest.mark.skipif(
    not (path("models") / "app_data.parquet").exists(),
    reason="run `python -m credit_risk.pipeline` first",
)


@pytest.mark.parametrize("page", ["streamlit_app.py", *["pages/" + p for p in (
    "2_Portfolio.py", "3_Model_comparison.py", "4_Monitoring.py",
    "5_Production_simulation.py")]])  # fmt: skip
def test_app_pages_run(page, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.syspath_prepend(str(ROOT / "app"))  # so pages can import common.py
    app = AppTest.from_file(str(ROOT / "app" / page), default_timeout=90).run()
    assert not app.exception
    if page == "streamlit_app.py":  # results only appear after the form is submitted
        app.button[0].click().run()
        assert not app.exception
        assert any(m.label == "Expected loss" for m in app.metric)
    if page.endswith("Production_simulation.py"):  # step through every month to the end
        for _ in range(40):
            buttons = [b for b in app.button if b.label.startswith("Next")]
            if buttons[0].disabled:
                break
            buttons[0].click().run()
            assert not app.exception
        assert app.session_state["sim_month"] == "2018-12"
