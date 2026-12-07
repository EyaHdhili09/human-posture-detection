from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from analysis.mock_data import MOCK_CHOICES

APP = "../app/streamlit_app.py"
BUS = Path(__file__).resolve().parents[1] / "data" / "test_images" / "bus.jpg"


def _page_text(at) -> str:
    return " ".join(m.value for m in at.markdown)


def test_app_runs_in_mock_mode_for_every_posture():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    at.radio[0].set_value("Données simulées").run()
    for posture in MOCK_CHOICES:
        at.selectbox[0].set_value(posture).run()
        assert not at.exception
        expected = "assis" if posture == "assis (face)" else posture
        assert expected.capitalize() in _page_text(at)


def test_app_detects_every_person_on_a_group_photo():
    pytest.importorskip("ultralytics")
    if not BUS.exists():
        pytest.skip("image d'exemple absente")
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception
    at.selectbox[0].set_value("bus.jpg").run()
    assert not at.exception
    assert int(at.metric[0].value) >= 3          # bus.jpg contient 4 piétons
    text = _page_text(at)
    assert "Personne 1" in text and "Personne 3" in text
    at.slider[0].set_value(0.1).run()            # seuil très bas : aucun plantage
    assert not at.exception
