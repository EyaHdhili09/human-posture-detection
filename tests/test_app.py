from streamlit.testing.v1 import AppTest

from analysis.mock_data import MOCK_CHOICES


def test_app_runs_in_mock_mode_for_every_posture():
    at = AppTest.from_file("../app/streamlit_app.py", default_timeout=30)
    at.run()
    assert not at.exception
    at.radio[0].set_value("Données simulées").run()
    for posture in MOCK_CHOICES:
        at.selectbox[0].set_value(posture).run()
        assert not at.exception
        expected = "assis" if posture == "assis (face)" else posture
        assert expected.upper() in at.expander[0].label
