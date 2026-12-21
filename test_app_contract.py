from pathlib import Path


def test_app_has_single_central_csv_uploader_and_no_sidebar_menu():
    app = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    assert app.count("file_uploader(") == 1
    assert "Competition Demo" in app
    assert "Custom temporal CSV" in app
    assert "with st.sidebar" not in app
    assert 'initial_sidebar_state="collapsed"' in app


def test_competition_workspaces_are_present():
    app = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    for page in ["Pulse Board", "Trend X-Ray", "Spread Map", "Forecast Lab", "Replay Lab", "Model Lab", "Data Studio"]:
        assert page in app


def test_core_product_features_are_exposed():
    app = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    for text in ["Viral DNA", "False-Hype", "What-If Simulator", "Model Ensemble Agreement", "Why Now", "Action Engine", "Model Replay", "Avg early warning"]:
        assert text in app
