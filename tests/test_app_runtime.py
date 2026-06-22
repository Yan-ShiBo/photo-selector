import os
from pathlib import Path

import app as app_module


def test_app_main_sets_runtime_env(monkeypatch):
    called = {}

    monkeypatch.setattr(app_module, "setup_logger", lambda folder=None: None)
    monkeypatch.setattr(app_module.threading, "Timer", lambda *args, **kwargs: type("T", (), {"start": lambda self: None})())
    monkeypatch.setattr(app_module.app, "run", lambda **kwargs: called.update(kwargs))
    monkeypatch.setattr(app_module, "SCRIPT_TOKEN", None)
    monkeypatch.setattr(app_module.sys, "argv", ["app.py", "--runtime", "cpu", "--port", "6060", "--no-browser"])

    app_module.main()

    assert os.environ["PIC_SELECTER_RUNTIME"] == "cpu"
    assert called["port"] == 6060


def test_apply_runtime_selection_resets_cached_device(monkeypatch):
    from pic_selecter import vision
    vision._DEVICE = "sentinel"
    monkeypatch.setenv("PIC_SELECTER_RUNTIME", "auto")

    app_module._apply_runtime_selection("cpu")

    assert os.environ["PIC_SELECTER_RUNTIME"] == "cpu"
    assert vision._DEVICE is None


def test_arena_pick_buttons_are_static_and_image_click_zooms():
    root = Path(__file__).resolve().parents[1]
    html = (root / "static" / "index.html").read_text(encoding="utf-8")
    js = (root / "static" / "app.js").read_text(encoding="utf-8")

    assert 'id="btn-pick-left"' in html
    assert 'id="btn-pick-right"' in html
    assert "function ensurePickButtons" not in js
    assert '$("btn-pick-left").addEventListener("click", () => decide("pick-left"))' in js
    assert '$("btn-pick-right").addEventListener("click", () => decide("pick-right"))' in js

    handler = js[js.index("function handleSideClick"):js.index('document.querySelectorAll(".kick-btn")')]
    assert "cycleZoom();" in handler
    assert "decide(" not in handler
