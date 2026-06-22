import importlib
import sys
import types
from pathlib import Path


def import_app_module():
    sys.modules.setdefault("imagehash", types.SimpleNamespace(phash=lambda *args, **kwargs: "0" * 16))
    if "flask" not in sys.modules:
        class FakeFlask:
            def __init__(self, *args, **kwargs):
                self.static_folder = kwargs.get("static_folder", "static")

            def route(self, *args, **kwargs):
                return lambda fn: fn

            def after_request(self, fn):
                return fn

            def before_request(self, fn):
                return fn

            def run(self, *args, **kwargs):
                return None

        sys.modules["flask"] = types.SimpleNamespace(
            Flask=FakeFlask,
            Response=lambda *args, **kwargs: types.SimpleNamespace(headers={}, *args, **kwargs),
            abort=lambda *args, **kwargs: None,
            jsonify=lambda *args, **kwargs: args[0] if args else kwargs,
            request=types.SimpleNamespace(path="/", host="localhost:5057", headers={}, method="GET", args={}),
            send_file=lambda *args, **kwargs: None,
            send_from_directory=lambda *args, **kwargs: None,
        )
    sys.modules.pop("app", None)
    mod = importlib.import_module("app")
    mod.jsonify = lambda *args, **kwargs: args[0] if args else kwargs
    mod.request = types.SimpleNamespace(
        path="/",
        host="localhost:5057",
        headers={},
        method="GET",
        args={},
        get_json=lambda *args, **kwargs: {},
    )
    return mod


def make_info(path: Path, score=80.0, auto_reject=False, reason=None):
    app = import_app_module()
    path.write_bytes(b"fake")
    return app.ImageInfo(
        path=str(path),
        phash="0" * 16,
        size=path.stat().st_size,
        mtime=path.stat().st_mtime,
        exif_summary={"width": 1000, "height": 800, "file_size": path.stat().st_size},
        quality={
            "quality_score": score,
            "flags": ["very_blurry"] if auto_reject else [],
            "auto_reject": auto_reject,
            "reject_reason": reason,
        },
    )


def build_session(tmp_path, raw_groups, enabled=True, strength="standard"):
    app = import_app_module()
    return app.build_session_from_groups(
        str(tmp_path),
        dry_run=True,
        mode="copy",
        raw_groups=raw_groups,
        infos=[info for group in raw_groups for info in group],
        threshold_near=10,
        threshold_far=6,
        near_seconds=300,
        prescreen_enabled=enabled,
        prescreen_strength=strength,
    )


def test_single_auto_rejected_image_goes_to_losers_not_winners(tmp_path):
    bad = make_info(tmp_path / "bad.jpg", score=8, auto_reject=True, reason="严重模糊")

    sess = build_session(tmp_path, [[bad]])

    group = sess.groups[0]
    assert group.finished is True
    assert group.winner is None
    assert group.losers == [bad.path]
    assert group.auto_rejected == [bad.path]
    assert group.auto_reject_reasons[bad.path] == "严重模糊"


def test_prescreen_removes_bad_photos_before_tournament(tmp_path):
    bad = make_info(tmp_path / "bad.jpg", score=5, auto_reject=True, reason="曝光过低")
    good1 = make_info(tmp_path / "good1.jpg", score=72)
    good2 = make_info(tmp_path / "good2.jpg", score=74)

    sess = build_session(tmp_path, [[bad, good1, good2]])

    group = sess.groups[0]
    assert group.finished is False
    assert group.losers == [bad.path]
    assert group.auto_rejected == [bad.path]
    assert group.left == good2.path
    assert group.right == good1.path


def test_standard_prescreen_keeps_survivors_for_pairwise_choice(tmp_path):
    best = make_info(tmp_path / "best.jpg", score=94)
    ok = make_info(tmp_path / "ok.jpg", score=62)
    weak = make_info(tmp_path / "weak.jpg", score=55)

    sess = build_session(tmp_path, [[best, ok, weak]], enabled=True, strength="standard")

    group = sess.groups[0]
    assert group.finished is False
    assert group.left == best.path
    assert group.right == ok.path
    assert group.losers == [weak.path]
    assert group.auto_rejected == [weak.path]
    assert group.auto_selected is False


def test_disabled_prescreen_keeps_original_multi_group_flow(tmp_path):
    bad = make_info(tmp_path / "bad.jpg", score=5, auto_reject=True, reason="严重模糊")
    good = make_info(tmp_path / "good.jpg", score=90)

    sess = build_session(tmp_path, [[bad, good]], enabled=False)

    group = sess.groups[0]
    assert group.finished is False
    assert group.left == good.path
    assert group.right == bad.path
    assert group.losers == []
    assert group.auto_rejected == []


def test_auto_rejected_api_lists_rejected_items(tmp_path):
    app = import_app_module()
    bad = make_info(tmp_path / "bad.jpg", score=8, auto_reject=True, reason="严重模糊")
    app.runtime.SESSION = build_session(tmp_path, [[bad]])

    payload = app.api_auto_rejected()

    assert payload["items"][0]["path"] == bad.path
    assert payload["items"][0]["reason"] == "严重模糊"
    assert payload["items"][0]["restored"] is False


def test_restore_rejected_adds_photo_to_winners_once(tmp_path):
    app = import_app_module()
    bad = make_info(tmp_path / "bad.jpg", score=8, auto_reject=True, reason="严重模糊")
    app.runtime.SESSION = build_session(tmp_path, [[bad]])
    app.request.get_json = lambda *args, **kwargs: {"group_id": app.runtime.SESSION.groups[0].id, "path": bad.path}

    first = app.api_restore_rejected()
    second = app.api_restore_rejected()

    group = app.runtime.SESSION.groups[0]
    assert first["ok"] is True
    assert second["ok"] is True
    assert group.manual_restored == [bad.path]
    assert bad.path in group.extra_winners


def test_confirm_prescreen_marks_session_reviewed(tmp_path):
    app = import_app_module()
    bad = make_info(tmp_path / "bad.jpg", score=8, auto_reject=True, reason="严重模糊")
    app.runtime.SESSION = build_session(tmp_path, [[bad]])

    payload = app.api_confirm_prescreen()

    assert payload["ok"] is True
    assert app.runtime.SESSION.prescreen_reviewed is True


def test_confirm_prescreen_groups_only_passed_and_restored_photos(tmp_path, monkeypatch):
    app = import_app_module()
    bad_drop = make_info(tmp_path / "drop.jpg", score=8, auto_reject=True, reason="严重模糊")
    bad_restore = make_info(tmp_path / "restore.jpg", score=9, auto_reject=True, reason="曝光过低")
    good = make_info(tmp_path / "good.jpg", score=88)
    infos = [bad_drop, bad_restore, good]
    app.runtime.LAST_INFOS = infos
    app.runtime.SESSION = app.build_prescreen_session_from_infos(
        str(tmp_path),
        dry_run=True,
        mode="copy",
        infos=infos,
        threshold_near=10,
        threshold_far=6,
        near_seconds=300,
        prescreen_enabled=True,
        prescreen_strength="standard",
    )
    app.request.get_json = lambda *args, **kwargs: {"group_id": "__prescreen__", "path": bad_restore.path}
    threaded = {}

    class RecordingThread:
        def __init__(self, target, args=(), daemon=None):
            threaded["target"] = target
            threaded["args"] = args
            threaded["daemon"] = daemon

        def start(self):
            threaded["started"] = True

    monkeypatch.setattr(app.threading, "Thread", RecordingThread)

    restored = app.api_restore_rejected()
    confirmed = app.api_confirm_prescreen()

    assert restored["ok"] is True
    assert confirmed["ok"] is True
    assert confirmed["async"] is True
    assert good.path in confirmed["all_paths"]
    assert bad_restore.path in confirmed["all_paths"]
    assert bad_drop.path not in confirmed["all_paths"]
    accepted_infos = threaded["args"][0]
    assert [info.path for info in accepted_infos] == [bad_restore.path, good.path]
    assert threaded["daemon"] is True
    assert threaded["started"] is True
