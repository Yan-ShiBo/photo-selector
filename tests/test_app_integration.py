import pytest
from pathlib import Path
import app
import backend.runtime as runtime

@pytest.fixture
def client(tmp_path: Path):
    app.app.config["TESTING"] = True
    runtime.SESSION = None
    runtime.JOB = None
    
    # Create some mock images
    (tmp_path / "img1.jpg").write_bytes(b"mock image 1")
    (tmp_path / "img2.jpg").write_bytes(b"mock image 2")
    
    with app.app.test_client() as client:
        yield client, tmp_path

def test_api_status(client):
    c, _ = client
    response = c.get("/api/status")
    assert response.status_code == 200
    data = response.get_json()
    assert "ready" in data

def test_api_scan_workflow(client):
    c, tmp_path = client
    
    # Start a scan
    response = c.post("/api/start", headers={"X-Token": "test"}, json={
        "folder": str(tmp_path),
        "mode": "copy",
        "engine": "fast"
    })
    
    assert response.status_code == 200
    data = response.get_json()
    assert data["ok"] is True
    
    # Check job status
    status_resp = c.get("/api/status")
    status_data = status_resp.get_json()
    assert "job" in status_data

def test_api_status_with_finished_job(client):
    c, tmp_path = client
    
    # Simulating a finished job and active session
    from backend.state import JobState, SessionState
    runtime.JOB = JobState(
        status="done",
        folder=str(tmp_path),
        dry_run=True,
        mode="copy",
        engine="fast",
        prescreen_enabled=True,
        prescreen_strength="standard",
    )
    runtime.SESSION = SessionState(
        folder=str(tmp_path),
        dry_run=True,
        mode="copy",
        engine="fast",
        groups=[],
        threshold_near=10,
        threshold_far=30,
        near_seconds=5,
        prescreen_enabled=True,
        prescreen_strength="standard",
        prescreen_reviewed=False,
        prescreen_rejected=[],
        prescreen_reject_reasons={},
        prescreen_restored=[],
        meta={},
        companions={},
    )
    
    status_resp = c.get("/api/status")
    assert status_resp.status_code == 200
    status_data = status_resp.get_json()
    assert status_data["ready"] is True
    assert "job" not in status_data

def test_api_compare_images(client, monkeypatch):
    c, tmp_path = client
    
    # 1. Setup mock session
    from backend.state import SessionState
    runtime.SESSION = SessionState(
        folder=str(tmp_path),
        dry_run=True,
        mode="copy",
        engine="expert",
        groups=[],
        threshold_near=10,
        threshold_far=30,
        near_seconds=5,
        prescreen_enabled=True,
        prescreen_strength="standard",
        prescreen_reviewed=False,
        prescreen_rejected=[],
        prescreen_reject_reasons={},
        prescreen_restored=[],
        meta={},
        companions={},
        llm_model="ollama:qwen3-vl:8b"
    )
    
    # 2. Mock compare_images
    from pic_selecter import llm_judge
    monkeypatch.setattr(llm_judge, "compare_images", lambda pl, pr, model: f"mock suggestion comparing {pl} and {pr} using {model}")
    
    # 3. Create mock image files
    img_l = tmp_path / "left.jpg"
    img_l.write_bytes(b"left image content")
    img_r = tmp_path / "right.jpg"
    img_r.write_bytes(b"right image content")
    
    # 4. Request comparison
    resp = c.post("/api/compare_images", json={
        "path_left": str(img_l),
        "path_right": str(img_r)
    })
    
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert "mock suggestion" in data["result"]


def test_api_compare_images_rejects_paths_outside_session(client):
    c, tmp_path = client

    from backend.state import SessionState
    runtime.SESSION = SessionState(
        folder=str(tmp_path),
        dry_run=True,
        mode="copy",
        engine="expert",
        groups=[],
        threshold_near=10,
        threshold_far=30,
        near_seconds=5,
        prescreen_enabled=True,
        prescreen_strength="standard",
        prescreen_reviewed=False,
        prescreen_rejected=[],
        prescreen_reject_reasons={},
        prescreen_restored=[],
        meta={},
        companions={},
        llm_model="ollama:qwen3-vl:8b",
    )

    outside = tmp_path.parent / "outside.jpg"
    outside.write_bytes(b"outside")
    inside = tmp_path / "inside.jpg"
    inside.write_bytes(b"inside")

    resp = c.post("/api/compare_images", json={
        "path_left": str(inside),
        "path_right": str(outside),
    })

    assert resp.status_code == 403


def test_api_compare_images_returns_structured_model_error(client, monkeypatch):
    c, tmp_path = client

    from backend.state import SessionState
    runtime.SESSION = SessionState(
        folder=str(tmp_path),
        dry_run=True,
        mode="copy",
        engine="expert",
        groups=[],
        threshold_near=10,
        threshold_far=30,
        near_seconds=5,
        prescreen_enabled=True,
        prescreen_strength="standard",
        prescreen_reviewed=False,
        prescreen_rejected=[],
        prescreen_reject_reasons={},
        prescreen_restored=[],
        meta={},
        companions={},
        llm_model="ollama:qwen3-vl:8b",
    )

    from pic_selecter import llm_judge

    def fail_compare(path_left, path_right, model):
        raise llm_judge.LLMJudgeError("Ollama compare failed")

    monkeypatch.setattr(llm_judge, "compare_images", fail_compare)

    left = tmp_path / "left.jpg"
    right = tmp_path / "right.jpg"
    left.write_bytes(b"left")
    right.write_bytes(b"right")

    resp = c.post("/api/compare_images", json={
        "path_left": str(left),
        "path_right": str(right),
    })

    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is False
    assert data["error"] == "Ollama compare failed"
