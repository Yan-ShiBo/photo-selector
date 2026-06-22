import pytest
import threading
from pathlib import Path
from backend.state import SessionState, GroupState, save_state, load_state

def test_atomic_save_and_load(tmp_path: Path):
    folder = str(tmp_path)
    state = SessionState(folder=folder, dry_run=True, mode='copy', groups=[GroupState(images=["a.jpg", "b.jpg"])])
    
    save_state(state)
    
    loaded = load_state(folder)
    assert loaded is not None
    assert loaded.folder == folder
    assert len(loaded.groups) == 1
    assert loaded.groups[0].images == ["a.jpg", "b.jpg"]

def test_concurrent_saves(tmp_path: Path):
    folder = str(tmp_path)
    state = SessionState(folder=folder, dry_run=True, mode='copy', groups=[GroupState(images=["init.jpg"])])
    
    exceptions = []
    def worker(i):
        try:
            local_state = SessionState(folder=folder, dry_run=True, mode='copy', groups=[GroupState(images=[f"{i}.jpg"])])
            save_state(local_state)
        except Exception as e:
            exceptions.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(50)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
        
    assert len(exceptions) == 0
    loaded = load_state(folder)
    assert loaded is not None
    assert len(loaded.groups) == 1
    # Depending on which thread finished last, it should be a valid state
    assert loaded.groups[0].images[0].endswith(".jpg")

def test_schema_migration_v6_to_v8(tmp_path: Path):
    import json
    from backend.state import _migrate_state
    
    # Create a mock schema version 6 state dict
    old_data = {
        "schema": 6,
        "folder": str(tmp_path),
        "dry_run": True,
        "mode": "copy",
        "groups": [],
        "companions": {"a.cr2": ["a.jpg"]}
    }
    
    # Run migration
    migrated = _migrate_state(old_data)
    
    # Assert it was upgraded to version 8
    assert migrated["schema"] == 8
    assert migrated["companions"] == {"a.cr2": ["a.jpg"]}
    assert migrated["llm_model"] is None
