from __future__ import annotations

import os
from pathlib import Path
from pic_selecter.grouper import scan_folder, _expert_tool_context, RAW_EXTS

def test_scan_folder_with_raw_companions(tmp_path):
    # Mock some image files
    jpg1 = tmp_path / "IMG_0001.JPG"
    jpg1.write_bytes(b"mock")
    cr2 = tmp_path / "IMG_0001.CR2"
    cr2.write_bytes(b"mock")
    
    jpg2 = tmp_path / "IMG_0002.jpeg"
    jpg2.write_bytes(b"mock")
    dng = tmp_path / "img_0002.dng"
    dng.write_bytes(b"mock")

    heic = tmp_path / "IMG_0003.HEIC"
    heic.write_bytes(b"mock")
    
    ignore_raw = tmp_path / "IMG_0004.ARW"
    ignore_raw.write_bytes(b"mock")
    
    # scan_folder returns list of tuples: [(primary, companions), ...]
    files = scan_folder(str(tmp_path))
    
    # Let's map stem to (primary, companions)
    results = {}
    for primary, companions in files:
        stem = Path(primary).stem.lower()
        results[stem] = {
            "primary": Path(primary).name.lower(),
            "companions": [Path(c).name.lower() for c in companions]
        }
        
    assert "img_0001" in results
    assert results["img_0001"]["primary"] == "img_0001.jpg"
    assert "img_0001.cr2" in results["img_0001"]["companions"]

    assert "img_0002" in results
    assert results["img_0002"]["primary"] == "img_0002.jpeg"
    assert "img_0002.dng" in results["img_0002"]["companions"]

    assert "img_0003" in results
    assert results["img_0003"]["primary"] == "img_0003.heic"

    assert "img_0004" in results
    assert results["img_0004"]["primary"] == "img_0004.arw"

def test_expert_tool_context_has_raw():
    class MockStat:
        st_size = 1000
        st_mtime = 123456
    
    class MockQuality:
        def to_dict(self):
            return {"blur_score": 0.5}

    ctx = _expert_tool_context(
        path="test.JPG",
        companions=["test.CR2"],
        st=MockStat(),
        exif_sum={},
        quality_info=MockQuality(),
        aesthetic=None,
        musiq=None,
        clipiqa=None,
        face_data=[]
    )
    assert ctx["has_raw"] is True
    
    ctx_no_raw = _expert_tool_context(
        path="test.JPG",
        companions=[],
        st=MockStat(),
        exif_sum={},
        quality_info=MockQuality(),
        aesthetic=None,
        musiq=None,
        clipiqa=None,
        face_data=[]
    )
    assert ctx_no_raw["has_raw"] is False
    
    ctx_raw_main = _expert_tool_context(
        path="test.DNG",
        companions=[],
        st=MockStat(),
        exif_sum={},
        quality_info=MockQuality(),
        aesthetic=None,
        musiq=None,
        clipiqa=None,
        face_data=[]
    )
    assert ctx_raw_main["has_raw"] is True


def test_prescreen_session_companions_tracking(tmp_path):
    from backend.pipeline import build_prescreen_session_from_infos
    from pic_selecter.grouper import ImageInfo
    
    info1 = ImageInfo(
        path=str(tmp_path / "IMG_0001.JPG"),
        phash="0" * 16,
        companions=[str(tmp_path / "IMG_0001.CR2")]
    )
    info2 = ImageInfo(
        path=str(tmp_path / "IMG_0002.JPG"),
        phash="0" * 16,
        companions=[]
    )
    
    state = build_prescreen_session_from_infos(
        folder=str(tmp_path),
        dry_run=True,
        mode="copy",
        infos=[info1, info2],
        threshold_near=10,
        threshold_far=6,
        near_seconds=300,
        prescreen_enabled=True,
        prescreen_strength="standard",
    )
    
    assert str(tmp_path / "IMG_0001.JPG") in state.companions
    assert state.companions[str(tmp_path / "IMG_0001.JPG")] == [str(tmp_path / "IMG_0001.CR2")]
    assert str(tmp_path / "IMG_0002.JPG") not in state.companions

