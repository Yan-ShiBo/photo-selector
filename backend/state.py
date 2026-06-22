from __future__ import annotations
import threading

STATE_LOCK = threading.Lock()
from backend.utils import state_path, pic_dir
import argparse
STATE_SCHEMA = 8
import hashlib
import io
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from dataclasses import asdict, dataclass, field
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable, Optional
from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory
from PIL import Image, ImageOps
from pic_selecter import grouper
from pic_selecter.grouper import (

    CancelledError,
    ImageInfo,
    THRESHOLD_NEAR,
    THRESHOLD_FAR,
    NEAR_SECONDS,
    build_groups,
    group_infos,
)

@dataclass
class GroupState:
    images: list[str]
    pending: list[str] = field(default_factory=list)
    left: Optional[str] = None
    right: Optional[str] = None
    losers: list[str] = field(default_factory=list)
    winner: Optional[str] = None
    # 通过"全要"决定共同获胜的图片（与 winner 一起进 winners/）
    extra_winners: list[str] = field(default_factory=list)
    finished: bool = False
    applied: bool = False
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    move_log: list[dict] = field(default_factory=list)
    auto_rejected: list[str] = field(default_factory=list)
    auto_reject_reasons: dict[str, str] = field(default_factory=dict)
    auto_selected: bool = False
    manual_restored: list[str] = field(default_factory=list)

@dataclass
class SessionState:
    folder: str
    dry_run: bool
    mode: str = "copy"                              # copy | move
    engine: str = "expert"                            # 选片模式
    runtime: str = "gpu"                            # fixed GPU by launcher/UI
    groups: list[GroupState] = field(default_factory=list)
    current_group: int = 0
    threshold_near: int = THRESHOLD_NEAR
    threshold_far: int = THRESHOLD_FAR
    near_seconds: int = NEAR_SECONDS
    prescreen_enabled: bool = True
    prescreen_strength: str = "standard"
    prescreen_reviewed: bool = False
    prescreen_rejected: list[str] = field(default_factory=list)
    prescreen_reject_reasons: dict[str, str] = field(default_factory=dict)
    prescreen_restored: list[str] = field(default_factory=list)
    # 撤销栈：每项 (group_index, group_snapshot_dict)，仅当前未完结组上允许
    undo_stack: list[dict] = field(default_factory=list)
    # 当前组与其它正在使用的图片的 EXIF 摘要（path -> dict）
    meta: dict[str, dict] = field(default_factory=dict)
    # ---- 偏好学习（Wave 3） ----
    # 每次擂台选择都会更新：用户更倾向哪个维度。值是 (winner_value, loser_value) 累积。
    # 用作 AI 候选排序的微调权重。
    pref_decisions: int = 0
    pref_aesthetic_chosen: float = 0.0   # 当美学分高的被选时 += 1
    pref_aesthetic_passed: float = 0.0   # 当美学分高的未被选 += 1
    pref_sharper_chosen: float = 0.0
    pref_sharper_passed: float = 0.0
    pref_brighter_chosen: float = 0.0
    pref_brighter_passed: float = 0.0
    # ---- RAW + JPG 同名配对（v6） ----
    # primary path → 同 stem 同目录的伴随文件（搬运时一起搬，分析时不参与）。
    # 典型：{".../IMG_001.CR2": [".../IMG_001.JPG"]}
    companions: dict[str, list[str]] = field(default_factory=dict)
    llm_model: Optional[str] = None

@dataclass
class JobState:
    """异步分组任务的进度。"""
    folder: str
    dry_run: bool
    mode: str = "copy"
    engine: str = "expert"
    status: str = "pending"  # pending | scanning | hashing | grouping | done | error | cancelled
    done: int = 0
    total: int = 0
    label: str = ""
    error: Optional[str] = None
    skipped: list[tuple[str, str]] = field(default_factory=list)
    started_at: float = 0.0
    finished_at: float = 0.0
    cancel_requested: bool = False
    threshold_near: int = THRESHOLD_NEAR
    threshold_far: int = THRESHOLD_FAR
    near_seconds: int = NEAR_SECONDS
    prescreen_enabled: bool = True
    prescreen_strength: str = "standard"
    face_aware: bool = True
    # 选片模式的本地视觉模型 ID，默认 ollama:qwen3-vl:8b
    llm_model: Optional[str] = None
    # 流式事件——每过一张图后端追加一条，前端 streaming log 用
    recent_events: list[dict] = field(default_factory=list)
    event_seq: int = 0

class JobLogger:
    """一次任务一个日志文件。线程安全。"""

    def __init__(self, folder: str, engine: str, llm_model: Optional[str] = None):
        ts = time.strftime("%Y%m%d-%H%M%S")
        suffix = f"-{engine}"
        if engine == "tycoon" and llm_model:
            # llm_model 可能含 slash 或 dot，用基础名
            safe = "".join(c if c.isalnum() else "_" for c in llm_model)[:40]
            suffix += f"-{safe}"
        self.path = pic_dir(folder) / "jobs" / f"{ts}{suffix}.log"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._fh = open(self.path, "w", encoding="utf-8", buffering=1)  # 行缓冲
        self.closed = False
        self._started_at = time.time()
        self._counts = {"pass": 0, "reject": 0, "fail": 0}

    def header(self, **fields) -> None:
        lines = ["=" * 78, f"Job started  {time.strftime('%Y-%m-%d %H:%M:%S')}"]
        for k, v in fields.items():
            lines.append(f"  {k}: {v}")
        lines.append("=" * 78)
        self.write("\n".join(lines) + "\n")

    def write(self, line: str) -> None:
        if self.closed:
            return
        with self._lock:
            try:
                self._fh.write(line)
                if not line.endswith("\n"):
                    self._fh.write("\n")
            except Exception:
                pass

    def log_image(self, *, name: str, engine: str, ok: bool, reject: bool,
                  reason: Optional[str], quality: Optional[dict],
                  info_extras: Optional[dict] = None) -> None:
        """每张图一行结构化数据，便于 grep 和复盘。"""
        if ok:
            self._counts["pass"] += 1
            verdict = "PASS"
        elif reject:
            self._counts["reject"] += 1
            verdict = f"REJECT[{reason or '?'}]"
        else:
            self._counts["fail"] += 1
            verdict = f"FAIL[{reason or '?'}]"

        ts = time.strftime("%H:%M:%S")
        # 选关键字段输出，省得日志爆炸；engine 不同字段也不同
        q = quality or {}
        parts = [f"score={q.get('quality_score')}"]
        flags = q.get("flags") or []
        if flags:
            parts.append(f"flags={flags}")
        parts.extend([
            f"face_count={q.get('face_count')}",
            f"face_sharp={q.get('face_sharpness')}",
            f"eyes={q.get('eyes_open_score')}",
            f"nima={q.get('aesthetic_score')}",
            f"musiq={q.get('musiq_score')}",
            f"clipiqa={q.get('clipiqa_score')}",
            f"salient={q.get('salient_sharpness')}",
        ])
        if info_extras:
            for k, v in info_extras.items():
                parts.append(f"{k}={v}")
        self.write(f"[{ts}] {verdict:30s} {name:50s} | {' | '.join(parts)}")

    def event(self, kind: str, msg: str) -> None:
        """非每张图事件：scan 开始、能力校验、错误、cancel 等。"""
        ts = time.strftime("%H:%M:%S")
        self.write(f"[{ts}] -- {kind:10s} | {msg}")

    def footer(self, status: str, error: Optional[str] = None,
               extra: Optional[dict] = None) -> None:
        dur = time.time() - self._started_at
        lines = [
            "-" * 78,
            f"Job finished status={status} duration={dur:.1f}s",
            f"  pass={self._counts['pass']}  reject={self._counts['reject']}"
            f"  fail={self._counts['fail']}",
        ]
        if error:
            lines.append(f"  error: {error}")
        if extra:
            for k, v in extra.items():
                lines.append(f"  {k}: {v}")
        lines.append("=" * 78)
        self.write("\n".join(lines) + "\n")

    def close(self) -> None:
        with self._lock:
            if self.closed:
                return
            self.closed = True
            try:
                self._fh.close()
            except Exception:
                pass

def save_state(state: SessionState) -> None:
    with STATE_LOCK:
        data = {
            "schema": STATE_SCHEMA,
            "folder": state.folder,
            "dry_run": state.dry_run,
            "mode": state.mode,
            "engine": state.engine,
            "current_group": state.current_group,
            "threshold_near": state.threshold_near,
            "threshold_far": state.threshold_far,
            "near_seconds": state.near_seconds,
            "prescreen_enabled": state.prescreen_enabled,
            "prescreen_strength": state.prescreen_strength,
            "prescreen_reviewed": state.prescreen_reviewed,
            "prescreen_rejected": state.prescreen_rejected,
            "prescreen_reject_reasons": state.prescreen_reject_reasons,
            "prescreen_restored": state.prescreen_restored,
            "llm_model": state.llm_model,
            "companions": state.companions,
            "groups": [asdict(g) for g in state.groups],
        }
        p = state_path(state.folder)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
        tmp.replace(p)

def _migrate_state(data: dict) -> dict:
    """老版本 state 升级到 STATE_SCHEMA。
    遇到太老的版本直接报错让用户重跑（项目无 git、单 session）。"""
    schema = data.get("schema", 1)
    if schema == STATE_SCHEMA:
        return data
    if schema == 4:
        # v4 → v5: 加预筛字段
        for g in data.get("groups", []):
            g.setdefault("auto_rejected", [])
            g.setdefault("auto_reject_reasons", {})
            g.setdefault("auto_selected", False)
            g.setdefault("manual_restored", [])
        data.setdefault("prescreen_enabled", True)
        data.setdefault("prescreen_strength", "standard")
        data.setdefault("prescreen_reviewed", False)
        data.setdefault("prescreen_rejected", [])
        data.setdefault("prescreen_reject_reasons", {})
        data.setdefault("prescreen_restored", [])
        data["schema"] = 5
        # 继续 fallthrough 升到下一档
        schema = 5
    if schema == 5:
        # v5 → v6: 加 RAW+JPG 配对支持
        data.setdefault("companions", {})
        data["schema"] = 6
        schema = 6
    if schema == 6:
        # v6 → v7: 升级 schema 字段
        data["schema"] = 7
        schema = 7
    if schema == 7:
        data.setdefault("llm_model", None)
        data["schema"] = 8
        return data
    raise ValueError(
        f"state schema {schema} 太旧（仅支持 v4+）。"
        f"请删除 .pic_selecter_state.json 重新跑。"
    )

def load_state(folder: str) -> Optional[SessionState]:
    with STATE_LOCK:
        p = state_path(folder)
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text())
            data = _migrate_state(data)
            groups = [_group_from_dict(g) for g in data["groups"]]
            sess = SessionState(
                folder=data["folder"],
                dry_run=data.get("dry_run", False),
                mode=data.get("mode", "copy"),
                engine=data.get("engine", "expert"),
                groups=groups,
                current_group=data.get("current_group", 0),
                threshold_near=data.get("threshold_near", THRESHOLD_NEAR),
                threshold_far=data.get("threshold_far", THRESHOLD_FAR),
                near_seconds=data.get("near_seconds", NEAR_SECONDS),
                prescreen_enabled=data.get("prescreen_enabled", True),
                prescreen_strength=data.get("prescreen_strength", "standard"),
                prescreen_reviewed=data.get("prescreen_reviewed", False),
                prescreen_rejected=data.get("prescreen_rejected", []),
                prescreen_reject_reasons=data.get("prescreen_reject_reasons", {}),
                prescreen_restored=data.get("prescreen_restored", []),
                llm_model=data.get("llm_model", None),
                undo_stack=[],
                meta={},
                companions=data.get("companions", {}),
            )
            return sess
        except Exception as e:
            logger.exception(f"读取状态失败: {e}")
            return None

def _group_from_dict(g: dict) -> GroupState:
    return GroupState(
        images=g.get("images", []),
        pending=g.get("pending", []),
        left=g.get("left"),
        right=g.get("right"),
        losers=g.get("losers", []),
        winner=g.get("winner"),
        extra_winners=g.get("extra_winners", []),
        finished=g.get("finished", False),
        applied=g.get("applied", False),
        id=g.get("id") or uuid.uuid4().hex,
        move_log=g.get("move_log", []),
        auto_rejected=g.get("auto_rejected", []),
        auto_reject_reasons=g.get("auto_reject_reasons", {}),
        auto_selected=g.get("auto_selected", False),
        manual_restored=g.get("manual_restored", []),
    )

@dataclass
class WatermarkJobState:
    """水印批处理任务的进度。和主 JOB 分开，避免主任务的字段污染。"""
    status: str = "idle"        # idle | running | done | error | cancelled
    done: int = 0
    total: int = 0
    current: str = ""           # 正在处理的文件名
    out_dir: str = ""           # 输出目录
    ok: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)
    error: Optional[str] = None
    started_at: float = 0.0
    finished_at: float = 0.0
    cancel_requested: bool = False
