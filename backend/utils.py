from __future__ import annotations
import argparse
from pathlib import Path
ARK_KEY_FILE = Path.home() / ".config" / "pic_selecter" / "ark_key"
STATE_FILENAME = ".pic_selecter_state.json"
PIC_DIR = "_pic_selecter"
THUMB_MAX = 1600
WASTE_DIR_NAME = "waste"
import hashlib
import io
import json
import logging
import threading

_JOB_LOG_LOCK = threading.Lock()
JOB_LOG = None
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
from typing import Callable, Optional, Any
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

logger = logging.getLogger("photo-selector")

def _normalize_runtime(value: str | None) -> str:
    runtime = (value or "gpu").strip().lower()
    return runtime if runtime in ("auto", "cpu", "gpu") else "gpu"

def _apply_runtime_selection(runtime: str) -> None:
    runtime = _normalize_runtime(runtime)
    prev = _normalize_runtime(os.environ.get("PIC_SELECTER_RUNTIME"))
    os.environ["PIC_SELECTER_RUNTIME"] = runtime
    if prev != runtime:
        try:
            from pic_selecter import vision
            vision.reset_runtime_state()
        except Exception:
            pass

def winners_dir(folder: str) -> Path:
    return Path(folder) / "winners"

def losers_dir(folder: str) -> Path:
    return Path(folder) / WASTE_DIR_NAME

def legacy_losers_dir(folder: str) -> Path:
    return Path(folder) / "losers"

def waste_path_candidates(folder: str, name: str) -> list[Path]:
    return [losers_dir(folder) / name, legacy_losers_dir(folder) / name]

def pic_dir(folder: str) -> Path:
    return Path(folder) / PIC_DIR

def thumbs_dir(folder: str) -> Path:
    return pic_dir(folder) / "thumbs"

def skipped_log_path(folder: str) -> Path:
    return pic_dir(folder) / "skipped.log"

def state_path(folder: str) -> Path:
    return Path(folder) / STATE_FILENAME

def _mask_key(k: str) -> str:
    """脱敏显示：只露后 4 位。"""
    if not k:
        return ""
    if len(k) <= 4:
        return "*" * len(k)
    return "*" * (len(k) - 4) + k[-4:]

def _load_ark_key_from_file() -> None:
    """启动时调；如果环境变量没设但文件存在，把文件里的 key 设到 os.environ。
    顺序：env var 优先（用户显式 export 的不动），其次文件。"""
    if os.environ.get("ARK_API_KEY"):
        return
    try:
        if ARK_KEY_FILE.exists():
            key = ARK_KEY_FILE.read_text(encoding="utf-8").strip()
            if key:
                os.environ["ARK_API_KEY"] = key
                logger.info(f"已从 {ARK_KEY_FILE} 载入 ARK_API_KEY")
    except OSError as e:
        logger.warning(f"读取 ARK key 文件失败: {e}")

def _save_ark_key_to_file(key: str) -> None:
    """写到 ~/.config/pic_selecter/ark_key，0600 权限。"""
    ARK_KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    ARK_KEY_FILE.write_text(key, encoding="utf-8")
    try:
        os.chmod(ARK_KEY_FILE, 0o600)
    except OSError:
        pass  # Windows 没 chmod，不致命

def setup_logger(folder: Optional[str]) -> None:
    """配置 rotating log handler。folder 变化时移除旧 handler，避免重复。"""
    for h in list(logger.handlers):
        logger.removeHandler(h)
    logger.setLevel(logging.INFO)
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(sh)
    if folder:
        try:
            d = pic_dir(folder)
            d.mkdir(exist_ok=True)
            fh = RotatingFileHandler(d / "log.txt", maxBytes=2_000_000, backupCount=2,
                                     encoding="utf-8")
            fh.setFormatter(logging.Formatter(
                "%(asctime)s %(levelname)s %(message)s"))
            logger.addHandler(fh)
        except Exception as e:
            logger.warning(f"日志文件初始化失败: {e}")

def _open_job_log(folder: str, engine: str, llm_model: Optional[str]) -> Optional[Any]:
    """开启一次任务的专属日志。失败不致命。"""
    global JOB_LOG
    with _JOB_LOG_LOCK:
        # 关掉上一次（如果还在）
        if JOB_LOG is not None:
            try:
                JOB_LOG.close()
            except Exception:
                pass
            JOB_LOG = None
        try:
            from backend.state import JobLogger
            JOB_LOG = JobLogger(folder, engine, llm_model)
            return JOB_LOG
        except Exception as e:
            logger.warning(f"per-job log 初始化失败: {e}")
            return None

def _close_job_log() -> None:
    global JOB_LOG
    with _JOB_LOG_LOCK:
        if JOB_LOG is not None:
            try:
                JOB_LOG.close()
            except Exception:
                pass
            JOB_LOG = None
