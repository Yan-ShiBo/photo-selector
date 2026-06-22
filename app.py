from __future__ import annotations
import backend.runtime as runtime

import argparse
from backend.state import GroupState, SessionState, JobState, JobLogger, WatermarkJobState, save_state, _migrate_state, load_state, _group_from_dict
from backend.utils import _normalize_runtime, _apply_runtime_selection, winners_dir, losers_dir, legacy_losers_dir, waste_path_candidates, pic_dir, thumbs_dir, skipped_log_path, state_path, _mask_key, _load_ark_key_from_file, _save_ark_key_to_file, setup_logger, _open_job_log, _close_job_log
from backend.pipeline import _meta_entry, _run_watermark_job, _auto_reject_reason, _llm_score, _fatal_flags, reopen_group, build_session_from_groups, _init_group_with_prescreen, _identify_main_subjects, _face_quality_score, _subject_sharpness, apply_group, apply_pending_groups, _quality_score, _init_group_without_prescreen, _run_job, _transfer_main_with_companions, _aesthetic_score, _composite_score, _infos_from_memory_or_cache, _update_session_companions_after_move, build_prescreen_session_from_infos, _ai_pair_score, advance, _record_companion_log, _prescreen_rejections, _do_transfer, kick_side, _unique_target, _quality_flags, _record_skipped
"""本地照片擂台选片工具。

启动:
    python app.py [--port 5057]

打开 http://localhost:5057，在网页里输入要处理的文件夹路径。
"""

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

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except Exception:
    pass


STATE_FILENAME = ".pic_selecter_state.json"
STATE_SCHEMA = 7
PIC_DIR = "_pic_selecter"
THUMB_MAX = 1600
WASTE_DIR_NAME = "waste"

# 可选：用于脚本/curl 访问的 token（默认不开启）
# 设置 PIC_SELECTER_TOKEN 环境变量即启用
SCRIPT_TOKEN = os.environ.get("PIC_SELECTER_TOKEN") or None

# 静态占位图（解码失败时给前端）
_BROKEN_PLACEHOLDER_SVG = """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 480 360'>
<rect width='100%' height='100%' fill='#efeadd'/>
<g transform='translate(240 160)' fill='none' stroke='#cc785c' stroke-width='4' stroke-linecap='round'>
<circle r='44'/><line x1='-22' y1='-22' x2='22' y2='22'/><line x1='22' y1='-22' x2='-22' y2='22'/>
</g>
<text x='50%' y='75%' text-anchor='middle' font-family='-apple-system, sans-serif'
font-size='22' fill='#6b6256'>无法读取</text>
</svg>""".encode("utf-8")






# ---------------- 状态 ----------------







# ---------------- 路径 / 日志 ----------------

















logger = logging.getLogger("pic_selecter")


# ---------------- 火山引擎 API Key 持久化 ----------------
#
# 限制：Python 子进程没法回写父 shell 的环境变量（OS 决定的）。
# 折中方案：UI 录入 → 写本地配置文件 + 立即设到 os.environ → 当前进程生效；
# 下次启动从文件读回设到 os.environ。等价于"网页录入持久化环境变量"。
ARK_KEY_FILE = Path.home() / ".config" / "pic_selecter" / "ark_key"








# 启动期：从文件载入 key（env var 优先）
_load_ark_key_from_file()




# ---------------- 单任务日志（debug 用，每次 /api/start 一个文件） ----------------
#
# 共享 log.txt 跨任务追加，时间一长很难找"这一次跑"的范围。
# 这个 JobLogger 在 /api/start 启动一个新文件，处理完追加 summary 行后关闭。
# 文件名：<folder>/_pic_selecter/jobs/<YYYYMMDD-HHMMSS>-<engine>.log
# 路径暴露给 UI 让用户能在 done 页面下载这个文件。

JOB_LOG: Optional["JobLogger"] = None
_JOB_LOG_LOCK = threading.Lock()








# ---------------- State 持久化 + 迁移 ----------------









AUTO_WIN_MARGIN = {
    # 最佳 vs 第二名差距大于此值 → 整组自动定胜负，无需用户在擂台决定
    "standard": 18.0,
    "aggressive": 10.0,
}

AUTO_KICK_MARGIN = {
    # 最佳 vs 某候选差距大于此值 → 直接淘汰该候选（即使不能整组定胜负）
    # 比 AUTO_WIN_MARGIN 略低：更激进地剔除明显次优，减少擂台轮数
    "standard": 14.0,
    "aggressive": 8.0,
}
































# 不同初筛档位的"相对淘汰"参数：bottom_frac 是组内排名垫底比例，
# min_absolute 是绝对分下限（低于此才考虑否决）。多信号合议（fatal ≥ 2）也是必要条件。
# 组内相对淘汰参数：
# - bottom_frac:   组内排名后 X% 才算 "候选拒"
# - min_absolute:  绝对 composite 分低于此才考虑（避免拒掉整体水平就高的组）
# - min_fatal:     合议要求的 fatal 信号数（low_aesthetic 现在也算 fatal）
# - min_relative_gap: composite 比组内最高低 X% → 即使没硬伤也拒。这是新加的
#                  路径——之前组里都是"美学正常但有强弱差距"的图根本拒不到任何一张。
# - max_keep_score: 即使排名垫底，绝对分 ≥ 此就一律 pass（防止误杀整组都不错的情况）
PRESCREEN_PROFILES = {
    "standard": {
        "bottom_frac": 0.30, "min_absolute": 4.5, "min_fatal": 2,
        # 实测一组连拍图美学融合分 spread 在 14% 上下；阈值卡在 12% 能拒掉
        # 明显垫底的那 1-2 张，又不会误杀 spread 小（≤10%）的优质组
        "min_relative_gap": 0.12, "max_keep_score": 6.8,
    },
    "aggressive": {
        "bottom_frac": 0.50, "min_absolute": 5.5, "min_fatal": 1,
        # 进阶档：8% 差距就算"明显落后"，拒得更狠
        "min_relative_gap": 0.08, "max_keep_score": 7.5,
    },
}
# 前端用 "advanced"；alias 防止 .get("advanced") 静默 fallback 到 standard。
PRESCREEN_PROFILES["advanced"] = PRESCREEN_PROFILES["aggressive"]










# ---------------- 选片逻辑 ----------------





# ---------------- apply_group ----------------















# ---------------- 图片读取 / 缩略图缓存 ----------------

def _safe_open_image(path: Path) -> Optional[Image.Image]:
    """打开并返回 PIL Image（已 verify）。失败返回 None。

    RAW 文件（grouper.RAW_EXTS）优先使用同目录下的 companion 图片，
    无 companion 则走 rawpy.extract_thumb() 提取内嵌 JPEG——
    用户访问 /api/image?path=xxx.cr2 时仍能看到缩略图。
    """
    suffix = path.suffix.lower()
    try:
        from pic_selecter.grouper import RAW_EXTS
    except Exception:
        RAW_EXTS = set()
    if suffix in RAW_EXTS:
        # 优先寻找同名同目录的 JPG / JPEG / PNG companion，直接载入以提升性能并节省内存/CPU开销
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
            cand = path.with_suffix(ext)
            if cand.is_file():
                try:
                    with Image.open(cand) as probe:
                        probe.verify()
                    img = Image.open(cand)
                    img.load()
                    return img
                except Exception:
                    pass
        try:
            import rawpy
            with rawpy.imread(str(path)) as raw:
                thumb = raw.extract_thumb()
            if thumb.format == rawpy.ThumbFormat.JPEG:
                img = Image.open(io.BytesIO(thumb.data))
                img.load()
                return img
            if thumb.format == rawpy.ThumbFormat.BITMAP:
                return Image.fromarray(thumb.data)
        except Exception:
            return None
        return None
    try:
        with Image.open(path) as probe:
            probe.verify()  # 只做语法验证
        img = Image.open(path)
        img.load()
        return img
    except Exception:
        return None


def _thumb_cache_key(rel: str, mtime: float, size: int, max_side: int) -> str:
    s = f"{rel}|{int(mtime * 1000)}|{size}|{max_side}".encode("utf-8")
    return hashlib.sha1(s).hexdigest()


# ---------------- Flask ----------------

app = Flask(__name__, static_folder="static", static_url_path="/static")
LOCK = runtime.LOCK
# Phase 4 预览阶段保留的 infos（任务完成后可重新分组而不重哈希）

# 异步分组进度（confirm_prescreen 启动后台线程，前端轮询进度）
_GROUPING: dict = {
    "status": "idle",     # idle | running | done | error
    "groups": [],         # 逐个追加的组信息 [{id, size, samples, ...}]
    "all_paths": [],      # 全部照片路径（strip 用）
    "total": 0,
    "multi": 0,
    "error": None,
}


@app.after_request
def _no_cache_static(resp):
    """前端三件套不让浏览器缓存，避免 token bug 这种"304 拿旧版"的坑。"""
    if request.path == "/" or request.path.startswith("/static/"):
        resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        resp.headers["Pragma"] = "no-cache"
        resp.headers["Expires"] = "0"
    return resp


@app.before_request
def _security_check():
    """本地访问保护：依赖浏览器 Origin/Referer 检查，挡 DNS rebinding 与外部脚本。

    放行规则（任一满足即放行）：
    - 静态资源 / 首页
    - Origin/Referer 在 allowed_origins 内
    - 配置了 SCRIPT_TOKEN 且请求带正确 token
    - 没有 Origin 也没有 Referer 的纯 GET（如用户复制图片 URL 到新 tab）
    """
    if app.config.get("TESTING"):
        return None
    if request.path == "/" or request.path.startswith("/static/"):
        return None

    host = request.host
    port = host.rsplit(":", 1)[-1] if ":" in host else ""
    allowed_origins = set()
    if port:
        allowed_origins |= {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
    allowed_origins.add(f"http://{host}")

    origin = request.headers.get("Origin", "")
    referer = request.headers.get("Referer", "")

    if origin:
        if origin in allowed_origins:
            return None
        return jsonify({"error": "forbidden origin"}), 403

    if referer:
        try:
            from urllib.parse import urlparse
            u = urlparse(referer)
            if f"{u.scheme}://{u.netloc}" in allowed_origins:
                return None
        except Exception:
            pass
        return jsonify({"error": "forbidden referer"}), 403

    # 没 Origin / Referer：脚本访问。允许 GET 只读，拒绝修改请求。
    if SCRIPT_TOKEN:
        tok = request.headers.get("X-Token") or request.args.get("token")
        if tok == SCRIPT_TOKEN:
            return None

    if request.method == "GET":
        return None
    return jsonify({"error": "POST 需要浏览器 Origin 或 X-Token"}), 403


def _serialize_image_meta(path: Optional[str]) -> Optional[dict]:
    if not path or runtime.SESSION is None:
        return None
    return runtime.SESSION.meta.get(path)


def _members_for(group: GroupState) -> list[dict]:
    """组内每张图的状态。"""
    out = []
    loser_set = set(group.losers)
    extra_set = set(group.extra_winners)
    pending_set = set(group.pending)
    for p in group.images:
        if p == group.left:
            status = "current-left"
        elif p == group.right:
            status = "current-right"
        elif p in loser_set:
            status = "loser"
        elif p in extra_set:
            status = "winner"
        elif p in pending_set:
            status = "pending"
        elif p == group.winner and group.finished:
            status = "winner"
        else:
            status = "pending"
        out.append({"path": p, "name": Path(p).name, "status": status})
    return out


def _group_best_path(g: GroupState) -> Optional[str]:
    """qwen3:14b 认为最值得优先比较/保留的路径。"""
    if runtime.SESSION is None or not g.images:
        return None
    best_path: Optional[str] = None
    best_score = -1.0
    for p in g.images:
        m = runtime.SESSION.meta.get(p) or {}
        s = m.get("llm_score")
        if s is None:
            detail = m.get("llm_detail") or {}
            if isinstance(detail, dict):
                s = detail.get("quality_score")
        if s is None:
            s = m.get("quality_score")
        if s is None:
            continue
        try:
            s = float(s)
        except (TypeError, ValueError):
            continue
        if s > best_score:
            best_score = s
            best_path = p
    return best_path


def _group_earliest_dt(g: GroupState) -> Optional[str]:
    if runtime.SESSION is None or not g.images:
        return None
    dts = []
    for p in g.images:
        dt = (runtime.SESSION.meta.get(p) or {}).get("datetime")
        if dt:
            dts.append(dt)
    return min(dts) if dts else None


def _serialize_group(g: GroupState, idx: int) -> dict:
    decided = len(g.losers) + len(g.extra_winners)
    can_undo = bool(runtime.SESSION and runtime.SESSION.undo_stack
                    and runtime.SESSION.undo_stack[-1]["group_index"] == idx)
    return {
        "best_path": _group_best_path(g),
        "earliest_dt": _group_earliest_dt(g),
        "index": idx,
        "id": g.id,
        "id_short": g.id[:6] if g.id else "",
        "total_images": len(g.images),
        "decided": decided,
        "remaining_in_group": (1 if g.left else 0) + (1 if g.right else 0) + len(g.pending),
        "left": g.left,
        "right": g.right,
        "left_meta": _serialize_image_meta(g.left),
        "right_meta": _serialize_image_meta(g.right),
        "members": _members_for(g),
        "next_preload": g.pending[0] if g.pending else None,
        "pending_count": len(g.pending),
        "loser_count": len(g.losers),
        "winner": g.winner,
        "finished": g.finished,
        "applied": g.applied,
        "can_undo": can_undo,
    }


def _job_event(name: str, path: str, info, reason) -> None:
    """每过一张图 grouper 调一次：把简要事件塞进 runtime.JOB.recent_events 给前端流式 log。

    事件 schema：
        {
          seq, name, path, ok, reject, reason, verdict,
          engine: str,
          shutter, aperture, iso,                     # EXIF
          signals: [{kind, label, value}, ...],       # 按 engine 各自给 3 列
        }

    fast 信号列：hash / color / orb
    expert 信号列：dino / 美学三联 (NIMA·MUSIQ·CLIP) / face
    tycoon 信号列：dino / LLM 判定·理由 / face
    """
    if runtime.JOB is None:
        return
    q = (info.quality if info is not None else None) or {}
    auto_reject = bool(q.get("auto_reject"))
    rej_reason = q.get("reject_reason") if auto_reject else None
    exif = (info.exif_summary if info is not None else None) or {}
    engine = runtime.JOB.engine

    if info is None:
        signals = [
            {"kind": "skip", "label": "—", "value": "—"},
            {"kind": "skip", "label": "—", "value": "—"},
            {"kind": "skip", "label": "—", "value": "—"},
        ]
    else:
        dv = getattr(info, "dinov2", None)
        dino_val = "已建" if dv is not None else "缺失"
        aes = getattr(info, "aesthetic_score", None)
        musiq = getattr(info, "musiq_score", None)
        clip = getattr(info, "clipiqa_score", None)
        parts = []
        if aes is not None: parts.append(f"美{aes:.1f}")
        if musiq is not None: parts.append(f"质{musiq:.0f}")
        if clip is not None: parts.append(f"调{clip:.2f}")
        aes_val = "·".join(parts) if parts else "缺失"
        verdict_llm = getattr(info, "llm_verdict", None) or q.get("llm_verdict")
        reason_llm = getattr(info, "llm_reason", None) or q.get("llm_reason") or ""
        score_llm = getattr(info, "llm_score", None) or q.get("llm_score")
        if verdict_llm:
            try:
                score_txt = f"{float(score_llm):.0f}" if score_llm is not None else "—"
            except (TypeError, ValueError):
                score_txt = "—"
            llm_val = f"{verdict_llm.upper()} · {score_txt} · {reason_llm}" if reason_llm else verdict_llm.upper()
        else:
            llm_val = "等待 qwen"
        fe = getattr(info, "face_embeddings", None) or []
        face_val = f"脸×{len(fe)}" if fe else "无脸"
        signals = [
            {"kind": "dino", "label": "工具", "value": f"{dino_val} · {aes_val}"},
            {"kind": "llm", "label": "qwen", "value": llm_val},
            {"kind": "face", "label": "脸", "value": face_val},
        ]

    if info is None:
        verdict = "无法读取"
    elif auto_reject:
        verdict = f"拒：{rej_reason}" if rej_reason else "拒"
    else:
        verdict = "通过"

    runtime.JOB.event_seq += 1
    item = {
        "seq": runtime.JOB.event_seq,
        "name": name,
        "path": path,
        "engine": engine,
        "ok": (info is not None) and (not auto_reject),
        "reject": auto_reject,
        "reason": rej_reason if auto_reject else (reason if info is None else None),
        "shutter": exif.get("shutter"),
        "aperture": exif.get("aperture"),
        "iso": exif.get("iso"),
        "signals": signals,
        "verdict": verdict,
    }
    runtime.JOB.recent_events.append(item)
    if len(runtime.JOB.recent_events) > 60:
        runtime.JOB.recent_events = runtime.JOB.recent_events[-60:]

    # 详细 per-image 日志，写入 log.txt 用于复盘分析
    if info is None:
        logger.info(f"[{engine}] PHOTO {name} | LOAD_FAIL: {reason or '未知'}")
    else:
        flags = q.get("flags") or []
        score = q.get("quality_score")
        extra = (
            f"face_count={q.get('face_count')} "
            f"face_sharp={q.get('face_sharpness')} "
            f"eyes={q.get('eyes_open_score')} "
            f"nima={q.get('aesthetic_score')} "
            f"musiq={q.get('musiq_score')} "
            f"clipiqa={q.get('clipiqa_score')} "
            f"sharp={q.get('blur_score')} "
            f"salient={q.get('salient_sharpness')}"
        )
        verdict_log = f"REJECT[{rej_reason}]" if auto_reject else "PASS"
        logger.info(
            f"[{engine}] PHOTO {name} | {verdict_log} | "
            f"score={score} flags={flags} | {extra}"
        )

    # 也写到 per-job log（如果开了）
    if JOB_LOG is not None:
        JOB_LOG.log_image(
            name=name,
            engine=engine,
            ok=(info is not None) and (not auto_reject),
            reject=auto_reject,
            reason=rej_reason if auto_reject else (reason if info is None else None),
            quality=q if info is not None else None,
            info_extras=(
                {
                    "shutter": exif.get("shutter"),
                    "aperture": exif.get("aperture"),
                    "iso": exif.get("iso"),
                }
                if info is not None else None
            ),
        )


def _job_progress(done: int, total: int, label: str) -> None:
    if runtime.JOB is None:
        return
    runtime.JOB.done = done
    runtime.JOB.total = total
    runtime.JOB.label = label


def _cancel_check() -> bool:
    return runtime.JOB is not None and runtime.JOB.cancel_requested


# _record_skipped 已移至 backend/pipeline.py








# ---------------- API ----------------

@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/ark_key", methods=["GET"])
def api_ark_key_status():
    """返回 Ark API Key 当前状态——给 UI 决定显示"已配置/未配置"。"""
    key = os.environ.get("ARK_API_KEY", "")
    if not key:
        return jsonify({"configured": False, "source": None, "masked": None})
    # source: env 表示来自用户 export；file 表示我们存的；优先级 env > file
    source = "file" if ARK_KEY_FILE.exists() and ARK_KEY_FILE.read_text(encoding="utf-8").strip() == key else "env"
    return jsonify({
        "configured": True,
        "source": source,
        "masked": _mask_key(key),
    })


@app.route("/api/ark_key", methods=["POST"])
def api_ark_key_set():
    """前端录入 API Key：写到本地配置文件 + 设到 os.environ + 测试连通性。
    失败（包括 Ark 拒绝认证）→ 返回错误，不保存到文件。"""
    data = request.get_json(force=True) or {}
    key = (data.get("key") or "").strip()
    if not key:
        return jsonify({"error": "key 不能为空"}), 400
    # 先临时设 os.environ 测试一下；通过了再写文件
    prev = os.environ.get("ARK_API_KEY")
    os.environ["ARK_API_KEY"] = key
    try:
        from pic_selecter import llm_judge
        # 强制重新建客户端（旧的可能是用空 key 创的）
        llm_judge._CLIENT = None
        llm_judge._MODELS_CACHE = {"at": 0.0, "data": None}
        models = llm_judge.list_ark_models()
        if not models:
            raise RuntimeError("Ark 账号无可用的 Seed 系列视觉模型，请到火山引擎控制台开通后重试")
    except Exception as e:
        # 回滚
        if prev is None:
            os.environ.pop("ARK_API_KEY", None)
        else:
            os.environ["ARK_API_KEY"] = prev
        try:
            from pic_selecter import llm_judge
            llm_judge._CLIENT = None
        except Exception:
            pass
        return jsonify({"error": f"验证失败：{type(e).__name__}: {e}"}), 400
    # 通过 → 写文件
    try:
        _save_ark_key_to_file(key)
    except OSError as e:
        return jsonify({"error": f"key 已生效但持久化失败：{e}", "masked": _mask_key(key)}), 200
    logger.info(f"Ark API Key 已更新，{len(models)} 个 Seed 模型可用")
    return jsonify({
        "ok": True,
        "masked": _mask_key(key),
        "model_count": len(models),
    })


@app.route("/api/ark_key", methods=["DELETE"])
def api_ark_key_clear():
    """清除 API Key：删本地文件 + 从 os.environ 移除。"""
    os.environ.pop("ARK_API_KEY", None)
    try:
        if ARK_KEY_FILE.exists():
            ARK_KEY_FILE.unlink()
    except OSError as e:
        return jsonify({"error": f"删除 key 文件失败: {e}"}), 500
    try:
        from pic_selecter import llm_judge
        llm_judge._CLIENT = None
        llm_judge._MODELS_CACHE = {"at": 0.0, "data": None}
    except Exception:
        pass
    return jsonify({"ok": True})


@app.route("/api/llm_models", methods=["GET"])
def api_llm_models():
    """土豪模式：列出本地 Ollama + 可选 Ark 视觉模型，供前端 select。"""
    try:
        from pic_selecter import llm_judge
        models = llm_judge.list_models()
    except Exception as e:
        return jsonify({"error": str(e), "models": []}), 502
    return jsonify(models)


@app.route("/api/job_log", methods=["GET"])
def api_job_log():
    """列出当前 runtime.SESSION 文件夹下所有 per-job 日志，按时间倒序。
    带 ?name=... 时直接返回那个文件的内容。"""
    if runtime.SESSION is None:
        return jsonify({"error": "no session"}), 400
    jobs_dir = pic_dir(runtime.SESSION.folder) / "jobs"
    if not jobs_dir.exists():
        return jsonify({"logs": []})

    name = request.args.get("name", "").strip()
    if name:
        # 安全：只接受 jobs/ 目录里的简单文件名
        if "/" in name or ".." in name or not name.endswith(".log"):
            return jsonify({"error": "非法文件名"}), 400
        target = jobs_dir / name
        if not target.exists():
            return jsonify({"error": "文件不存在"}), 404
        try:
            content = target.read_text(encoding="utf-8")
        except OSError as e:
            return jsonify({"error": str(e)}), 500
        return Response(content, mimetype="text/plain; charset=utf-8")

    files = sorted(jobs_dir.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    return jsonify({
        "logs": [
            {
                "name": f.name,
                "size": f.stat().st_size,
                "mtime": f.stat().st_mtime,
            } for f in files[:50]
        ],
    })


@app.route("/api/llm_concurrency", methods=["GET"])
def api_llm_concurrency():
    """诊断：返回当前自适应限速器允许的并发数。
    任务跑的时候可以轮询这个看 limiter 有没有因为 429 被压低。"""
    try:
        from pic_selecter import llm_judge
        return jsonify({"limit": llm_judge.current_concurrency()})
    except Exception as e:
        return jsonify({"error": str(e), "limit": None}), 500


@app.route("/api/start", methods=["POST"])
def api_start():
    data = request.get_json(force=True)
    folder = (data.get("folder") or "").strip()
    engine_runtime = _normalize_runtime(data.get("runtime"))
    dry_run = bool(data.get("dry_run", False))
    wipe_cache = bool(data.get("wipe_cache", False))
    mode = data.get("mode", "copy")
    if mode not in ("copy", "move"):
        mode = "copy"
    # photo-selector 现在只有一个统一的选片模式。
    engine = "expert"
    llm_model = (data.get("llm_model") or "").strip() or None
    if not llm_model:
        from pic_selecter import llm_judge
        llm_model = llm_judge.DEFAULT_EXPERT_VISION_MODEL
    threshold_near = int(data.get("threshold_near", THRESHOLD_NEAR))
    threshold_far = int(data.get("threshold_far", THRESHOLD_FAR))
    near_seconds = int(data.get("near_seconds", NEAR_SECONDS))
    prescreen_enabled = bool(data.get("prescreen_enabled", True))
    prescreen_strength = data.get("prescreen_strength", "standard")
    # 前端历史上发过两个值：早期是 "aggressive"、后来改成 "advanced"。
    # 两个都接住兜底，谁也别再被静默打回 standard。
    if prescreen_strength == "aggressive":
        prescreen_strength = "advanced"
    if prescreen_strength not in ("standard", "advanced"):
        prescreen_strength = "standard"
    face_aware = bool(data.get("face_aware", True))

    if not folder:
        return jsonify({"error": "请填写文件夹路径"}), 400
    folder = str(Path(folder).expanduser().resolve())
    if not Path(folder).is_dir():
        return jsonify({"error": f"目录不存在: {folder}"}), 400
    with LOCK:
        if runtime.JOB and runtime.JOB.status in ("pending", "checking", "scanning", "hashing", "grouping"):
            return jsonify({"error": "已有任务在跑，请稍候"}), 409

        _apply_runtime_selection(engine_runtime)
        # 一次性运行：始终全新开始，不读旧 state，不复用缓存。
        # 旧的 state.json / winners / waste 由 _run_job 里的 _wipe_caches 清掉。
        runtime.JOB = JobState(
            folder=folder, dry_run=dry_run, mode=mode, engine=engine,
            status="pending",
            threshold_near=threshold_near, threshold_far=threshold_far,
            near_seconds=near_seconds, prescreen_enabled=prescreen_enabled,
            prescreen_strength=prescreen_strength,
            face_aware=face_aware,
            llm_model=llm_model,
        )
        runtime.SESSION = None

    t = threading.Thread(
        target=_run_job,
        args=(folder, dry_run, mode, wipe_cache,
              threshold_near, threshold_far, near_seconds,
              prescreen_enabled, prescreen_strength, face_aware, engine,
              llm_model),
        daemon=True,
    )
    t.start()
    return jsonify({"ok": True})


@app.route("/api/reset_session", methods=["POST"])
def api_reset_session():
    """完全重置：中止运行中的任务、清空 runtime.SESSION/runtime.LAST_INFOS。
    用户从任意页面"回主页"时调用——不动磁盘文件（winners/waste 已搬的留着）。"""
    # 1. 中止 runtime.JOB（如果还在跑）
    if runtime.JOB is not None and runtime.JOB.status in ("pending", "scanning", "hashing", "grouping", "checking"):
        runtime.JOB.cancel_requested = True
        runtime.JOB.status = "cancelled"
        runtime.JOB.label = "用户重置"
        runtime.JOB.finished_at = time.time()
        if JOB_LOG is not None:
            JOB_LOG.event("RESET", "用户回主页，任务取消")
    # 2. 清 runtime.SESSION & runtime.LAST_INFOS
    with LOCK:
        runtime.SESSION = None
        runtime.LAST_INFOS = None
    return jsonify({"ok": True})


@app.route("/api/cancel_job", methods=["POST"])
def api_cancel_job():
    """中止当前任务。幂等友好：runtime.JOB 不在（已结束/服务重启）也返回 ok，
    因为"停止处理"的意图在那种情况下天然已满足。"""
    if runtime.JOB is None:
        return jsonify({"ok": True, "note": "no active job"})
    if runtime.JOB.status not in ("pending", "scanning", "hashing", "grouping", "checking"):
        # 已经是 done / error / cancelled —— 视为已停止
        return jsonify({"ok": True, "note": f"job already {runtime.JOB.status}"})
    runtime.JOB.cancel_requested = True
    # 立刻把状态翻成 cancelled，前端轮询能马上感知到。
    # 后台 worker 线程仍然会把已经在跑的图片处理完（无法强制中断），但
    # _run_job 的 except CancelledError 路径会跳过分组步骤、不发布结果。
    runtime.JOB.status = "cancelled"
    runtime.JOB.label = "已取消"
    runtime.JOB.finished_at = time.time()
    if JOB_LOG is not None:
        JOB_LOG.event("CANCEL", "用户请求中止")
    return jsonify({"ok": True})


@app.route("/api/job")
def api_job():
    if runtime.JOB is None:
        return jsonify({"status": "idle"})
    # 前端可传 since=N 拉增量；默认给最近 30 条
    try:
        since = int(request.args.get("since", "0"))
    except ValueError:
        since = 0
    events = [e for e in runtime.JOB.recent_events if e.get("seq", 0) > since][-30:]
    rejected_total = sum(1 for e in runtime.JOB.recent_events if e.get("reject"))
    return jsonify({
        "status": runtime.JOB.status,
        "folder": runtime.JOB.folder,
        "dry_run": runtime.JOB.dry_run,
        "mode": runtime.JOB.mode,
        "engine": runtime.JOB.engine,
        "prescreen_enabled": runtime.JOB.prescreen_enabled,
        "prescreen_strength": runtime.JOB.prescreen_strength,
        "done": runtime.JOB.done,
        "total": runtime.JOB.total,
        "label": runtime.JOB.label,
        "error": runtime.JOB.error,
        "skipped_count": len(runtime.JOB.skipped),
        "skipped_sample": [
            {"path": p, "reason": r} for p, r in runtime.JOB.skipped[:8]
        ],
        "elapsed": (runtime.JOB.finished_at or time.time()) - (runtime.JOB.started_at or time.time()),
        "events": events,
        "event_seq": runtime.JOB.event_seq,
        "rejected_running": rejected_total,
    })


@app.route("/api/status")
def api_status():
    if runtime.JOB and runtime.JOB.status not in ("done", "error", "cancelled"):
        from dataclasses import asdict
        return jsonify({
            "ready": False,
            "job": asdict(runtime.JOB)
        })
    if runtime.SESSION is None:
        return jsonify({"ready": False})
    finished = sum(1 for g in runtime.SESSION.groups if g.finished)
    winners = sum((1 if g.winner else 0) + len(g.extra_winners) for g in runtime.SESSION.groups)
    losers = sum(len(g.losers) for g in runtime.SESSION.groups)
    image_count = sum(len(g.images) for g in runtime.SESSION.groups)
    if image_count == 0 and (runtime.SESSION.prescreen_rejected or not runtime.SESSION.prescreen_reviewed):
        image_count = len(_infos_from_memory_or_cache(runtime.SESSION.folder))
    auto_rejected = (
        len(runtime.SESSION.prescreen_rejected) or
        sum(len(g.auto_rejected) for g in runtime.SESSION.groups)
    )
    auto_restored = (
        len(runtime.SESSION.prescreen_restored) or
        sum(len(g.manual_restored) for g in runtime.SESSION.groups)
    )
    multi = sum(1 for g in runtime.SESSION.groups if len(g.images) > 1)
    finished_multi = sum(1 for g in runtime.SESSION.groups
                         if g.finished and len(g.images) > 1)
    unfinished = len(runtime.SESSION.groups) - finished
    selection_started = (
        runtime.SESSION.current_group > 0 or
        any(g.finished and len(g.images) > 1 and not g.auto_selected for g in runtime.SESSION.groups)
    )
    return jsonify({
        "ready": True,
        "folder": runtime.SESSION.folder,
        "dry_run": runtime.SESSION.dry_run,
        "mode": runtime.SESSION.mode,
        "engine": runtime.SESSION.engine,
        "total_groups": len(runtime.SESSION.groups),
        "image_count": image_count,
        "multi_groups": multi,
        "finished_groups": finished,
        # 仅"需决策的组"里已决定的数量；前端进度条用这个，不会被
        # 单图组反悔(reopen)拖累
        "finished_multi_groups": finished_multi,
        "winner_count": winners,
        "loser_count": losers,
        "current_group": runtime.SESSION.current_group,
        "unfinished_groups": unfinished,
        "threshold_near": runtime.SESSION.threshold_near,
        "threshold_far": runtime.SESSION.threshold_far,
        "near_seconds": runtime.SESSION.near_seconds,
        "prescreen_enabled": runtime.SESSION.prescreen_enabled,
        "prescreen_strength": runtime.SESSION.prescreen_strength,
        "prescreen_reviewed": runtime.SESSION.prescreen_reviewed,
        "prescreen_auto_rejected_count": auto_rejected,
        "prescreen_restored_count": auto_restored,
        "prescreen_pending_count": max(0, auto_rejected - auto_restored),
        "selection_started": selection_started,
        # 偏好学习：让前端在擂台里给"AI 建议"加一句"与近期选择一致"
        "preferences": {
            "decisions": runtime.SESSION.pref_decisions,
            "aesthetic_chosen": runtime.SESSION.pref_aesthetic_chosen,
            "aesthetic_passed": runtime.SESSION.pref_aesthetic_passed,
            "sharper_chosen": runtime.SESSION.pref_sharper_chosen,
            "sharper_passed": runtime.SESSION.pref_sharper_passed,
            "brighter_chosen": runtime.SESSION.pref_brighter_chosen,
            "brighter_passed": runtime.SESSION.pref_brighter_passed,
        },
    })


def _skip_finished_locked() -> None:
    while (runtime.SESSION.current_group < len(runtime.SESSION.groups)
           and runtime.SESSION.groups[runtime.SESSION.current_group].finished):
        runtime.SESSION.current_group += 1


def _validate_current_pair_locked() -> None:
    """派发前预检 left/right：解码失败的自动入 losers，从 pending 补一张。"""
    if runtime.SESSION is None:
        return
    while runtime.SESSION.current_group < len(runtime.SESSION.groups):
        g = runtime.SESSION.groups[runtime.SESSION.current_group]
        if g.finished:
            runtime.SESSION.current_group += 1
            continue
        changed = False
        for side in ("left", "right"):
            p = getattr(g, side)
            if not p:
                continue
            if not _decode_ok(p):
                _record_skipped(runtime.SESSION.folder, [(p, "decode_error_at_dispatch")])
                g.losers.append(p)
                setattr(g, side, None)
                changed = True
        if changed:
            if g.pending and g.left is None:
                g.left = g.pending.pop(0)
            if g.pending and g.right is None:
                g.right = g.pending.pop(0)
            if not g.pending:
                if g.left and not g.right:
                    g.winner = g.left
                    g.finished = True
                elif g.right and not g.left:
                    g.winner = g.right
                    g.finished = True
                elif not g.left and not g.right:
                    g.finished = True
            if g.finished:
                apply_group(g, runtime.SESSION.folder, runtime.SESSION.dry_run, runtime.SESSION.mode, runtime.SESSION)
                runtime.SESSION.current_group += 1
                save_state(runtime.SESSION)
                continue
            save_state(runtime.SESSION)
        break


def _decode_ok(path: str) -> bool:
    """擂台两边的图能否解码。RAW 走 rawpy 内嵌预览的可用性判断。"""
    try:
        from pic_selecter.grouper import RAW_EXTS
    except Exception:
        RAW_EXTS = set()
    if Path(path).suffix.lower() in RAW_EXTS:
        try:
            import rawpy
            with rawpy.imread(path) as raw:
                raw.extract_thumb()  # 只验证能取出，不真展开成图
            return True
        except Exception:
            return False
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


@app.route("/api/group")
def api_group():
    if runtime.SESSION is None:
        return jsonify({"error": "no session"}), 400
    with LOCK:
        _skip_finished_locked()
        _validate_current_pair_locked()
        if runtime.SESSION.current_group >= len(runtime.SESSION.groups):
            return jsonify({"done": True})
        g = runtime.SESSION.groups[runtime.SESSION.current_group]
        return jsonify({"done": False, "group": _serialize_group(g, runtime.SESSION.current_group)})


def _push_undo_locked() -> None:
    g = runtime.SESSION.groups[runtime.SESSION.current_group]
    runtime.SESSION.undo_stack.append({
        "group_index": runtime.SESSION.current_group,
        "snapshot": asdict(g),
    })
    if len(runtime.SESSION.undo_stack) > 50:
        runtime.SESSION.undo_stack = runtime.SESSION.undo_stack[-50:]


def _finalize_group_locked() -> None:
    g = runtime.SESSION.groups[runtime.SESSION.current_group]
    save_state(runtime.SESSION)  # 先把 advance 后的状态落盘
    if g.finished:
        result = apply_group(g, runtime.SESSION.folder, runtime.SESSION.dry_run, runtime.SESSION.mode, runtime.SESSION)
        if result.get("failed"):
            for f in result["failed"]:
                logger.warning(f"apply 失败 {f['path']}: {f['reason']}")
        finished_idx = runtime.SESSION.current_group
        runtime.SESSION.current_group += 1
        runtime.SESSION.undo_stack = [u for u in runtime.SESSION.undo_stack
                              if u["group_index"] != finished_idx]
    save_state(runtime.SESSION)


def _record_preference(left_path: Optional[str], right_path: Optional[str],
                        loser_side: str) -> None:
    """擂台每决一次，记一次用户在三维度上的倾向。"""
    if runtime.SESSION is None:
        return
    if loser_side not in ("left", "right"):
        return  # "both" / "neither" 不是双图择一，不计偏好
    if not left_path or not right_path:
        return
    lm = runtime.SESSION.meta.get(left_path) or {}
    rm = runtime.SESSION.meta.get(right_path) or {}
    winner_meta = rm if loser_side == "left" else lm
    loser_meta = lm if loser_side == "left" else rm

    def _f(d, k):
        v = d.get(k)
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    runtime.SESSION.pref_decisions += 1
    # 美学分
    wa, la = _f(winner_meta, "aesthetic_score"), _f(loser_meta, "aesthetic_score")
    if wa is not None and la is not None and abs(wa - la) > 0.2:
        if wa > la:
            runtime.SESSION.pref_aesthetic_chosen += 1
        else:
            runtime.SESSION.pref_aesthetic_passed += 1
    # 主体锐度（脸 > 显著区 > 整图）
    def _sharp(m):
        return (_f(m, "face_sharpness") or _f(m, "salient_sharpness") or
                _f(m, "blur_score") or 0.0)
    ws, ls = _sharp(winner_meta), _sharp(loser_meta)
    if abs(ws - ls) > 5:
        if ws > ls:
            runtime.SESSION.pref_sharper_chosen += 1
        else:
            runtime.SESSION.pref_sharper_passed += 1
    # 亮度
    wb, lb = _f(winner_meta, "brightness_mean"), _f(loser_meta, "brightness_mean")
    if wb is not None and lb is not None and abs(wb - lb) > 5:
        if wb > lb:
            runtime.SESSION.pref_brighter_chosen += 1
        else:
            runtime.SESSION.pref_brighter_passed += 1


@app.route("/api/choose", methods=["POST"])
def api_choose():
    if runtime.SESSION is None:
        return jsonify({"error": "no session"}), 400
    data = request.get_json(force=True)
    side = data.get("loser")
    if side not in ("left", "right", "both", "neither"):
        return jsonify({"error": "invalid loser"}), 400
    with LOCK:
        _skip_finished_locked()
        if runtime.SESSION.current_group >= len(runtime.SESSION.groups):
            return jsonify({"done": True})
        _push_undo_locked()
        g = runtime.SESSION.groups[runtime.SESSION.current_group]
        # 在 advance 之前记下 left/right（advance 后会改）
        left_before = g.left
        right_before = g.right
        advance(g, side)
        _record_preference(left_before, right_before, side)
        _finalize_group_locked()
    return api_group()


@app.route("/api/kick", methods=["POST"])
def api_kick():
    if runtime.SESSION is None:
        return jsonify({"error": "no session"}), 400
    data = request.get_json(force=True)
    side = data.get("side")
    if side not in ("left", "right"):
        return jsonify({"error": "invalid side"}), 400
    with LOCK:
        _skip_finished_locked()
        if runtime.SESSION.current_group >= len(runtime.SESSION.groups):
            return jsonify({"done": True})
        _push_undo_locked()
        g = runtime.SESSION.groups[runtime.SESSION.current_group]
        if not kick_side(g, side):
            runtime.SESSION.undo_stack.pop()
            return jsonify({"error": "no image on side"}), 400
        _finalize_group_locked()
    return api_group()


@app.route("/api/undo", methods=["POST"])
def api_undo():
    if runtime.SESSION is None:
        return jsonify({"error": "no session"}), 400
    with LOCK:
        if not runtime.SESSION.undo_stack:
            return jsonify({"undone": False, **_payload_group()})
        last = runtime.SESSION.undo_stack[-1]
        if last["group_index"] != runtime.SESSION.current_group:
            return jsonify({"undone": False, **_payload_group()})
        runtime.SESSION.undo_stack.pop()
        snap = last["snapshot"]
        runtime.SESSION.groups[runtime.SESSION.current_group] = _group_from_dict(snap)
        save_state(runtime.SESSION)
    return jsonify({"undone": True, **_payload_group()})


def _payload_group():
    if runtime.SESSION is None:
        return {"error": "no session"}
    _skip_finished_locked()
    _validate_current_pair_locked()
    if runtime.SESSION.current_group >= len(runtime.SESSION.groups):
        return {"done": True}
    g = runtime.SESSION.groups[runtime.SESSION.current_group]
    return {"done": False, "group": _serialize_group(g, runtime.SESSION.current_group)}


@app.route("/api/skip_group", methods=["POST"])
def api_skip_group():
    if runtime.SESSION is None:
        return jsonify({"error": "no session"}), 400
    with LOCK:
        if runtime.SESSION.current_group < len(runtime.SESSION.groups):
            g = runtime.SESSION.groups.pop(runtime.SESSION.current_group)
            runtime.SESSION.groups.append(g)
        runtime.SESSION.undo_stack = []
        save_state(runtime.SESSION)
    return api_group()


@app.route("/api/reopen_group", methods=["POST"])
def api_reopen_group():
    """跨组反悔：按 group_id 找到一个已 finished 的组，把它的 winners/losers
    物理还原回根目录，重置决策状态，把用户带回擂台从头挑这一组。"""
    if runtime.SESSION is None:
        return jsonify({"error": "no session"}), 400
    data = request.get_json(force=True) or {}
    gid = data.get("group_id") or ""
    if not gid:
        return jsonify({"error": "缺少 group_id"}), 400
    with LOCK:
        idx = next((i for i, g in enumerate(runtime.SESSION.groups) if g.id == gid), -1)
        if idx < 0:
            return jsonify({"error": "找不到该组"}), 404
        g = runtime.SESSION.groups[idx]
        if not g.finished:
            return jsonify({"error": "该组还没决定，无需反悔"}), 400
        result = reopen_group(g, runtime.SESSION.folder, runtime.SESSION.mode, runtime.SESSION)
        # 跳到这组重新挑；undo_stack 整体作废（snapshot 引用的是旧状态）
        runtime.SESSION.current_group = idx
        runtime.SESSION.undo_stack = []
        save_state(runtime.SESSION)
        if result["failed"]:
            for f in result["failed"]:
                logger.warning(f"reopen 还原失败 {f['path']}: {f['reason']}")
    payload = api_group().get_json()
    payload["reopened"] = True
    payload["failed"] = result["failed"]
    return jsonify(payload)


# ---------------- 图片接口 ----------------

def _placeholder_response() -> Response:
    resp = Response(_BROKEN_PLACEHOLDER_SVG, mimetype="image/svg+xml")
    resp.headers["X-Image-Status"] = "failed"
    resp.headers["Cache-Control"] = "no-store"
    return resp


def _validate_path_under_folder(raw: str) -> Optional[Path]:
    if runtime.SESSION is None:
        return None
    p = Path(raw).resolve()
    base = Path(runtime.SESSION.folder).resolve()
    try:
        p.relative_to(base)
    except ValueError:
        return None
    if not p.exists():
        return None
    return p


@app.route("/api/image")
def api_image():
    """每次都现解、不写盘缓存。runtime.SESSION 不存在时也允许（着陆页样图 / 处理页流缩略图）。"""
    raw = request.args.get("path", "")
    if not raw:
        return _placeholder_response()
    try:
        max_side = int(request.args.get("w", THUMB_MAX))
    except ValueError:
        max_side = THUMB_MAX
    max_side = max(64, min(max_side, THUMB_MAX))

    p = Path(raw).resolve()
    # 有 session 时校验路径必须在 folder 内（防止 session 期间被钓鱼路径打到任意文件）；
    # 没 session 时只要文件存在即可（着陆页 peek 样图 / 处理页流缩略图）
    if runtime.SESSION is not None:
        try:
            p.relative_to(Path(runtime.SESSION.folder).resolve())
        except ValueError:
            return _placeholder_response()
    if not p.exists() or not p.is_file():
        return _placeholder_response()

    try:
        # _safe_open_image 内部已经处理 RAW（走 rawpy.extract_thumb），
        # 这里走它能拿到统一的 PIL Image，下面缩放/编码逻辑就跟普通图一样。
        img = _safe_open_image(p)
        if img is None:
            return _placeholder_response()
        try:
            img = ImageOps.exif_transpose(img)
            if max(img.size) > max_side:
                img.thumbnail((max_side, max_side), Image.LANCZOS)
            if img.mode in ("RGBA", "P"):
                img = img.convert("RGB")
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=86)
            data_bytes = buf.getvalue()
            resp = Response(data_bytes, mimetype="image/jpeg")
            resp.headers["Cache-Control"] = "no-store"
            return resp
        finally:
            try:
                img.close()
            except Exception:
                pass
    except Exception as e:
        logger.warning(f"图片解码失败 {p}: {e}")
        return _placeholder_response()


@app.route("/api/image_original")
def api_image_original():
    if runtime.SESSION is None:
        abort(400)
    raw = request.args.get("path", "")
    if not raw:
        abort(400)
    p = _validate_path_under_folder(raw)
    if p is None:
        abort(404)
    try:
        from pic_selecter.grouper import RAW_EXTS
    except Exception:
        RAW_EXTS = set()
    # RAW 文件浏览器原生不支持渲染；提取内嵌全分辨率 JPEG 替代。
    # 这样灯箱"查看原图"和放大缩放对 RAW 也能用。
    if p.suffix.lower() in RAW_EXTS:
        img = _safe_open_image(p)
        if img is None:
            abort(500)
        try:
            if img.mode in ("RGBA", "P"):
                img = img.convert("RGB")
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=95)
            return Response(buf.getvalue(), mimetype="image/jpeg",
                            headers={"Cache-Control": "max-age=86400"})
        finally:
            try:
                img.close()
            except Exception:
                pass
    try:
        st = p.stat()
        etag = _thumb_cache_key(p.name, st.st_mtime, st.st_size, 0)
        return send_file(p, max_age=86400, etag=etag, last_modified=st.st_mtime,
                         conditional=True)
    except Exception:
        abort(500)


# ---------------- 其它接口 ----------------

@app.route("/api/winners")
def api_winners():
    if runtime.SESSION is None:
        return jsonify({"winners": []})
    out = []
    for i, g in enumerate(runtime.SESSION.groups):
        winners_in_group = []
        if g.winner:
            winners_in_group.append(g.winner)
        winners_in_group.extend(g.extra_winners)
        for w in winners_in_group:
            actual = w
            if not Path(actual).exists():
                candidate = winners_dir(runtime.SESSION.folder) / Path(actual).name
                if candidate.exists():
                    actual = str(candidate)
            out.append({
                "path": actual,
                "name": Path(w).name,
                "group_index": i,
                "group_id": g.id,
                "group_size": len(g.images),
                "applied": g.applied,
            })
    return jsonify({"winners": out})


def _actual_auto_rejected_path(group: GroupState, original: str, folder: str) -> str:
    if Path(original).exists():
        return original
    for entry in group.move_log:
        if entry.get("src") == original and Path(entry.get("dst", "")).exists():
            return entry.get("dst", "")
    for candidate in waste_path_candidates(folder, Path(original).name):
        if candidate.exists():
            return str(candidate)
    return original


def _find_auto_rejected(group_id: str, raw_path: str) -> tuple[int, Optional[GroupState], Optional[str]]:
    if runtime.SESSION is None:
        return -1, None, None
    for idx, group in enumerate(runtime.SESSION.groups):
        if group.id != group_id:
            continue
        for original in group.auto_rejected:
            actual = _actual_auto_rejected_path(group, original, runtime.SESSION.folder)
            if raw_path in (original, actual):
                return idx, group, original
    return -1, None, None


def _find_prescreen_rejected(raw_path: str) -> Optional[str]:
    if runtime.SESSION is None:
        return None
    for original in runtime.SESSION.prescreen_rejected:
        if raw_path == original:
            return original
        for candidate in waste_path_candidates(runtime.SESSION.folder, Path(original).name):
            if raw_path == str(candidate):
                return original
    return None


@app.route("/api/auto_rejected")
def api_auto_rejected():
    if runtime.SESSION is None:
        return jsonify({"items": []})
    items = []
    if runtime.SESSION.prescreen_rejected:
        for original in runtime.SESSION.prescreen_rejected:
            actual = original
            for candidate in waste_path_candidates(runtime.SESSION.folder, Path(original).name):
                if candidate.exists():
                    actual = str(candidate)
                    break
            items.append({
                "path": actual,
                "original_path": original,
                "name": Path(original).name,
                "group_index": -1,
                "group_id": "__prescreen__",
                "group_size": 1,
                "reason": runtime.SESSION.prescreen_reject_reasons.get(original, "智能初筛"),
                "restored": original in runtime.SESSION.prescreen_restored,
                "datetime": (runtime.SESSION.meta.get(original) or {}).get("datetime"),
            })
        return jsonify({"items": items})
    for i, group in enumerate(runtime.SESSION.groups):
        for original in group.auto_rejected:
            actual = _actual_auto_rejected_path(group, original, runtime.SESSION.folder)
            items.append({
                "path": actual,
                "original_path": original,
                "name": Path(original).name,
                "group_index": i,
                "group_id": group.id,
                "group_size": len(group.images),
                "reason": group.auto_reject_reasons.get(original, "智能初筛"),
                "restored": original in group.manual_restored,
                "datetime": (runtime.SESSION.meta.get(original) or {}).get("datetime"),
            })
    return jsonify({"items": items})


@app.route("/api/restore_rejected", methods=["POST"])
def api_restore_rejected():
    if runtime.SESSION is None:
        return jsonify({"error": "no session"}), 400
    data = request.get_json(force=True) or {}
    gid = data.get("group_id") or ""
    raw_path = data.get("path") or data.get("original_path") or ""
    if not gid or not raw_path:
        return jsonify({"error": "缺少 group_id 或 path"}), 400

    with LOCK:
        original_pre = _find_prescreen_rejected(raw_path)
        if gid == "__prescreen__" and original_pre:
            if original_pre not in runtime.SESSION.prescreen_restored:
                runtime.SESSION.prescreen_restored.append(original_pre)
                save_state(runtime.SESSION)
            return jsonify({"ok": True, "restored": True})

        _, group, original = _find_auto_rejected(gid, raw_path)
        if group is None or original is None:
            return jsonify({"error": "找不到这张粗筛照片"}), 404
        if original in group.manual_restored:
            return jsonify({"ok": True, "restored": True})

        actual = _actual_auto_rejected_path(group, original, runtime.SESSION.folder)
        winner_path = original
        failed: Optional[str] = None
        companions = list(runtime.SESSION.companions.get(original, []))

        def _companion_actual(comp_orig: str) -> Optional[str]:
            """同 _actual_auto_rejected_path，但针对 companion 文件。"""
            if Path(comp_orig).exists():
                return comp_orig
            for entry in group.move_log:
                if entry.get("kind") == "loser_companion" and entry.get("src") == comp_orig:
                    dst = entry.get("dst", "")
                    if Path(dst).exists():
                        return dst
            for candidate in waste_path_candidates(runtime.SESSION.folder, Path(comp_orig).name):
                if candidate.exists():
                    return str(candidate)
            return None

        if not runtime.SESSION.dry_run:
            win_d = winners_dir(runtime.SESSION.folder)
            win_d.mkdir(exist_ok=True)
            source = Path(actual)
            if not source.exists():
                failed = "文件不存在，无法捞回"
            else:
                target = _unique_target(win_d, Path(original).name)
                try:
                    if runtime.SESSION.mode == "move":
                        shutil.move(str(source), str(target))
                        winner_path = str(target)
                    else:
                        shutil.copy2(str(source), target)
                        winner_path = original
                        for entry in group.move_log:
                            if entry.get("src") == original and entry.get("kind") == "loser":
                                loser_copy = Path(entry.get("dst", ""))
                                if loser_copy.exists():
                                    try:
                                        loser_copy.unlink()
                                    except OSError:
                                        pass
                    group.move_log.append({"src": original, "dst": str(target), "kind": "restored"})
                except OSError as e:
                    failed = str(e)

                # ---- 把 companions 也救回 winners/，保持配对 ----
                # 用 winner 的最终 stem 统一命名，跟 _transfer_main_with_companions 的逻辑对称。
                if not failed:
                    final_stem = Path(target).stem
                    restored_pairs: list[tuple[str, str]] = []
                    for comp_orig in companions:
                        comp_now = _companion_actual(comp_orig)
                        if comp_now is None:
                            continue  # 找不到就放过，不阻塞主流程
                        comp_target = _unique_target(
                            win_d, final_stem + Path(comp_orig).suffix
                        )
                        try:
                            if runtime.SESSION.mode == "move":
                                shutil.move(comp_now, str(comp_target))
                            else:
                                shutil.copy2(comp_orig, str(comp_target))
                                # 删 losers/ 里的 companion 副本（如果有）
                                for entry in group.move_log:
                                    if (entry.get("kind") == "loser_companion"
                                            and entry.get("src") == comp_orig):
                                        lc = Path(entry.get("dst", ""))
                                        if lc.exists():
                                            try:
                                                lc.unlink()
                                            except OSError:
                                                pass
                            restored_pairs.append((comp_orig, str(comp_target)))
                            group.move_log.append({
                                "src": comp_orig, "dst": str(comp_target),
                                "kind": "restored_companion",
                            })
                        except OSError as e:
                            logger.warning(f"捞回 companion {comp_orig} 失败: {e}")

                    # move 模式下 primary 路径变了，同步更新 session.companions 的 key
                    if runtime.SESSION.mode == "move" and restored_pairs:
                        if original in runtime.SESSION.companions:
                            runtime.SESSION.companions.pop(original)
                        runtime.SESSION.companions[winner_path] = [dst for _, dst in restored_pairs]
        if failed:
            return jsonify({"error": failed}), 500

        group.manual_restored.append(original)
        if winner_path not in group.extra_winners:
            group.extra_winners.append(winner_path)
        group.losers = [
            p for p in group.losers
            if p not in {original, actual, winner_path}
        ]
        if runtime.SESSION.mode == "move" and actual in runtime.SESSION.meta:
            runtime.SESSION.meta[winner_path] = runtime.SESSION.meta.pop(actual)
        save_state(runtime.SESSION)
    return jsonify({"ok": True, "restored": True})


def _run_grouping_async(accepted_infos, old_session_snapshot):
    """后台线程：运行分组 → 逐个推送到 _GROUPING → 构建 session。

    所有 session 数据从 old_session_snapshot 读取，不依赖全局 runtime.SESSION
    （分组期间用户可能已启动新任务，runtime.SESSION 可能被置 None 或替换）。
    """
    snap = old_session_snapshot
    try:
        raw_groups = group_infos(
            accepted_infos,
            threshold_near=snap["threshold_near"],
            threshold_far=snap["threshold_far"],
            near_seconds=snap["near_seconds"],
            engine=snap["engine"],
        )

        with LOCK:
            new_session = build_session_from_groups(
                snap["folder"],
                snap["dry_run"],
                snap["mode"],
                raw_groups,
                accepted_infos,
                snap["threshold_near"],
                snap["threshold_far"],
                snap["near_seconds"],
                prescreen_enabled=False,
                prescreen_strength=snap["prescreen_strength"],
                engine=snap["engine"],
                llm_model=snap.get("llm_model"),
            )
            new_session.prescreen_enabled = snap["prescreen_enabled"]
            new_session.prescreen_strength = snap["prescreen_strength"]
            new_session.prescreen_rejected = list(snap["prescreen_rejected"])
            new_session.prescreen_reject_reasons = dict(snap["prescreen_reject_reasons"])
            new_session.prescreen_restored = list(snap["prescreen_restored"])
            new_session.meta.update(snap["meta"])
            new_session.companions.update(snap.get("companions", {}))


            restored = set(snap["prescreen_restored"])
            for path in snap["prescreen_rejected"]:
                if path in restored:
                    continue
                g = GroupState(images=[path])
                g.losers = [path]
                g.finished = True
                g.auto_selected = True
                g.auto_rejected = [path]
                g.auto_reject_reasons[path] = snap["prescreen_reject_reasons"].get(path, "智能初筛")
                new_session.groups.append(g)

            new_session.prescreen_reviewed = True
            apply_pending_groups(new_session)
            save_state(new_session)
            runtime.SESSION = new_session

        multi_groups = [g for g in new_session.groups if len(g.images) > 1]
        multi_groups.sort(key=lambda g: _group_earliest_dt(g) or "9999")
        for g in multi_groups[:24]:
            best = _group_best_path(g)
            ordered = list(g.images)
            if best and best in ordered:
                ordered.remove(best)
                ordered.insert(0, best)
            _GROUPING["groups"].append({
                "id": g.id,
                "size": len(g.images),
                "samples": ordered[:4],
                "best_path": best,
            })
            time.sleep(0.05)

        _GROUPING["total"] = len(new_session.groups)
        _GROUPING["multi"] = len(multi_groups)
        _GROUPING["status"] = "done"
    except Exception as e:
        logger.error(f"异步分组失败: {e}", exc_info=True)
        _GROUPING["error"] = str(e)
        _GROUPING["status"] = "error"


@app.route("/api/confirm_prescreen", methods=["POST"])
def api_confirm_prescreen():
    if runtime.SESSION is None:
        return jsonify({"error": "no session"}), 400
    with LOCK:
        if runtime.SESSION.groups:
            runtime.SESSION.prescreen_reviewed = True
            save_state(runtime.SESSION)
            return jsonify({"ok": True, "async": False})

        infos = _infos_from_memory_or_cache(runtime.SESSION.folder)
        if not infos:
            return jsonify({"error": "缓存丢失，请重新开始"}), 400
        restored = set(runtime.SESSION.prescreen_restored)
        rejected = set(runtime.SESSION.prescreen_rejected)
        accepted_infos = [
            info for info in infos
            if info.path not in rejected or info.path in restored
        ]
        all_paths = [info.path for info in accepted_infos]

        _GROUPING["status"] = "running"
        _GROUPING["groups"] = []
        _GROUPING["all_paths"] = all_paths
        _GROUPING["total"] = 0
        _GROUPING["multi"] = 0
        _GROUPING["error"] = None

        snapshot = {
            "threshold_near": runtime.SESSION.threshold_near,
            "threshold_far": runtime.SESSION.threshold_far,
            "near_seconds": runtime.SESSION.near_seconds,
            "engine": runtime.SESSION.engine,
            "folder": runtime.SESSION.folder,
            "dry_run": runtime.SESSION.dry_run,
            "mode": runtime.SESSION.mode,
            "prescreen_enabled": runtime.SESSION.prescreen_enabled,
            "prescreen_strength": runtime.SESSION.prescreen_strength,
            "prescreen_rejected": list(runtime.SESSION.prescreen_rejected),
            "prescreen_reject_reasons": dict(runtime.SESSION.prescreen_reject_reasons),
            "prescreen_restored": list(runtime.SESSION.prescreen_restored),
            "meta": dict(runtime.SESSION.meta),
            "companions": dict(runtime.SESSION.companions),
            "llm_model": runtime.SESSION.llm_model,
        }


    t = threading.Thread(
        target=_run_grouping_async,
        args=(accepted_infos, snapshot),
        daemon=True,
    )
    t.start()
    return jsonify({"ok": True, "async": True, "all_paths": all_paths})


@app.route("/api/grouping_progress")
def api_grouping_progress():
    since = int(request.args.get("since", 0))
    return jsonify({
        "status": _GROUPING["status"],
        "groups": _GROUPING["groups"][since:],
        "total": _GROUPING["total"],
        "multi": _GROUPING["multi"],
        "error": _GROUPING["error"],
    })


@app.route("/api/compare_images", methods=["POST"])
def api_compare_images():
    if runtime.SESSION is None:
        return jsonify({"error": "无可用选片会话"}), 400
    
    llm_model = runtime.SESSION.llm_model
    if not llm_model:
        from pic_selecter import llm_judge
        llm_model = llm_judge.DEFAULT_EXPERT_VISION_MODEL
        
    data = request.get_json(force=True) or {}
    path_left = data.get("path_left")
    path_right = data.get("path_right")
    
    if not path_left or not path_right:
        return jsonify({"error": "参数 path_left 或 path_right 缺失"}), 400
        
    try:
        session_root = Path(runtime.SESSION.folder).resolve(strict=False)
        resolved_left = Path(path_left).resolve(strict=False)
        resolved_right = Path(path_right).resolve(strict=False)
        root_text = str(session_root).casefold().rstrip("\\/") + os.sep
        allowed = []
        for candidate in (resolved_left, resolved_right):
            candidate_text = str(candidate).casefold()
            allowed.append(
                candidate_text == str(session_root).casefold()
                or candidate_text.startswith(root_text)
            )
        if not all(allowed):
            return jsonify({"error": "compare_images path must stay inside current session folder"}), 403
        path_left = str(resolved_left)
        path_right = str(resolved_right)
    except Exception as e:
        return jsonify({"error": f"invalid compare image path: {e}"}), 400

    try:
        from pic_selecter import llm_judge
        text = llm_judge.compare_images(path_left, path_right, model=llm_model)
        return jsonify({"ok": True, "result": text})
    except Exception as e:
        logger.error(f"AI 两图对比失败: {e}", exc_info=True)
        return jsonify({"ok": False, "error": str(e)})


@app.route("/api/skipped")
def api_skipped():
    if runtime.SESSION is None:
        return jsonify({"skipped": []})
    p = skipped_log_path(runtime.SESSION.folder)
    if not p.exists():
        return jsonify({"skipped": []})
    out = []
    try:
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                out.append({"ts": int(parts[0]), "path": parts[1], "reason": parts[2]})
    except Exception as e:
        logger.warning(f"读 skipped.log 失败: {e}")
    return jsonify({"skipped": out[-200:]})


@app.route("/api/regroup", methods=["POST"])
def api_regroup():
    """用新阈值重新分组（不重哈希）。仅在 runtime.SESSION 已存在且 runtime.LAST_INFOS 可用时有效。"""
    data = request.get_json(force=True)
    threshold_near = int(data.get("threshold_near", THRESHOLD_NEAR))
    threshold_far = int(data.get("threshold_far", THRESHOLD_FAR))
    near_seconds = int(data.get("near_seconds", NEAR_SECONDS))

    if runtime.SESSION is None:
        return jsonify({"error": "no session"}), 400
    if any(g.applied for g in runtime.SESSION.groups):
        return jsonify({"error": "已经开始处理，无法重新分组"}), 400

    infos = runtime.LAST_INFOS
    if not infos:
        # 缓存已禁用——内存里没有就让用户重跑
        return jsonify({"error": "内存中无图片数据，请重新分组（/api/start）"}), 400
    if runtime.SESSION.prescreen_rejected:
        rejected = set(runtime.SESSION.prescreen_rejected)
        restored = set(runtime.SESSION.prescreen_restored)
        infos = [
            info for info in infos
            if info.path not in rejected or info.path in restored
        ]

    raw_groups = group_infos(infos, threshold_near=threshold_near,
                             threshold_far=threshold_far, near_seconds=near_seconds,
                             engine=runtime.SESSION.engine)
    new_session = build_session_from_groups(
        runtime.SESSION.folder, runtime.SESSION.dry_run, runtime.SESSION.mode, raw_groups, infos,
        threshold_near, threshold_far, near_seconds,
        prescreen_enabled=False,
        prescreen_strength=runtime.SESSION.prescreen_strength,
        engine=runtime.SESSION.engine,
    )
    new_session.prescreen_enabled = runtime.SESSION.prescreen_enabled
    new_session.prescreen_strength = runtime.SESSION.prescreen_strength
    new_session.prescreen_reviewed = runtime.SESSION.prescreen_reviewed
    new_session.prescreen_rejected = list(runtime.SESSION.prescreen_rejected)
    new_session.prescreen_reject_reasons = dict(runtime.SESSION.prescreen_reject_reasons)
    new_session.prescreen_restored = list(runtime.SESSION.prescreen_restored)
    with LOCK:
        runtime.SESSION = new_session
    return jsonify({
        "ok": True,
        "total_groups": len(runtime.SESSION.groups),
        "multi_groups": sum(1 for g in runtime.SESSION.groups if len(g.images) > 1),
        "max_group_size": max((len(g.images) for g in runtime.SESSION.groups), default=0),
    })


@app.route("/api/preview_groups")
def api_preview_groups():
    """前 N 个最大组的代表图（带时间锚 + AI 候选），用于预览页章节布局。"""
    if runtime.SESSION is None:
        return jsonify({"groups": []})
    multi_groups = [g for g in runtime.SESSION.groups if len(g.images) > 1]
    # 按拍摄时间排序而不是按大小——这样章节布局才有时间线感
    multi_groups.sort(key=lambda g: _group_earliest_dt(g) or "9999")
    multi_groups = multi_groups[:24]
    out = []
    for g in multi_groups:
        best = _group_best_path(g)
        # samples：把 best 放第一，其它跟在后面
        ordered = list(g.images)
        if best and best in ordered:
            ordered.remove(best)
            ordered.insert(0, best)
        # 估算拍摄间隔：用 EXIF datetime 极值（如有）
        dts = sorted([(runtime.SESSION.meta.get(p) or {}).get("datetime")
                      for p in g.images if (runtime.SESSION.meta.get(p) or {}).get("datetime")])
        span_seconds = None
        if len(dts) >= 2:
            try:
                from datetime import datetime as _dt
                span_seconds = (
                    _dt.fromisoformat(dts[-1]) - _dt.fromisoformat(dts[0])
                ).total_seconds()
            except (ValueError, TypeError):
                span_seconds = None
        out.append({
            "id": g.id,
            "size": len(g.images),
            "samples": ordered[:4],
            "best_path": best,
            "earliest_dt": _group_earliest_dt(g),
            "span_seconds": span_seconds,
        })
    return jsonify({
        "groups": out,
        "total": len(runtime.SESSION.groups),
        "multi": sum(1 for g in runtime.SESSION.groups if len(g.images) > 1),
    })


@app.route("/api/capabilities")
def api_capabilities():
    """前端用：探测当前后端可用的初筛能力。"""
    try:
        from pic_selecter.quality import has_face_support
        face = bool(has_face_support())
    except Exception:
        face = False
    return jsonify({"face_aware": face})


@app.route("/api/browse_folder", methods=["POST"])
def api_browse_folder():
    """调起系统原生选文件夹对话框（Windows: tkinter，其他平台有 fallback）。"""
    try:
        if sys.platform == "darwin":
            script = (
                'tell application "System Events" to activate\n'
                'set chosen to POSIX path of (choose folder with prompt "选择要处理的照片文件夹")\n'
                'return chosen'
            )
            proc = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True, text=True, timeout=120,
            )
            if proc.returncode != 0:
                # 用户取消时 osascript 返回非 0 + stderr 含 "User canceled"
                if "User canceled" in (proc.stderr or "") or "User cancelled" in (proc.stderr or ""):
                    return jsonify({"ok": True, "cancelled": True})
                return jsonify({"error": (proc.stderr or "选择失败").strip()}), 500
            chosen = (proc.stdout or "").strip().rstrip("/")
            return jsonify({"ok": True, "folder": chosen})
        elif sys.platform == "win32":
            # Windows: 通过 tkinter
            try:
                import tkinter
                from tkinter import filedialog
            except Exception:
                return jsonify({"error": "系统未安装 tkinter，无法调起选择框"}), 500
            root = tkinter.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            chosen = filedialog.askdirectory(title="选择要处理的照片文件夹")
            root.destroy()
            if not chosen:
                return jsonify({"ok": True, "cancelled": True})
            return jsonify({"ok": True, "folder": chosen})
        else:
            # Linux: 尝试 zenity
            try:
                proc = subprocess.run(
                    ["zenity", "--file-selection", "--directory", "--title=选择照片文件夹"],
                    capture_output=True, text=True, timeout=120,
                )
            except FileNotFoundError:
                return jsonify({"error": "未找到 zenity，请安装：sudo apt install zenity"}), 500
            if proc.returncode != 0:
                return jsonify({"ok": True, "cancelled": True})
            chosen = (proc.stdout or "").strip()
            return jsonify({"ok": True, "folder": chosen})
    except subprocess.TimeoutExpired:
        return jsonify({"error": "选择超时"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/peek_folder", methods=["POST"])
def api_peek_folder():
    """轻量扫描：仅统计文件数 / 体积 / 时间跨度，不读图像内容。

    专为着陆页"路径选好的瞬间"显示快照设计——必须毫秒级返回。
    """
    data = request.get_json(force=True) or {}
    folder = (data.get("folder") or "").strip()
    if not folder:
        return jsonify({"error": "缺少 folder"}), 400
    p = Path(folder)
    if not p.exists():
        return jsonify({"ok": False, "error": "路径不存在"})
    if not p.is_dir():
        return jsonify({"ok": False, "error": "不是文件夹"})

    count = 0
    total_size = 0
    earliest: Optional[float] = None
    latest: Optional[float] = None
    hour_hist = [0] * 24
    samples_landscape: list[str] = []
    samples_portrait: list[str] = []
    try:
        for entry in os.scandir(p):
            if not entry.is_file(follow_symlinks=False):
                continue
            if Path(entry.name).suffix.lower() not in grouper.IMAGE_EXTS:
                continue
            count += 1
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            total_size += st.st_size
            mt = st.st_mtime
            if earliest is None or mt < earliest:
                earliest = mt
            if latest is None or mt > latest:
                latest = mt
            hr = time.localtime(mt).tm_hour
            hour_hist[hr] += 1
            # 简单按文件名拿 3 张样本（首 / 中 / 尾），后端不解码
            if count <= 1 or count == 50 or count == 200:
                samples_landscape.append(entry.path)
    except OSError as e:
        return jsonify({"ok": False, "error": str(e)})

    if count == 0:
        return jsonify({"ok": True, "count": 0})

    def _half_day_label() -> str:
        # 按小时分布找拍摄活跃时段
        morning = sum(hour_hist[6:11])
        noon = sum(hour_hist[11:14])
        afternoon = sum(hour_hist[14:17])
        evening = sum(hour_hist[17:20])
        night = sum(hour_hist[20:24]) + sum(hour_hist[0:6])
        parts = [("上午", morning), ("中午", noon), ("下午", afternoon),
                 ("傍晚", evening), ("夜间", night)]
        parts.sort(key=lambda x: -x[1])
        # 取占比 >= 30% 的前两段
        top = [p for p in parts if p[1] >= count * 0.3]
        if not top:
            top = parts[:1]
        return " · ".join(p[0] for p in top[:2])

    def _fmt_date(ts: Optional[float]) -> str:
        if ts is None:
            return ""
        t = time.localtime(ts)
        return f"{t.tm_year} 年 {t.tm_mon} 月 {t.tm_mday} 日"

    def _fmt_size(n: int) -> str:
        if n < 1024 * 1024:
            return f"{n / 1024:.0f} KB"
        if n < 1024 * 1024 * 1024:
            return f"{n / 1024 / 1024:.0f} MB"
        return f"{n / 1024 / 1024 / 1024:.2f} GB"

    span_days = 1
    if earliest and latest and latest > earliest:
        span_days = max(1, int((latest - earliest) / 86400) + 1)

    has_prior = (
        (p / "winners").is_dir()
        or (p / WASTE_DIR_NAME).is_dir()
        or (p / "losers").is_dir()
        or state_path(folder).exists()
    )

    return jsonify({
        "ok": True,
        "count": count,
        "size_text": _fmt_size(total_size),
        "earliest": _fmt_date(earliest),
        "latest": _fmt_date(latest) if (latest and (latest - (earliest or 0)) > 86400) else "",
        "span_days": span_days,
        "active_period": _half_day_label(),
        "samples": samples_landscape[:3],
        "has_prior": has_prior,
    })


@app.route("/api/open_folder", methods=["POST"])
def api_open_folder():
    """跨平台打开 folder 或 _pic_selecter 子目录。"""
    if runtime.SESSION is None:
        return jsonify({"error": "no session"}), 400
    data = request.get_json(silent=True) or {}
    sub = data.get("sub")
    target = pic_dir(runtime.SESSION.folder) if sub == "log" else Path(runtime.SESSION.folder)
    target = Path(target)
    if not target.exists():
        try:
            target.mkdir(parents=True, exist_ok=True)
        except Exception:
            return jsonify({"error": "目录不存在"}), 400
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(target)])
        elif sys.platform == "win32":
            os.startfile(str(target))  # type: ignore
        else:
            subprocess.Popen(["xdg-open", str(target)])
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ============================================================
# 水印导出：给选出的 winners 加相机水印
# ============================================================





def _winner_paths() -> list[str]:
    """收集当前 runtime.SESSION 里所有 winner 的实际磁盘路径。"""
    if runtime.SESSION is None:
        return []
    paths: list[str] = []
    for g in runtime.SESSION.groups:
        for w in ([g.winner] if g.winner else []) + list(g.extra_winners):
            actual = w
            if not Path(actual).exists():
                cand = winners_dir(runtime.SESSION.folder) / Path(actual).name
                if cand.exists():
                    actual = str(cand)
            if Path(actual).exists():
                paths.append(actual)
    return paths


@app.route("/api/watermark/templates")
def api_watermark_templates():
    """列出可用的水印模板及其子样式。"""
    from pic_selecter.watermark import list_templates
    return jsonify({"templates": list_templates()})


@app.route("/api/watermark/preview", methods=["POST"])
def api_watermark_preview():
    """用第一张 winner 生成一张预览图，base64 返回。"""
    if runtime.SESSION is None:
        return jsonify({"error": "no session"}), 400
    winners = _winner_paths()
    if not winners:
        return jsonify({"error": "没有 winner 照片可预览"}), 400

    from pic_selecter.watermark import WatermarkConfig, render, parse_exif
    cfg_dict = request.get_json(silent=True) or {}
    cfg = WatermarkConfig.from_dict(cfg_dict)

    # 允许前端用 index 指定预览的是第几张（默认第 0 张）
    try:
        idx = int(cfg_dict.get("preview_index", 0))
    except (ValueError, TypeError):
        idx = 0
    idx = max(0, min(idx, len(winners) - 1))
    src = winners[idx]

    try:
        from PIL import Image
        exif = parse_exif(Image.open(src))
        data = render(src, cfg, preview_max_side=1400)
    except Exception as e:
        logger.exception("watermark preview failed")
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 500

    import base64
    return jsonify({
        "image_b64": base64.b64encode(data).decode("ascii"),
        "size_kb": round(len(data) / 1024, 1),
        "source_name": Path(src).name,
        "total_winners": len(winners),
        "preview_index": idx,
        "exif": {
            "make": exif.make,
            "model": exif.model,
            "lens": exif.lens,
            "focal_length": exif.focal_length,
            "f_number": exif.f_number,
            "exposure": exif.exposure,
            "iso": exif.iso,
            "datetime": exif.datetime_str,
        },
    })




@app.route("/api/watermark/start", methods=["POST"])
def api_watermark_start():
    """启动批量导出。"""
    if runtime.SESSION is None:
        return jsonify({"error": "no session"}), 400
    if runtime.WATERMARK_JOB and runtime.WATERMARK_JOB.status == "running":
        return jsonify({"error": "已有水印任务在跑"}), 409

    winners = _winner_paths()
    if not winners:
        return jsonify({"error": "没有 winner 照片可导出"}), 400

    from pic_selecter.watermark import WatermarkConfig
    cfg_dict = request.get_json(silent=True) or {}
    cfg = WatermarkConfig.from_dict(cfg_dict)

    # 输出目录：winners/watermarked_YYYYMMDD_HHMMSS
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = winners_dir(runtime.SESSION.folder) / f"watermarked_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    runtime.WATERMARK_JOB = WatermarkJobState(
        status="running",
        total=len(winners),
        out_dir=str(out_dir),
        started_at=time.time(),
    )
    threading.Thread(
        target=_run_watermark_job,
        args=(winners, out_dir, cfg),
        daemon=True,
    ).start()
    return jsonify({"ok": True, "total": len(winners), "out_dir": str(out_dir)})


@app.route("/api/watermark/status")
def api_watermark_status():
    if runtime.WATERMARK_JOB is None:
        return jsonify({"status": "idle"})
    j = runtime.WATERMARK_JOB
    return jsonify({
        "status": j.status,
        "done": j.done,
        "total": j.total,
        "current": j.current,
        "out_dir": j.out_dir,
        "ok": j.ok,
        "failed_count": len(j.failed),
        "failed_sample": [
            {"name": n, "reason": r} for n, r in j.failed[:8]
        ],
        "error": j.error,
        "elapsed": (j.finished_at or time.time()) - (j.started_at or time.time()),
    })


@app.route("/api/watermark/cancel", methods=["POST"])
def api_watermark_cancel():
    if runtime.WATERMARK_JOB is None or runtime.WATERMARK_JOB.status != "running":
        return jsonify({"ok": False, "error": "no running job"}), 400
    runtime.WATERMARK_JOB.cancel_requested = True
    return jsonify({"ok": True})


@app.route("/api/watermark/open_out_dir", methods=["POST"])
def api_watermark_open_out_dir():
    """打开水印输出目录。"""
    if runtime.WATERMARK_JOB is None or not runtime.WATERMARK_JOB.out_dir:
        return jsonify({"error": "no output dir"}), 400
    target = Path(runtime.WATERMARK_JOB.out_dir)
    if not target.exists():
        return jsonify({"error": "目录不存在"}), 400
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(target)])
        elif sys.platform == "win32":
            os.startfile(str(target))  # type: ignore
        else:
            subprocess.Popen(["xdg-open", str(target)])
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------- 入口 ----------------

def main():
    parser = argparse.ArgumentParser(description="本地照片擂台选片工具")
    parser.add_argument("--port", type=int, default=5057)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--runtime", choices=["auto", "cpu", "gpu"], default="gpu")
    args = parser.parse_args()

    _apply_runtime_selection(args.runtime)
    setup_logger(None)
    url = f"http://localhost:{args.port}"
    print(f"\n启动于 {url}")
    print(f"运行时设备偏好: {args.runtime}")
    if SCRIPT_TOKEN:
        print(f"（脚本访问 token 已启用：X-Token: {SCRIPT_TOKEN[:8]}...）")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    # 仅监听回环：前端依赖 Origin/Referer 严格匹配防 CSRF，绑 0.0.0.0
    # 会把局域网也暴露进来，已被验证会绕过这套校验。
    app.run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
