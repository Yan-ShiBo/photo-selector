from __future__ import annotations
import backend.runtime as runtime
import argparse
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
from backend.state import GroupState, SessionState, JobState, JobLogger, WatermarkJobState, save_state, _migrate_state, load_state, _group_from_dict
from backend.utils import WASTE_DIR_NAME, _normalize_runtime, _apply_runtime_selection, winners_dir, losers_dir, legacy_losers_dir, waste_path_candidates, pic_dir, thumbs_dir, skipped_log_path, state_path, _mask_key, _load_ark_key_from_file, _save_ark_key_to_file, setup_logger, _open_job_log, _close_job_log
import hashlib
import io
import json
import logging

logger = logging.getLogger("photo-selector")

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

def _record_skipped(folder: str, items: list[tuple[str, str]]) -> None:
    """将跳过的文件记录到 skipped.log。"""
    if not items:
        return
    try:
        d = pic_dir(folder)
        d.mkdir(exist_ok=True)
        with open(skipped_log_path(folder), "a", encoding="utf-8") as f:
            for p, reason in items:
                f.write(f"{int(time.time())}\t{p}\t{reason}\n")
    except Exception as e:
        logger.warning(f"写 skipped.log 失败: {e}")

def _quality_score(info: ImageInfo) -> float:
    """旧版工程师质量分（0-100）。保留作 fallback / 显示。"""
    q = info.quality or {}
    try:
        return float(q.get("quality_score", 50.0))
    except (TypeError, ValueError):
        return 50.0

def _llm_score(info: ImageInfo) -> Optional[float]:
    q = info.quality or {}
    v = getattr(info, "llm_score", None)
    if v is None:
        v = q.get("llm_score")
    if v is None:
        detail = q.get("llm_detail") or {}
        if isinstance(detail, dict):
            v = detail.get("quality_score")
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None

def _ai_pair_score(info: ImageInfo, main_subject_present: bool = False) -> float:
    llm = _llm_score(info)
    if llm is not None:
        score = llm / 10.0
    else:
        score = _composite_score(info, main_subject_present=main_subject_present)
    if main_subject_present:
        score += 0.3
    return score

def _aesthetic_score(info: ImageInfo) -> Optional[float]:
    """融合美学子分（0-10）。三模型可用即一起平均，提升组内区分度。

    单独看 NIMA 分布太窄（实测一组连拍 spread 才 0.24），
    把 MUSIQ（0-100 → /10）和 CLIP-IQA（0-1 → ×10）也归一进来，
    spread 立刻能拉到 ~1（4 倍区分度），组内排序才稳。
    """
    q = info.quality or {}
    nima = getattr(info, "aesthetic_score", None)
    if nima is None:
        nima = q.get("aesthetic_score")
    musiq = getattr(info, "musiq_score", None)
    if musiq is None:
        musiq = q.get("musiq_score")
    clipiqa = getattr(info, "clipiqa_score", None)
    if clipiqa is None:
        clipiqa = q.get("clipiqa_score")

    parts: list[float] = []
    for v, scale in ((nima, 1.0), (musiq, 0.1), (clipiqa, 10.0)):
        try:
            if v is not None:
                parts.append(float(v) * scale)
        except (TypeError, ValueError):
            pass
    return sum(parts) / len(parts) if parts else None

def _face_quality_score(info: ImageInfo) -> float:
    """脸部质量子分（0-1）。无脸时返回 0.5 中性。

    考虑：脸锐度 + 眼睛开合 + 没贴边。
    """
    q = info.quality or {}
    face_count = q.get("face_count") or 0
    if face_count == 0:
        return 0.5
    face_sharp = q.get("face_sharpness")
    eyes = q.get("eyes_open_score")
    clipped = q.get("face_clipped")
    score = 0.5
    if face_sharp is not None:
        # 200+ 锐度算高分，30- 算低
        score += min(0.3, max(-0.3, (float(face_sharp) - 70) / 400))
    if eyes is not None:
        if eyes < 0.15:
            score -= 0.35  # 闭眼重罚
        elif eyes < 0.25:
            score -= 0.1
    if clipped:
        score -= 0.1
    return max(0.0, min(1.0, score))

def _subject_sharpness(info: ImageInfo) -> float:
    """主体锐度（0-1）：人脸优先 > 显著区 > 整图。"""
    q = info.quality or {}
    face_count = q.get("face_count") or 0
    face_sharp = q.get("face_sharpness")
    if face_count > 0 and face_sharp is not None:
        return min(1.0, float(face_sharp) / 300.0)
    sal = q.get("salient_sharpness")
    if sal is not None:
        return min(1.0, float(sal) / 300.0)
    blur = q.get("blur_score") or 0
    return min(1.0, float(blur) / 200.0)

def _composite_score(info: ImageInfo, main_subject_present: bool = False) -> float:
    """组内排名用的合成分。范围 ~0-10，越大越好。

    权重：美学 0.50 · 主体锐度 0.20 · 脸部质量 0.15 · 旧技术分 0.15
    主角出现时给 +0.5 加成。
    """
    aes = _aesthetic_score(info)
    aes01 = (aes / 10.0) if aes is not None else 0.5
    subj = _subject_sharpness(info)
    facq = _face_quality_score(info)
    techq = _quality_score(info) / 100.0  # 0-1

    score = (0.50 * aes01 + 0.20 * subj + 0.15 * facq + 0.15 * techq) * 10.0
    if main_subject_present:
        score += 0.5
    # 致命旗（闭眼 / 严重糊脸）一刀压低
    flags = _quality_flags(info)
    if "eyes_closed" in flags:
        score -= 1.5
    if "face_very_blurry" in flags or "very_blurry" in flags:
        score -= 1.2
    if "underexposed" in flags or "overexposed" in flags:
        score -= 0.5
    return score

def _quality_flags(info: ImageInfo) -> set[str]:
    q = info.quality or {}
    flags = q.get("flags") or []
    return set(flags if isinstance(flags, list) else [])

def _fatal_flags(info: ImageInfo) -> int:
    """致命问题计数（多信号合议用）：达到 min_fatal 才考虑自动否决。"""
    flags = _quality_flags(info)
    fatal = 0
    if "eyes_closed" in flags:
        fatal += 1
    if "very_blurry" in flags or "face_very_blurry" in flags:
        fatal += 1
    if "underexposed" in flags or "overexposed" in flags:
        fatal += 1
    if "too_small" in flags or "tiny_file" in flags:
        fatal += 1
    if "low_information" in flags:
        fatal += 1
    # 美学 2-of-3 低 = 一个 fatal 信号（之前完全没参与合议）
    if "low_aesthetic" in flags:
        fatal += 1
    return fatal

def _auto_reject_reason(info: ImageInfo) -> Optional[str]:
    """单图绝对判定（仅用于明显废片，比如截图、严重曝光错误）。

    组内相对判定改在 _init_group_with_prescreen_v2 里做。
    """
    q = info.quality or {}
    if not q.get("auto_reject"):
        return None
    return q.get("reject_reason") or "智能初筛"

def _meta_entry(info: ImageInfo) -> dict:
    """合并 EXIF 摘要 + 质量信号给前端用（擂台两图差异提示靠这个）。"""
    out: dict = dict(info.exif_summary or {})
    q = info.quality or {}
    for k in ("quality_score", "blur_score", "brightness_mean",
              "face_count", "face_sharpness", "eyes_open_score",
              "salient_sharpness", "aesthetic_score",
              "musiq_score", "clipiqa_score",
              "llm_verdict", "llm_reason", "llm_score",
              "llm_advice", "llm_artistic", "llm_detail"):
        v = q.get(k)
        if v is not None:
            out[k] = v
    # 也直接从 info 上读（compute_infos 写到了 quality dict 里，但兜底）
    aes = getattr(info, "aesthetic_score", None)
    if aes is not None and "aesthetic_score" not in out:
        out["aesthetic_score"] = aes
    for k in ("musiq_score", "clipiqa_score", "llm_verdict", "llm_reason",
              "llm_score", "llm_advice", "llm_artistic", "llm_detail"):
        v = getattr(info, k, None)
        if v is not None and k not in out:
            out[k] = v
    flags = q.get("flags") or []
    if flags:
        out["flags"] = list(flags) if isinstance(flags, list) else []
    return out

def _prescreen_rejections(infos: list[ImageInfo]) -> tuple[list[str], dict[str, str]]:
    rejected: list[str] = []
    reasons: dict[str, str] = {}
    for info in infos:
        reason = _auto_reject_reason(info)
        if reason:
            rejected.append(info.path)
            reasons[info.path] = reason
    return rejected, reasons

def _infos_from_memory_or_cache(folder: str) -> list[ImageInfo]:
    if runtime.LAST_INFOS:
        return runtime.LAST_INFOS
    # 缓存已禁用：runtime.LAST_INFOS 没有就空列表（用户需要重新 /api/start）
    return []

def build_prescreen_session_from_infos(
    folder: str,
    dry_run: bool,
    mode: str,
    infos: list[ImageInfo],
    threshold_near: int,
    threshold_far: int,
    near_seconds: int,
    prescreen_enabled: bool,
    prescreen_strength: str,
    engine: str = "expert",
    llm_model: Optional[str] = None,
) -> SessionState:
    rejected, reasons = _prescreen_rejections(infos) if prescreen_enabled else ([], {})
    companions = {
        i.path: list(getattr(i, "companions", None) or [])
        for i in infos
        if getattr(i, "companions", None)
    }
    state = SessionState(
        folder=folder,
        dry_run=dry_run,
        mode=mode,
        engine=engine,
        groups=[],
        threshold_near=threshold_near,
        threshold_far=threshold_far,
        near_seconds=near_seconds,
        prescreen_enabled=prescreen_enabled,
        prescreen_strength=prescreen_strength,
        prescreen_reviewed=False,
        prescreen_rejected=rejected,
        prescreen_reject_reasons=reasons,
        prescreen_restored=[],
        meta={i.path: _meta_entry(i) for i in infos},
        companions=companions,
        llm_model=llm_model,
    )
    save_state(state)
    return state


def _init_group_without_prescreen(group_infos: list[ImageInfo]) -> GroupState:
    ordered = sorted(group_infos, key=lambda i: _ai_pair_score(i), reverse=True)
    paths = [info.path for info in ordered]
    gs = GroupState(images=list(paths))
    if len(paths) == 1:
        gs.winner = paths[0]
        gs.finished = True
    else:
        gs.left = paths[0]
        gs.right = paths[1]
        gs.pending = paths[2:]
    return gs

def _init_group_with_prescreen(
    group_infos: list[ImageInfo],
    strength: str,
    main_subject_ids: Optional[set] = None,
) -> GroupState:
    """新版组内相对排名 + 多信号合议初筛。

    流程：
    1. 算每张的 composite 分（美学 + 主体锐度 + 脸质 + 技术分），主角出现加分。
    2. 单图绝对致命旗（截图 / 严重曝光）→ 直接 reject。
    3. 多图：组内按 composite 降序。AI 候选 = 第一名。
       垫底 bottom_frac 的、且绝对分 < min_absolute、且 fatal_flags >= min_fatal → reject。
    4. 组内全部都低于 min_absolute → AI 撒手（全留进擂台）。
    5. 仅剩 1 张 → 直接当 winner（auto_selected）。
    """
    paths = [info.path for info in group_infos]
    gs = GroupState(images=list(paths))

    profile = PRESCREEN_PROFILES.get(strength, PRESCREEN_PROFILES["standard"])

    # ---- 步骤 1：单图绝对致命否决（仅当问题特别明显） ----
    candidates: list[ImageInfo] = []
    for info in group_infos:
        flags = _quality_flags(info)
        # 截图 / 文件异常小 / 严重过曝/欠曝 → 直接 reject（这是工程师都同意的明显问题）
        absolute_fatal = bool(flags & {"too_small", "tiny_file"})
        auto_reason = _auto_reject_reason(info)
        if auto_reason or absolute_fatal:
            reason = auto_reason or "明显非拍摄文件"
            gs.losers.append(info.path)
            gs.auto_rejected.append(info.path)
            gs.auto_reject_reasons[info.path] = reason
        else:
            candidates.append(info)

    if not candidates:
        gs.finished = True
        gs.auto_selected = bool(paths)
        return gs

    if len(candidates) == 1:
        gs.winner = candidates[0].path
        gs.finished = True
        gs.auto_selected = len(paths) > 1 or bool(gs.auto_rejected)
        return gs

    # ---- 步骤 2：主角识别 → composite 分 ----
    def _has_main_subject(info: ImageInfo) -> bool:
        if not main_subject_ids:
            return False
        ids = getattr(info, "_main_subject_ids", None)
        if ids is None:
            return False
        return bool(ids & main_subject_ids)

    scored = [
        (info, _ai_pair_score(info, main_subject_present=_has_main_subject(info)))
        for info in candidates
    ]
    scored.sort(key=lambda x: x[1], reverse=True)

    # ---- 步骤 3：相对淘汰（多信号合议） ----
    n = len(scored)
    top_score = scored[0][1]

    # 极端情况：组内全部都低于 min_absolute → 全留，AI 撒手
    if top_score < profile["min_absolute"]:
        survivors = [info for info, _ in scored]
    else:
        # 至少 1 张可候选（n=2 时也能拒最差那张）；上限 n//2 保证至少留一半进擂台。
        # 之前 max(0, int(n*0.3)) → n=2/3 时 bottom_count=0，小组永远拒不到。
        if n >= 2:
            bottom_count = max(1, int(round(n * profile["bottom_frac"])))
            bottom_count = min(bottom_count, n // 2 if n >= 4 else 1)
        else:
            bottom_count = 0
        min_relative_gap = profile.get("min_relative_gap", 1.0)
        max_keep_score = profile.get("max_keep_score", 999.0)
        survivors: list[ImageInfo] = []
        for rank, (info, score) in enumerate(scored):
            is_bottom = rank >= n - bottom_count
            fatal = _fatal_flags(info)
            # 两条拒片路径，垫底排名是共同前提：
            # A) 经典路径：绝对分低 + fatal 信号合议达标（适合"真有硬伤"）
            # B) 相对路径：比组内 top 落后 ≥ min_relative_gap 且自身没好到能锁定（
            #    适合"组里都没硬伤但有明显强弱"——这是实测中的常态，
            #    之前 expert 模式完全拒不到任何这类图）
            path_absolute = (score < profile["min_absolute"]
                             and fatal >= profile["min_fatal"])
            score_gap_pct = ((top_score - score) / top_score) if top_score > 0 else 0
            path_relative = (score_gap_pct >= min_relative_gap
                             and score < max_keep_score)
            should_reject = is_bottom and (path_absolute or path_relative)
            if should_reject:
                if path_relative and not path_absolute:
                    reason = "同组美学/质量评分明显落后"
                else:
                    reason = _auto_reject_reason(info) or "同组中评分明显较低"
                gs.losers.append(info.path)
                gs.auto_rejected.append(info.path)
                gs.auto_reject_reasons[info.path] = reason
            else:
                survivors.append(info)

    if not survivors:
        gs.finished = True
        gs.auto_selected = True
        return gs

    if len(survivors) == 1:
        gs.winner = survivors[0].path
        gs.finished = True
        gs.auto_selected = True
        return gs

    # 把 AI 候选放在第一位，让擂台一开始就是它
    survivor_scores = {info.path: _ai_pair_score(info, _has_main_subject(info))
                       for info in survivors}
    survivors.sort(key=lambda i: survivor_scores[i.path], reverse=True)

    remaining = [info.path for info in survivors]
    gs.left = remaining[0]
    gs.right = remaining[1] if len(remaining) > 1 else None
    gs.pending = remaining[2:]
    return gs

def _identify_main_subjects(infos: list[ImageInfo]) -> set:
    """全相册人脸聚类 → 找出"主角"人脸 ID 集合。

    返回 set[int] —— 主角的脸簇 id。同时把 `_main_subject_ids` 字段直接挂到
    每张 info 上（per-image 主角集合），后续 _init_group_with_prescreen 直接读。

    定义：出现次数 ≥ max(3, 总人脸数 × 0.2) 的脸簇就算主角。
    人脸 ID 匹配阈值：cosine 余弦 > 0.65。
    """
    import numpy as np

    # 收集 (info_idx, face_idx, embedding)
    all_embs = []
    for i, info in enumerate(infos):
        embs = info.face_embeddings or []
        for j, e in enumerate(embs):
            all_embs.append((i, j, e))

    if not all_embs:
        for info in infos:
            info._main_subject_ids = set()
        return set()

    # 简易贪心聚类：按顺序遍历，跟所有现有簇心比；最相似且 > 0.65 则归入，否则新建簇
    cluster_centers = []  # 簇心向量
    cluster_counts = []   # 每簇人脸数
    cluster_members = []  # 每个 face 属于哪个簇
    SIM_TH = 0.65

    for (i, j, e) in all_embs:
        if not cluster_centers:
            cluster_centers.append(e.copy())
            cluster_counts.append(1)
            cluster_members.append(0)
            continue
        # 计算和各簇心的余弦
        sims = [float(np.dot(e, c)) for c in cluster_centers]
        best = int(np.argmax(sims))
        if sims[best] > SIM_TH:
            # 增量更新簇心
            n_old = cluster_counts[best]
            new_center = (cluster_centers[best] * n_old + e) / (n_old + 1)
            # L2 归一保持
            norm = float(np.linalg.norm(new_center)) + 1e-8
            cluster_centers[best] = (new_center / norm).astype(np.float32)
            cluster_counts[best] += 1
            cluster_members.append(best)
        else:
            cluster_centers.append(e.copy())
            cluster_counts.append(1)
            cluster_members.append(len(cluster_centers) - 1)

    # 主角阈值
    n_faces = len(all_embs)
    main_threshold = max(3, int(n_faces * 0.20))
    main_ids = {cid for cid, cnt in enumerate(cluster_counts) if cnt >= main_threshold}

    # 把每张照片含哪些 cluster id 写到 info 上
    per_image: dict[int, set] = {}
    for (i, j, _), cid in zip(all_embs, cluster_members):
        per_image.setdefault(i, set()).add(cid)
    for i, info in enumerate(infos):
        info._main_subject_ids = per_image.get(i, set())

    if main_ids:
        logger.info(f"主角识别：发现 {len(main_ids)} 个主角脸簇（总簇数 {len(cluster_centers)}，"
                    f"总人脸 {n_faces}）。出现次数 {[cluster_counts[i] for i in main_ids]}")
    return main_ids

def build_session_from_groups(folder: str, dry_run: bool, mode: str,
                              raw_groups, infos: list[ImageInfo],
                              threshold_near: int, threshold_far: int,
                              near_seconds: int,
                              prescreen_enabled: bool = True,
                              prescreen_strength: str = "standard",
                              engine: str = "expert",
                              llm_model: Optional[str] = None) -> SessionState:
    # 全局主角识别（pre-pass：所有照片做一次脸簇）—— expert 模式才有 face embedding
    main_subjects = (
        _identify_main_subjects(infos)
        if (prescreen_enabled and engine == "expert") else set()
    )

    groups: list[GroupState] = []
    for g in raw_groups:
        if prescreen_enabled:
            gs = _init_group_with_prescreen(list(g), prescreen_strength,
                                            main_subject_ids=main_subjects)
        else:
            gs = _init_group_without_prescreen(list(g))
        groups.append(gs)
    meta = {i.path: _meta_entry(i) for i in infos}
    companions = {
        i.path: list(getattr(i, "companions", None) or [])
        for i in infos
        if getattr(i, "companions", None)
    }
    state = SessionState(
        folder=folder, dry_run=dry_run, mode=mode, engine=engine, groups=groups,
        threshold_near=threshold_near, threshold_far=threshold_far,
        near_seconds=near_seconds, prescreen_enabled=prescreen_enabled,
        prescreen_strength=prescreen_strength, prescreen_reviewed=False, meta=meta,
        companions=companions, llm_model=llm_model,
    )
    save_state(state)
    apply_pending_groups(state)
    save_state(state)
    return state

def apply_pending_groups(state: SessionState) -> list[dict]:
    """对所有 finished 但未 applied 的组补做物理处理（dry-run 不实际搬运、不置 applied）。"""
    results = []
    for g in state.groups:
        if g.finished and not g.applied:
            results.append(apply_group(g, state.folder, state.dry_run, state.mode, state))
    return results

def advance(group: GroupState, loser_side: str) -> None:
    if group.finished:
        return

    # 全要 / 全不要会清空两侧。如果 pending 里只剩奇数张漏到一侧，那张
    # 用户其实"还没看见"，不能像 pick-* 那样把当前 left/right 当成 user 已选
    # 直接钦定为 winner。drained_both 用来跳过这种情况下的 auto-finalize。
    drained_both = loser_side in ("both", "neither")

    if loser_side == "both":
        if group.left:
            group.losers.append(group.left)
        if group.right:
            group.losers.append(group.right)
        group.left = None
        group.right = None
    elif loser_side == "neither":
        # 全要：左右都进 extra_winners
        if group.left:
            group.extra_winners.append(group.left)
        if group.right:
            group.extra_winners.append(group.right)
        group.left = None
        group.right = None
    elif loser_side == "left":
        if group.left:
            group.losers.append(group.left)
        group.left = None
    elif loser_side == "right":
        if group.right:
            group.losers.append(group.right)
        group.right = None
    else:
        return

    if group.pending and group.left is None:
        group.left = group.pending.pop(0)
    if group.pending and group.right is None:
        group.right = group.pending.pop(0)

    if not group.pending:
        if group.left and not group.right:
            if drained_both:
                # 漏检：用户没看过这张，停在单张待决态等用户决定
                return
            group.winner = group.left
            group.finished = True
        elif group.right and not group.left:
            if drained_both:
                return
            group.winner = group.right
            group.finished = True
        elif not group.left and not group.right:
            group.winner = None
            group.finished = True

def kick_side(group: GroupState, side: str) -> bool:
    """单独把某一侧丢入 losers。返回是否动作成功。"""
    if group.finished:
        return False
    if side == "left" and group.left:
        group.losers.append(group.left)
        group.left = None
    elif side == "right" and group.right:
        group.losers.append(group.right)
        group.right = None
    else:
        return False

    if group.pending and group.left is None:
        group.left = group.pending.pop(0)
    if group.pending and group.right is None:
        group.right = group.pending.pop(0)

    if not group.pending:
        if group.left and not group.right:
            group.winner = group.left
            group.finished = True
        elif group.right and not group.left:
            group.winner = group.right
            group.finished = True
        elif not group.left and not group.right:
            group.winner = None
            group.finished = True
    return True

def _do_transfer(src: str, dst: Path, mode: str) -> tuple[bool, Optional[str]]:
    try:
        if mode == "copy":
            shutil.copy2(src, dst)
        else:
            shutil.move(src, dst)
        return True, None
    except FileNotFoundError as e:
        return False, f"文件不存在: {e}"
    except OSError as e:
        return False, str(e)

def apply_group(group: GroupState, folder: str, dry_run: bool, mode: str,
                session: Optional[SessionState] = None) -> dict:
    if group.applied or not group.finished:
        return {"skipped": True}

    # 没东西要搬（异常状态：finished 但没 winner 也没 waste），仅标 applied，
    # 不创建空 winners/ waste/。正常单图组在 build_session 时已被赋 winner=images[0]。
    has_winner = bool(group.winner) or bool(group.extra_winners)
    has_losers = bool(group.losers)
    if not has_winner and not has_losers:
        if not dry_run:
            group.applied = True
        return {"winner": None, "extra_winners": [], "losers": [], "failed": [],
                "dry_run": dry_run, "mode": mode, "noop": True}

    win_d = winners_dir(folder)
    lose_d = losers_dir(folder)
    if has_winner:
        win_d.mkdir(exist_ok=True)
    if has_losers:
        lose_d.mkdir(exist_ok=True)

    moved = {"winner": None, "extra_winners": [], "losers": [], "failed": [],
             "dry_run": dry_run, "mode": mode}

    def _get_comps(p: str) -> list[str]:
        return list(session.companions.get(p, [])) if session else []

    if group.winner:
        old = group.winner
        comps = _get_comps(old)
        target_preview = _unique_target(win_d, Path(old).name)
        moved["winner"] = {"from": old, "to": str(target_preview)}
        if not dry_run:
            result = _transfer_main_with_companions(old, win_d, mode, comps)
            if result["ok"]:
                new_main = result["main_target"]
                group.move_log.append({"src": old, "dst": new_main, "kind": "winner"})
                _record_companion_log(group, result["companion_pairs"], "winner_companion")
                moved["winner"] = {"from": old, "to": new_main}
                for cf in result["companion_failed"]:
                    moved["failed"].append(cf)
                if mode == "move":
                    if session is not None and old in session.meta:
                        session.meta[new_main] = session.meta[old]
                    _update_session_companions_after_move(
                        session, old, new_main, result["companion_pairs"]
                    )
                    group.winner = new_main
            else:
                moved["failed"].append({"path": old, "reason": result["main_error"]})

    new_extras = []
    for extra in group.extra_winners:
        comps = _get_comps(extra)
        target_preview = _unique_target(win_d, Path(extra).name)
        moved["extra_winners"].append({"from": extra, "to": str(target_preview)})
        if not dry_run:
            result = _transfer_main_with_companions(extra, win_d, mode, comps)
            if result["ok"]:
                new_main = result["main_target"]
                group.move_log.append({"src": extra, "dst": new_main, "kind": "winner"})
                _record_companion_log(group, result["companion_pairs"], "winner_companion")
                for cf in result["companion_failed"]:
                    moved["failed"].append(cf)
                if mode == "move":
                    if session is not None and extra in session.meta:
                        session.meta[new_main] = session.meta[extra]
                    _update_session_companions_after_move(
                        session, extra, new_main, result["companion_pairs"]
                    )
                    new_extras.append(new_main)
                else:
                    new_extras.append(extra)
            else:
                moved["failed"].append({"path": extra, "reason": result["main_error"]})
                new_extras.append(extra)
        else:
            new_extras.append(extra)
    group.extra_winners = new_extras

    new_losers = []
    for loser in group.losers:
        comps = _get_comps(loser)
        target_preview = _unique_target(lose_d, Path(loser).name)
        moved["losers"].append({"from": loser, "to": str(target_preview)})
        if not dry_run:
            result = _transfer_main_with_companions(loser, lose_d, mode, comps)
            if result["ok"]:
                new_main = result["main_target"]
                group.move_log.append({"src": loser, "dst": new_main, "kind": "loser"})
                _record_companion_log(group, result["companion_pairs"], "loser_companion")
                for cf in result["companion_failed"]:
                    moved["failed"].append(cf)
                if mode == "move":
                    if session is not None and loser in session.meta:
                        session.meta[new_main] = session.meta[loser]
                    _update_session_companions_after_move(
                        session, loser, new_main, result["companion_pairs"]
                    )
                    new_losers.append(new_main)
                else:
                    new_losers.append(loser)
            else:
                moved["failed"].append({"path": loser, "reason": result["main_error"]})
                new_losers.append(loser)
        else:
            new_losers.append(loser)
    group.losers = new_losers

    if not dry_run and not moved["failed"]:
        group.applied = True
    elif not dry_run and moved["failed"]:
        # 只要还有失败项，applied 仍标记为 True 防止反复重试同一批，但 failed 列表保留供 UI 提示
        group.applied = True
    return moved

def _unique_target(folder: Path, name: str) -> Path:
    target = folder / name
    if not target.exists():
        return target
    stem, suffix = target.stem, target.suffix
    i = 1
    while True:
        candidate = folder / f"{stem}_{i}{suffix}"
        if not candidate.exists():
            return candidate
        i += 1

def _transfer_main_with_companions(
    src_main: str,
    target_dir: Path,
    mode: str,
    companions: list[str],
) -> dict:
    """搬主文件 + 同 stem 搬伴随文件到 target_dir。

    伴随文件统一沿用主文件最终 stem（_unique_target 之后的）来命名，
    保证 winner.CR2 和 winner.JPG 始终成对、且后缀不变。

    返回 dict 包含：
      ok: bool                 主文件是否搬成功
      main_target: str|None    主文件最终位置
      main_error: str|None     主文件失败原因
      companion_pairs: list    [(src, dst), ...]，成功搬的 companions
      companion_failed: list   [{"path", "reason"}, ...]
    """
    target = _unique_target(target_dir, Path(src_main).name)
    ok, err = _do_transfer(src_main, target, mode)
    if not ok:
        return {
            "ok": False, "main_target": None, "main_error": err,
            "companion_pairs": [], "companion_failed": [],
        }
    final_stem = Path(target).stem
    pairs: list[tuple[str, str]] = []
    failed: list[dict] = []
    for comp in companions:
        comp_name = final_stem + Path(comp).suffix
        comp_target = _unique_target(target_dir, comp_name)
        ok_c, err_c = _do_transfer(comp, comp_target, mode)
        if ok_c:
            pairs.append((comp, str(comp_target)))
        else:
            failed.append({"path": comp, "reason": err_c})
    return {
        "ok": True, "main_target": str(target), "main_error": None,
        "companion_pairs": pairs, "companion_failed": failed,
    }

def _record_companion_log(group: "GroupState", pairs: list[tuple[str, str]], kind: str) -> None:
    for src, dst in pairs:
        group.move_log.append({"src": src, "dst": dst, "kind": kind})

def _update_session_companions_after_move(
    session: Optional["SessionState"], old_primary: str,
    new_primary: str, new_comp_pairs: list[tuple[str, str]],
) -> None:
    """move 模式下 primary 路径变了，把 session.companions 的映射同步过来。"""
    if session is None:
        return
    if old_primary in session.companions:
        session.companions.pop(old_primary)
    if new_comp_pairs:
        session.companions[new_primary] = [dst for _, dst in new_comp_pairs]

def reopen_group(group: GroupState, folder: str, mode: str,
                 session: SessionState) -> dict:
    """物理倒带 + 状态重置：把已搬到 winners/losers 的文件还原回根目录，
    然后清空决策状态让用户重新挑这组。

    - copy 模式：winners/losers 是副本 → 删掉副本即可，原图本来就在根目录。
    - move 模式：原图本体在 winners/losers → 搬回根目录，名字冲突时加 _1 _2 后缀。
    - move_log 缺失或文件已不在目标位置：跳过该项，记入 failed 但不阻断整个流程。
    """
    failed: list[dict] = []
    root = Path(folder)
    # 记录：本次反悔涉及的 (old_dst_primary -> restored_src_primary) 映射，
    # 用于把 session.companions 的 key 从 winners/ 路径换回原 src 路径。
    primary_restorations: dict[str, str] = {}
    # companion 也类似：(old_dst -> restored_src)，最后统一回写 session.companions
    companion_restorations: dict[str, str] = {}
    if group.applied and group.move_log:
        for entry in group.move_log:
            src = entry.get("src", "")
            dst = entry.get("dst", "")
            kind = entry.get("kind", "")
            is_companion = kind.endswith("_companion")
            dst_p = Path(dst)
            if not dst_p.exists():
                failed.append({"path": dst, "reason": "目标不存在（可能已被手动删除/移动）"})
                continue
            if mode == "copy":
                try:
                    dst_p.unlink()
                except OSError as e:
                    failed.append({"path": dst, "reason": str(e)})
                else:
                    # copy 模式下 src 本来就在原地，companions 映射不需要改 key
                    pass
            else:  # move
                src_p = Path(src) if src else root / dst_p.name
                # src 位置可能已被同名文件占用（罕见，比如用户手动放回去过）
                if src_p.exists():
                    src_p = _unique_target(root, src_p.name)
                try:
                    shutil.move(str(dst_p), str(src_p))
                    if dst in session.meta:
                        session.meta[str(src_p)] = session.meta.pop(dst)
                    if is_companion:
                        companion_restorations[dst] = str(src_p)
                    else:
                        primary_restorations[dst] = str(src_p)
                except OSError as e:
                    failed.append({"path": dst, "reason": str(e)})

    # move 模式下：把 session.companions 的 key 从 winners/losers 路径换回原 primary 路径，
    # 同时把 value 里的 companion 路径也换回 restored 位置。
    if primary_restorations and mode == "move":
        for old_primary, new_primary in primary_restorations.items():
            if old_primary in session.companions:
                old_comps = session.companions.pop(old_primary)
                # 用 companion_restorations 反查每个 companion 的还原后位置
                new_comps = [companion_restorations.get(c, c) for c in old_comps]
                session.companions[new_primary] = new_comps

    # 状态重置：回到"刚分组完，还没动手挑"的样子
    group.move_log = []
    group.winner = None
    group.extra_winners = []
    group.losers = []
    if len(group.images) == 1:
        # 单图组反悔：放进擂台单边，让用户决定保留还是丢
        group.left = group.images[0]
        group.right = None
        group.pending = []
    else:
        group.left = group.images[0] if group.images else None
        group.right = group.images[1] if len(group.images) > 1 else None
        group.pending = list(group.images[2:])
    group.finished = False
    group.applied = False
    return {"failed": failed}

def _run_job(folder: str, dry_run: bool, mode: str, wipe_cache: bool,
             threshold_near: int, threshold_far: int, near_seconds: int,
             prescreen_enabled: bool, prescreen_strength: str,
             face_aware: bool = True, engine: str = "expert",
             llm_model: Optional[str] = None) -> None:
    job = runtime.JOB
    assert job is not None
    engine = "expert"
    if not llm_model:
        from pic_selecter import llm_judge
        llm_model = llm_judge.DEFAULT_EXPERT_VISION_MODEL
    # 一次性运行：每次 start 都清掉旧的 state.json / winners / waste / 缩略图盘缓存。
    _wipe_caches(folder)
    runtime.LAST_INFOS = None
    setup_logger(folder)
    # 单任务日志（每次 /api/start 一个文件，便于复盘单次运行的数据）
    jlog = _open_job_log(folder, engine, llm_model)
    if jlog:
        jlog.header(
            folder=folder,
            engine=engine,
            mode=mode,
            dry_run=dry_run,
            prescreen=f"{prescreen_enabled}/{prescreen_strength}",
            face_aware=face_aware,
            llm_model=llm_model or "(none)",
            threshold_near=threshold_near,
            threshold_far=threshold_far,
            near_seconds=near_seconds,
        )
    try:
        job.started_at = time.time()

        def _job_progress(done: int, total: int, name: str):
            job.done = done
            job.total = total
            job.current = name

        def _cancel_check() -> bool:
            return job.cancel_requested

        def _job_event(event: str, detail: str):
            if jlog:
                jlog.event(event, detail)

        # ---- 启动期能力硬校验：缺一即报错，不进入"假装在跑"的状态 ----
        job.status = "checking"
        job.label = f"校验 {engine} 模式依赖..."
        if jlog: jlog.event("CHECK", f"engine={engine} 依赖校验中…")
        logger.info(f"[{engine}] 启动任务：folder={folder} prescreen={prescreen_enabled}/{prescreen_strength} mode={mode}")
        _require_engine(engine, llm_model)
        if jlog: jlog.event("CHECK", "依赖校验通过")

        job.status = "hashing"
        if engine == "fast":
            job.label = "正在扫描照片、计算每张图的画面指纹..."
        else:
            job.label = "正在扫描照片：基础工具分析 → qwen3-vl 评审 → qwen3:14b 推理..."
        infos, skipped = grouper.compute_infos(
            folder,
            progress=_job_progress,
            cancel_check=_cancel_check,
            strength=prescreen_strength if prescreen_enabled else "standard",
            face_aware=face_aware and prescreen_enabled and engine == "expert",
            event_cb=_job_event,
            engine=engine,
            llm_model=llm_model,
        )
        if _cancel_check():
            raise CancelledError()
        job.skipped = list(skipped)
        _record_skipped(folder, skipped)

        if prescreen_enabled:
            rejected, reasons = _prescreen_rejections(infos)
            # 落总结到 log.txt：每个 reject 一行，便于复盘
            from collections import Counter
            reason_counts = Counter(reasons.values())
            logger.info(
                f"[{engine}] 初筛汇总：共 {len(infos)} 张，自动 reject {len(rejected)} 张"
            )
            for r, n in reason_counts.most_common():
                logger.info(f"[{engine}]   · {r}: {n} 张")
            sess = build_prescreen_session_from_infos(
                folder, dry_run, mode, infos,
                threshold_near, threshold_far, near_seconds,
                prescreen_enabled, prescreen_strength, engine=engine,
                llm_model=llm_model,
            )
            if _cancel_check() or job.status == "cancelled":
                raise CancelledError()
            with runtime.LOCK:
                runtime.SESSION = sess
                runtime.LAST_INFOS = infos
            job.status = "done"
            if rejected:
                job.label = f"初筛出 {len(rejected)} 张失败照片，等待复核"
            else:
                job.label = f"扫描 {len(infos)} 张，未发现失败照片"
            job.done = job.total = len(infos)
            job.finished_at = time.time()
            if jlog:
                jlog.footer(
                    status="done(prescreen)",
                    extra={
                        "total_images": len(infos),
                        "prescreen_rejected": len(rejected),
                        "label": job.label,
                    },
                )
            return

        job.status = "grouping"
        job.label = "构建分组..."
        raw_groups = group_infos(
            infos,
            threshold_near=threshold_near,
            threshold_far=threshold_far,
            near_seconds=near_seconds,
            engine=engine,
        )
        sess = build_session_from_groups(
            folder, dry_run, mode, raw_groups, infos,
            threshold_near, threshold_far, near_seconds,
            prescreen_enabled=False,
            prescreen_strength=prescreen_strength,
            engine=engine,
        )
        sess.runtime = _normalize_runtime(os.environ.get("PIC_SELECTER_RUNTIME"))
        sess.prescreen_enabled = prescreen_enabled
        sess.prescreen_strength = prescreen_strength
        sess.prescreen_reviewed = True
        save_state(sess)
        if _cancel_check() or job.status == "cancelled":
            raise CancelledError()
        with runtime.LOCK:
            runtime.SESSION = sess
            runtime.LAST_INFOS = infos
        job.status = "done"
        if skipped:
            job.label = f"共 {len(sess.groups)} 组（跳过 {len(skipped)} 张无法读取）"
        else:
            job.label = f"共 {len(sess.groups)} 组"
        job.done = job.total = len(sess.groups)
        job.finished_at = time.time()
        if jlog:
            jlog.footer(
                status="done",
                extra={
                    "groups": len(sess.groups),
                    "skipped": len(skipped),
                    "label": job.label,
                },
            )
    except CancelledError:
        # 状态可能已由 api_cancel_job 提前置位
        if job.status != "cancelled":
            job.status = "cancelled"
            job.label = "已取消"
            job.finished_at = time.time()
        logger.info("job cancelled")
        if jlog: jlog.footer(status="cancelled")
    except Exception as e:
        logger.exception("job error")
        job.status = "error"
        job.error = str(e)
        job.finished_at = time.time()
        if jlog: jlog.footer(status="error", error=str(e))
    finally:
        _close_job_log()

def _run_watermark_job(src_paths: list[str], dst: Path, cfg) -> None:
    job = runtime.WATERMARK_JOB
    assert job is not None
    from pic_selecter.watermark import batch_export

    def _progress(done: int, total: int, name: str):
        job.done = done
        job.total = total
        job.current = name

    def _cancel():
        return job.cancel_requested

    try:
        result = batch_export(src_paths, dst, cfg,
                              progress_cb=_progress, cancel_check=_cancel)
        job.ok = result["ok"]
        job.failed = result["failed"]
        job.finished_at = time.time()
        if job.cancel_requested:
            job.status = "cancelled"
        else:
            job.status = "done"
        logger.info(
            f"watermark: 完成 ok={result['ok']} failed={len(result['failed'])} "
            f"out={dst}"
        )
    except Exception as e:
        logger.exception("watermark batch error")
        job.status = "error"
        job.error = f"{type(e).__name__}: {e}"
        job.finished_at = time.time()


def _wipe_caches(folder: str) -> None:
    """全新开始：把目录恢复到"从没用过本工具"的状态。

    - copy 模式：winners/ waste/ 是副本，原图还在根目录 → 直接删 winners/ waste/。
    - move 模式：winners/ waste/ 里就是原图本体 → 把文件搬回根目录再删空目录。
    - 同时清掉 phash 缓存、session 进度、_pic_selecter/（日志/缩略图/skipped）。
    """
    # 先读上次的 mode（在删 state 之前），决定 winners/waste 怎么处理。
    # 读不到时默认按 move 处理（先把文件搬回根目录再删空）—— 这样即使原本是
    # copy 模式也只是产生重名副本，不会丢图；反过来按 copy 误删就是真丢数据。
    prev_mode = "move"
    sp = state_path(folder)
    if sp.exists():
        try:
            data = json.loads(sp.read_text())
            if data.get("mode") in ("copy", "move"):
                prev_mode = data["mode"]
        except Exception as e:
            logger.warning(f"读 state 判断 mode 失败，按 move 兜底处理: {e}")

    root = Path(folder)
    for sub in ("winners", WASTE_DIR_NAME, "losers"):
        d = root / sub
        if not d.is_dir():
            continue
        if prev_mode == "move":
            # 把文件搬回根目录（重名时加 _1 _2 后缀）
            for f in list(d.iterdir()):
                if not f.is_file():
                    continue
                target = _unique_target(root, f.name)
                try:
                    shutil.move(str(f), str(target))
                except OSError as e:
                    logger.warning(f"还原 {f} 失败: {e}")
        try:
            shutil.rmtree(d)
        except OSError as e:
            logger.warning(f"删 {sub}/ 失败: {e}")

    # 清 state.json
    try:
        if sp.exists():
            sp.unlink()
    except OSError as e:
        logger.warning(f"清 state.json 失败 {sp}: {e}")

    pd = pic_dir(folder)
    if pd.exists():
        try:
            shutil.rmtree(pd)
        except OSError as e:
            logger.warning(f"清 _pic_selecter 目录失败: {e}")


def _require_engine(engine: str, llm_model: Optional[str] = None) -> None:
    """启动期硬校验当前 engine 的全部依赖。任何缺失 → 抛异常，由 _run_job 接住置 error。

    极速模式：cv2 (含 saliency 子模块) + imagehash —— 全部本地、无网络。
    选片模式：本地视觉工具栈 + Ollama qwen3-vl:8b/qwen3:14b。
              这里把模型一次性加载/校验完，失败立即抛。
    """
    if engine == "fast":
        import importlib
        for mod in ("cv2", "imagehash", "pic_selecter.fast_quality", "pic_selecter.fast_clustering"):
            try:
                importlib.import_module(mod)
            except ImportError as e:
                raise RuntimeError(f"[fast] 缺少依赖 {mod}: {e}") from e
        # A1 修复：fast 用 ORB（cv2 主包自带）+ 本地 FFT saliency（不依赖 contrib）。
        # 旧注释错说"含 saliency 子模块"——fast_quality._saliency_map 是 numpy FFT
        # 自己实现，不读 cv2.saliency。这里只校验 ORB 真能调起来。
        import cv2
        try:
            cv2.ORB_create()
        except Exception as e:
            raise RuntimeError(f"[fast] cv2.ORB_create 不可用：{type(e).__name__}: {e}") from e
        logger.info("[fast] 依赖校验通过：cv2(ORB), imagehash, fast_quality, fast_clustering")
    elif engine == "expert":
        try:
            import cv2  # noqa: F401
        except ImportError as e:
            raise RuntimeError(f"[expert] 缺少 cv2：{e}") from e
        from pic_selecter import vision
        from pic_selecter import llm_judge
        vision.require_expert_capabilities()  # imports 检查
        vision.prewarm_all()                  # 真正加载模型权重；失败 raise
        llm_judge.require_expert_llm_capabilities(llm_model or llm_judge.DEFAULT_EXPERT_VISION_MODEL)
        logger.info("[expert] 选片模式依赖校验通过：基础工具 + qwen3-vl:8b + qwen3:14b 全部就绪")

    elif engine == "tycoon":
        # 土豪模式：分组依赖 DINOv2 + InsightFace；初筛靠本地/云端视觉 LLM
        from pic_selecter import vision
        from pic_selecter import llm_judge
        vision.require_tycoon_capabilities()
        vision.prewarm_tycoon()
        llm_judge.require_llm_capabilities(llm_model)
        logger.info("[tycoon] 依赖校验通过：DINOv2 / InsightFace + 视觉 LLM 就绪")
    else:
        raise ValueError(f"未知 engine: {engine!r}")
