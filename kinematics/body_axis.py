"""整段的体长轴 x_body（带序列连续性修正）。

单帧 PCA 主轴在体点云接近圆盘时方向不稳，头尾符号也只能靠"头朝上"猜。这里改为整段处理：
1. 锚点帧：两翅展开、近似 T 字形，且体点云足够细长的帧。锚点帧的 PCA 主轴（朝上）是可信的，只用来给重启的链当引导。
2. 引导链：逐帧用上一帧的轴作为引导，取体点云两端的端点质心（far+CC），用头减尾得到本帧轴。
   遇到断帧时重新起链：优先用最近锚点的轴作为引导，没有锚点时用本帧 PCA 主轴（朝上）。
3. chain_up 头尾判据：每条引导链（链内头尾符号一致）按 Σ sin(pitch) 定一次头尾，< 0 则整条链取反。
旧的锚点校验头尾判据、points 体点见 commit a9a0a6c。
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from utils import geometry as geo
from .body import UP, end_centroids
from .io import FrameParts

MIN_BODY_POINTS = 10
ANGLE_DEV_QUANTILE = 0.25
"""锚点条件：两翅质心相对体轴偏离 90° 的平均值 <= 全段该分位数。"""
WING_SPAN_QUANTILE = 0.75
"""锚点条件：两翅质心间距 >= 全段该分位数。"""
EIGVAL_RATIO_ANCHOR_THRESHOLD = 0.2
"""锚点条件：体点云 PCA 第二/第一特征值之比 < 该值（足够细长）。"""

_RESET_METHODS = ("anchor_guide", "pca_up_fallback")


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    a_n = a / np.linalg.norm(a)
    b_n = b / np.linalg.norm(b)
    return float(np.degrees(np.arccos(float(np.clip(np.dot(a_n, b_n), -1.0, 1.0)))))


def _pca_axis_up(body_xyz: np.ndarray) -> tuple[np.ndarray, float]:
    """本帧 PCA 主轴（朝上）和第二/第一特征值之比。"""
    eigvals, eigvecs, _ = geo.weighted_pca(body_xyz)
    eigval_ratio = float(eigvals[-2] / eigvals[-1]) if eigvals[-1] > 0 else float("nan")
    return geo.orient_to_reference(eigvecs[:, -1], UP), eigval_ratio


def detect_anchors(frames: dict[int, FrameParts], frame_ids: list[int]) -> dict[int, np.ndarray]:
    """锚点帧 -> 该帧 PCA 主轴（朝上）。"""
    pca_axis, eigval_ratio, angle_dev, wing_span = {}, {}, {}, {}
    for fid in frame_ids:
        parts = frames[fid]
        pca_axis[fid], eigval_ratio[fid] = _pca_axis_up(parts.body)
        if len(parts.wing_L) == 0 or len(parts.wing_R) == 0:
            continue
        body_cm = parts.body.mean(axis=0)
        wing_L_cm, wing_R_cm = parts.wing_L.mean(axis=0), parts.wing_R.mean(axis=0)
        angle_L = _angle_deg(wing_L_cm - body_cm, pca_axis[fid])
        angle_R = _angle_deg(wing_R_cm - body_cm, pca_axis[fid])
        angle_dev[fid] = float(np.mean([abs(angle_L - 90.0), abs(angle_R - 90.0)]))
        wing_span[fid] = float(np.linalg.norm(wing_L_cm - wing_R_cm))

    if not angle_dev:
        return {}
    angle_dev_thr = float(np.quantile(list(angle_dev.values()), ANGLE_DEV_QUANTILE))
    wing_span_thr = float(np.quantile(list(wing_span.values()), WING_SPAN_QUANTILE))
    return {
        fid: pca_axis[fid] for fid in angle_dev
        if angle_dev[fid] <= angle_dev_thr
        and wing_span[fid] >= wing_span_thr
        and eigval_ratio[fid] < EIGVAL_RATIO_ANCHOR_THRESHOLD
    }


def _robust_x_body(
    body_xyz: np.ndarray, prev_axis: np.ndarray | None, anchor_axis: np.ndarray | None
) -> tuple[np.ndarray, str]:
    w = np.ones(body_xyz.shape[0])
    body_cm = (body_xyz * w[:, None]).sum(axis=0) / w.sum()
    if prev_axis is not None:
        guide_axis, method = geo.unit(prev_axis), "prev_frame_guide"
    elif anchor_axis is not None:
        guide_axis, method = geo.unit(anchor_axis), "anchor_guide"
    else:
        _, eigvecs, _ = geo.weighted_pca(body_xyz, w)
        guide_axis, method = geo.orient_to_reference(eigvecs[:, -1], UP), "pca_up_fallback"
    head_cm, tail_cm = end_centroids(body_xyz, body_cm, guide_axis, w)
    return geo.unit(head_cm - tail_cm), method


def _guide_chain(
    frames: dict[int, FrameParts], frame_ids: list[int], anchor_axes: dict[int, np.ndarray]
) -> tuple[dict[int, np.ndarray], dict[int, str]]:
    axes: dict[int, np.ndarray] = {}
    methods: dict[int, str] = {}
    prev_axis: np.ndarray | None = None
    prev_fid: int | None = None
    for fid in frame_ids:
        if prev_fid is None or fid - prev_fid > 1:
            prev_axis = None
        anchor_axis = None
        if prev_axis is None and anchor_axes:
            anchor_axis = anchor_axes[min(anchor_axes, key=lambda a: abs(a - fid))]
        try:
            axes[fid], methods[fid] = _robust_x_body(frames[fid].body, prev_axis, anchor_axis)
            prev_axis = axes[fid]
        except Exception as e:  # noqa: BLE001
            axes[fid], methods[fid] = np.full(3, np.nan), f"failed:{e}"
            prev_axis = None
        prev_fid = fid
    return axes, methods


def _split_chains(
    frame_ids: list[int], axes: dict[int, np.ndarray], methods: dict[int, str]
) -> list[list[int]]:
    """把逐帧的轴切成引导链（链内头尾符号一致）。切点：链重启、帧号不连续、失败帧、相邻有效帧 x 点积 < 0（保险）。"""
    chains: list[list[int]] = []
    cur: list[int] = []
    for fid in frame_ids:
        a = axes.get(fid)
        if a is None or np.any(np.isnan(a)):
            if cur:
                chains.append(cur)
            cur = []
            continue
        if cur and (fid - cur[-1] > 1 or methods.get(fid, "") in _RESET_METHODS
                    or float(np.dot(axes[cur[-1]], a)) < 0.0):
            chains.append(cur)
            cur = []
        cur.append(fid)
    if cur:
        chains.append(cur)
    return chains


def _flip_by_chains(
    frame_ids: list[int], axes: dict[int, np.ndarray], methods: dict[int, str],
) -> dict[int, np.ndarray]:
    """chain_up：每条引导链一个符号，S = Σ sin(pitch_t) < 0 则整条链取反。"""
    corrected = dict(axes)
    chains = _split_chains(frame_ids, axes, methods)
    log = []
    for chain in chains:
        sin_p = np.array([float(np.dot(axes[f], UP)) for f in chain])
        evid = float(sin_p.sum())
        flip = evid < 0.0
        if flip:
            for f in chain:
                corrected[f] = -corrected[f]
        log.append(f"{chain[0]}-{chain[-1]}:up={evid:+.4g}:{'flip' if flip else 'keep'}")
    print(f"[kinematics] chain_up: {len(chains)} chains; " + "; ".join(log))
    return corrected


def sequence_x_body(frames: dict[int, FrameParts], body_points: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """frame_id -> 单位 x_body。体点数不足或链失败的帧不在表里。
    body_points：frame_id -> 替代 parts.body 的体点（body_volume 的体素中心），锚点 PCA、引导链、端点质心都用它；
    表里没有的帧（体素退回）用原 parts.body。翅点不变。头尾符号按 chain_up 定。"""
    frames = {fid: (replace(p, body=body_points[fid]) if fid in body_points else p) for fid, p in frames.items()}
    frame_ids = sorted(fid for fid, p in frames.items() if len(p.body) >= MIN_BODY_POINTS)
    anchor_axes = detect_anchors(frames, frame_ids)
    axes, methods = _guide_chain(frames, frame_ids, anchor_axes)
    corrected = _flip_by_chains(frame_ids, axes, methods)
    return {fid: a for fid, a in corrected.items() if not np.any(np.isnan(a))}
