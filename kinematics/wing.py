"""单帧单翅角度：翅展 -> φ（stroke）/ θ（deviation）；弦向 -> η（pitch）。

翅展 plate_span 和弦线 plate_chord_line 来自平板（wing_plate.py）；弦向的正负号由整段连续链定（resolve_chord_signs）。
旧的对角线法（estimate_span / estimate_chord）见 commit a9a0a6c。
"""
from __future__ import annotations

import math

import numpy as np

from utils import geometry as geo
from .body import BodyFrame

SIGN_LEFT = {"wing_L": -1.0, "wing_R": 1.0}

SPAN_ORIENT_MIN_COS_MARGIN = 0.1
"""|cos(翅展轴, 翅质心 - 体质心)| 小于该值时，翅展朝向无法判定，该翅本帧报错（不猜）。"""


def phi_theta(span: np.ndarray, body_frame: BodyFrame, side: str) -> tuple[float, float]:
    """φ：翅展在拍动平面内相对 x_body 的方位角，[0, 360)，前拍极限附近为 0、后拍极限附近为 180，左右翅相同；
    θ：翅展偏离拍动平面的角度。单位为度。与 JEB hullAna_class.wingAngles 相同：侧向参考是 x_sp × n_sp（不是 y_body）。"""
    n_sp = body_frame.n_sp
    x_sp = geo.project_onto_plane(body_frame.x_body, n_sp)
    y_ref = np.cross(x_sp, n_sp)
    span_sp = geo.project_onto_plane(span, n_sp)

    phi = math.degrees(math.atan2(SIGN_LEFT[side] * float(np.dot(span_sp, y_ref)), float(np.dot(span_sp, x_sp)))) % 360.0
    theta = 90.0 - math.degrees(math.acos(np.clip(np.dot(n_sp, span), -1.0, 1.0)))
    return phi, theta


def _eta(chord: np.ndarray, span: np.ndarray, n_sp: np.ndarray, sign_left: float) -> float:
    """η：弦向在垂直翅展的平面内，相对 (翅展 × 拍动平面法向) 的角度。单位为度。"""
    le_spn = np.cross(n_sp, span) if sign_left > 0 else np.cross(span, n_sp)
    le_spn = le_spn / np.linalg.norm(le_spn)
    sp_chord = np.cross(span, le_spn)
    sp_chord = sp_chord / np.linalg.norm(sp_chord)
    x = float(np.dot(chord, le_spn))
    y = float(np.dot(chord, sp_chord))
    return math.degrees(math.atan2(sign_left * y, x))


def plate_span(fit, body_cm: np.ndarray) -> np.ndarray:
    """平板翅展（翅根 -> 翅尖）：平板主轴，令其指向平板质心远离身体质心的方向。"""
    out_ref = fit.centroid - np.asarray(body_cm, dtype=float)
    out_ref_norm = float(np.linalg.norm(out_ref))
    cos_margin = abs(float(np.dot(fit.span_axis, out_ref)) / out_ref_norm) if out_ref_norm > 0.0 else 0.0
    if cos_margin < SPAN_ORIENT_MIN_COS_MARGIN:
        raise ValueError(f"plate_span: span sign ambiguous (|cos|={cos_margin:.4f} < {SPAN_ORIENT_MIN_COS_MARGIN})")
    return geo.orient_to_reference(fit.span_axis, out_ref)



LINK_MIN_COS = 0.5
"""相邻两帧弦线 |cos| 不小于该值（夹角 <= 60°）才连成一条连续链；否则断链。"""


def plate_chord_line(fit, span: np.ndarray) -> np.ndarray:
    """未定号的弦线 = 平板法向 × 翅展。"""
    return geo.unit(np.cross(fit.normal, span))


def resolve_chord_signs(
    frame_ids: list[int], span: dict[int, np.ndarray], chord_line: dict[int, np.ndarray]
) -> tuple[dict[int, np.ndarray], dict[int, float]]:
    """一只翅整段弦线定号：前缘朝运动方向 + 逐帧连续链。

    1. 连续链：相邻帧都有效且 |c_t·c_{t+1}| >= LINK_MIN_COS 时相连，链内按点积 >= 0 逐帧对齐符号。
       翻转（换向）时弦向转得快但逐帧仍连续，链会穿过换向，所以一条链同时拿到上、下拍两侧的证据。
    2. 运动证据：翅展中心差分 v = s_{t+1} − s_{t−1}，去掉沿翅展的分量后与弦线点积 e_t = c_t·v⊥。
       e_t 的大小正比于翅展角速度，换向附近角速度趋于零，证据自然趋于零，不会被硬判。
    3. 每条链取 sign(Σ e_t) 作为整体符号（前缘 = 运动方向）。返回 (frame_id -> 定号弦向, frame_id -> 所在链的
       一致度 |Σe|/Σ|e|)。整条链没有任何运动证据时沿用上一条链末帧的方向。
    """
    valid = [f for f in frame_ids if f in chord_line]
    chains: list[list[int]] = []
    aligned: dict[int, np.ndarray] = {}
    for f in valid:
        c = chord_line[f]
        prev = f - 1
        if chains and chains[-1][-1] == prev and abs(float(np.dot(aligned[prev], c))) >= LINK_MIN_COS:
            aligned[f] = c if float(np.dot(aligned[prev], c)) >= 0.0 else -c
            chains[-1].append(f)
        else:
            aligned[f] = c
            chains.append([f])

    out: dict[int, np.ndarray] = {}
    conf: dict[int, float] = {}
    last: np.ndarray | None = None
    for chain in chains:
        e = []
        for f in chain:
            if (f - 1) in span and (f + 1) in span:
                v = span[f + 1] - span[f - 1]
                v = v - span[f] * float(np.dot(v, span[f]))
                e.append(float(np.dot(aligned[f], v)))
        total, mag = float(np.sum(e)), float(np.sum(np.abs(e)))
        if mag > 0.0:
            sign = 1.0 if total >= 0.0 else -1.0
            c_val = abs(total) / mag
        else:
            sign = 1.0 if last is None or float(np.dot(last, aligned[chain[0]])) >= 0.0 else -1.0
            c_val = 0.0
        for f in chain:
            out[f] = sign * aligned[f]
            conf[f] = c_val
        last = out[chain[-1]]
    return out, conf


def eta_from_chord(chord: np.ndarray, span: np.ndarray, body_frame: BodyFrame, side: str) -> float:
    return _eta(chord, span, body_frame.n_sp, SIGN_LEFT[side])
