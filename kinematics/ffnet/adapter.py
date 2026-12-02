"""5100 个有序表面点 -> 9 个角 -> angles.csv 表（列、平滑与平板法相同）。

输入：每帧 (5100, 3) 点，实验室系（+z 朝上），米；点序 = 合成 gt.h5 的 surface（= Lang Qin canonical_points.npz）。
向量定义与合成评分器（eval-synth 分支 eval/synth/gt.py 的 compute_gt）相同：
  x_body  头+胸+腹点 -> gt_x_body（PCA 引导轴 + body.end_centroids，头端按头部点质心定向）；
  y_body  翅根 L − 翅根 R，去掉沿 x_body 的分量；翅根 = 胸部刚体拟合（Kabsch，模板 hinge_th_*）后的翅根位置；
  span    wing_span（翅质心 -> 翅尖）；chord  翅刚体拟合后的网格弦轴（模板 chord_w_*，已含前缘符号）。
角度：body.zero_roll_basis/_calculate_roll/stroke_plane_normal，wing.phi_theta/eta_from_chord。
平滑：smooth_body_angles（段首段尾不参与）-> run.wing_angles_in_smoothed_frame -> run.smooth_wing_columns（全部帧参与，
      不做 wing-qc：它的证据来自平板，网络没有对应量）。
模板常数 template.npz 是模型常数（由原型 learn.adapter --build-template 从训练段 gt.h5 求出，ffnet-proto 分支）。
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..body import BodyFrame, _calculate_roll, end_centroids, stroke_plane_normal, zero_roll_basis
from ..io import OUTPUT_COLUMNS
from ..run import full_window_frames, smooth_wing_columns, wing_angles_in_smoothed_frame
from ..smooth import smooth_body_angles, unwrap_centered
from ..wing import eta_from_chord, phi_theta

TEMPLATE = Path(__file__).resolve().parent / "template.npz"
BODY_PARTS = ("head", "thorax", "abdomen")
WING_KEY = {"L": "wing_left", "R": "wing_right"}
LE_SIGN = {"L": 1.0, "R": -1.0}  # = eval/synth/gt.py LE_SIGN
TIP_FRACTION = 0.05
TIP_MIN_COS = 0.5


def _unit(v):
    return v / np.linalg.norm(v)


def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Q ≈ R P + t（P 模板，Q 观测，(N,3)）。"""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, qc - R @ pc


# 以下两个函数逐字照搬 eval/synth/gt.py（评分器的 GT 定义）
def wing_span(wing_xyz: np.ndarray, body_cm: np.ndarray) -> np.ndarray:
    cm = wing_xyz.mean(axis=0)
    far = wing_xyz[np.argmax(np.linalg.norm(wing_xyz - body_cm, axis=1))]
    s0 = _unit(far - cm)
    if np.dot(cm - body_cm, s0) < 0:
        s0 = -s0
    rel = wing_xyz - cm
    dst = np.linalg.norm(rel, axis=1)
    cone = (rel @ s0) / np.maximum(dst, 1e-12) > TIP_MIN_COS
    cand, dc = wing_xyz[cone], dst[cone]
    tip = cand[np.argsort(-dc)[:int(math.ceil(len(cand) * TIP_FRACTION))]].mean(axis=0)
    s = _unit(tip - cm)
    return s if np.dot(cm - body_cm, s) >= 0 else -s


def gt_x_body(body_xyz: np.ndarray, head_xyz: np.ndarray) -> np.ndarray:
    w = np.ones(body_xyz.shape[0])
    cm = body_xyz.mean(axis=0)
    Q = body_xyz - cm
    guide = np.linalg.eigh(Q.T @ Q)[1][:, -1]
    if np.dot(head_xyz.mean(axis=0) - cm, guide) < 0:
        guide = -guide
    head_end, tail_end = end_centroids(body_xyz, cm, guide, w)
    x = _unit(head_end - tail_end)
    return x if np.dot(head_xyz.mean(axis=0) - cm, x) >= 0 else -x


class Adapter:
    def __init__(self, template: Path = TEMPLATE):
        t = np.load(template)
        self.part = t["part_id"]
        names = [str(n) for n in t["part_names"]]
        self.names = names
        self.canon = t["canon"]
        self.body = np.isin(self.part, [names.index(n) for n in BODY_PARTS])
        self.head = self.part == names.index("head")
        self.th = self.part == names.index("thorax")
        self.wing = {s: self.part == names.index(k) for s, k in WING_KEY.items()}
        self.hinge_th = {s: t[f"hinge_th_{s}"] for s in "LR"}
        self.chord_w = {s: t[f"chord_w_{s}"] for s in "LR"}

    def frame(self, P: np.ndarray) -> dict:
        """P (5100, 3) 实验室系 -> 一行：9 个角 + 向量（实验室系）。"""
        P = np.asarray(P, dtype=np.float64)
        x = gt_x_body(P[self.body], P[self.head])
        Rt, tt = kabsch(self.canon[self.th], P[self.th])
        hinge = {s: Rt @ self.hinge_th[s] + tt for s in "LR"}
        y = hinge["L"] - hinge["R"]
        y = _unit(y - x * np.dot(x, y))
        yaw, pitch, _, _ = zero_roll_basis(x)
        roll = _calculate_roll(yaw, pitch, y)
        n_sp = stroke_plane_normal(x, y)
        body_cm = P[self.body].mean(0)
        bf = BodyFrame(x, y, np.cross(x, y), n_sp, math.degrees(yaw), math.degrees(pitch), math.degrees(roll), body_cm)
        row = dict(yaw=bf.yaw, pitch=bf.pitch, roll=bf.roll, chord_conf_L=1.0, chord_conf_R=1.0, status="ok")
        for c, v in zip("xyz", n_sp):
            row[f"sp_normal_{c}"] = v
        for s in "LR":
            sp = wing_span(P[self.wing[s]], body_cm)
            Rw, _ = kabsch(self.canon[self.wing[s]], P[self.wing[s]])
            ch = Rw @ self.chord_w[s]
            row[f"phi_{s}"], row[f"theta_{s}"] = phi_theta(sp, bf, f"wing_{s}")
            row[f"eta_{s}"] = eta_from_chord(ch, sp, bf, f"wing_{s}")
            for c, v in zip("xyz", sp):
                row[f"span_{s}_{c}"] = v
            for c, v in zip("xyz", ch):
                row[f"chord_{s}_{c}"] = v
            for c, v in zip("xyz", hinge[s]):
                row[f"hinge_{s}_{c}"] = v
        for c, v in zip("xyz", body_cm):
            row[f"body_cm_{c}"] = v
        return row

    def segment(self, points: dict[int, np.ndarray], fps: float, to_lab: np.ndarray) -> pd.DataFrame:
        """frame_id -> (5100,3) 实验室系点 -> angles.csv 表（向量列写回输入坐标系，同第 5 步）。"""
        fids = sorted(points)
        rows = []
        for f in fids:
            try:
                r = self.frame(points[f])
            except Exception as e:  # noqa: BLE001
                r = dict(status=f"fail:{type(e).__name__}")
            r["frame_id"] = f
            rows.append(r)
        df = pd.DataFrame(rows)
        for c in OUTPUT_COLUMNS:
            if c not in df:
                df[c] = np.nan
        df["wing_masked_L"] = False
        df["wing_masked_R"] = False
        trusted = df["frame_id"].isin(full_window_frames(fids, fps)).to_numpy()
        df["yaw_smooth"], df["pitch_smooth"], df["roll_smooth"] = smooth_body_angles(
            df["yaw"].to_numpy(float), df["pitch"].to_numpy(float), df["roll"].to_numpy(float), fps, trusted)
        df = wing_angles_in_smoothed_frame(df)
        for s in "LR":
            for a in ("phi", "eta"):
                df[f"{a}_{s}"] = unwrap_centered(df[f"{a}_{s}"].to_numpy(float))
        smooth_wing_columns(df, fps, np.ones(len(df), dtype=bool), None)  # 翅角：段首段尾照常参与（同 run.compute_angles）
        for vec in ("sp_normal", "span_L", "span_R", "chord_L", "chord_R", "hinge_L", "hinge_R", "body_cm"):
            cols = [f"{vec}_{c}" for c in "xyz"]
            df[cols] = df[cols].to_numpy(float) @ to_lab
        front = OUTPUT_COLUMNS
        return df[front + [c for c in df.columns if c not in front]]
