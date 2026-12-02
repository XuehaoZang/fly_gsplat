"""第 2 步的 splat.ply + dataparser_transforms.json -> 标定坐标系（easyWand，米）的高斯：中心、协方差、不透明度。

换算同第 3 步 gaussians/extract_features.py（Mov044 f0200 上与 CSV 逐位核对过）：
  xyz = (X / scale − T[:,3]) @ T[:,:3]；σ = exp(scale_i) / scale；R_world = T[:,:3]ᵀ R(quat wxyz)；Σ = R_world diag(σ²) R_worldᵀ；
  不透明度 = sigmoid(opacity)。行序 = splat.ply 行序。
网络输入（frame_input）：实验室系（+z 朝上），减帧中心（不透明度 > 0.1 的高斯中心逐坐标中位数），单位 cm；协方差 (100 µm)²。
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.spatial.transform import Rotation

CENTRE_MIN_OP = 0.1


def frame_dir(param_dir: Path, fid: int) -> Path | None:
    """<param_set>/f####/splatfacto/<时间戳>/ 里最新的、含 splat.ply 的目录。"""
    ds = sorted(glob.glob(str(Path(param_dir) / f"f{fid:04d}" / "*" / "*")))
    ds = [d for d in ds if os.path.exists(f"{d}/splat.ply")]
    return Path(ds[-1]) if ds else None


def load_splat(d: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v = PlyData.read(str(Path(d) / "splat.ply"))["vertex"]
    dp = json.loads((Path(d) / "dataparser_transforms.json").read_text())
    T, s = np.array(dp["transform"], dtype=np.float64), float(dp["scale"])
    X = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    xyz = (X / s - T[:, 3]) @ T[:, :3]
    q = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], 1).astype(np.float64)
    Rq = Rotation.from_quat(q[:, [1, 2, 3, 0]] / np.linalg.norm(q, axis=1, keepdims=True)).as_matrix()
    sig = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1).astype(np.float64)) / s
    Rw = T[:, :3].T[None] @ Rq
    cov = Rw @ (sig[:, :, None] ** 2 * np.eye(3)) @ Rw.transpose(0, 2, 1)
    op = 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], dtype=np.float64)))
    return xyz, cov, op


def cov6(C: np.ndarray) -> np.ndarray:
    return np.stack([C[:, 0, 0], C[:, 1, 1], C[:, 2, 2], C[:, 0, 1], C[:, 0, 2], C[:, 1, 2]], 1)


def frame_input(xyz: np.ndarray, C: np.ndarray, op: np.ndarray, to_lab: np.ndarray) -> tuple[dict, np.ndarray]:
    """标定系高斯 -> (网络输入 dict(pos cm, cov (100 µm)², op)，帧中心（实验室系，米）)。"""
    xl = xyz @ to_lab.T
    c = np.median(xl[op > CENTRE_MIN_OP], 0)
    return dict(pos=((xl - c) * 100).astype(np.float32), cov=(cov6(to_lab[None] @ C @ to_lab.T[None]) * 1e8).astype(np.float32),
                op=op.astype(np.float32)), c
