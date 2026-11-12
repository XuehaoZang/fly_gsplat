"""body 高斯 -> 实心身体体素（--body-method volume，只用于 body_axis.sequence_x_body 的输入点）。

每帧：
1. 把 body 标签高斯铺到边长 VOXEL_UM 的全局体素格（体素中心在 k·h 上）：
   密度 D(v) = Σ α_i · exp(−½ d_M²)，d_M 是体素中心到高斯 i 的 Mahalanobis 距离（1σ 协方差），只累加 d_M ≤ MAHA_CUTOFF；
2. 占据 = D ≥ OCC_THRESHOLD；
3. 26 连通最大连通块，返回其体素中心（米，(M,3)）。
不做形态学开运算（round_03 用户裁决：固定为 R = 0 的行为）。
体素数 < min_points 或占据为空时返回 None（调用方退回原 points 输入）。
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .io import Gaussians

VOXEL_UM = 30.0
"""体素边长 µm：小于 body 高斯 σ_min 中位数（40–55 µm），单个高斯 1σ 内至少约 3 个体素。"""
MAHA_CUTOFF = 3.0
"""只累加 Mahalanobis 距离 ≤ 3σ 的体素：3σ 外单个高斯的贡献 < exp(−4.5) ≈ 1%，可忽略。"""
OCC_THRESHOLD = 0.2
"""占据阈值：≈ 中位不透明度 0.3–0.5 的单个高斯在 1.0–1.3σ 处的密度。"""
_CONN26 = np.ones((3, 3, 3), dtype=bool)
"""26 连通（面、棱、角相邻都算相连）。"""


def splat_density(g: Gaussians, h: float) -> tuple[np.ndarray, np.ndarray]:
    """高斯 -> (密度网格 D, 网格 [0,0,0] 体素中心的整数格坐标 k0)。体素中心 = (k0 + idx) · h。"""
    xyz = np.asarray(g.xyz, dtype=float)
    cov = np.asarray(g.cov, dtype=float)
    alpha = np.asarray(g.opacity, dtype=float)
    # 3σ 椭球沿第 j 个坐标轴的半宽 = 3·sqrt(Σ_jj)（精确包围盒）
    half = MAHA_CUTOFF * np.sqrt(np.clip(np.einsum("nii->ni", cov), 0.0, None))
    lo = np.ceil((xyz - half) / h).astype(np.int64)
    hi = np.floor((xyz + half) / h).astype(np.int64)
    k0 = lo.min(axis=0)
    shape = tuple(int(s) for s in hi.max(axis=0) - k0 + 1)
    D = np.zeros(shape, dtype=np.float64)
    prec = np.linalg.inv(cov)
    cut2 = MAHA_CUTOFF * MAHA_CUTOFF
    for i in range(xyz.shape[0]):
        if np.any(hi[i] < lo[i]):
            continue  # 3σ 椭球里没有体素中心（极小的高斯）
        dx = np.arange(lo[i, 0], hi[i, 0] + 1) * h - xyz[i, 0]
        dy = np.arange(lo[i, 1], hi[i, 1] + 1) * h - xyz[i, 1]
        dz = np.arange(lo[i, 2], hi[i, 2] + 1) * h - xyz[i, 2]
        P = prec[i]
        x, y, z = dx[:, None, None], dy[None, :, None], dz[None, None, :]
        q = (P[0, 0] * x * x + P[1, 1] * y * y + P[2, 2] * z * z
             + 2.0 * (P[0, 1] * x * y + P[0, 2] * x * z + P[1, 2] * y * z))
        contrib = np.where(q <= cut2, alpha[i] * np.exp(-0.5 * q), 0.0)
        s = lo[i] - k0
        D[s[0]:s[0] + contrib.shape[0], s[1]:s[1] + contrib.shape[1], s[2]:s[2] + contrib.shape[2]] += contrib
    return D, k0


def body_voxels(g: Gaussians | None, min_points: int) -> np.ndarray | None:
    """body 高斯 -> 实心身体（占据阈值后 26 连通最大块）的体素中心（米）；不足 min_points 或为空时返回 None。"""
    if g is None or len(g.xyz) == 0:
        return None
    h = VOXEL_UM * 1e-6
    D, k0 = splat_density(g, h)
    occ = D >= OCC_THRESHOLD
    if not occ.any():
        return None
    labels, n = ndimage.label(occ, structure=_CONN26)
    if n > 1:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        occ = labels == int(np.argmax(sizes))
    idx = np.argwhere(occ)
    if idx.shape[0] < min_points:
        return None
    return (idx + k0) * h
