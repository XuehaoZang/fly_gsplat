"""翅根点（--roll hinge_near_med 用）。

在平板拟合的最大连通块（PlateFit.component）里取到"过体质心、沿 x_body 的直线"距离最小的 HINGE_NEAR_Q
那部分高斯（至少 MIN_HINGE_GAUSS 个），按不透明度加权求质心；不依赖翅展方向。
旧的 body.wing_hinge（far+CC 端点质心，--roll hinge）不变。
"""
from __future__ import annotations

import math

import numpy as np

from .io import Gaussians

HINGE_NEAR_Q = 0.10
"""离体轴最近的 10% 翅高斯：翅根贴着体侧，离体轴最近的一小部分高斯集中在翅根附近（翅长约 2.5 mm，
约对应最靠内的 0.25 mm），比例再大会混进翅面中段、把翅根点往翅尖拉。"""
MIN_HINGE_GAUSS = 3
"""翅根质心至少需要的高斯数（少于 3 个时质心由一两个高斯决定，太不稳）。"""


def _opacity_centroid(xyz: np.ndarray, w: np.ndarray) -> np.ndarray | None:
    if xyz.shape[0] < MIN_HINGE_GAUSS or not np.isfinite(w).all() or float(w.sum()) <= 0.0:
        return None
    return (xyz * w[:, None]).sum(axis=0) / float(w.sum())


def hinge_near(g: Gaussians, component: np.ndarray, body_cm: np.ndarray, x_body: np.ndarray) -> np.ndarray | None:
    """连通块高斯到"过 body_cm、沿 x_body 的直线"的距离最小的 max(MIN_HINGE_GAUSS, ceil(q·N)) 个高斯的加权质心。"""
    xyz, op = g.xyz[component], g.opacity[component]
    n = xyz.shape[0]
    if n < MIN_HINGE_GAUSS:
        return None
    x = np.asarray(x_body, dtype=float)
    x = x / np.linalg.norm(x)
    r = xyz - np.asarray(body_cm, dtype=float)
    d = np.linalg.norm(r - np.outer(r @ x, x), axis=1)
    k = min(n, max(MIN_HINGE_GAUSS, int(math.ceil(HINGE_NEAR_Q * n))))
    sel = np.argsort(d, kind="stable")[:k]
    return _opacity_centroid(xyz[sel], op[sel])
