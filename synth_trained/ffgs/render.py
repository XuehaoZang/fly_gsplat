"""Differentiable silhouette rendering of a point set with gsplat.

Each point becomes a small isotropic Gaussian with a fixed grey level (the material intensity
of the surface sample), rendered on a white background through the four crop cameras. Used for
the rendering loss (differentiable w.r.t. the point positions) and for silhouette IoU metrics.
"""
from __future__ import annotations

import torch


def viewmats_from_rt(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """R (C, 3, 3), t (C, 3) -> (C, 4, 4) world-to-camera matrices."""
    C = R.shape[0]
    M = torch.zeros(C, 4, 4, dtype=R.dtype, device=R.device)
    M[:, :3, :3] = R
    M[:, :3, 3] = t
    M[:, 3, 3] = 1.0
    return M


def render_gray(points_cm: torch.Tensor, gray01: torch.Tensor, R: torch.Tensor, t: torch.Tensor,
                Kc: torch.Tensor, size: int, scale_cm: float = 0.006, opacity: float = 0.9) -> torch.Tensor:
    """points (N, 3) world cm, gray01 (N,) -> rendered grey images (C, size, size) in [0, 1], white = 1."""
    from gsplat import rasterization

    N = points_cm.shape[0]
    dev = points_cm.device
    quats = torch.zeros(N, 4, device=dev, dtype=points_cm.dtype)
    quats[:, 0] = 1.0
    scales = torch.full((N, 3), scale_cm, device=dev, dtype=points_cm.dtype)
    opacities = torch.full((N,), opacity, device=dev, dtype=points_cm.dtype)
    colors = gray01.to(points_cm.dtype)[:, None].expand(N, 3).contiguous()
    C = R.shape[0]
    out, _, _ = rasterization(
        points_cm, quats, scales, opacities, colors,
        viewmats_from_rt(R, t), Kc, width=size, height=size,
        backgrounds=torch.ones(C, 3, device=dev, dtype=points_cm.dtype), packed=False,
    )
    return out.mean(-1).clamp(0.0, 1.0)  # (C, size, size)


def render_gaussians(points_cm: torch.Tensor, colors: torch.Tensor, scales_cm: torch.Tensor, quats: torch.Tensor,
                     opacities: torch.Tensor, R: torch.Tensor, t: torch.Tensor, Kc: torch.Tensor, size: int,
                     background: float = 1.0) -> torch.Tensor:
    """Full Gaussians: points (N, 3) world cm, colors (N, 3) in [0, 1], scales (N, 3) cm, quats (N, 4) wxyz,
    opacities (N,) -> colour images (C, size, size, 3) in [0, 1] on a flat background."""
    from gsplat import rasterization

    C = R.shape[0]
    out, _, _ = rasterization(
        points_cm, torch.nn.functional.normalize(quats, dim=-1), scales_cm, opacities, colors,
        viewmats_from_rt(R, t), Kc, width=size, height=size,
        backgrounds=torch.full((C, 3), background, device=points_cm.device, dtype=points_cm.dtype), packed=False,
    )
    return out.clamp(0.0, 1.0)


def silhouette_iou(render01: torch.Tensor, target01: torch.Tensor, thresh: float = 0.98) -> torch.Tensor:
    """IoU of the dark pixels (< thresh) of two grey image stacks, averaged over images."""
    a = render01 < thresh
    b = target01 < thresh
    inter = (a & b).flatten(1).sum(1).float()
    union = (a | b).flatten(1).sum(1).float().clamp(min=1)
    return (inter / union).mean()
