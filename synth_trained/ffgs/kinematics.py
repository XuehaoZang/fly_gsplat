"""Differentiable wing angles from the ordered, labelled surface point cloud.

Every sample is a fixed material point, so the thorax and each wing are rigid point sets. A
batched Kabsch fit (SVD) recovers each part's rotation; the wing rotation relative to the thorax
is R_rel = R(q_wing_base) Rz(yaw) Rx(roll) Ry(pitch) (verified against MuJoCo forward kinematics
of synth/synthfly/model/fruitfly_synth.xml, see kinematics_calib.json), and the recorded angles
are stroke = yaw + 90, deviation = -roll, rotation = pitch + 45 (degrees). Applied to ground-truth
points this reproduces the ground-truth angles to 1e-3 deg; applied to predicted points it gives
angles "measured" from the reconstruction, which can be compared with the angle head (consistency)
and with the ground truth (geometric supervision).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def quat_to_mat_wxyz(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def kabsch_rotation(P: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """P (N, 3) canonical points, Q (B, N, 3) observed points -> R (B, 3, 3) with Q ~ R P + t."""
    Pc = P - P.mean(0, keepdim=True)
    Qc = Q - Q.mean(1, keepdim=True)
    H = torch.einsum("ni,bnj->bij", Pc.double(), Qc.double())  # (B, 3, 3)
    U, _, Vh = torch.linalg.svd(H)
    V = Vh.transpose(-1, -2)
    det = torch.det(V @ U.transpose(-1, -2))
    D = torch.diag_embed(torch.stack([torch.ones_like(det), torch.ones_like(det), det.sign()], -1))
    R = V @ D @ U.transpose(-1, -2)
    return R.to(Q.dtype)


class WingKinematics:
    def __init__(self, device):
        calib = json.loads((HERE / "kinematics_calib.json").read_text())
        canon = np.load(HERE / "canonical_points.npz")
        part_id, names = canon["part_id"], [str(n) for n in canon["part_names"]]
        self.masks = {p: torch.from_numpy(part_id == names.index(p)).to(device)
                      for p in ("thorax", "wing_left", "wing_right")}
        self.canon = {p: torch.from_numpy(canon["body_xyz"][part_id == names.index(p)]).float().to(device)
                      for p in self.masks}
        self.Rq = {p: torch.from_numpy(quat_to_mat_wxyz(calib["bodies"][p]["quat_wxyz"])).float().to(device)
                   for p in ("wing_left", "wing_right")}

    @classmethod
    def from_tensors(cls, masks: dict, canon: dict, Rq: dict) -> "WingKinematics":
        """The same object from tensors that already live on the right device (buffers of a model)."""
        kin = cls.__new__(cls)
        kin.masks, kin.canon, kin.Rq = masks, canon, Rq
        return kin

    def rotations(self, points: torch.Tensor) -> dict:
        """points (B, P, 3) -> {part: R (B, 3, 3)} world-from-body rotations."""
        return {p: kabsch_rotation(self.canon[p], points[:, m]) for p, m in self.masks.items()}

    def angles(self, points: torch.Tensor, eps: float = 1e-6, detach_thorax: bool = False):
        """points (B, P, 3) -> (B, 6) [stroke_L, deviation_L, rotation_L, stroke_R, ...] in degrees,
        plus the thorax rotation (B, 3, 3).

        detach_thorax=True stops gradients through the thorax fit. Use it (or substitute the true
        thorax points) in training losses: the thorax rotation enters all six angles, so an angle loss
        that can move the thorax points learns to counter-rotate the thorax instead of fixing the wings
        (measured in v10: thorax rotation error 11.6 deg vs 6.4 deg without the angle losses)."""
        R = self.rotations(points)
        R_th = R["thorax"].detach() if detach_thorax else R["thorax"]
        R_th_T = R_th.transpose(-1, -2)
        out = []
        for side in ("wing_left", "wing_right"):
            Rj = self.Rq[side].T[None] @ R_th_T @ R[side]
            yaw = torch.atan2(-Rj[:, 0, 1], Rj[:, 1, 1])
            roll = torch.asin(Rj[:, 2, 1].clamp(-1 + eps, 1 - eps))
            pitch = torch.atan2(-Rj[:, 2, 0], Rj[:, 2, 2])
            out += [torch.rad2deg(yaw) + 90.0, -torch.rad2deg(roll), torch.rad2deg(pitch) + 45.0]
        return torch.stack(out, -1), R["thorax"]
