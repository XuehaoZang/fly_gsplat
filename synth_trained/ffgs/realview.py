"""Bring the real recording into the attitude range the network was trained on, without re-rendering.

Finding of 2026-11-18: in the calibration frame of the real rig, +z points DOWN. The four cameras sit at
z = +20..+37 cm and look towards -z, the real fly's legs hang towards +z: the cameras look at the fly from
below, at its ventral side. The simulated scene was built with +z up, so every synthetic image shows a fly seen
from its dorsal side, and a network trained on them reconstructs the real fly belly-up.

The images are backlit shadows, so a camera on the opposite side of the fly would record the mirror image of
what the real camera records (same lines of sight; exact for parallel rays, and the fly is 3 mm long at 35 cm).
The real frame is therefore re-expressed in three exact or near-exact steps:

  1. opposite view   every real view becomes the virtual camera on the other side of the cube centre, with the
                     image mirrored left-right (`opposite_view`);
  2. turn the world  the frame is rotated by 180 deg about a horizontal axis through the cube centre, which puts
                     the virtual cameras back on the +z side and the fly dorsal side up (`turn_world`, exact:
                     the images do not change);
  3. roll / order    each view may be rolled by 180 deg about its optical axis (image rotated, exact) and the
                     views are re-ordered, so that the four virtual cameras sit where the four training cameras
                     sit (`roll_view`; the rig is three cameras 120 deg apart plus one on the axis, which a mirror
                     plane maps onto itself).

`plan(R, t)` finds the axis, the order and the rolls once per rig; `to_training_frame` applies them to one
frame; `points_to_world` turns the network output back into the real world frame.
"""
from __future__ import annotations

import itertools

import numpy as np

FLIP_XZ = np.diag([-1.0, 1.0, -1.0])
FLIP_XY = np.diag([-1.0, -1.0, 1.0])


def opposite_view(crop: np.ndarray, Kc: np.ndarray, R: np.ndarray, t: np.ndarray, centre: np.ndarray):
    """One view (crop (S, S), Kc, R, t) -> the virtual camera on the opposite side of `centre`, looking back
    along the same lines of sight, with the image mirrored left-right. Orthographic approximation."""
    S = crop.shape[-1]
    pc = R @ centre + t                      # cube centre in camera coordinates: (rho, omega, Z)
    C = -R.T @ t
    R2 = FLIP_XZ @ R
    t2 = -R2 @ (2.0 * centre - C)
    K2 = Kc.copy()
    K2[0, 2] = S - Kc[0, 2] - 2.0 * Kc[0, 0] * pc[0] / pc[2]
    K2[1, 2] = Kc[1, 2] + 2.0 * Kc[1, 1] * pc[1] / pc[2]
    return np.ascontiguousarray(crop[..., ::-1]), K2, R2, t2


def turn_world(R: np.ndarray, t: np.ndarray, centre: np.ndarray, Q: np.ndarray):
    """The world rotated by Q about `centre` (x' = c + Q (x - c)): camera pose in the new frame. Exact."""
    R2 = R @ Q.T
    return R2, t + R @ centre - R2 @ centre


def roll_view(crop: np.ndarray, Kc: np.ndarray, R: np.ndarray, t: np.ndarray):
    """The camera rolled by 180 deg about its optical axis: image rotated by 180 deg. Exact."""
    S = crop.shape[-1]
    K2 = Kc.copy()
    K2[0, 2], K2[1, 2] = S - Kc[0, 2], S - Kc[1, 2]
    return np.ascontiguousarray(crop[..., ::-1, ::-1]), K2, FLIP_XY @ R, FLIP_XY @ t


def axis_turn(psi_deg: float) -> np.ndarray:
    """Rotation by 180 deg about the horizontal axis at azimuth psi."""
    a = np.array([np.cos(np.radians(psi_deg)), np.sin(np.radians(psi_deg)), 0.0])
    return 2.0 * np.outer(a, a) - np.eye(3)


def _angle(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1.0) / 2.0, -1.0, 1.0))))


def plan(R: np.ndarray, t: np.ndarray) -> dict:
    """For the rig (R (4, 3, 3), t (4, 3)): the horizontal axis (azimuth psi), the roll of every view and the
    order of the views for which the virtual cameras are closest to the real (= training) cameras.
    Returns {"psi", "Q", "roll" (4 bools, per real view), "order" (order[j] = real view that takes the place of
    training camera j), "mismatch_deg" (4, rotation between virtual camera and training camera j)}."""
    best = None
    c = np.zeros(3)
    for psi in np.arange(0.0, 180.0, 0.5):
        Q = axis_turn(psi)
        virt = []
        for k in range(4):
            Rk = FLIP_XZ @ R[k]
            Rk, _ = turn_world(Rk, np.zeros(3), c, Q)
            virt.append((Rk, FLIP_XY @ Rk))
        for order in itertools.permutations(range(4)):
            mis, rolls = [], []
            for j, k in enumerate(order):
                a0, a1 = _angle(virt[k][0], R[j]), _angle(virt[k][1], R[j])
                mis.append(min(a0, a1))
                rolls.append(a1 < a0)
            if best is None or max(mis) < max(best["mismatch_deg"]):
                roll = [False] * 4
                for j, k in enumerate(order):
                    roll[k] = bool(rolls[j])
                best = {"psi": float(psi), "Q": Q, "roll": roll, "order": list(order), "mismatch_deg": mis}
    return best


def to_training_frame(crops: np.ndarray, Kc: np.ndarray, R: np.ndarray, t: np.ndarray, centre: np.ndarray, pl: dict):
    """One real frame (crops (4, S, S) uint8, Kc (4, 3, 3), R (4, 3, 3), t (4, 3), centre (3,)) -> the same frame
    as the network should see it: crops, Kc, R, t in the order of the training cameras, in the turned world."""
    out = []
    centre = centre.astype(np.float64)
    for k in range(4):
        c2, K2, R2, t2 = opposite_view(crops[k], Kc[k].astype(np.float64), R[k].astype(np.float64),
                                       t[k].astype(np.float64), centre)
        R2, t2 = turn_world(R2, t2, centre, pl["Q"])
        if pl["roll"][k]:
            c2, K2, R2, t2 = roll_view(c2, K2, R2, t2)
        out.append((c2, K2, R2, t2))
    o = pl["order"]
    return (np.stack([out[k][0] for k in o]), np.stack([out[k][1] for k in o]).astype(np.float32),
            np.stack([out[k][2] for k in o]).astype(np.float32), np.stack([out[k][3] for k in o]).astype(np.float32))


def points_to_world(points_rel: np.ndarray, pl: dict) -> np.ndarray:
    """Network output (..., P, 3) relative to the cube centre in the turned world -> relative to the cube centre
    in the real world frame (x = c + Q^T (x' - c))."""
    return (points_rel @ pl["Q"]).astype(points_rel.dtype)  # row vectors: (Q^T p)^T = p^T Q
