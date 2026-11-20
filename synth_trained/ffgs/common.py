"""Shared helpers: journal/state bookkeeping and camera geometry.

Units: everything geometric is in centimetres (the MuJoCo / gt.h5 convention); the fly_gsplat
`transforms.json` files are in metres and are converted on load. Camera convention is OpenCV:
x_cam = R @ X_world + t, u = fx * x/z + cx, v = fy * y/z + cy, pixel (i, j) covers [i, i+1).
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
JOURNAL = ROOT / "JOURNAL.md"
STATE = ROOT / "STATE.json"

FLIP_YZ = np.diag([1.0, -1.0, -1.0])


# ------------------------------------------------------------------ bookkeeping
def journal(tag: str, msg: str) -> None:
    line = f"- {datetime.now().isoformat(timespec='seconds')} [{tag}] {msg}\n"
    with open(JOURNAL, "a", encoding="utf-8") as f:
        f.write(line)
    print(line.strip(), flush=True)


def set_state(stage: str, **fields) -> None:
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"stages": {}}
    state.setdefault("stages", {}).setdefault(stage, {}).update(fields)
    state["last_update"] = datetime.now().isoformat(timespec="seconds")
    tmp = STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(STATE)


def get_state(stage: str) -> dict:
    if not STATE.exists():
        return {}
    return json.loads(STATE.read_text(encoding="utf-8")).get("stages", {}).get(stage, {})


# ------------------------------------------------------------------- geometry
def cameras_from_transforms(path: Path, units_scale: float = 100.0):
    """fly_gsplat transforms.json (OpenGL c2w, metres) -> per camera K (3x3), R (3x3), t (3) in cm.

    Frames are returned in file order (P<n>CAM1..4)."""
    frames = json.loads(Path(path).read_text(encoding="utf-8"))["frames"]
    Ks, Rs, ts, names = [], [], [], []
    for fr in frames:
        M = np.asarray(fr["transform_matrix"], dtype=np.float64)
        rot_gl = M[:3, :3]
        pos = M[:3, 3] * units_scale
        R = FLIP_YZ @ rot_gl.T
        t = -R @ pos
        K = np.array([[fr["fl_x"], 0.0, fr["cx"]], [0.0, fr["fl_y"], fr["cy"]], [0.0, 0.0, 1.0]])
        Ks.append(K)
        Rs.append(R)
        ts.append(t)
        names.append(Path(fr["file_path"]).stem)
    return np.stack(Ks), np.stack(Rs), np.stack(ts), names


def project(K: np.ndarray, R: np.ndarray, t: np.ndarray, X: np.ndarray):
    """(N,3) world cm -> (N,2) pixels, (N,) depth."""
    Xc = X @ R.T + t
    z = np.where(np.abs(Xc[:, 2]) < 1e-12, 1e-12, Xc[:, 2])
    u = K[0, 0] * Xc[:, 0] / z + K[0, 2]
    v = K[1, 1] * Xc[:, 1] / z + K[1, 2]
    return np.stack([u, v], 1), Xc[:, 2]


def triangulate(Ks: np.ndarray, Rs: np.ndarray, ts: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Least-squares intersection of the rays through pixel uv[c] of camera c. Returns (3,) cm."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for K, R, t, (u, v) in zip(Ks, Rs, ts, uv):
        C = -R.T @ t
        d = R.T @ np.linalg.solve(K, np.array([u, v, 1.0]))
        d /= np.linalg.norm(d)
        M = np.eye(3) - np.outer(d, d)
        A += M
        b += M @ C
    return np.linalg.solve(A, b)


def silhouette_centroid(gray: np.ndarray, thresh: int = 250):
    """Centroid (u, v) of pixels darker than `thresh` and the pixel count."""
    mask = gray < thresh
    n = int(mask.sum())
    if n == 0:
        h, w = gray.shape
        return np.array([w / 2.0, h / 2.0]), 0
    rows, cols = np.nonzero(mask)
    return np.array([cols.mean() + 0.5, rows.mean() + 0.5]), n


def crop_origin(centre_uv: np.ndarray, size: int, width: int, height: int) -> np.ndarray:
    """Top-left corner (x0, y0) of a size x size crop centred on centre_uv, kept inside the image."""
    x0 = int(round(centre_uv[0] - size / 2.0))
    y0 = int(round(centre_uv[1] - size / 2.0))
    x0 = min(max(x0, 0), max(width - size, 0))
    y0 = min(max(y0, 0), max(height - size, 0))
    return np.array([x0, y0])


def crop_image(gray: np.ndarray, origin: np.ndarray, size: int, fill: int = 255) -> np.ndarray:
    x0, y0 = int(origin[0]), int(origin[1])
    out = np.full((size, size), fill, dtype=gray.dtype)
    h, w = gray.shape
    x1, y1 = min(x0 + size, w), min(y0 + size, h)
    out[: y1 - y0, : x1 - x0] = gray[y0:y1, x0:x1]
    return out


def crop_intrinsics(K: np.ndarray, origin: np.ndarray) -> np.ndarray:
    Kc = K.copy()
    Kc[0, 2] -= origin[0]
    Kc[1, 2] -= origin[1]
    return Kc


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
