"""Real-like degradations of the synthetic backlit grey crops, applied in image space when a sample is built.

The simulator renders one clean look. The real recording differs in ways that can be imitated on the image:
the wing membrane is paler and uneven, the body is darker, the edges are softer, the sensor adds noise, and the
recorder stores only pixels darker than a per-camera cut (everything lighter becomes white). The real fly is
also smaller than the model; that is a geometric change of image AND labels and is done by `zoom_views` here
plus a scaling of the labels in ffgs.data.

Every range is scaled by one number, the severity s in [0, 1]: s = 0 leaves the crops unchanged, s = 1 is the
widest range. Training (ffgs.train --degrade S [--degrade-ramp E]) draws a severity per sample from U(0, S),
so the easier levels stay in the mixture; with --degrade-ramp the largest S grows over the first E epochs.
The degradations need the part-id crops (data set built with --parts) and act on grey or mask inputs.

    wing transparency  membrane alpha 0.55 -> 0.55 - 0.25 s   (grey over the background 94 -> up to 152; the real
                       wing interior has a median of 111-120, p10-p90 93-147)
    wing texture       low-frequency modulation of the membrane transmittance, up to +/-12% (1 sigma)
    darkness gain      whole fly, 1 - 0.05 s .. 1 + 0.20 s (real body grey 37 against 53), and per camera +/-8% s
    blur               extra Gaussian blur, sigma up to 1.2 s px (the render already has sigma 1 px)
    noise              Gaussian sensor noise, sigma up to 5 s grey levels
    recorder cut       per camera, pixels at or above 250 - 100 s U(0, 1) become white (real cut 150-203)
    size               zoom 1 - 0.15 s .. 1 + 0.05 s about the cube centre (the real fly is 8-11% smaller)
"""
from __future__ import annotations

import cv2
import numpy as np

BODY_GREY = 53.0   # rendered grey of every opaque material in the backlit look (body_gray 0.16)
ALPHA0 = 0.55      # membrane alpha of every rendered clip (two layers: grey 94 over the background)
WING_IDS = (5, 6)  # part ids of wing_left, wing_right in the part-id crops
K3 = np.ones((3, 3), np.uint8)


def sample(rng: np.random.Generator, s: float) -> dict:
    """One draw of the degradation parameters at severity s (per sample; shared by the frames of a window)."""
    s = float(np.clip(s, 0.0, 1.0))
    return {
        "severity": s,
        "alpha": ALPHA0 - s * rng.uniform(0.0, 0.25),
        "wing_tex": s * rng.uniform(0.0, 0.12),
        "gain": 1.0 + s * rng.uniform(-0.05, 0.20),
        "view_gain": 1.0 + s * rng.uniform(-0.08, 0.08, size=4),
        "blur": s * rng.uniform(0.0, 1.2),
        "noise": s * rng.uniform(0.0, 5.0),
        "cut": 250.0 - s * rng.uniform(0.0, 100.0, size=4),
        "zoom": 1.0 + s * rng.uniform(-0.15, 0.05),
        "seed": int(rng.integers(2 ** 31)),
    }


def zoom_views(crops: np.ndarray, parts: np.ndarray | None, centres_uv: np.ndarray, zoom: float):
    """Scale every view about the projection of the cube centre (centres_uv (V, 2), pixel (i, j) covers
    [i, i+1)). With the labels scaled by the same factor about the cube centre this is a fly of another size
    (weak perspective: the fly is 3 mm long and tens of centimetres away). White / background fill."""
    if abs(zoom - 1.0) < 1e-6:
        return crops, parts
    V, S, _ = crops.shape
    out = np.empty_like(crops)
    out_p = np.empty_like(parts) if parts is not None else None
    for v in range(V):
        u, w = float(centres_uv[v, 0]) - 0.5, float(centres_uv[v, 1]) - 0.5  # OpenCV: integer = pixel centre
        M = np.array([[zoom, 0.0, (1.0 - zoom) * u], [0.0, zoom, (1.0 - zoom) * w]], dtype=np.float32)
        out[v] = cv2.warpAffine(crops[v], M, (S, S), flags=cv2.INTER_LINEAR, borderValue=255)
        if parts is not None:
            out_p[v] = cv2.warpAffine(parts[v], M, (S, S), flags=cv2.INTER_NEAREST, borderValue=0)
    return out, out_p


def apply(crops: np.ndarray, parts: np.ndarray, p: dict) -> np.ndarray:
    """crops (V, S, S) uint8 backlit grey (white background), parts (V, S, S) uint8 part ids (front-most part
    per pixel) -> degraded crops (V, S, S) uint8. The zoom is NOT applied here (see zoom_views)."""
    if p["severity"] <= 0.0:
        return crops
    rng = np.random.default_rng(p.get("frame_seed", p["seed"]))  # frames of one time window: own noise
    V, S, _ = crops.shape
    gamma = np.log(1.0 - p["alpha"]) / np.log(1.0 - ALPHA0)  # < 1: fewer "optical layers", paler membrane
    out = np.empty_like(crops)
    for v in range(V):
        g = crops[v].astype(np.float32)
        # 1. wing transparency: transmittance T of the membrane stack relative to the background, T -> T^gamma.
        #    Opaque parts (veins, wing over body: T ~ 0) stay dark. The wing region is grown by one pixel into
        #    the background so that the blurred rim of the render follows the wing.
        wing = np.isin(parts[v], WING_IDS).astype(np.uint8)
        if wing.any():
            rim = cv2.dilate(wing, K3) & (parts[v] == 0).astype(np.uint8)
            m = (wing | rim).astype(bool)
            T = np.clip((g[m] - BODY_GREY) / (255.0 - BODY_GREY), 0.0, 1.0)
            T = T ** gamma
            if p["wing_tex"] > 0:
                tex = cv2.GaussianBlur(rng.standard_normal((S, S)).astype(np.float32), (0, 0), 3.0)
                tex /= max(float(tex.std()), 1e-6)
                keep = T  # only pull the membrane itself (0 < T < 1), never whiten veins or darken the background
                T = np.clip(T * (1.0 + p["wing_tex"] * tex[m] * (keep > 0.02) * (keep < 0.98)), 0.0, 1.0)
            g[m] = BODY_GREY + (255.0 - BODY_GREY) * T
        # 2. darkness gain (illumination / exposure), whole fly and per camera
        g = 255.0 - (255.0 - g) * (p["gain"] * p["view_gain"][v])
        # 3. optics and sensor
        if p["blur"] > 0.15:
            g = cv2.GaussianBlur(g, (0, 0), p["blur"])
        if p["noise"] > 0:
            g = g + p["noise"] * rng.standard_normal((S, S)).astype(np.float32)
        # 4. recorder: only pixels darker than the cut are stored
        g = np.where(g >= p["cut"][v], 255.0, g)
        out[v] = np.clip(np.rint(g), 0, 255).astype(np.uint8)
    return out
