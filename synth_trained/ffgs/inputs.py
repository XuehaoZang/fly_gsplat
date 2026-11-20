"""Input representations for the network, shared by training and evaluation.

`gray`  : one channel, 1 - gray/255 (v1).
`mask2` : two binary channels computed from thresholds, so that wing texture, exposure and
          blur differences between the synthetic renders and the real recordings disappear:
            0. silhouette  gray < 240, followed by a morphological opening that strips thin
               appendages (dangling legs in the real videos; the synthetic model flies with
               tucked legs), the same trick fly_gsplat's newest commit uses for its hull masks;
            1. dark core   gray < 70, the opaque body (the wing membrane is lighter in both
               domains).
          With augment=True the thresholds, blur and mask morphology are jittered.
`parts` : the "ideal" synthetic input (stage 6): the gray channel plus a one-hot map of the ten
          rendered part ids (thorax .. leg_right, front-most part per pixel), 11 channels. Needs a
          dataset built with `--parts`; no augmentation of the images. Real recordings have no such
          labels, so this input only serves as the top rung of the training-set ladder: models with
          this input cannot use --real-dir and must be evaluated with --skip-real.
`rgb`   : stage 7, the best images the simulator can give: the fly model in its own colours, lit, on a
          white background, no blur and no noise (scripts/render_rgb.py), 3 channels 1 - rgb / 255 so that
          the background is 0 like in every other mode. `rgb2x` is the same at twice the pixel density (512 px crops); the network
          then gets the intrinsics scaled by 2 (item key Kc_in). Needs the colour side-car files
          (`python -m ffgs.data addrgb --scale 1|2`).
`rgbhl` : `rgb` rendered with the camera headlight only (scripts/render_rgb.py --headlight-only, side-car
          `addrgb --mode rgbhl`): the model's lights have a fixed direction in the world, which the rotation
          augmentation (fly and cameras turned together, images unchanged) contradicts; the headlight does not.
`rgbblur` : control for `rgb`: the same colour crops blurred with the Gaussian blur of the grey renders
          (sigma 1 px; `rgbblur<N>` = sigma N / 10 px) when the input is built. Separates "sharper image" from
          "the fly's colours and lighting". Uses the `rgb` side-car.
"""
from __future__ import annotations

import cv2
import numpy as np

OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
K3 = np.ones((3, 3), np.uint8)
N_PARTS = 10  # part ids 1..10 of the renderer (0 = background)


def parse_mode(mode: str):
    """'gray' | 'mask2' | 'mask2k<N>' (N = opening kernel size, default 7) | 'parts' | 'rgb' | 'rgb2x' |
    'rgbhl' |
    'rgbblur[<N>]' (N = blur sigma in tenths of a pixel, default 10). For the colour modes the second value is
    that blur (0 = none)."""
    if mode in ("gray", "parts"):
        return mode, 0
    if mode in ("rgb", "rgb2x", "rgbhl"):
        return "rgb", 0
    if mode.startswith("rgbblur"):
        return "rgb", int(mode[7:]) if len(mode) > 7 else 10
    if mode.startswith("mask2"):
        k = int(mode[6:]) if len(mode) > 5 and mode[5] == "k" else 7
        return "mask2", k
    raise ValueError(mode)


def n_channels(mode: str) -> int:
    return {"gray": 1, "mask2": 2, "parts": 1 + N_PARTS, "rgb": 3}[parse_mode(mode)[0]]


def input_scale(mode: str) -> int:
    """Pixel density of the network input relative to the grey crops (and to the real cameras)."""
    return 2 if mode == "rgb2x" else 1


def geom_jitter(inp: np.ndarray, rng: np.random.Generator, shift_px: int = 4, scale: float = 0.05,
                dropout: float = 0.1) -> np.ndarray:
    """Perturb the network input (V, C, S, S) per camera without touching the intrinsics: small
    shifts and rescalings mimic calibration / synchronisation errors of real recordings, camera
    dropout blanks a view. Ground truth and cameras stay exact."""
    V, C, S, _ = inp.shape
    out = np.zeros_like(inp)
    for v in range(V):
        if rng.random() < dropout:
            continue
        s = rng.uniform(1.0 - scale, 1.0 + scale)
        dx, dy = rng.integers(-shift_px, shift_px + 1, size=2)
        M = np.array([[s, 0.0, (1.0 - s) * S / 2 + dx], [0.0, s, (1.0 - s) * S / 2 + dy]], dtype=np.float32)
        for c in range(C):
            out[v, c] = cv2.warpAffine(inp[v, c], M, (S, S), flags=cv2.INTER_NEAREST, borderValue=0)
    return out


def add_leg_blobs(sil: np.ndarray, core: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Paste 1-3 filled ellipses touching the body: the residue that dangling legs leave in the real
    silhouettes after the opening (the synthetic model flies with its legs tucked away)."""
    ys, xs = np.nonzero(core)
    if len(xs) == 0:
        return sil
    cx, cy = xs.mean(), ys.mean()
    out = sil.copy()
    for _ in range(rng.integers(1, 4)):
        ang = rng.uniform(0, 2 * np.pi)
        r = rng.uniform(8, 30)
        centre = (int(cx + r * np.cos(ang)), int(cy + r * np.sin(ang)))
        axes = (int(rng.integers(6, 16)), int(rng.integers(4, 10)))
        cv2.ellipse(out, centre, axes, float(rng.uniform(0, 180)), 0, 360, 1, -1)
    return out


def make_input(crops: np.ndarray, mode: str, augment: bool = False, rng: np.random.Generator | None = None,
               leg_blobs: bool = False, parts: np.ndarray | None = None, parts_dropout: float = 0.0,
               rgb: np.ndarray | None = None) -> np.ndarray:
    """crops (V, S, S) uint8 with white background -> (V, C, S, S) float32 in [0, 1] (1 = fly).
    `parts` (V, S, S) uint8 part ids, required by mode 'parts' only; `rgb` (V, S', S', 3) uint8 colour crops
    on a white background, required by the modes 'rgb' / 'rgb2x' only. `parts_dropout` p: each view's
    one-hot block is zeroed with probability p (the degradation schedule of the training-set chain;
    p = 1 leaves the grey channel only, i.e. the 'gray' input in the 11-channel format)."""
    kind, k = parse_mode(mode)
    if kind == "gray":
        return (1.0 - crops.astype(np.float32) / 255.0)[:, None]
    if kind == "rgb":
        if rgb is None:
            raise ValueError(f"input mode {mode!r} needs the colour crops: run `python -m ffgs.data addrgb`")
        if k > 0:  # the blur of the grey renders, quantised like a stored image; the border stays white
            rgb = np.stack([np.rint(cv2.GaussianBlur(v.astype(np.float32), (0, 0), k / 10.0,
                                                     borderType=cv2.BORDER_REPLICATE)) for v in rgb])
        return 1.0 - np.ascontiguousarray(rgb.transpose(0, 3, 1, 2)).astype(np.float32) / 255.0  # (V, 3, S, S), background 0
    if kind == "parts":
        if parts is None:
            raise ValueError("input mode 'parts' needs part-id images: build the dataset with --parts")
        gray = (1.0 - crops.astype(np.float32) / 255.0)[:, None]
        ids = np.arange(1, N_PARTS + 1, dtype=np.uint8)[None, :, None, None]
        onehot = (parts[:, None, :, :] == ids).astype(np.float32)
        if parts_dropout > 0:
            rng = rng or np.random.default_rng()
            drop = rng.random(parts.shape[0]) < parts_dropout if parts_dropout < 1 else np.ones(parts.shape[0], bool)
            onehot[drop] = 0.0
        return np.concatenate([gray, onehot], axis=1)
    kernel = OPEN_KERNEL if k == 7 else cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    rng = rng or np.random.default_rng()
    V, S, _ = crops.shape
    out = np.zeros((V, 2, S, S), dtype=np.float32)
    for v in range(V):
        g = crops[v].astype(np.float32)
        # synthetic body ~41, synthetic membrane ~115, real body p10 ~36, real membrane lighter:
        # keep the core threshold and the gain such that the membrane never enters the core channel
        t_sil, t_core = 240.0, 70.0
        if augment:
            sigma = rng.uniform(0.0, 1.5)
            if sigma > 0.2:
                g = cv2.GaussianBlur(g, (0, 0), sigma)
            g = 255.0 - (255.0 - g) * rng.uniform(0.95, 1.2)
            t_sil += rng.uniform(-15.0, 10.0)
            t_core += rng.uniform(-10.0, 10.0)
        sil = (g < t_sil).astype(np.uint8)
        core = (g < t_core).astype(np.uint8)
        if augment and leg_blobs and rng.random() < 0.7:
            sil = add_leg_blobs(sil, core, rng)
        sil = cv2.morphologyEx(sil, cv2.MORPH_OPEN, kernel)
        if augment:
            r = rng.random()
            if r < 0.25:
                sil = cv2.erode(sil, K3)
            elif r < 0.5:
                sil = cv2.dilate(sil, K3)
        out[v, 0] = sil
        out[v, 1] = core
    return out
