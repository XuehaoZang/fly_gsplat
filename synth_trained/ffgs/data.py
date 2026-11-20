"""Dataset construction from rendered clips, and the torch Dataset used for training.

Build (inside the fly_gsplat conda env):

    python -m ffgs.data build --clips data/clips --out ~/fly_ffgs/data --crop 256

writes `<out>/v1_train.h5` and `<out>/v1_val.h5`. Per frame the file holds the four 256x256
crops centred on the silhouette centroid of each camera, the crop origins, the triangulated
3D centre of the fly (cm), the ground-truth surface samples relative to that centre (cm), the
wing angles (deg), the root pose, and the per-camera visibility of every sample. Camera
intrinsics/extrinsics are stored once (all clips share the ctrl_009_002 calibration).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np

from .common import (ROOT, crop_image, crop_intrinsics, crop_origin, journal, set_state,
                     silhouette_centroid, triangulate)

CAM_KEYS = ("cam1", "cam2", "cam3", "cam4")


def read_png(path: Path) -> np.ndarray:
    import imageio.v2 as imageio

    im = imageio.imread(path)
    if im.ndim == 3:
        im = im[..., 0]
    return np.asarray(im, dtype=np.uint8)


def read_rgb(path: Path) -> np.ndarray:
    import imageio.v2 as imageio

    im = np.asarray(imageio.imread(path), dtype=np.uint8)
    if im.ndim != 3 or im.shape[2] < 3:
        raise ValueError(f"{path}: expected a colour image, got shape {im.shape}")
    return im[..., :3]


def crop_rgb(img: np.ndarray, origin: np.ndarray, size: int, fill: int = 255) -> np.ndarray:
    x0, y0 = int(origin[0]), int(origin[1])
    out = np.full((size, size, 3), fill, dtype=img.dtype)
    h, w = img.shape[:2]
    x1, y1 = min(x0 + size, w), min(y0 + size, h)
    out[: y1 - y0, : x1 - x0] = img[y0:y1, x0:x1]
    return out


def clip_cameras(h5: h5py.File):
    names = [n.decode() if isinstance(n, bytes) else str(n) for n in h5.attrs["camera_names"]]
    Ks, Rs, ts = [], [], []
    for n in names:
        g = h5["cameras"][n]
        Ks.append(g["K"][:])
        Rs.append(g["R_cv"][:])
        ts.append(g["t_cv"][:])
    return names, np.stack(Ks), np.stack(Rs), np.stack(ts)


def build_split(clips_dir: Path, manifest: dict, split: str, out_path: Path, crop: int, parts: bool = False) -> dict:
    clips = sorted(t for t, r in manifest["clips"].items() if r["split"] == split and r["status"] == "done")
    if not clips:
        raise SystemExit(f"no finished clips for split {split!r}")
    if parts:  # every clip must have passed scripts/render_parts.py (marker written only after its checks)
        missing = [t for t in clips if not (clips_dir / t / ".parts_done").exists()]
        if missing:
            raise SystemExit(f"part-id render missing or failed for {len(missing)} {split} clips: {missing}")
    first = h5py.File(clips_dir / clips[0] / "gt.h5", "r")
    cam_names, K, R, t = clip_cameras(first)
    P = int(first["surface/part_id"].shape[0])
    part_id = first["surface/part_id"][:]
    material_gray = first["surface/material_gray"][:]
    part_names = [n.decode() if isinstance(n, bytes) else str(n) for n in first["parts/names"][:]]
    first.close()

    n_total = 0
    per_clip = []
    for trial in clips:
        with h5py.File(clips_dir / trial / "gt.h5", "r") as h5:
            start, length = [int(v) for v in h5.attrs["fully_visible_longest_run"]]
        per_clip.append((trial, start, length))
        n_total += length

    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with h5py.File(out_path, "w") as out:
        out.attrs["split"] = split
        out.attrs["crop"] = crop
        out.attrs["clips"] = json.dumps(clips)
        out.attrs["part_names"] = json.dumps(part_names)
        out.attrs["camera_names"] = json.dumps(cam_names)
        out.create_dataset("K", data=K)
        out.create_dataset("R", data=R)
        out.create_dataset("t", data=t)
        out.create_dataset("part_id", data=part_id)
        out.create_dataset("material_gray", data=material_gray)
        d_crops = out.create_dataset("crops", (n_total, 4, crop, crop), dtype=np.uint8, chunks=(1, 4, crop, crop))
        d_parts = None
        if parts:  # per-pixel part ids (scripts/render_parts.py), same crops, background 0
            d_parts = out.create_dataset("parts", (n_total, 4, crop, crop), dtype=np.uint8, chunks=(1, 4, crop, crop))
        d_origin = out.create_dataset("origin", (n_total, 4, 2), dtype=np.int32)
        d_centre = out.create_dataset("centre", (n_total, 3), dtype=np.float32)
        d_points = out.create_dataset("points", (n_total, P, 3), dtype=np.float32, chunks=(1, P, 3))
        d_visible = out.create_dataset("visible", (n_total, P, 4), dtype=np.uint8, chunks=(1, P, 4))
        d_angles = out.create_dataset("angles", (n_total, 6), dtype=np.float32)
        d_root_pos = out.create_dataset("root_pos", (n_total, 3), dtype=np.float32)
        d_root_quat = out.create_dataset("root_quat", (n_total, 4), dtype=np.float32)
        d_clip = out.create_dataset("clip_index", (n_total,), dtype=np.int32)
        d_frame = out.create_dataset("frame_index", (n_total,), dtype=np.int32)
        d_dsf = out.create_dataset("dataset_frame", (n_total,), dtype=np.int32)

        i = 0
        for ci, (trial, start, length) in enumerate(per_clip):
            cdir = clips_dir / trial
            with h5py.File(cdir / "gt.h5", "r") as h5:
                _, Kc, Rc, tc = clip_cameras(h5)
                if not (np.allclose(Kc, K) and np.allclose(Rc, R) and np.allclose(tc, t, atol=1e-6)):
                    raise SystemExit(f"{trial}: calibration differs from {clips[0]}")
                xyz = h5["surface/xyz_cm"][start:start + length]  # (L, P, 3)
                vis = h5["surface/visible"][start:start + length]  # (L, P, C)
                ang = h5["frames/wing_angles_deg"][start:start + length]
                rpos = h5["frames/root_pos_cm"][start:start + length]
                rquat = h5["frames/root_quat_wxyz"][start:start + length]
            for k in range(length):
                imgs = [read_png(cdir / "dataset" / f"f{k:04d}" / "images" / f"P{k}CAM{c + 1}.png") for c in range(4)]
                uv = np.stack([silhouette_centroid(im)[0] for im in imgs])
                centre = triangulate(K, R, t, uv)
                origins = np.stack([crop_origin(uv[c], crop, imgs[c].shape[1], imgs[c].shape[0]) for c in range(4)])
                d_crops[i] = np.stack([crop_image(imgs[c], origins[c], crop) for c in range(4)])
                if d_parts is not None:
                    pimgs = [read_png(cdir / "dataset" / f"f{k:04d}" / "images" / f"P{k}CAM{c + 1}_parts.png") for c in range(4)]
                    d_parts[i] = np.stack([crop_image(pimgs[c], origins[c], crop, fill=0) for c in range(4)])
                d_origin[i] = origins
                d_centre[i] = centre
                d_points[i] = (xyz[k] - centre).astype(np.float32)
                d_visible[i] = vis[k].astype(np.uint8)
                d_angles[i] = ang[k]
                d_root_pos[i] = (rpos[k] - centre).astype(np.float32)
                d_root_quat[i] = rquat[k]
                d_clip[i] = ci
                d_frame[i] = start + k
                d_dsf[i] = k
                i += 1
            print(f"  [{split}] {trial}: {length} frames ({i}/{n_total}), {time.time() - t0:.0f} s", flush=True)
    info = {"split": split, "frames": n_total, "clips": len(clips), "points": P, "seconds": round(time.time() - t0, 1),
            "path": str(out_path)}
    return info


def rgb_sidecar(path: Path, mode: str) -> Path:
    """v1_train.h5 -> v1_train.rgb.h5 / v1_train.rgb2x.h5 (colour crops of the same rows, same crop origins).
    The blurred control modes (rgbblur...) read the `rgb` file."""
    return path.with_name(f"{path.stem}.{'rgb' if mode.startswith('rgbblur') else mode}.h5")


def sidecar_complete(path: Path, n: int, every: int = 20) -> bool:
    """The side-car was closed by its writer (attribute `complete`) and every sampled frame can be read and is
    not blank."""
    try:
        with h5py.File(path, "r") as h5:
            if int(h5.attrs.get("complete", 0)) != 1 or h5["rgb"].shape[0] != n:
                return False
            for i in sorted(set(range(0, n, every)) | {n - 1}):
                x = h5["rgb"][i]
                if x.min() == 255 or x.max() == 0:
                    return False
    except (OSError, KeyError):
        return False
    return True


def add_rgb(args) -> None:
    """Colour crops (scripts/render_rgb.py) for an existing data set, as a side-car file per split: the rows,
    crop origins and ground truth are those of the data set, so every grey-input run stays comparable."""
    mode = args.mode or ("rgb" if args.scale == 1 else f"rgb{args.scale}x")
    stage = f"addrgb_{mode}" + (f"_{args.tag}" if args.tag else "")
    set_state(stage, status="running")
    try:
        infos = []
        for name in ("v1_train.h5", "v1_val.h5"):
            base = args.data / name
            with h5py.File(base, "r") as h5:
                origin, clip_index, frame = h5["origin"][:], h5["clip_index"][:], h5["dataset_frame"][:]
                clips, crop = json.loads(h5.attrs["clips"]), int(h5.attrs["crop"])
            missing = [t for t in clips if not (args.clips / t / f".{mode}_done").exists()]
            if missing:
                raise SystemExit(f"colour render ({mode}) missing or failed for {len(missing)} clips: {missing}")
            n, S = len(origin), crop * args.scale
            t0 = time.time()
            side = rgb_sidecar(base, mode)
            if side.exists() and not args.force and sidecar_complete(side, n):
                journal(stage, f"{side.name}: complete, kept")
                continue
            # private temporary file, renamed when complete: a reader never sees a partial side-car and a
            # second builder cannot truncate this one (HDF5 truncates before it takes the file lock)
            tmp = side.with_name(f"{side.name}.{os.getpid()}.tmp")
            with h5py.File(tmp, "w") as out:
                out.attrs["scale"] = args.scale
                out.attrs["base"] = name
                d = out.create_dataset("rgb", (n, 4, S, S, 3), dtype=np.uint8, chunks=(1, 1, S, S, 3), compression="lzf")
                for i in range(n):
                    trial, k = clips[int(clip_index[i])], int(frame[i])
                    img_dir = args.clips / trial / "dataset" / f"f{k:04d}" / "images"
                    d[i] = np.stack([crop_rgb(read_rgb(img_dir / f"P{k}CAM{c + 1}_{mode}.png"), origin[i, c] * args.scale, S)
                                     for c in range(4)])
                    if (i + 1) % 1000 == 0 or i + 1 == n:
                        print(f"  [{name}] {i + 1}/{n} frames, {time.time() - t0:.0f} s", flush=True)
                out.attrs["complete"] = 1
            if not sidecar_complete(tmp, n):
                raise RuntimeError(f"{tmp}: verification failed after writing")
            os.replace(tmp, side)
            info = {"file": str(side), "frames": n, "crop": S, "scale": args.scale, "seconds": round(time.time() - t0, 1),
                    "size_GB": round(side.stat().st_size / 1e9, 2)}
            journal(stage, json.dumps(info))
            infos.append(info)
        set_state(stage, status="done", info=infos)
    except Exception as e:  # record, then re-raise for the shell
        set_state(stage, status="failed", error=f"{type(e).__name__}: {e}")
        journal(stage, f"FAILED {type(e).__name__}: {e}")
        raise


def build(args) -> None:
    manifest = json.loads((args.clips / "manifest.json").read_text(encoding="utf-8"))
    stage = "build" if not args.tag else f"build_{args.tag}"
    set_state(stage, status="running")
    try:
        infos = []
        for split, name in (("train", "v1_train.h5"), ("validation", "v1_val.h5")):
            info = build_split(args.clips, manifest, split, args.out / name, args.crop, parts=args.parts)
            journal(stage, json.dumps(info))
            infos.append(info)
        set_state(stage, status="done", info=infos, out=str(args.out))
    except Exception as e:  # record, then re-raise for the shell
        set_state(stage, status="failed", error=f"{type(e).__name__}: {e}")
        journal(stage, f"FAILED {type(e).__name__}: {e}")
        raise


# ------------------------------------------------------------------ torch side
class FrameDataset:
    """Whole split in memory. Items are numpy arrays; the collate in train.py makes tensors."""

    def __init__(self, path: Path, augment: bool = False, seed: int = 0, max_frames: int | None = None,
                 input_mode: str = "gray", geom_jitter: bool = False, leg_blobs: bool = False,
                 prior_lag_max: int = 1, window: int = 1, window_stride: int = 1,
                 rot_aug_deg: float = 0.0, rot_aug_p: float = 0.5, parts_dropout: float = 0.0,
                 degrade: float = 0.0, degrade_mode: str = "uniform", degrade_seed: int | None = None):
        """degrade > 0 switches on the real-like degradations of ffgs.degrade (grey and mask inputs only; needs
        the part-id crops). It is the largest severity: with degrade_mode "uniform" every training sample draws
        its severity from U(0, degrade) (the easier levels stay in the mixture), with "fixed" every sample has
        exactly this severity. `set_severity` changes it between epochs (the curriculum). degrade_seed (for
        validation sets, augment=False): every row gets the same draw in every run, at severity = degrade."""
        self.path = Path(path)
        self.degrade, self.degrade_mode, self.degrade_seed = float(degrade), str(degrade_mode), degrade_seed
        if self.degrade_mode not in ("uniform", "fixed"):
            raise ValueError(f"degrade_mode {degrade_mode!r}")
        self.degrade_on = self.degrade > 0  # fixed at construction: decides whether the part-id crops are loaded
        self.prior_lag_max = prior_lag_max
        self.rot_aug_deg, self.rot_aug_p = float(rot_aug_deg), float(rot_aug_p)
        self.parts_dropout = float(parts_dropout) if augment else 0.0  # chain degradation, training only
        self.window, self.window_stride = int(window), int(window_stride)
        assert self.window % 2 == 1, "window must be odd (centred on the current frame)"
        self.input_mode = input_mode
        self.geom_jitter = geom_jitter
        self.leg_blobs = leg_blobs
        with h5py.File(self.path, "r") as h5:
            n = h5["crops"].shape[0] if max_frames is None else min(max_frames, h5["crops"].shape[0])
            self.crops = h5["crops"][:n]
            # part-id crops, only loaded for input mode 'parts' (1.8 GB for the 5 kHz training split)
            self.parts = h5["parts"][:n] if ((input_mode == "parts" or self.degrade_on) and "parts" in h5) else None
            self.origin = h5["origin"][:n]
            self.centre = h5["centre"][:n]
            self.points = h5["points"][:n]
            self.visible = h5["visible"][:n]
            self.angles = h5["angles"][:n]
            self.root_pos = h5["root_pos"][:n]
            self.root_quat = h5["root_quat"][:n]
            self.clip_index = h5["clip_index"][:n]
            self.frame_index = h5["frame_index"][:n]
            self.dataset_frame = h5["dataset_frame"][:n]
            self.K = h5["K"][:]
            self.R = h5["R"][:]
            self.t = h5["t"][:]
            self.part_id = h5["part_id"][:]
            self.material_gray = h5["material_gray"][:]
            self.part_names = json.loads(h5.attrs["part_names"])
            self.clips = json.loads(h5.attrs["clips"])
            self.crop = int(h5.attrs["crop"])
        from .inputs import input_scale, parse_mode
        self.rgb, self.rgb_scale = None, input_scale(input_mode)
        if parse_mode(input_mode)[0] == "rgb":  # colour crops live in a side-car file (ffgs.data addrgb)
            side = rgb_sidecar(self.path, input_mode)
            if not side.exists():
                raise ValueError(f"{side} missing: run `python -m ffgs.data addrgb` for input mode {input_mode!r}")
            with h5py.File(side, "r") as h5:
                assert int(h5.attrs["scale"]) == self.rgb_scale and h5["rgb"].shape[0] >= n
                self.rgb = h5["rgb"][:n]
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        if self.input_mode == "parts" and self.parts is None:
            raise ValueError(f"{self.path}: input mode 'parts' needs a dataset built with --parts")
        if self.degrade_on and self.parts is None:
            raise ValueError(f"{self.path}: the degradations need a dataset built with --parts (wing pixels)")
        if self.degrade_on and parse_mode(input_mode)[0] not in ("gray", "mask2"):
            raise ValueError(f"the degradations act on the grey crops: input mode {input_mode!r} is not supported")
        # previous consecutive frame of the same clip (rows are stored in clip / frame order)
        n = len(self.clip_index)
        prev = np.arange(n) - 1
        ok = (prev >= 0) & (self.clip_index[np.maximum(prev, 0)] == self.clip_index) & \
             (self.dataset_frame[np.maximum(prev, 0)] == self.dataset_frame - 1)
        self.prev_index = np.where(ok, prev, -1)
        nxt = np.arange(n) + 1
        okn = (nxt < n) & (self.clip_index[np.minimum(nxt, n - 1)] == self.clip_index) & \
              (self.dataset_frame[np.minimum(nxt, n - 1)] == self.dataset_frame + 1)
        self.next_index = np.where(okn, nxt, -1)
        # rows of the time window around every frame: offsets -k*s..k*s, clamped at the clip ends.
        # stride 0 = static window (the current frame in every member): the control that has the network and
        # the cost of a window model but no temporal information
        k = self.window // 2
        offsets = [0] * self.window if self.window_stride == 0 else             list(range(-k * self.window_stride, k * self.window_stride + 1, self.window_stride))
        self.window_rows = np.zeros((n, self.window), dtype=np.int64)
        for i in range(n):
            for w, off in enumerate(offsets):
                j = i
                for _ in range(abs(off)):
                    nj = self.prev_index[j] if off < 0 else self.next_index[j]
                    if nj < 0:
                        break
                    j = int(nj)
                self.window_rows[i, w] = j
        self.part_channel = np.zeros(len(self.part_id), dtype=np.int64)  # 0 body, 1 wing_left, 2 wing_right
        self.part_channel[self.part_id == self.part_names.index("wing_left")] = 1
        self.part_channel[self.part_id == self.part_names.index("wing_right")] = 2

    def __len__(self) -> int:
        return int(self.crops.shape[0])

    def set_severity(self, severity: float) -> None:
        """Largest degradation severity from now on (the curriculum calls this before every epoch)."""
        if severity > 0 and not self.degrade_on:
            raise ValueError("this dataset was built without degradations (degrade = 0 at construction)")
        self.degrade = float(severity)

    def _degrade_params(self, i: int):
        """Degradation draw for row i, or None. Training (augment): severity from U(0, degrade) or = degrade.
        Validation (degrade_seed): a fixed draw per row at severity = degrade."""
        if not self.degrade_on or self.degrade <= 0:
            return None
        from . import degrade as dg
        if self.degrade_seed is not None:
            return dg.sample(np.random.default_rng([int(self.degrade_seed), int(i)]), self.degrade)
        if not self.augment:
            return None
        sev = self.degrade if self.degrade_mode == "fixed" else self.rng.uniform(0.0, self.degrade)
        return dg.sample(self.rng, sev)

    def _degrade_views(self, crops: np.ndarray, parts: np.ndarray, Kc: np.ndarray, centre: np.ndarray, dp: dict):
        """Zoom about the projected cube centre, then the image-space degradations. Returns crops, parts."""
        from . import degrade as dg
        from .common import project
        c = centre.astype(np.float64)[None]
        uv = np.stack([project(Kc[v].astype(np.float64), self.R[v], self.t[v], c)[0][0] for v in range(4)])
        crops, parts = dg.zoom_views(crops, parts, uv, dp["zoom"])
        return dg.apply(crops, parts, dp), parts

    def _targets(self, i: int, zoom: float = 1.0) -> dict:
        """Labels of row i; zoom scales the fly about the cube centre (size degradation)."""
        points = self.points[i] if zoom == 1.0 else (self.points[i] * zoom).astype(np.float32)
        root_pos = self.root_pos[i] if zoom == 1.0 else (self.root_pos[i] * zoom).astype(np.float32)
        return {"R": self.R.astype(np.float32), "t": self.t.astype(np.float32), "centre": self.centre[i],
                "points": points, "visible": self.visible[i], "angles": self.angles[i],
                "root_pos": root_pos, "root_quat": self.root_quat[i], "index": np.int64(i),
                "has_prev": np.bool_(False), "prev_world": (self.centre[i] + points).astype(np.float32)}

    def _window_item(self, i: int):
        """Window inputs with one augmentation draw shared by all frames of the window (same crop shifts,
        gain and mask-threshold jitter), so the frames differ only by the fly's motion."""
        from .inputs import make_input
        S = self.crop
        shifts = self.rng.integers(-8, 9, size=(4, 2)) if self.augment else np.zeros((4, 2), dtype=np.int64)
        gain = self.rng.uniform(0.85, 1.15) if self.augment else 1.0
        seed = int(self.rng.integers(2 ** 31))
        dp = self._degrade_params(i)  # one draw for the whole window
        inps, kcs, centre_crops, centre_kc, centre_parts = [], [], None, None, None
        for w, j in enumerate(self.window_rows[i]):
            crops = self.crops[j].copy()
            parts = self.parts[j].copy() if self.parts is not None else None
            rgb = self.rgb[j].copy() if self.rgb is not None else None
            origin = self.origin[j].copy()
            if self.augment:
                crops = shift_views(crops, shifts, 255)
                if parts is not None:
                    parts = shift_views(parts, shifts, 0)
                if rgb is not None:
                    rgb = shift_views(rgb, shifts * self.rgb_scale, 255)
                for c in range(4):
                    origin[c] -= shifts[c]
                crops = np.clip(255 - (255 - crops.astype(np.float32)) * gain, 0, 255).astype(np.uint8)
                if rgb is not None:
                    rgb = np.clip(255 - (255 - rgb.astype(np.float32)) * gain, 0, 255).astype(np.uint8)
            kc = np.stack([crop_intrinsics(self.K[c], origin[c]) for c in range(4)]).astype(np.float32)
            if dp is not None:  # every member is scaled about the CURRENT frame's cube centre
                # one draw for the window, but every member frame gets its own sensor noise
                dpw = {**dp, "frame_seed": int(dp["seed"]) + 7919 * w}
                crops, parts = self._degrade_views(crops, parts, kc, self.centre[i], dpw)
            inps.append(make_input(crops, self.input_mode, augment=self.augment, rng=np.random.default_rng(seed),
                                   leg_blobs=self.leg_blobs, parts=parts, parts_dropout=self.parts_dropout, rgb=rgb))
            if w == self.window // 2:
                centre_crops, centre_kc, centre_parts = crops, kc, parts
            if self.rgb_scale != 1:  # the network sees the colour input at another pixel density
                kc = kc.copy()
                kc[:, :2, :] *= self.rgb_scale
            kcs.append(kc)
        return np.stack(inps), np.stack(kcs), centre_crops, centre_kc, centre_parts, (dp["zoom"] if dp is not None else 1.0)

    def _rotate_world(self, item: dict) -> dict:
        """Rotate the fly AND the cameras by one rotation Q about the cube centre c. The images do not change
        (relative geometry is the same), so the silhouettes stay exact; the cube is fixed in the world, so the
        network sees the fly at a new attitude. x' = c + Q (x - c)  =>  R' = R Q^T, t' = t + R c - R' c."""
        from scipy.spatial.transform import Rotation
        axis = self.rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        rot = Rotation.from_rotvec(axis * np.radians(self.rng.uniform(0.0, self.rot_aug_deg)))
        Q = rot.as_matrix().astype(np.float32)
        c = item["centre"].astype(np.float32)
        R, t = item["R"], item["t"]
        R_new = R @ Q.T
        item["R"] = R_new.astype(np.float32)
        item["t"] = (t + R @ c - R_new @ c).astype(np.float32)
        item["points"] = (item["points"] @ Q.T).astype(np.float32)
        item["root_pos"] = (Q @ item["root_pos"]).astype(np.float32)
        q = item["root_quat"]  # wxyz
        xyzw = (rot * Rotation.from_quat([q[1], q[2], q[3], q[0]])).as_quat()
        item["root_quat"] = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float32)
        item["prev_world"] = (c + (item["prev_world"] - c) @ Q.T).astype(np.float32)
        return item

    def __getitem__(self, i: int) -> dict:
        item = self._item(i)
        if self.augment and self.rot_aug_deg > 0 and self.rng.random() < self.rot_aug_p:
            item = self._rotate_world(item)
        return item

    def _item(self, i: int) -> dict:
        if self.window > 1:
            inp_w, kc_w, crops, Kc, parts, zoom = self._window_item(i)
            item = self._targets(i, zoom)
            item.update({"crops": crops, "inp": inp_w, "Kc": Kc, "Kc_win": kc_w})
            if parts is not None and self.input_mode == "parts":
                item["parts"] = parts
            return item
        crops = self.crops[i].copy()
        parts = self.parts[i].copy() if self.parts is not None else None
        rgb = self.rgb[i].copy() if self.rgb is not None else None
        origin = self.origin[i].copy()
        if self.augment:
            # shift each crop by a few pixels and move the intrinsics with it (geometry stays exact)
            shifts = self.rng.integers(-8, 9, size=(4, 2))
            crops = shift_views(crops, shifts, 255)
            if parts is not None:
                parts = shift_views(parts, shifts, 0)
            if rgb is not None:  # same shift in fly-scale pixels; white background like the grey crops
                rgb = shift_views(rgb, shifts * self.rgb_scale, 255)
            for c in range(4):
                origin[c] -= shifts[c]
            gain = self.rng.uniform(0.85, 1.15)
            crops = np.clip(255 - (255 - crops.astype(np.float32)) * gain, 0, 255).astype(np.uint8)
            if rgb is not None:
                rgb = np.clip(255 - (255 - rgb.astype(np.float32)) * gain, 0, 255).astype(np.uint8)
        Kc = np.stack([crop_intrinsics(self.K[c], origin[c]) for c in range(4)]).astype(np.float32)
        dp = self._degrade_params(i)
        zoom = 1.0
        if dp is not None:
            crops, parts = self._degrade_views(crops, parts, Kc, self.centre[i], dp)
            zoom = dp["zoom"]
        from .inputs import geom_jitter, make_input
        inp = make_input(crops, self.input_mode, augment=self.augment, rng=self.rng, leg_blobs=self.leg_blobs, parts=parts,
                         parts_dropout=self.parts_dropout, rgb=rgb)
        if self.augment and self.geom_jitter:
            inp = geom_jitter(inp, self.rng)
        j = int(self.prev_index[i])
        if self.augment and self.prior_lag_max > 1 and j >= 0:
            # robust prior training: the prior comes from 1..prior_lag_max frames back (stops at the clip start)
            for _ in range(int(self.rng.integers(1, self.prior_lag_max + 1)) - 1):
                if self.prev_index[j] < 0:
                    break
                j = int(self.prev_index[j])
        has_prev = j >= 0
        prev_world = (self.centre[j] + self.points[j]) if has_prev else (self.centre[i] + self.points[i])
        item = {
            "crops": crops, "inp": inp, "Kc": Kc, "R": self.R.astype(np.float32), "t": self.t.astype(np.float32),
            "centre": self.centre[i], "points": self.points[i], "visible": self.visible[i],
            "angles": self.angles[i], "root_pos": self.root_pos[i], "root_quat": self.root_quat[i],
            "index": np.int64(i), "has_prev": np.bool_(has_prev), "prev_world": prev_world.astype(np.float32),
        }
        if zoom != 1.0:  # a fly of another size: the labels scale about the cube centre like the images
            item["points"] = (item["points"] * zoom).astype(np.float32)
            item["root_pos"] = (item["root_pos"] * zoom).astype(np.float32)
            item["prev_world"] = (self.centre[i] + (item["prev_world"] - self.centre[i]) * zoom).astype(np.float32)
        if parts is not None and self.input_mode == "parts":
            item["parts"] = parts
        if rgb is not None:
            if not self.augment:  # evaluation helpers rebuild the input from the item; training uses item["inp"]
                item["rgb"] = rgb
            if self.rgb_scale != 1:  # intrinsics of the network input (the grey crops keep Kc)
                Kc_in = Kc.copy()
                Kc_in[:, :2, :] *= self.rgb_scale
                item["Kc_in"] = Kc_in
        return item


def shift_views(imgs: np.ndarray, shifts: np.ndarray, fill: int) -> np.ndarray:
    """Shift each of the (V, S, S[, C]) images by an integer (dx, dy) per view, filling the exposed border."""
    V, S = imgs.shape[:2]
    out = np.full_like(imgs, fill)
    for c in range(V):
        dx, dy = int(shifts[c, 0]), int(shifts[c, 1])
        sx0, sx1 = max(0, dx), min(S, S + dx)
        sy0, sy1 = max(0, dy), min(S, S + dy)
        out[c, sy0:sy1, sx0:sx1] = imgs[c, sy0 - dy:sy1 - dy, sx0 - dx:sx1 - dx]
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--clips", type=Path, default=ROOT / "data" / "clips")
    b.add_argument("--out", type=Path, default=Path("~/fly_ffgs/data").expanduser())
    b.add_argument("--crop", type=int, default=256)
    b.add_argument("--tag", default="", help="STATE.json stage name suffix, e.g. full -> build_full")
    b.add_argument("--parts", action="store_true", help="also store the part-id crops (needs scripts/render_parts.py)")
    a = sub.add_parser("addrgb", help="colour crops (scripts/render_rgb.py) as side-car files of an existing data set")
    a.add_argument("--clips", type=Path, required=True)
    a.add_argument("--data", type=Path, required=True, help="data set folder with v1_train.h5 / v1_val.h5")
    a.add_argument("--scale", type=int, default=1, help="pixel density of the colour render (1 or 2)")
    a.add_argument("--mode", default="", help="file suffix of the render and name of the side-car / input mode "
                                              "(default rgb or rgb2x from --scale; rgbhl = headlight-only render)")
    a.add_argument("--tag", default="", help="STATE.json stage name suffix")
    a.add_argument("--force", action="store_true", help="rebuild side-cars that are already complete")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        build(args)
    elif args.cmd == "addrgb":
        add_rgb(args)


if __name__ == "__main__":
    main()
