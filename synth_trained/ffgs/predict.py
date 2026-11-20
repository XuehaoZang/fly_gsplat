"""Predict the 5100 labelled surface points of the fly (and the wing angles measured on them) for one kind of input.

    # synthetic rows of a data set: the labels are known, so the errors are printed; --degrade S shows the frames
    # through the real-like degradations of ffgs.degrade at severity S (0..1, grey and mask inputs)
    python -m ffgs.predict --run v28 --data ~/fly_ffgs/data_fullp/v1_val.h5
    python -m ffgs.predict --run <grey run> --data ~/fly_ffgs/data_5kp/v1_val.h5 --degrade 1.0 --adapt-bn 512

    # frame folders in the fly_gsplat layout f####/{images/P<n>CAM<c>.png, transforms.json}: rendered clips
    # (--views as_is) or the real recording (--views opposite, REQUIRED for the real rig, see ffgs/realview.py)
    python -m ffgs.predict --run <grey run> --frames-dir ../fly_gsplat/data/ctrl_009_002 --frames 200 400 --views opposite
    python -m ffgs.predict --run v28 --frames-dir <clip>/dataset --frames 200 400 --views as_is --rgb-suffix _rgb

Which model for which input: a model reads only the input mode it was trained with (`cfg["input_mode"]`: rgb, gray,
mask2, ...). Real recordings are backlit grey, so they need a grey (or mask) model, preferably one trained with
`--degrade` (ffgs.train); the shipped v28 is a colour model and reads only the natural colour render. `--adapt-bn N`
re-estimates the batch-norm statistics on the first N frames of the input before predicting (ffgs.adabn; no labels).

Writes runs/<run>/predict_<tag>.npz (or --out): frames, points_world (F, 5100, 3) cm, centre (F, 3) cm,
angles_from_points (F, 6) and angles_head (F, 6) deg, part_id, part_names; with labels also the per-frame errors.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .adabn import adapt_bn
from .common import ROOT, cameras_from_transforms, crop_image, crop_intrinsics, crop_origin, silhouette_centroid, triangulate
from .data import FrameDataset, crop_rgb, read_png, read_rgb
from .inputs import make_input
from .kinematics import WingKinematics
from .train import build_model, to_inputs


def load_model(args, device):
    path = Path(args.ckpt_path) if args.ckpt_path else ROOT / "runs" / args.run / f"{args.ckpt}.pt"
    ck = torch.load(path, map_location=device)
    model = build_model(ck["cfg"], ck["mean_points"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck, path


def frame_folders(args):
    """The frame folders to read, their cameras (K, R, t) and, for --views opposite, the plan of ffgs.realview."""
    from . import realview
    root = Path(args.frames_dir)
    if not root.is_absolute():
        root = (ROOT / root).resolve()
    frames = [n for n in range(*args.frames) if (root / f"f{n:04d}").exists()]
    if not frames:
        raise SystemExit(f"no frame folders f{args.frames[0]:04d}..f{args.frames[1] - 1:04d} in {root}")
    K, R, t, _ = cameras_from_transforms(root / f"f{frames[0]:04d}" / "transforms.json")
    pl = realview.plan(R, t) if args.views == "opposite" else None
    return root, frames, K, R, t, pl


def frame_folder_batches(args, cfg, batch: int, root, frames, K, R, t, pl):
    """Yields (frame ids, model inputs (inp, Kc, R, t, centre) as numpy) per batch of frame folders."""
    from . import realview
    mode = cfg.get("input_mode", "gray")
    if int(cfg.get("window", 1)) > 1:
        raise SystemExit("window models: use the data-set path (--data); frame folders take single-frame models")
    if mode.startswith("rgb") and not args.rgb_suffix:
        raise SystemExit(f"input mode {mode}: colour models need --rgb-suffix (colour renders of a simulated clip)")
    if mode.startswith("rgb") and pl is not None:
        raise SystemExit("colour input exists only for rendered clips, which need --views as_is")
    for s in range(0, len(frames), batch):
        ids, inps, Kcs, Rs, ts, cs = [], [], [], [], [], []
        for n in frames[s:s + batch]:
            fdir = root / f"f{n:04d}" / "images"
            imgs = [read_png(fdir / f"P{n}CAM{c + 1}.png") for c in range(4)]
            uv = np.stack([silhouette_centroid(im)[0] for im in imgs])
            centre = triangulate(K, R, t, uv)
            origins = np.stack([crop_origin(uv[c], 256, imgs[c].shape[1], imgs[c].shape[0]) for c in range(4)])
            crops = np.stack([crop_image(imgs[c], origins[c], 256) for c in range(4)])
            Kc = np.stack([crop_intrinsics(K[c], origins[c]) for c in range(4)]).astype(np.float32)
            Ri, ti = R.astype(np.float32), t.astype(np.float32)
            rgb = None
            if args.rgb_suffix:
                rgb = np.stack([crop_rgb(read_rgb(fdir / f"P{n}CAM{c + 1}{args.rgb_suffix}.png"), origins[c], 256)
                                for c in range(4)])
            if pl is not None:  # the real rig looks at the fly from below: show it as the training cameras do
                crops, Kc, Ri, ti = realview.to_training_frame(crops, Kc, R, t, centre, pl)
            ids.append(n)
            inps.append(make_input(crops, mode, rgb=rgb))
            Kcs.append(Kc)
            Rs.append(Ri)
            ts.append(ti)
            cs.append(centre.astype(np.float32))
        yield ids, (np.stack(inps), np.stack(Kcs), np.stack(Rs), np.stack(ts), np.stack(cs))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v28")
    ap.add_argument("--ckpt", default="best", choices=["best", "last"])
    ap.add_argument("--ckpt-path", default="", help="a checkpoint file instead of runs/<run>/<ckpt>.pt")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", type=Path, help="data-set file (v1_val.h5) with labels")
    src.add_argument("--frames-dir", help="folder of frame folders f####/ (fly_gsplat layout)")
    ap.add_argument("--degrade", type=float, default=0.0, help="--data only: degradation severity 0..1 (fixed draw per row)")
    ap.add_argument("--frames", type=int, nargs=2, default=[200, 400], help="--frames-dir only: first, last + 1")
    ap.add_argument("--views", default="as_is", choices=["as_is", "opposite"],
                    help="--frames-dir only: opposite = the real rig (cameras below the fly), as_is = rendered clips")
    ap.add_argument("--rgb-suffix", default="", help="--frames-dir only: colour render P<n>CAM<c><suffix>.png for colour models")
    ap.add_argument("--adapt-bn", type=int, default=0, help="AdaBN on the first N frames of the input before predicting")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck, path = load_model(args, device)
    cfg = ck["cfg"]
    kin = WingKinematics(device)

    if args.data is not None:
        ds = FrameDataset(args.data.expanduser(), augment=False, input_mode=cfg.get("input_mode", "gray"),
                          window=int(cfg.get("window", 1)), window_stride=int(cfg.get("window_stride", 1)),
                          degrade=args.degrade, degrade_seed=1234 if args.degrade > 0 else None)

        def batches(limit=None):
            n = 0
            for b in DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=4):
                inp = to_inputs(b, device)
                yield b["index"].numpy(), (inp["crops01"], inp["Kc_model"], inp["R"], inp["t"], inp["centre"]), inp
                n += len(b["index"])
                if limit is not None and n >= limit:
                    return
    else:
        folders = frame_folders(args)

        def batches(limit=None):
            n = 0
            for ids, arrays in frame_folder_batches(args, cfg, args.batch, *folders):
                yield np.asarray(ids), tuple(torch.from_numpy(a).to(device) for a in arrays), None
                n += len(ids)
                if limit is not None and n >= limit:
                    return

    if args.adapt_bn > 0:
        used = adapt_bn(model, (x for _, x, _ in batches(args.adapt_bn)))
        print(f"AdaBN: batch-norm statistics re-estimated on {used} frames of this input")

    pl = folders[-1] if args.frames_dir is not None else None
    out = {"frames": [], "points_world": [], "centre": [], "angles_from_points": [], "angles_head": []}
    err = {"point_err_mm": [], "angle_err_from_points_deg": [], "angle_err_head_deg": []}
    with torch.no_grad():
        for ids, x, lab in batches():
            pred = model(*x)
            pts = pred["points"]
            ang_pts, _ = kin.angles(pts)  # relative angles: the same in the turned and in the real world frame
            p = pts.cpu().numpy()
            if pl is not None:
                from . import realview
                p = realview.points_to_world(p, pl)
            centre = x[4].cpu().numpy()
            out["frames"].append(ids)
            out["points_world"].append((centre[:, None, :] + p).astype(np.float32))
            out["centre"].append(centre)
            out["angles_from_points"].append(ang_pts.cpu().numpy())
            out["angles_head"].append(pred["angles"].cpu().numpy())
            if lab is not None:
                err["point_err_mm"].append(((pts - lab["points"]).norm(dim=-1).mean(1) * 10.0).cpu().numpy())
                err["angle_err_from_points_deg"].append((ang_pts - lab["angles"]).abs().mean(1).cpu().numpy())
                err["angle_err_head_deg"].append((pred["angles"] - lab["angles"]).abs().mean(1).cpu().numpy())
    res = {k: np.concatenate(v) for k, v in out.items()}
    res.update({k: np.concatenate(v) for k, v in err.items() if v})
    res["part_id"] = np.asarray(ck["part_id"])
    res["part_names"] = np.asarray(ck["part_names"])
    dest = args.out or (ROOT / "runs" / args.run / f"predict_{args.tag or 'out'}.npz")
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **res)
    summary = {"checkpoint": str(path.name), "frames": int(len(res["frames"])), "adapt_bn": args.adapt_bn}
    if "point_err_mm" in res:
        summary.update({"point_err_mm": float(res["point_err_mm"].mean()),
                        "angle_err_from_points_deg": float(res["angle_err_from_points_deg"].mean()),
                        "angle_err_head_deg": float(res["angle_err_head_deg"].mean()), "degrade": args.degrade})
    print(json.dumps(summary))
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
