"""Evaluate a run on the synthetic validation clips.

    python -m ffgs.evaluate --run v28 --data ~/fly_ffgs/data_fullp --ckpt best

Writes runs/<run>/eval[_<tag>]/: metrics_val.json, val_overlay.png (GT vs predicted points projected onto
the crops), val_angles.png, val_point_error_hist.png. Real frames are not evaluated here: they must be shown
to the network through the opposite virtual cameras of ffgs.realview, which `python -m ffgs.predict
--frames-dir ... --views opposite` does (the real-frame check this script once had did not, and the real fly
came out belly-up; removed 2026-11-19).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import ROOT, journal, project, set_state
from .data import FrameDataset
from .train import build_model, evaluate

ANGLE_NAMES = ["stroke_L", "deviation_L", "rotation_L", "stroke_R", "deviation_R", "rotation_R"]
PART_COLORS = {"thorax": "tab:gray", "head": "tab:olive", "abdomen": "tab:brown", "wing_left": "tab:blue",
               "wing_right": "tab:red", "leg_left": "tab:cyan", "leg_right": "tab:pink"}


def load_run(run_dir: Path, device: torch.device, which: str = "best"):
    """which: "best" (lowest no-prior validation point error, falls back to last) or "last"."""
    path = run_dir / "best.pt" if (which == "best" and (run_dir / "best.pt").exists()) else run_dir / "last.pt"
    ck = torch.load(path, map_location=device)
    model = build_model(ck["cfg"], ck["mean_points"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck, path


def overlay_axes(ax, crop: np.ndarray, pts_list, Kc, R, t, colors, sizes):
    ax.imshow(crop, cmap="gray", vmin=0, vmax=255)
    for pts, col, s in zip(pts_list, colors, sizes):
        uv, _ = project(Kc, R, t, pts)
        ax.scatter(uv[:, 0], uv[:, 1], s=s, c=col, alpha=0.5, linewidths=0)
    ax.set_xlim(0, crop.shape[1])
    ax.set_ylim(crop.shape[0], 0)
    ax.axis("off")


@torch.no_grad()
def predict(model, ck, crops: np.ndarray, Kc: np.ndarray, R: np.ndarray, t: np.ndarray, centre: np.ndarray, device,
            prior_world: np.ndarray | None = None, part_channel: np.ndarray | None = None,
            inp_win: np.ndarray | None = None, Kc_win: np.ndarray | None = None, parts: np.ndarray | None = None,
            rgb: np.ndarray | None = None, Kc_in: np.ndarray | None = None):
    """Single-frame prediction. For prior models, `prior_world` (P, 3) world cm (e.g. the previous
    frame's own prediction) is voxelised into the prior channels; None = no prior. `parts` (4, S, S)
    part-id crops are needed by models with input mode 'parts'; `rgb` (4, S', S', 3) colour crops and, at
    another pixel density, their intrinsics `Kc_in` by models with input mode 'rgb' / 'rgb2x'."""
    from .inputs import make_input
    model.eval()
    inp = {
        "crops01": torch.from_numpy(inp_win if inp_win is not None
                                    else make_input(crops, ck["cfg"].get("input_mode", "gray"), parts=parts,
                                                    rgb=rgb))[None].to(device),
        "Kc": torch.from_numpy((Kc_win if Kc_win is not None else Kc_in if Kc_in is not None else Kc)
                               .astype(np.float32))[None].to(device),
        "R": torch.from_numpy(R.astype(np.float32))[None].to(device),
        "t": torch.from_numpy(t.astype(np.float32))[None].to(device),
        "centre": torch.from_numpy(centre.astype(np.float32))[None].to(device),
    }
    prior_vol = rel = mask = None
    if getattr(model, "prior_channels", 0) and prior_world is not None:
        rel = torch.from_numpy((prior_world - centre).astype(np.float32))[None].to(device)
        prior_vol = model.voxelize_points(rel, torch.from_numpy(part_channel).to(device), model.prior_channels)
        mask = torch.ones(1, dtype=torch.bool, device=device)
    pred = model(inp["crops01"], inp["Kc"], inp["R"], inp["t"], inp["centre"], prior_vol=prior_vol,
                 prior_points=rel, prior_mask=mask)
    return {k: v[0].cpu().numpy() for k, v in pred.items() if k != "feature"}, inp


def predict_clip(model, ck, ds: FrameDataset, idx: np.ndarray, device) -> list:
    """Predict the consecutive rows `idx` of one clip. Prior models get their own previous prediction
    as the prior (none for the first frame or after a gap); single-frame models are unaffected."""
    preds, prev_world, prev_row = [], None, None
    for i in idx:
        it = ds[i]
        use = prev_world is not None and int(ds.prev_index[i]) == prev_row
        p, _ = predict(model, ck, it["crops"], it["Kc"], it["R"], it["t"], it["centre"], device,
                       prior_world=prev_world if use else None, part_channel=ds.part_channel,
                       inp_win=it["inp"] if "Kc_win" in it else None, Kc_win=it.get("Kc_win"), parts=it.get("parts"),
                       rgb=it.get("rgb"), Kc_in=it.get("Kc_in"))
        preds.append(p)
        prev_world, prev_row = it["centre"] + p["points"], int(i)
    return preds


@torch.no_grad()
def eval_clips(model, ck, ds: FrameDataset, device, kin) -> dict:
    """Deployment-mode metrics, per validation clip and pooled. Every clip is predicted in frame order
    with predict_clip: prior models get their own previous prediction as the prior (none on the first
    frame), single-frame models are unaffected. Runs in eval mode. The per-clip numbers allow a paired
    comparison between runs evaluated on the same data."""
    model.eval()
    per_clip, errs, angs, geos, parts = {}, [], [], [], {}
    names = ds.part_names
    for c in np.unique(ds.clip_index):
        idx = np.nonzero(ds.clip_index == c)[0]
        preds = predict_clip(model, ck, ds, idx, device)
        pts = np.stack([p["points"] for p in preds])
        d = np.linalg.norm(pts - ds.points[idx], axis=-1) * 10.0  # (F, P) mm
        a = np.abs(np.stack([p["angles"] for p in preds]) - ds.angles[idx])
        g = np.abs(kin.angles(torch.from_numpy(pts).to(device))[0].cpu().numpy() - ds.angles[idx])
        per_clip[ds.clips[int(c)]] = {"frames": int(len(idx)), "point_err_mm": float(d.mean()),
                                      "angle_mae_deg_mean": float(a.mean()), "geo_angle_mae_deg_mean": float(g.mean())}
        errs.append(d)
        angs.append(a)
        geos.append(g)
    d, a, g = np.concatenate(errs), np.concatenate(angs), np.concatenate(geos)
    per_part = {n: float(d[:, ds.part_id == i].mean()) for i, n in enumerate(names) if (ds.part_id == i).any()}
    return {"frames": int(len(d)), "prior_used": bool(getattr(model, "prior_channels", 0)),
            "point_err_mm": float(d.mean()), "point_err_mm_per_part": per_part,
            "angle_mae_deg": a.mean(0).round(3).tolist(), "angle_mae_deg_mean": float(a.mean()),
            "geo_angle_mae_deg": g.mean(0).round(3).tolist(), "geo_angle_mae_deg_mean": float(g.mean()),
            "per_clip": per_clip}


def eval_validation(model, ck, args, device, out: Path) -> dict:
    ds = FrameDataset(args.data / "v1_val.h5", augment=False, input_mode=ck["cfg"].get("input_mode", "gray"),
                      window=int(ck["cfg"].get("window", 1)), window_stride=int(ck["cfg"].get("window_stride", 1)))
    if getattr(args, "drop_parts", False):
        if ds.parts is None:
            raise SystemExit("--drop-parts needs a 'parts' model on a --parts dataset")
        ds.parts[:] = 0  # no part labels at all: the one-hot block is zero in every view (the chain's end point)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    gray01 = torch.from_numpy(ds.material_gray.astype(np.float32) / 255.0).to(device)
    from .kinematics import WingKinematics
    kin = WingKinematics(device)
    part_channel = torch.from_numpy(ds.part_channel).to(device)
    metrics = evaluate(model, loader, ds.part_id, ds.part_names, gray01, device, n_render=128, scale_cm=ck["cfg"]["scale_cm"],
                       kin=kin, prior_mode="none", part_channel=part_channel)
    if model.prior_channels:
        m_or = evaluate(model, loader, ds.part_id, ds.part_names, gray01, device, n_render=0, scale_cm=ck["cfg"]["scale_cm"],
                        kin=kin, prior_mode="oracle", part_channel=part_channel)
        metrics["prior_oracle"] = {k: m_or[k] for k in ("point_err_mm", "angle_mae_deg", "angle_mae_deg_mean", "geo_angle_mae_deg_mean",
                                                        "root_pos_err_mm", "root_rot_err_deg")}
    metrics["deployed"] = eval_clips(model, ck, ds, device, kin)
    dep = metrics["deployed"]
    journal("eval", f"{args.run} [{getattr(args, 'ckpt', 'best')}.pt] deployed (clip-sequential{', own previous prediction as prior' if dep['prior_used'] else ''}): "
                    f"{dep['point_err_mm']:.4f} mm, head angles {dep['angle_mae_deg_mean']:.3f} deg, from points {dep['geo_angle_mae_deg_mean']:.3f} deg; "
                    f"per clip mm {[round(v['point_err_mm'], 4) for v in dep['per_clip'].values()]}"
                    + (f"; no prior {metrics['point_err_mm']:.4f} mm, oracle previous truth {metrics['prior_oracle']['point_err_mm']:.4f} mm"
                       if model.prior_channels else ""))
    (out / "metrics_val.json").write_text(json.dumps(metrics, indent=2))

    # per-point error histogram per part + overlay of 4 frames
    picks = np.linspace(0, len(ds) - 1, 4).round().astype(int)
    fig, axes = plt.subplots(4, 4, figsize=(13, 13))
    errs = {name: [] for name in ds.part_names}
    for row, i in enumerate(picks):
        item = ds[i]
        pred, _ = predict(model, ck, item["crops"], item["Kc"], item["R"], item["t"], item["centre"], device,
                          inp_win=item["inp"] if "Kc_win" in item else None, Kc_win=item.get("Kc_win"), parts=item.get("parts"),
                          rgb=item.get("rgb"), Kc_in=item.get("Kc_in"))
        gt_w = item["centre"] + item["points"]
        pr_w = item["centre"] + pred["points"]
        d = np.linalg.norm(pr_w - gt_w, axis=1) * 10.0
        for pid, name in enumerate(ds.part_names):
            m = ds.part_id == pid
            if m.any():
                errs[name].append(d[m])
        for c in range(4):
            overlay_axes(axes[row, c], item["crops"][c], [gt_w, pr_w], item["Kc"][c], item["R"][c], item["t"][c],
                         ["lime", "red"], [2, 2])
            axes[row, c].set_title(f"val frame {i} cam {c + 1}: GT green, pred red", fontsize=8)
    fig.suptitle(f"validation: mean point error {metrics['point_err_mm']:.3f} mm, IoU {metrics['silhouette_iou']:.3f}")
    fig.tight_layout()
    fig.savefig(out / "val_overlay.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for name, chunks in errs.items():
        if chunks:
            ax.hist(np.concatenate(chunks), bins=60, range=(0, 1.0), histtype="step", label=name)
    ax.set_xlabel("point error (mm), 4 validation frames")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "val_point_error_hist.png", dpi=110)
    plt.close(fig)

    # wing angles over the longest validation clip
    clip = np.bincount(ds.clip_index).argmax()
    idx = np.nonzero(ds.clip_index == clip)[0]
    pred_ang, gt_ang = [], []
    for i in idx:
        item = ds[i]
        pred, _ = predict(model, ck, item["crops"], item["Kc"], item["R"], item["t"], item["centre"], device,
                          inp_win=item["inp"] if "Kc_win" in item else None, Kc_win=item.get("Kc_win"), parts=item.get("parts"),
                          rgb=item.get("rgb"), Kc_in=item.get("Kc_in"))
        pred_ang.append(pred["angles"])
        gt_ang.append(item["angles"])
    pred_ang, gt_ang = np.array(pred_ang), np.array(gt_ang)
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
    for k, name in enumerate(ANGLE_NAMES):
        ax = axes[k % 3, k // 3]
        ax.plot(ds.frame_index[idx], gt_ang[:, k], "-", lw=1, label="GT")
        ax.plot(ds.frame_index[idx], pred_ang[:, k], "--", lw=1, label="pred")
        ax.set_ylabel(f"{name} (deg)")
        ax.grid(alpha=0.3)
    axes[0, 0].legend()
    fig.suptitle(f"validation clip {ds.clips[clip]}: MAE {np.abs(pred_ang - gt_ang).mean(0).round(2).tolist()} deg")
    fig.tight_layout()
    fig.savefig(out / "val_angles.png", dpi=110)
    plt.close(fig)
    return metrics


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v1")
    ap.add_argument("--data", type=Path, default=Path("~/fly_ffgs/data").expanduser())
    ap.add_argument("--skip-real", action="store_true", help="accepted for old command lines; no effect")
    ap.add_argument("--tag", default="", help="suffix of the output folder, e.g. heldout -> eval_heldout")
    ap.add_argument("--ckpt", default="best", choices=["best", "last"], help="checkpoint to evaluate")
    ap.add_argument("--drop-parts", action="store_true", help="parts models: evaluate with the part labels zeroed")
    args = ap.parse_args(argv)
    device = torch.device("cuda")
    run_dir = ROOT / "runs" / args.run
    out = run_dir / ("eval" if not args.tag else f"eval_{args.tag}")
    out.mkdir(parents=True, exist_ok=True)
    stage = f"eval_{args.run}" + (f"_{args.tag}" if args.tag else "")
    set_state(stage, status="running", run=args.run)
    try:
        model, ck, path = load_run(run_dir, device, which=args.ckpt)
        journal("eval", f"{args.run}: loaded {path.name} (step {ck['step']}){' with the part labels zeroed' if args.drop_parts else ''}")
        val = eval_validation(model, ck, args, device, out)
        journal("eval", f"{args.run} validation: point err {val['point_err_mm']:.3f} mm, per part "
                        f"{ {k: round(v, 3) for k, v in val['point_err_mm_per_part'].items()} }, angles MAE "
                        f"{[round(a, 2) for a in val['angle_mae_deg']]} deg, from points "
                        f"{[round(a, 2) for a in val.get('geo_angle_mae_deg', [])]} deg, head-vs-points "
                        f"{val.get('head_vs_geo_mae_deg_mean', float('nan')):.2f} deg, IoU {val['silhouette_iou']:.3f}")
        set_state(stage, status="done", val=val, out=str(out))
    except Exception as e:
        set_state(stage, status="failed", error=f"{type(e).__name__}: {e}")
        journal("eval", f"FAILED {args.run}: {type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
