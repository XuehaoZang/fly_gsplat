"""Per-clip analysis of a run on the synthetic validation split: angle traces, error breakdown,
pose consistency between the angle head and the predicted point cloud, and a panel video.

    python -m ffgs.analyze --run v8 --data ~/fly_ffgs/data_fullp [--clip <index or trial name>] [--no-video]

Outputs in runs/<run>/analysis/<clip>/:
    angles.png          six wing angles, prediction vs ground truth, with per-angle MAE
    errors.png          per-part point error vs frame, and vs the ground-truth stroke angle (wing phase)
    wing_pose.png       rigid-alignment error of the predicted wing point sets vs ground truth
                        (rotation deg / translation mm), compared with the angle-head errors
    summary.json        all numbers
    panel.mp4           4 camera crops with GT (green) and predicted (red) points, 3D view, angle traces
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

from .common import ROOT, journal, project
from .data import FrameDataset
from .evaluate import load_run, predict

ANGLE_NAMES = ["stroke_L", "deviation_L", "rotation_L", "stroke_R", "deviation_R", "rotation_R"]
PART_COLORS = {"thorax": "dimgray", "head": "olive", "antenna": "olive", "abdomen": "saddlebrown",
               "wing_left": "tab:blue", "wing_right": "tab:red", "haltere_left": "cyan", "haltere_right": "magenta",
               "leg_left": "cyan", "leg_right": "magenta"}


def kabsch(P: np.ndarray, Q: np.ndarray):
    """Rigid transform aligning P onto Q (same ordering). Returns rotation angle (deg), translation (cm)."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    return float(ang), float(np.linalg.norm(qc - pc))


def run_clip(model, ck, ds: FrameDataset, idx: np.ndarray, device):
    """Prior models run sequentially on their own previous prediction (evaluate.predict_clip)."""
    from .evaluate import predict_clip
    preds = predict_clip(model, ck, ds, idx, device)
    gts = [ds[i] for i in idx]
    return preds, gts


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v8")
    ap.add_argument("--data", type=Path, default=Path("~/fly_ffgs/data_fullp").expanduser())
    ap.add_argument("--clip", default=None, help="validation clip index or trial name; default = longest clip")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--video-fps", type=int, default=20)
    ap.add_argument("--ckpt", default="best", choices=["best", "last"])
    args = ap.parse_args(argv)
    device = torch.device("cuda")
    model, ck, path = load_run(ROOT / "runs" / args.run, device, which=args.ckpt)
    ds = FrameDataset(args.data / "v1_val.h5", augment=False, input_mode=ck["cfg"].get("input_mode", "gray"),
                      window=int(ck["cfg"].get("window", 1)), window_stride=int(ck["cfg"].get("window_stride", 1)))
    part, names = ds.part_id, ds.part_names
    if args.clip is None:
        clip = int(np.bincount(ds.clip_index).argmax())
    elif args.clip.isdigit():
        clip = int(args.clip)
    else:
        clip = ds.clips.index(args.clip)
    idx = np.nonzero(ds.clip_index == clip)[0]
    trial = ds.clips[clip]
    out = ROOT / "runs" / args.run / "analysis" / trial
    out.mkdir(parents=True, exist_ok=True)
    preds, gts = run_clip(model, ck, ds, idx, device)
    frames = ds.frame_index[idx]
    F = len(idx)

    # ---------------------------------------------------------------- angles
    from .kinematics import WingKinematics
    kin = WingKinematics(device)
    A_pred = np.array([p["angles"] for p in preds])
    A_gt = np.array([g["angles"] for g in gts])
    with torch.no_grad():
        A_geo = kin.angles(torch.from_numpy(np.stack([p["points"] for p in preds])).to(device))[0].cpu().numpy()
    mae = np.abs(A_pred - A_gt).mean(0)
    mae_geo = np.abs(A_geo - A_gt).mean(0)
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
    for k, name in enumerate(ANGLE_NAMES):
        ax = axes[k % 3, k // 3]
        ax.plot(frames, A_gt[:, k], "-", lw=1.2, label="simulation ground truth")
        ax.plot(frames, A_pred[:, k], "--", lw=1.2, label="prediction (angle head)")
        ax.plot(frames, A_geo[:, k], ":", lw=1.2, label="measured from predicted points")
        ax.set_ylabel(f"{name} (deg)")
        ax.set_title(f"MAE head {mae[k]:.2f} deg, from points {mae_geo[k]:.2f} deg", fontsize=9)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("clip frame (every 4th native state, 1250 Hz)")
    fig.suptitle(f"{args.run} on validation clip {trial}: wing angles")
    fig.tight_layout()
    fig.savefig(out / "angles.png", dpi=110)
    plt.close(fig)

    # ------------------------------------------------------- point errors
    err = np.array([np.linalg.norm(p["points"] - g["points"], axis=1) * 10.0 for p, g in zip(preds, gts)])  # (F, P) mm
    part_names_present = [n for i, n in enumerate(names) if (part == i).any()]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    for i, n in enumerate(names):
        m = part == i
        if m.any():
            axes[0].plot(frames, err[:, m].mean(1), lw=1, label=n, color=PART_COLORS.get(n))
    axes[0].set_ylabel("mean point error (mm)")
    axes[0].set_xlabel("clip frame")
    axes[0].legend(fontsize=7, ncol=5)
    axes[0].grid(alpha=0.3)
    # error vs wing phase: bin by ground-truth left stroke angle
    bins = np.linspace(A_gt[:, 0].min(), A_gt[:, 0].max(), 13)
    which = np.digitize(A_gt[:, 0], bins) - 1
    for n, col in (("wing_left", "tab:blue"), ("wing_right", "tab:red"), ("thorax", "dimgray")):
        m = part == names.index(n)
        e = err[:, m].mean(1)
        means = [e[which == b].mean() if (which == b).any() else np.nan for b in range(len(bins) - 1)]
        axes[1].plot(0.5 * (bins[1:] + bins[:-1]), means, "o-", label=n, color=col)
    axes[1].set_xlabel("ground-truth stroke_L (deg)  ~ wing phase")
    axes[1].set_ylabel("mean point error (mm)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.suptitle(f"{args.run} on {trial}: point error by part, over time and over the stroke")
    fig.tight_layout()
    fig.savefig(out / "errors.png", dpi=110)
    plt.close(fig)

    # ------------------------------------ wing pose from points vs angle head
    rot_err, trans_err = {"wing_left": [], "wing_right": []}, {"wing_left": [], "wing_right": []}
    for p, g in zip(preds, gts):
        for n in rot_err:
            m = part == names.index(n)
            r, tr = kabsch(p["points"][m], g["points"][m])
            rot_err[n].append(r)
            trans_err[n].append(tr * 10.0)
    head_err = {"wing_left": np.abs(A_pred[:, :3] - A_gt[:, :3]).mean(1), "wing_right": np.abs(A_pred[:, 3:] - A_gt[:, 3:]).mean(1)}
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for n, col in (("wing_left", "tab:blue"), ("wing_right", "tab:red")):
        axes[0].plot(frames, rot_err[n], lw=1, color=col, label=f"{n}: rigid-alignment rotation error of predicted points")
        axes[0].plot(frames, head_err[n], "--", lw=1, color=col, label=f"{n}: angle-head mean abs error (3 angles)")
        axes[1].plot(frames, trans_err[n], lw=1, color=col, label=f"{n}: translation error of the wing point set")
    axes[0].set_ylabel("deg")
    axes[1].set_ylabel("mm")
    axes[1].set_xlabel("clip frame")
    for ax in axes:
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    consistency = {n: round(float(np.corrcoef(rot_err[n], head_err[n])[0, 1]), 3) for n in rot_err}
    fig.suptitle(f"{args.run} on {trial}: wing pose from the point cloud vs the angle head "
                 f"(corr of per-frame errors L {consistency['wing_left']}, R {consistency['wing_right']})")
    fig.tight_layout()
    fig.savefig(out / "wing_pose.png", dpi=110)
    plt.close(fig)

    summary = {
        "run": args.run, "checkpoint": path.name, "clip": trial, "frames": int(F),
        "angle_mae_deg": {n: round(float(v), 2) for n, v in zip(ANGLE_NAMES, mae)},
        "angle_from_points_mae_deg": {n: round(float(v), 2) for n, v in zip(ANGLE_NAMES, mae_geo)},
        "head_vs_points_mae_deg": round(float(np.abs(A_pred - A_geo).mean()), 2),
        "point_err_mm_mean": round(float(err.mean()), 4),
        "point_err_mm_per_part": {n: round(float(err[:, part == names.index(n)].mean()), 4) for n in part_names_present},
        "wing_rigid_rotation_err_deg_mean": {n: round(float(np.mean(v)), 2) for n, v in rot_err.items()},
        "wing_rigid_translation_err_mm_mean": {n: round(float(np.mean(v)), 3) for n, v in trans_err.items()},
        "corr_pointcloud_rot_err_vs_angle_head_err": consistency,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    journal("analyze", f"{args.run} clip {trial}: point err {summary['point_err_mm_mean']:.3f} mm, angle MAE "
                       f"{[round(float(v), 1) for v in mae]}, wing rigid rot err {summary['wing_rigid_rotation_err_deg_mean']}, "
                       f"consistency corr {consistency}")
    print(json.dumps(summary, indent=1))

    # ------------------------------------------------------------- video
    if args.no_video:
        return
    import imageio.v2 as imageio
    colors = np.array([PART_COLORS.get(names[i], "k") for i in part], dtype=object)
    S = ds.crop
    writer = imageio.get_writer(str(out / "panel.mp4"), fps=args.video_fps, codec="libx264", quality=8, macro_block_size=None)
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.2, 1.2, 1.0])
    ax_cam = [fig.add_subplot(gs[0, c]) for c in range(4)]
    ax3d = fig.add_subplot(gs[1, :2], projection="3d")
    ax3d_gt = fig.add_subplot(gs[1, 2:], projection="3d")
    ax_ang = [fig.add_subplot(gs[2, c]) for c in range(4)]
    ang_pairs = [(0, 3, "stroke"), (1, 4, "deviation"), (2, 5, "rotation")]
    for f in range(F):
        p, g = preds[f], gts[f]
        gt_w, pr_w = g["centre"] + g["points"], g["centre"] + p["points"]
        for c in range(4):
            ax = ax_cam[c]
            ax.clear()
            ax.imshow(g["crops"][c], cmap="gray", vmin=0, vmax=255)
            uv_g, _ = project(g["Kc"][c], g["R"][c], g["t"][c], gt_w)
            uv_p, _ = project(g["Kc"][c], g["R"][c], g["t"][c], pr_w)
            ax.scatter(uv_g[:, 0], uv_g[:, 1], s=1, c="lime", alpha=0.35, linewidths=0)
            ax.scatter(uv_p[:, 0], uv_p[:, 1], s=1, c="red", alpha=0.35, linewidths=0)
            ax.set_xlim(0, S)
            ax.set_ylim(S, 0)
            ax.axis("off")
            ax.set_title(f"cam {c + 1}: GT green, pred red", fontsize=9)
        for ax, pts, title in ((ax3d, p["points"], "prediction"), (ax3d_gt, g["points"], "simulation ground truth")):
            ax.clear()
            ax.scatter(pts[:, 0] * 10, pts[:, 1] * 10, pts[:, 2] * 10, s=1, c=colors, depthshade=False)
            ax.set_xlim(-2.5, 2.5)
            ax.set_ylim(-2.5, 2.5)
            ax.set_zlim(-2.5, 2.5)
            ax.set_title(f"{title} (mm, parts coloured)", fontsize=9)
            ax.view_init(elev=25, azim=-60)
        for k, (i_l, i_r, name) in enumerate(ang_pairs):
            ax = ax_ang[k]
            ax.clear()
            ax.plot(frames, A_gt[:, i_l], "-", lw=1, color="tab:blue", label="L GT")
            ax.plot(frames, A_pred[:, i_l], "--", lw=1, color="tab:blue", label="L pred")
            ax.plot(frames, A_gt[:, i_r], "-", lw=1, color="tab:red", label="R GT")
            ax.plot(frames, A_pred[:, i_r], "--", lw=1, color="tab:red", label="R pred")
            ax.axvline(frames[f], color="k", lw=0.8)
            ax.set_title(f"{name} (deg)", fontsize=9)
            ax.grid(alpha=0.3)
            if k == 0:
                ax.legend(fontsize=6, ncol=2)
        ax = ax_ang[3]
        ax.clear()
        for n, col in (("wing_left", "tab:blue"), ("wing_right", "tab:red"), ("thorax", "dimgray")):
            ax.plot(frames, err[:, part == names.index(n)].mean(1), lw=1, color=col, label=n)
        ax.axvline(frames[f], color="k", lw=0.8)
        ax.set_title("point error (mm)", fontsize=9)
        ax.legend(fontsize=6)
        ax.grid(alpha=0.3)
        fig.suptitle(f"{args.run} on validation clip {trial}: frame {frames[f]} ({f + 1}/{F})", fontsize=11)
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        writer.append_data(img)
    writer.close()
    plt.close(fig)
    print("video ->", out / "panel.mp4")


if __name__ == "__main__":
    main()
