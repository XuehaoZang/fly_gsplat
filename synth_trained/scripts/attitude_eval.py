"""Error versus body attitude on a validation split: point error, thorax orientation error and wing angles
measured from the predicted points, binned by |bank| (roll about the body long axis). The training sets never
exceed ~44 deg of bank; data_full validation clip Mov341 reaches 65 deg and fails there.

    python scripts/attitude_eval.py --data ~/fly_ffgs/data_fullp --runs t_single_pd:last t_rot_pd:last v12:best
Window runs are evaluated with their own window and stride on the rows of the data set, so the data set
must have the frame rate the run was trained on."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ffgs.common import journal  # noqa: E402
from ffgs.data import FrameDataset  # noqa: E402
from ffgs.evaluate import load_run, predict_clip  # noqa: E402
from ffgs.kinematics import WingKinematics, kabsch_rotation  # noqa: E402

BINS = [(0, 20), (20, 30), (30, 45), (45, 90)]


def bank_deg(q):
    Rm = Rotation.from_quat(np.c_[q[:, 1:], q[:, :1]]).as_matrix()
    return np.degrees(np.arcsin(np.clip(Rm[:, 2, 1], -1, 1)))  # body y (left) above the horizon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="run:ckpt, e.g. t_rot_pd:last")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-frames", type=int, default=None, help="first N rows only (testing)")
    args = ap.parse_args()
    dev = torch.device(args.device)
    kin = WingKinematics(dev)
    th = kin.masks["thorax"]
    results = {}
    for spec in args.runs:
        run, which = spec.split(":")
        model, ck, _ = load_run(ROOT / "runs" / run, dev, which=which)
        ds = FrameDataset(args.data / "v1_val.h5", augment=False, input_mode=ck["cfg"].get("input_mode", "gray"),
                         max_frames=args.max_frames, window=int(ck["cfg"].get("window", 1)),
                         window_stride=int(ck["cfg"].get("window_stride", 1)))
        bank = np.abs(bank_deg(ds.root_quat))
        n = len(ds)
        err, th_err, ang_err = np.zeros(n), np.zeros(n), np.zeros(n)
        for c in range(len(ds.clips)):
            idx = np.nonzero(ds.clip_index == c)[0]
            if len(idx) == 0:
                continue
            preds = predict_clip(model, ck, ds, idx, dev)
            P = torch.from_numpy(np.stack([p["points"] for p in preds])).float().to(dev)
            G = torch.from_numpy(ds.points[idx]).float().to(dev)
            err[idx] = ((P - G).norm(dim=-1).mean(-1) * 10).cpu().numpy()
            canon = kin.canon["thorax"].to(dev)  # (N, 3), shared by the batch
            Rp, Rg = kabsch_rotation(canon, P[:, th]), kabsch_rotation(canon, G[:, th])
            cos = ((Rp.transpose(1, 2) @ Rg).diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2
            th_err[idx] = np.degrees(np.arccos(cos.clamp(-1, 1).cpu().numpy()))
            ang, _ = kin.angles(P)
            ang_err[idx] = (ang - torch.from_numpy(ds.angles[idx]).float().to(dev)).abs().mean(-1).cpu().numpy()
        rows = {}
        for lo, hi in BINS:
            m = (bank >= lo) & (bank < hi)
            if m.any():
                rows[f"{lo}-{hi}"] = {"frames": int(m.sum()), "point_err_mm": float(err[m].mean()),
                                      "thorax_rot_err_deg": float(th_err[m].mean()),
                                      "thorax_err_gt40_frac": float((th_err[m] > 40).mean()),
                                      "wing_angle_err_deg": float(ang_err[m].mean())}
        rows["all"] = {"frames": n, "point_err_mm": float(err.mean()), "thorax_rot_err_deg": float(th_err.mean()),
                       "thorax_err_gt40_frac": float((th_err > 40).mean()), "wing_angle_err_deg": float(ang_err.mean())}
        results[spec] = rows
        print(spec)
        for k, r in rows.items():
            print(f"  |bank| {k:6s} n {r['frames']:5d}  points {r['point_err_mm']:.4f} mm  thorax {r['thorax_rot_err_deg']:6.2f} deg "
                  f"(>40 deg: {r['thorax_err_gt40_frac'] * 100:4.1f}%)  wing angles {r['wing_angle_err_deg']:.2f} deg")
        summary = ", ".join(f"{k}: {r['point_err_mm']:.3f} mm / {r['thorax_rot_err_deg']:.1f} deg (n {r['frames']})" for k, r in rows.items())
        if args.max_frames is None:
            journal("attitude_eval", f"{spec} on {args.data.name} val, by |bank|: {summary}")
    if args.max_frames is not None:
        return
    out = ROOT / "runs" / f"attitude_eval_{args.data.name}.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    out.write_text(json.dumps(old | results, indent=2))


if __name__ == "__main__":
    main()
