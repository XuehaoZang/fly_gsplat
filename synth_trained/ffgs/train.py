"""Train the v1 model (resumable).

    python -m ffgs.train --run v1 --data ~/fly_ffgs/data [--epochs 40 --batch 16 --lr 5e-4]
    python -m ffgs.train --run smoke --data ~/fly_ffgs/smoke --smoke      # 10 steps, tiny subset

Checkpoints go to runs/<run>/last.pt (every --ckpt-every steps and at every epoch end) and
runs/<run>/best.pt (lowest validation point error). Re-running the same command resumes from
last.pt unless --fresh is given. Progress lines are appended to JOURNAL.md; per-step numbers
go to runs/<run>/log.csv and per-epoch validation to runs/<run>/val.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import ROOT, journal, set_state
from .data import FrameDataset
from .model import FFGS
from .render import render_gaussians, render_gray, silhouette_iou


def to_inputs(batch: dict, device: torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device, non_blocking=True)
    out["crops01"] = out["inp"].float()                  # network input (B, 4, C_in, S, S), 1 = fly
    out["target01"] = out["crops"].float() / 255.0       # white background = 1, what the renderer produces
    for k in ("Kc", "Kc_win", "Kc_in", "R", "t", "centre", "points", "angles", "root_pos", "root_quat", "prev_world"):
        if k in out:
            out[k] = out[k].float()
    # what the network sees: window intrinsics, or those of a colour input at another pixel density
    out["Kc_model"] = out["Kc_win"] if "Kc_win" in out else out.get("Kc_in", out["Kc"])
    return out


def quat_angle_deg(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    d = (q1 * q2).sum(-1).abs().clamp(max=1.0)
    return torch.rad2deg(2.0 * torch.acos(d))


def render_loss(pred_points: torch.Tensor, inp: dict, gray01: torch.Tensor, n_frames: int, scale_cm: float):
    """Mean L1 between rendered and input crops over the first n_frames of the batch."""
    losses, ious = [], []
    B = pred_points.shape[0]
    S = inp["target01"].shape[-1]  # the grey crops (the network input may have another pixel density)
    for b in range(min(B, n_frames)):
        img = render_gray(inp["centre"][b] + pred_points[b], gray01, inp["R"][b], inp["t"][b], inp["Kc"][b], S, scale_cm)
        losses.append((img - inp["target01"][b]).abs().mean())
        ious.append(silhouette_iou(img.detach(), inp["target01"][b]))
    return torch.stack(losses).mean(), torch.stack(ious).mean()


def gauss_render_loss(pred: dict, inp: dict, n_frames: int):
    """Gaussian-splatting loss: every predicted Gaussian (mean = the labelled point, plus its predicted colour,
    scale, rotation, opacity) is rendered through the four crop cameras on a white background and compared
    (L1) with the colour input image, which is its own target. Returns the loss and the PSNR (dB)."""
    target = 1.0 - inp["crops01"].permute(0, 1, 3, 4, 2)  # (B, 4, S, S, 3), white background = 1
    S = target.shape[2]
    losses, psnr = [], []
    for b in range(min(pred["points"].shape[0], n_frames)):
        img = render_gaussians(inp["centre"][b] + pred["points"][b], pred["g_colors"][b], pred["g_scales"][b],
                               pred["g_quats"][b], pred["g_opacities"][b], inp["R"][b], inp["t"][b],
                               inp["Kc_model"][b], S)
        losses.append((img - target[b]).abs().mean())
        psnr.append(-10.0 * torch.log10(((img.detach() - target[b]) ** 2).mean().clamp(min=1e-12)))
    return torch.stack(losses).mean(), torch.stack(psnr).mean()


@torch.no_grad()
def evaluate(model: FFGS, loader: DataLoader, part_id: np.ndarray, part_names: list, gray01: torch.Tensor,
             device: torch.device, n_render: int = 32, scale_cm: float = 0.006, kin=None,
             prior_mode: str = "none", part_channel: torch.Tensor | None = None) -> dict:
    was_training = model.training  # restore the caller's mode on exit (was: always model.train())
    model.eval()
    err_sum = np.zeros(len(part_id))
    n = 0
    ang_abs = torch.zeros(6)
    geo_abs, geo_vs_head = torch.zeros(6), torch.zeros(6)
    root_pos_err, quat_err, ious = [], [], []
    rendered = 0
    for batch in loader:
        inp = to_inputs(batch, device)
        pv, pp, pm = prior_inputs(model, inp, part_channel, prior_mode) if model.prior_channels else (None, None, None)
        pred = model(inp["crops01"], inp["Kc_model"], inp["R"], inp["t"], inp["centre"], prior_vol=pv,
                     prior_points=pp, prior_mask=pm)
        d = (pred["points"] - inp["points"]).norm(dim=-1)  # (B, P) cm
        err_sum += d.sum(0).cpu().numpy()
        n += d.shape[0]
        ang_abs += (pred["angles"] - inp["angles"]).abs().sum(0).cpu()
        if kin is not None:
            ang_geo, _ = kin.angles(pred["points"])
            geo_abs += (ang_geo - inp["angles"]).abs().sum(0).cpu()
            geo_vs_head += (ang_geo - pred["angles"]).abs().sum(0).cpu()
        root_pos_err.append((pred["root_pos"] - inp["root_pos"]).norm(dim=-1).cpu())
        quat_err.append(quat_angle_deg(pred["root_quat"], inp["root_quat"]).cpu())
        if rendered < n_render:
            k = min(inp["crops01"].shape[0], n_render - rendered)
            _, iou = render_loss(pred["points"][:k], inp, gray01, k, scale_cm)
            ious.append(float(iou))
            rendered += k
    per_point = err_sum / max(n, 1)
    per_part = {name: float(per_point[part_id == pid].mean() * 10.0) for pid, name in enumerate(part_names)
                if (part_id == pid).any()}
    metrics = {
        "frames": n,
        "point_err_mm": float(per_point.mean() * 10.0),
        "point_err_mm_per_part": per_part,
        "angle_mae_deg": [float(v) for v in (ang_abs / max(n, 1))],
        "angle_mae_deg_mean": float((ang_abs / max(n, 1)).mean()),
        "root_pos_err_mm": float(torch.cat(root_pos_err).mean() * 10.0),
        "root_rot_err_deg": float(torch.cat(quat_err).mean()),
        "silhouette_iou": float(np.mean(ious)) if ious else None,
    }
    if kin is not None:
        metrics["geo_angle_mae_deg"] = [float(v) for v in (geo_abs / max(n, 1))]
        metrics["geo_angle_mae_deg_mean"] = float((geo_abs / max(n, 1)).mean())
        metrics["head_vs_geo_mae_deg_mean"] = float((geo_vs_head / max(n, 1)).mean())
    model.train(was_training)
    return metrics


def build_model(cfg: dict, mean_points: torch.Tensor) -> FFGS:
    from .inputs import n_channels
    return FFGS(cfg["n_points"], mean_points, grid=cfg["grid"], side_cm=cfg["side_cm"], feat=cfg["feat"],
                hidden=cfg["hidden"], in_channels=n_channels(cfg.get("input_mode", "gray")),
                features=cfg.get("features", "cnn"), prior_channels=3 if cfg.get("prior") else 0,
                prior_residual=bool(cfg.get("prior_residual", False)), window=int(cfg.get("window", 1)),
                point_decoder=int(cfg.get("point_decoder", 0)), gauss_head=bool(cfg.get("gauss_head", False)),
                gauss_scale_cm=float(cfg.get("scale_cm", 0.006)), stem=int(cfg.get("stem", 0)),
                angle_head=cfg.get("angle_head", "linear"), enc2d=cfg.get("enc2d", "base"),
                angle_grad=cfg.get("angle_grad", "all"), angle_aux=bool(cfg.get("angle_aux", False)))


def rodrigues(axis_angle: torch.Tensor) -> torch.Tensor:
    """(B, 3) axis * angle (rad) -> (B, 3, 3) rotation matrices."""
    theta = axis_angle.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    k = axis_angle / theta
    K = torch.zeros(axis_angle.shape[0], 3, 3, device=axis_angle.device, dtype=axis_angle.dtype)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K = K - K.transpose(1, 2)
    th = theta[..., None]
    return torch.eye(3, device=K.device, dtype=K.dtype)[None] + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)


def perturb_prior(pts: torch.Tensor, part_channel: torch.Tensor, rng, trans_cm: float, rot_deg) -> torch.Tensor:
    """Structured, prediction-like errors: every part rotated about its own centroid by a random axis and an
    angle ~ U(0, rot_deg[part]), then the whole prior shifted by a Gaussian translation with a random scale
    ~ U(0, trans_cm) per sample."""
    B = pts.shape[0]
    out = pts.clone()
    for c, max_deg in enumerate(rot_deg):
        if max_deg <= 0:
            continue
        m = part_channel == c
        axis = torch.from_numpy(rng.normal(size=(B, 3)).astype(np.float32)).to(pts.device)
        axis = axis / axis.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        ang = torch.from_numpy(np.deg2rad(rng.uniform(0, max_deg, size=(B, 1))).astype(np.float32)).to(pts.device)
        Rm = rodrigues(axis * ang)
        cen = out[:, m].mean(1, keepdim=True)
        out[:, m] = torch.einsum("bij,bnj->bni", Rm, out[:, m] - cen) + cen
    if trans_cm > 0:
        scale = torch.from_numpy(rng.uniform(0, trans_cm, size=(B, 1, 1)).astype(np.float32)).to(pts.device)
        out = out + scale * torch.randn(B, 1, 3, device=pts.device)
    return out


def prior_inputs(model: FFGS, inp: dict, part_channel: torch.Tensor, mode: str, rng=None,
                 noise_cm: float = 0.03, p_prev: float = 0.4, p_current: float = 0.2,
                 trans_cm: float = 0.0, rot_deg=(0.0, 0.0, 0.0)):
    """Prior for a batch -> (prior_vol, prior_points relative to the current centre, prior_mask), or
    (None, None, None). mode "train": per sample the previous-frame truth + noise (p_prev), the current
    truth + noise (p_current) or nothing; "oracle": previous-frame truth without noise; "none": no prior."""
    if mode == "none":
        return None, None, None
    B = inp["points"].shape[0]
    prev_rel = inp["prev_world"] - inp["centre"][:, None, :]
    if mode == "oracle":
        pts, mask = prev_rel, inp["has_prev"].bool()
    else:
        u = torch.from_numpy(rng.random(B)).to(inp["points"].device)
        use_prev = (u < p_prev) & inp["has_prev"].bool()
        use_cur = (u >= p_prev) & (u < p_prev + p_current)
        pts = torch.where(use_prev[:, None, None], prev_rel, inp["points"])
        sigma = torch.from_numpy(rng.uniform(0.0, noise_cm, size=B).astype(np.float32)).to(pts.device)
        if trans_cm > 0 or any(r > 0 for r in rot_deg):
            pts = perturb_prior(pts, part_channel, rng, trans_cm, rot_deg)
        pts = pts + sigma[:, None, None] * torch.randn_like(pts)
        mask = use_prev | use_cur
    vol = model.voxelize_points(pts, part_channel, 3) * mask.to(pts.dtype)[:, None, None, None, None]
    return vol, pts, mask


def prior_volume(model: FFGS, inp: dict, part_channel: torch.Tensor, mode: str, rng=None,
                 noise_cm: float = 0.03, p_prev: float = 0.4, p_current: float = 0.2) -> torch.Tensor | None:
    """Backward-compatible wrapper: only the prior occupancy volume."""
    return prior_inputs(model, inp, part_channel, mode, rng, noise_cm, p_prev, p_current)[0]


RESUME_KEYS = ("input_mode", "window", "window_stride", "stem", "point_decoder", "gauss_head", "features", "prior",
               "w_points", "w_angles", "w_root", "w_render", "w_coarse", "w_geo", "w_consist", "rot_aug_deg", "rot_aug_p",
               "parts_dropout", "lr", "wd", "epochs", "batch", "seed", "angle_head", "enc2d", "aug_streams",
               "angle_grad", "angle_aux", "degrade", "degrade_ramp", "degrade_mode")


def aug_stream_init(worker_id: int) -> None:
    """DataLoader worker_init_fn: every worker gets its own augmentation stream, new at every epoch (the workers
    are started again at every epoch; the seed comes from torch's generator, so runs stay reproducible). Without
    it every worker copies the generator of the parent process and all epochs repeat the same draws."""
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed)


def code_hash() -> str:
    """Short hash of the package source: which code trained a run (journal start line, checkpoints)."""
    import hashlib
    h = hashlib.sha1()
    for f in sorted(Path(__file__).resolve().parent.glob("*.py")):
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:10]


def init_weights(model, spec: str, device) -> str:
    """Load runs/<RUN>/<which>.pt into `model` (the training-set ladder: a model trained on a richer
    input initialises the next rung). Tensors with equal shapes are copied; a 4-d weight whose only
    difference is the input-channel count (the first conv) keeps the overlapping leading channels and
    the fresh initialisation for the rest; anything else stays as initialised."""
    run_name, _, which = spec.partition(":")
    path = ROOT / "runs" / run_name / f"{which or 'last'}.pt"
    ck = torch.load(path, map_location=device)
    src = ck["model"]
    if int(ck.get("cfg", {}).get("stem", 0)) != int(getattr(model, "stem", 0)):
        raise RuntimeError(f"--init {spec}: the source has stem {ck.get('cfg', {}).get('stem', 0)}, the model stem "
                           f"{getattr(model, 'stem', 0)}; the 2D encoder layers would be copied one position off")
    sd = model.state_dict()
    copied, sliced, skipped = [], [], []
    for k, v in src.items():
        if k not in sd:
            skipped.append(k)
        elif v.shape == sd[k].shape:
            sd[k] = v
            copied.append(k)
        elif v.ndim == 4 and sd[k].ndim == 4 and v.shape[0] == sd[k].shape[0] and v.shape[2:] == sd[k].shape[2:]:
            c = min(v.shape[1], sd[k].shape[1])
            w = sd[k].clone()
            w[:, :c] = v[:, :c]
            sd[k] = w
            sliced.append(f"{k} {tuple(v.shape)} -> {tuple(sd[k].shape)}")
        else:
            skipped.append(f"{k} {tuple(v.shape)} vs {tuple(sd[k].shape)}")
    missing = [k for k in sd if k not in src]
    model.load_state_dict(sd)
    return (f"init from {path.relative_to(ROOT)}: {len(copied)} tensors copied, sliced {sliced or 'none'}, "
            f"skipped {skipped or 'none'}, not in source {missing or 'none'}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v1")
    ap.add_argument("--data", type=Path, default=Path("~/fly_ffgs/data").expanduser())
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--grid", type=int, default=32)
    ap.add_argument("--side-cm", type=float, default=0.7)
    ap.add_argument("--feat", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--input-mode", default="gray",
                    help="gray | mask2 | mask2k<N> (opening kernel) | parts (needs a --parts dataset) | rgb | rgb2x | rgbhl | "
                         "rgbblur[<N>] (need `ffgs.data addrgb`); parts and the colour modes are synthetic only, "
                         "see ffgs.inputs")
    ap.add_argument("--geom-jitter", action="store_true", help="per-camera shift/scale/dropout of the input masks")
    ap.add_argument("--features", default="cnn", choices=["cnn", "hull"], help="see ffgs.model.FFGS")
    ap.add_argument("--leg-blobs", action="store_true", help="paste leg-like blobs next to the body in training masks")
    ap.add_argument("--w-points", type=float, default=10.0, help="weight of the point L1 (cm)")
    ap.add_argument("--w-angles", type=float, default=1.0, help="weight of the wing-angle L1 (deg/90)")
    ap.add_argument("--w-root", type=float, default=1.0)
    ap.add_argument("--w-render", type=float, default=0.0,
                    help="weight of the gsplat rendering L1; 0 disables. Default 0 since stage 7 (was 0.5): the fixed "
                         "grey splat loss costs 7%% on the grey input and is neutral on the colour input")
    ap.add_argument("--angle-head", default="linear", choices=["linear", "geo"],
                    help="linear = one linear layer on the global feature; geo = the angles measured on the network's "
                         "own points plus a learned correction (needs --point-decoder), see ffgs.model.FFGS")
    ap.add_argument("--angle-grad", default="all", choices=["all", "global", "none"],
                    help="angle head geo: the angle loss sends its gradient into the encoders through the local and the "
                         "global features (all), through the global feature only (global), or nowhere (none)")
    ap.add_argument("--angle-aux", action="store_true",
                    help="angle head geo: keep the linear head on the global feature as an auxiliary output with its "
                         "own loss (weight --w-angles)")
    ap.add_argument("--enc2d", default="base", choices=["base", "wide"],
                    help="2D encoder: base (0.033 M parameters, receptive field 21 px) or wide (0.46 M, 37 px)")
    ap.add_argument("--aug-streams", action="store_true",
                    help="own augmentation stream for every DataLoader worker and epoch (off = the behaviour of all "
                         "runs up to v16: the workers share one stream that repeats every epoch)")
    ap.add_argument("--stem", type=int, default=0,
                    help="extra stride-2 blocks in front of the 2D encoder; 1 for --input-mode rgb2x (feature maps get "
                         "the pixel pitch of the 1x models)")
    ap.add_argument("--prior", action="store_true", help="add the previous-estimate prior volume input (see prior_volume)")
    ap.add_argument("--prior-noise-cm", type=float, default=0.03)
    ap.add_argument("--prior-residual", action="store_true", help="point head predicts a correction to the prior (or mean shape)")
    ap.add_argument("--prior-p-prev", type=float, default=0.4, help="fraction of training samples given the previous truth + noise")
    ap.add_argument("--prior-p-current", type=float, default=0.2, help="fraction given the current truth + noise")
    ap.add_argument("--prior-lag-max", type=int, default=1, help="prior taken from 1..N frames back (training)")
    ap.add_argument("--window", type=int, default=1, help="odd number of frames in the input time window (1 = single frame)")
    ap.add_argument("--point-decoder", type=int, default=0, help="per-point refinement iterations (0 = global head only)")
    ap.add_argument("--w-coarse", type=float, default=0.2, help="weight of the coarse points relative to --w-points")
    ap.add_argument("--window-stride", type=int, default=1, help="frames between window members")
    ap.add_argument("--rot-aug-deg", type=float, default=0.0,
                    help="max angle of a random rotation of fly + cameras about the cube centre (training; 0 = off)")
    ap.add_argument("--rot-aug-p", type=float, default=0.5, help="fraction of training samples that get --rot-aug-deg")
    ap.add_argument("--gauss-head", action="store_true",
                    help="per-point Gaussian attributes (colour, anisotropic scale, rotation, opacity); the rendering loss "
                         "then compares the colour splat with the colour input image (input modes rgb only)")
    ap.add_argument("--parts-dropout", type=float, default=0.0,
                    help="input mode parts: probability that a view's one-hot part block is zeroed (training only)")
    ap.add_argument("--init", default="", help="RUN[:best|last]: initialise the weights from another run (fresh starts only); "
                                              "a first conv with a different channel count keeps the overlapping channels")
    ap.add_argument("--prior-trans-cm", type=float, default=0.0, help="max scale of a random global prior shift (training)")
    ap.add_argument("--prior-rot-deg", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                    help="max random rotation of the prior's body / wing_L / wing_R about their centroids (training)")
    ap.add_argument("--w-geo", type=float, default=0.0, help="L1 (deg/90) between angles measured from the predicted points and the truth")
    ap.add_argument("--w-consist", type=float, default=0.0, help="L1 (deg/90) between angles measured from the predicted points and the angle head")
    ap.add_argument("--render-frames", type=int, default=4, help="frames per batch that get the rendering loss")
    ap.add_argument("--render-every", type=int, default=1)
    ap.add_argument("--scale-cm", type=float, default=0.006, help="Gaussian sigma used for rendering")
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--degrade", type=float, default=0.0,
                    help="largest severity (0..1) of the real-like degradations of the grey crops (ffgs.degrade): wing "
                         "transparency and texture, darkness, blur, noise, recorder cut, body size; 0 = off")
    ap.add_argument("--degrade-ramp", type=int, default=0,
                    help="number of epochs over which the largest severity grows linearly from 0 to --degrade "
                         "(0 = the full range from the first epoch)")
    ap.add_argument("--degrade-mode", default="uniform", choices=["uniform", "fixed"],
                    help="uniform: every sample draws its severity from U(0, current largest), so the easier levels "
                         "stay in the mixture; fixed: every sample has the current largest severity")
    ap.add_argument("--allow-changed-args", action="store_true",
                    help="resume although arguments that change the training differ from the checkpoint's")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    if args.smoke:
        args.epochs, args.batch, args.max_steps, args.ckpt_every, args.log_every, args.workers = 1, 4, 10, 5, 1, 0
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    run_dir = ROOT / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    stage = f"train_{args.run}" if not args.smoke else "train_smoke"
    if (run_dir / "last.pt").exists() and not args.fresh and not args.max_steps:
        done_epochs = int(torch.load(run_dir / "last.pt", map_location="cpu")["epoch"])
        if done_epochs >= args.epochs:  # nothing to train: leave STATE.json and the run as they are
            print(f"{args.run}: last.pt has {done_epochs} of {args.epochs} epochs, nothing to do (--fresh retrains)")
            return
    code = code_hash()
    set_state(stage, status="running", run=str(run_dir), args=vars(args) | {"data": str(args.data)})
    try:
        max_frames = 64 if args.smoke else None
        train_ds = FrameDataset(args.data / "v1_train.h5", augment=True, seed=args.seed, max_frames=max_frames,
                                input_mode=args.input_mode, geom_jitter=args.geom_jitter, leg_blobs=args.leg_blobs,
                                prior_lag_max=args.prior_lag_max, window=args.window, window_stride=args.window_stride,
                                rot_aug_deg=args.rot_aug_deg, rot_aug_p=args.rot_aug_p, parts_dropout=args.parts_dropout,
                                degrade=args.degrade, degrade_mode=args.degrade_mode)
        val_ds = FrameDataset(args.data / "v1_val.h5", augment=False, max_frames=max_frames, input_mode=args.input_mode,
                              window=args.window, window_stride=args.window_stride)
        train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                                  drop_last=True, pin_memory=True,
                                  worker_init_fn=aug_stream_init if args.aug_streams and args.workers > 0 else None)
        val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0)
        P = train_ds.points.shape[1]
        mean_points = torch.from_numpy(train_ds.points.mean(0))
        cfg = {"n_points": P, "grid": args.grid, "side_cm": args.side_cm, "feat": args.feat, "hidden": args.hidden,
               "crop": train_ds.crop, "scale_cm": args.scale_cm, "input_mode": args.input_mode,
               "geom_jitter": args.geom_jitter, "features": args.features, "leg_blobs": args.leg_blobs,
               "prior": args.prior, "prior_noise_cm": args.prior_noise_cm, "w_geo": args.w_geo, "w_consist": args.w_consist,
               "prior_residual": args.prior_residual, "prior_p_prev": args.prior_p_prev, "prior_p_current": args.prior_p_current,
               "prior_lag_max": args.prior_lag_max, "prior_trans_cm": args.prior_trans_cm, "prior_rot_deg": args.prior_rot_deg,
               "window": args.window, "window_stride": args.window_stride, "point_decoder": args.point_decoder,
               "w_coarse": args.w_coarse, "rot_aug_deg": args.rot_aug_deg, "rot_aug_p": args.rot_aug_p,
               "parts_dropout": args.parts_dropout, "init": args.init, "gauss_head": args.gauss_head,
               "stem": args.stem, "w_render": args.w_render, "angle_head": args.angle_head, "enc2d": args.enc2d,
               "aug_streams": args.aug_streams, "angle_grad": args.angle_grad,
               "angle_aux": args.angle_aux, "degrade": args.degrade, "degrade_ramp": args.degrade_ramp,
               "degrade_mode": args.degrade_mode}
        if args.gauss_head and args.input_mode != "rgb":
            raise SystemExit("--gauss-head needs --input-mode rgb (the colour image is the rendering target)")
        model = build_model(cfg, mean_points).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        gray01 = torch.from_numpy(train_ds.material_gray.astype(np.float32) / 255.0).to(device)
        part_id, part_names = train_ds.part_id, train_ds.part_names
        from .kinematics import WingKinematics
        kin = WingKinematics(device)
        part_channel = torch.from_numpy(train_ds.part_channel).to(device)
        prior_rng = np.random.default_rng(args.seed + 7)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        steps_per_epoch = len(train_loader)
        total_steps = args.max_steps if args.max_steps > 0 else args.epochs * steps_per_epoch
        warmup = min(200, max(1, total_steps // 20))

        def lr_at(step: int) -> float:
            if step < warmup:
                return args.lr * (step + 1) / warmup
            p = (step - warmup) / max(1, total_steps - warmup)
            return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p))))

        step, start_epoch, best = 0, 0, float("inf")
        last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
        if last_path.exists() and not args.fresh:
            ck = torch.load(last_path, map_location=device)
            old = ck.get("args", {})
            changed = {k: (old[k], getattr(args, k)) for k in RESUME_KEYS
                       if k in old and hasattr(args, k) and old[k] != getattr(args, k)}
            if changed and not args.allow_changed_args:
                raise RuntimeError(f"resume of {args.run}: arguments differ from the checkpoint (checkpoint, now): {changed}. "
                                   "Pass the checkpoint's values, or --fresh, or --allow-changed-args")
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            step, start_epoch, best = ck["step"], ck["epoch"], ck.get("best", float("inf"))
            journal(stage, f"resumed {args.run} from step {step}, epoch {start_epoch}, best {best:.3f} mm, "
                           f"w_render {args.w_render}, code {code}"
                           + (f", CHANGED ARGUMENTS {changed}" if changed else ""))
        else:
            if args.init:
                journal(stage, f"{args.run}: {init_weights(model, args.init, device)}")
            journal(stage, f"start {args.run}: input {args.input_mode}, features {args.features}, geom_jitter {args.geom_jitter}, "
                           f"leg_blobs {args.leg_blobs}, "
                           f"{len(train_ds)} train / {len(val_ds)} val frames, {P} points, "
                           f"{n_params / 1e6:.1f}M params, {steps_per_epoch} steps/epoch, {args.epochs} epochs, "
                           f"w_points {args.w_points} w_angles {args.w_angles} w_root {args.w_root} w_render {args.w_render}"
                           + (f", rot_aug {args.rot_aug_deg} deg (p {args.rot_aug_p})" if args.rot_aug_deg > 0 else "")
                           + (f", parts_dropout {args.parts_dropout}" if args.parts_dropout > 0 else "")
                           + (", gauss head (colour rendering loss)" if args.gauss_head else "")
                           + (f", stem {args.stem}" if args.stem else "")
                           + (f", angle head {args.angle_head} (gradient: {args.angle_grad}"
                              f"{', auxiliary linear head' if args.angle_aux else ''})"
                              if args.angle_head != "linear" else "")
                           + (f", enc2d {args.enc2d}" if args.enc2d != "base" else "")
                           + (f", point decoder {args.point_decoder}" if args.point_decoder else "")
                           + (", own augmentation stream per worker and epoch" if args.aug_streams else "")
                           + (f", window {args.window} stride {args.window_stride}" if args.window > 1 else "")
                           + (f", degradations up to severity {args.degrade} ({args.degrade_mode}"
                              f"{f', ramp over {args.degrade_ramp} epochs' if args.degrade_ramp else ''})"
                              if args.degrade > 0 else "")
                           + (f", seed {args.seed}" if args.seed else "")
                           + (f", lr {args.lr}, {args.epochs} epochs" if args.init else "")
                           + f", code {code}")

        def save(path: Path, epoch: int) -> None:
            tmp = path.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "epoch": epoch,
                        "best": best, "cfg": cfg, "mean_points": mean_points, "args": vars(args) | {"data": str(args.data)},
                        "code": code,
                        "part_id": part_id, "part_names": part_names, "material_gray": train_ds.material_gray,
                        "K": train_ds.K, "R": train_ds.R, "t": train_ds.t}, tmp)
            tmp.replace(path)

        log_path = run_dir / "log.csv"
        val_path = run_dir / "val.csv"
        new_log = not log_path.exists() or args.fresh
        log_f = open(log_path, "a", newline="")
        log_w = csv.writer(log_f)
        if new_log:
            log_w.writerow(["step", "epoch", "loss", "l_points_cm", "l_angles", "l_root", "l_render", "iou", "lr", "sec",
                            "l_geo", "l_consist", "severity"])
        t0 = time.time()
        done = False
        severity = 0.0
        for epoch in range(start_epoch, args.epochs):
            if args.degrade > 0:  # the largest severity grows, the easier levels stay in the mixture
                severity = args.degrade * (min(1.0, (epoch + 1) / args.degrade_ramp) if args.degrade_ramp > 0 else 1.0)
                train_ds.set_severity(severity)
            model.train()
            for batch in train_loader:
                if args.max_steps and step >= args.max_steps:
                    done = True
                    break
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                inp = to_inputs(batch, device)
                pv, pp, pm = (prior_inputs(model, inp, part_channel, "train", prior_rng, args.prior_noise_cm,
                                           args.prior_p_prev, args.prior_p_current, args.prior_trans_cm,
                                           tuple(args.prior_rot_deg)) if args.prior else (None, None, None))
                pred = model(inp["crops01"], inp["Kc_model"], inp["R"], inp["t"], inp["centre"], prior_vol=pv,
                             prior_points=pp, prior_mask=pm)
                l_points = (pred["points"] - inp["points"]).abs().mean()
                if "points_coarse" in pred:
                    l_points = l_points + args.w_coarse * (pred["points_coarse"] - inp["points"]).abs().mean()
                l_angles = (pred["angles"] - inp["angles"]).abs().mean() / 90.0
                if "angles_aux" in pred:  # auxiliary linear head on the global feature
                    l_angles = l_angles + (pred["angles_aux"] - inp["angles"]).abs().mean() / 90.0
                l_root = (pred["root_pos"] - inp["root_pos"]).abs().mean() + \
                    (1.0 - (pred["root_quat"] * inp["root_quat"]).sum(-1).abs()).mean()
                if args.w_render > 0 and step % args.render_every == 0 and args.gauss_head:
                    l_render, iou = gauss_render_loss(pred, inp, args.render_frames)  # "iou" column = PSNR / 100
                    iou = iou / 100.0
                elif args.w_render > 0 and step % args.render_every == 0:
                    l_render, iou = render_loss(pred["points"], inp, gray01, args.render_frames, args.scale_cm)
                else:
                    l_render, iou = torch.zeros((), device=device), torch.zeros((), device=device)
                loss = args.w_points * l_points + args.w_angles * l_angles + args.w_root * l_root + args.w_render * l_render
                if args.w_geo > 0 or args.w_consist > 0:
                    # the angle losses must not move the thorax points (v10 learned to counter-rotate the
                    # thorax): geometric supervision measures the predicted wings against the TRUE thorax,
                    # the consistency term uses the predicted thorax with its gradient stopped
                    th = kin.masks["thorax"]
                    pts_sup = pred["points"].clone()
                    pts_sup[:, th] = inp["points"][:, th]
                    ang_sup, _ = kin.angles(pts_sup)
                    ang_geo, _ = kin.angles(pred["points"], detach_thorax=True)
                    l_geo = (ang_sup - inp["angles"]).abs().mean() / 90.0
                    l_consist = (ang_geo - pred["angles"]).abs().mean() / 90.0
                    loss = loss + args.w_geo * l_geo + args.w_consist * l_consist
                else:
                    l_geo = l_consist = torch.zeros((), device=device)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                step += 1
                if step % args.log_every == 0:
                    log_w.writerow([step, epoch, f"{loss.item():.5f}", f"{l_points.item():.5f}", f"{l_angles.item():.5f}",
                                    f"{l_root.item():.5f}", f"{l_render.item():.5f}", f"{iou.item():.4f}",
                                    f"{lr_at(step):.2e}", f"{time.time() - t0:.0f}",
                                    f"{float(l_geo):.5f}", f"{float(l_consist):.5f}", f"{severity:.3f}"])
                    log_f.flush()
                if step % args.ckpt_every == 0:
                    save(last_path, epoch)
            metrics = evaluate(model, val_loader, part_id, part_names, gray01, device, scale_cm=args.scale_cm, kin=kin,
                               prior_mode="none", part_channel=part_channel)
            if args.prior:
                m_or = evaluate(model, val_loader, part_id, part_names, gray01, device, n_render=0, scale_cm=args.scale_cm,
                                kin=kin, prior_mode="oracle", part_channel=part_channel)
                metrics["oracle_prior"] = {k: m_or[k] for k in ("point_err_mm", "angle_mae_deg_mean", "geo_angle_mae_deg_mean",
                                                                "root_pos_err_mm", "root_rot_err_deg")}
            metrics.update({"epoch": epoch + 1, "step": step, "sec": round(time.time() - t0)})
            with open(val_path, "a") as f:
                f.write(json.dumps(metrics) + "\n")
            if metrics["point_err_mm"] < best:
                best = metrics["point_err_mm"]
                save(best_path, epoch + 1)
            save(last_path, epoch + 1)
            journal(stage, f"{args.run} epoch {epoch + 1}/{args.epochs} step {step}: val point err {metrics['point_err_mm']:.3f} mm "
                           f"(best {best:.3f}), angles MAE {metrics['angle_mae_deg_mean']:.2f} deg (from points "
                           f"{metrics.get('geo_angle_mae_deg_mean', float('nan')):.2f}, head-vs-points {metrics.get('head_vs_geo_mae_deg_mean', float('nan')):.2f}), "
                           f"root {metrics['root_pos_err_mm']:.3f} mm / {metrics['root_rot_err_deg']:.2f} deg, IoU {metrics['silhouette_iou']:.3f}"
                           + (f", with oracle prior {metrics['oracle_prior']['point_err_mm']:.3f} mm / {metrics['oracle_prior']['angle_mae_deg_mean']:.2f} deg"
                              if args.prior else "") + f", {(time.time() - t0) / 60:.1f} min")
            if done:
                break
        log_f.close()
        final = {"best_point_err_mm": best, "last": metrics, "steps": step, "minutes": round((time.time() - t0) / 60, 1),
                 "params_M": round(n_params / 1e6, 2)}
        if args.degrade > 0:  # the same validation flights seen through the degradations (one fixed draw per frame)
            deg_ds = FrameDataset(args.data / "v1_val.h5", augment=False, max_frames=max_frames, input_mode=args.input_mode,
                                  window=args.window, window_stride=args.window_stride, degrade=args.degrade,
                                  degrade_seed=1234)
            deg_loader = DataLoader(deg_ds, batch_size=args.batch, shuffle=False, num_workers=0)
            m_deg = evaluate(model, deg_loader, part_id, part_names, gray01, device, n_render=0, scale_cm=args.scale_cm,
                             kin=kin, prior_mode="none", part_channel=part_channel)
            final["degraded_val"] = {"severity": args.degrade, "point_err_mm": m_deg["point_err_mm"],
                                     "geo_angle_mae_deg_mean": m_deg.get("geo_angle_mae_deg_mean")}
        (run_dir / "metrics.json").write_text(json.dumps(final, indent=2))
        set_state(stage, status="done", metrics=final)
        journal(stage, f"finished {args.run}: {json.dumps(final)}")
    except Exception as e:
        set_state(stage, status="failed", error=f"{type(e).__name__}: {e}")
        journal(stage, f"FAILED {args.run}: {type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
