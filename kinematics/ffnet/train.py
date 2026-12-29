"""训练 GaussNet（配方 = v2 权重 data/models/ffnet_v2.pt，原型名 v21b）。

    python -m kinematics.ffnet.train --run v2 [--seed 0] [--smoke] [--max-steps N]
输入：data.py 的缓存（outputs/ffnet/cache）：合成训练段 data.TRAIN（17 段，逐帧）+ 姿态试验 POSE_TRIALS（只取 GT pitch ≥ 0 的帧）；
      验证段 data.VAL（4 段，每 8 帧取 1 帧）。
输出：outputs/ffnet/runs/<run>/{args.json, log.csv, val.csv, best.pt, last.pt, weights.pt}；weights.pt = best.pt 去掉优化器
      （kinematics.run --ffnet-weights 用这个）。已有 last.pt 时续训（--fresh 从头）。
损失：10 × L1(最终点, cm) + 2 × L1(粗点) + L1(辅助翅角, 圆周差, deg/90；各向异性缩放的样本不计) + 0.5 × CE(4 类)。
优化：AdamW lr 5e-4 wd 1e-4，batch 16，线性预热 min(200, 总步数/20) 后余弦降到 5%，梯度范数裁剪 5，18 个 epoch（21906 步，
      RTX A5000 约 2.6 小时）。best.pt = 验证点误差最小的 epoch（v2 是最后一个 epoch）。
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
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import OUT, TRAIN, VAL, Frames, mean_points
from .net import GaussNet, collate, to_device

RUNS = Path(__file__).resolve().parents[2] / "outputs/ffnet/runs"
PART_GROUPS = {"body": (1, 2, 4), "wing_L": (5,), "wing_R": (6,), "other": (3, 7, 8, 9, 10)}
POSE_TRIALS = "*[vc][23]s1__pose"  # 4 相机 _v2s1（228 个试验）+ 3 相机 _c3s1（114 个）
NET = dict(grid=48, side_cm=0.7, sub=2, n_dec=3, knn=8)
AUG = dict(augment=True, rot_deg=60.0, rot_p=0.5, yaw_deg=180.0, drop_max=0.35, op_lo=0.55)
EPOCHS, BATCH, LR, WD, W_CLS, VAL_STEP = 18, 16, 5e-4, 1e-4, 0.5, 8
W_CONF = 0.1  # 置信头（12-23）


def wrap180(x):
    return (x + 180.0) % 360.0 - 180.0


def losses(out, b):
    lp = (out["points"] - b["pts"]).abs().mean()
    lc = (out["points_coarse"] - b["pts"]).abs().mean()
    m = b["aux_ok"].float()
    la = (wrap180(out["angles"] - b["ang"]).abs().mean(1) * m).sum() / m.sum().clamp(min=1) / 90.0
    lg = out["logits"]
    lcls = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), b["lab"].reshape(-1), ignore_index=-100)
    with torch.no_grad():
        target = torch.log10((out["points"] - b["pts"]).norm(dim=-1).mean(1) * 10 + 1e-3)  # log10 mm，逐帧
    lconf = F.smooth_l1_loss(out["log_err"], target)
    tot = 10 * lp + 0.2 * 10 * lc + la + W_CLS * lcls + W_CONF * lconf
    return tot, dict(l_pts=lp.item(), l_coarse=lc.item(), l_ang=la.item(), l_cls=lcls.item(), l_conf=lconf.item())


@torch.no_grad()
def evaluate(model, loader, dev, part_id):
    was = model.training
    model.eval()
    err, n = 0.0, 0
    per = {k: 0.0 for k in PART_GROUPS}
    conf = torch.zeros(4, 4, dtype=torch.long)
    aerr = 0.0
    le_pred, le_true = [], []
    for b in loader:
        b = to_device(b, dev)
        out = model(b)
        e = (out["points"] - b["pts"]).norm(dim=-1) * 10  # mm
        err += e.mean(1).sum().item(); n += b["B"]
        le_pred.append(out["log_err"].cpu()); le_true.append(torch.log10(e.mean(1) + 1e-3).cpu())
        for k, ids in PART_GROUPS.items():
            msk = torch.isin(part_id, torch.tensor(ids, device=dev))
            per[k] += e[:, msk].mean(1).sum().item()
        pr = out["logits"].argmax(-1)
        v = b["lab"] >= 0
        conf += torch.bincount((b["lab"][v] * 4 + pr[v]).cpu(), minlength=16).reshape(4, 4)
        aerr += wrap180(out["angles"] - b["ang"]).abs().mean(1).sum().item()
    model.train(was)
    rec = (conf.diag().float() / conf.sum(1).clamp(min=1)).tolist()
    prec = (conf.diag().float() / conf.sum(0).clamp(min=1)).tolist()
    lp_, lt_ = torch.cat(le_pred), torch.cat(le_true)
    conf_r = float(torch.corrcoef(torch.stack([lp_, lt_]))[0, 1]) if len(lp_) > 2 else float("nan")
    k = max(1, len(lt_) // 10)  # 预测误差最大的 10 % 帧里，真实误差也在最大 10 % 的比例
    conf_top = float(np.isin(torch.topk(lp_, k).indices.numpy(), torch.topk(lt_, k).indices.numpy()).mean())
    return dict(pt_mm=err / n, **{f"pt_{k}_mm": v / n for k, v in per.items()}, ang_head_deg=aerr / n, conf_r=conf_r, conf_top10=conf_top,
                **{f"rec_{c}": r for c, r in zip(("body", "wL", "wR", "flt"), rec)},
                **{f"prec_{c}": p for c, p in zip(("body", "wL", "wR", "flt"), prec)})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=0, help="只训这么多步（核对用）；0 = 完整 18 个 epoch")
    ap.add_argument("--smoke", action="store_true", help="64 帧训 10 步、32 帧验证，只检查能跑通")
    ap.add_argument("--fresh", action="store_true")
    # 第二代选项（2026-12-23）。默认值复现 v2/v21b 配方。
    ap.add_argument("--pose-glob", default=POSE_TRIALS, help="缓存目录里姿态试验的通配，逗号分隔可给多个，如 '*_g2c3__pose,*_g2c3b__pose'")
    ap.add_argument("--min-pitch", default="0", help="姿态试验只取 GT pitch >= 该值的帧；'none' = 不过滤（第二代）")
    ap.add_argument("--rot-deg", type=float, default=AUG["rot_deg"], help="随机轴旋转增广的最大角度（第二代 B 路线：180）")
    ap.add_argument("--rot-p", type=float, default=AUG["rot_p"], help="旋转增广概率（第二代 B 路线：1.0）")
    ap.add_argument("--no-synth", action="store_true", help="不用 data.TRAIN 的 17 段合成序列（3 相机模型：只有姿态试验）")
    ap.add_argument("--val-pose-every", type=int, default=0, help=">0：每第 k 个姿态试验留作验证（不进训练），3 相机没有合成验证段时用")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--canon", action="store_true", help="A 路线（12-23）：输入先转到 data.canon_frame 的规范系（PCA + 偏度定号），输出转回；权重里记 canon")
    a = ap.parse_args(argv)
    min_pitch = None if str(a.min_pitch).lower() == "none" else float(a.min_pitch)
    aug = dict(AUG, rot_deg=a.rot_deg, rot_p=a.rot_p, canon=a.canon)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    run = RUNS / a.run
    run.mkdir(parents=True, exist_ok=True)
    extra = sorted({p.name for g in a.pose_glob.split(",") for p in OUT.glob(g) if (p / "ok.npy").exists()})  # 逗号分隔多个通配（多个 seed 集）
    val_extra = extra[::a.val_pose_every] if a.val_pose_every > 0 else []
    extra = [e for e in extra if e not in set(val_extra)]
    tr_extra = Frames(extra, seed=a.seed, min_pitch=min_pitch, **aug)
    if a.no_synth:
        tr = tr_extra
        n0 = 0
    else:
        tr = Frames(TRAIN, seed=a.seed, **aug)
        n0 = len(tr.items)
        tr.segs += tr_extra.segs
        tr.items += [(i + len(tr.segs) - len(tr_extra.segs), f) for i, f in tr_extra.items]
    print(f"[train] pose trials {a.pose_glob}: {len(extra)} train trials ({len(tr.items) - n0} frames, min_pitch {min_pitch}), "
          f"{len(val_extra)} val trials; synth train segs {0 if a.no_synth else len(TRAIN)}; aug rot {aug['rot_deg']} deg p {aug['rot_p']}", flush=True)
    va = Frames(val_extra, step=1, canon=a.canon) if a.no_synth else Frames(VAL, step=VAL_STEP, canon=a.canon)
    if val_extra and not a.no_synth:  # 两种验证都有：合成段 + 留出的姿态试验
        ve = Frames(val_extra, step=1, canon=a.canon); va.segs += ve.segs; va.items += [(i + len(va.segs) - len(ve.segs), f) for i, f in ve.items]
    if a.smoke:
        tr.items = tr.items[::max(1, len(tr.items) // 64)][:64]; va.items = va.items[:32]
    mp = torch.from_numpy(mean_points(tr))
    part_id = torch.from_numpy(np.load(Path(__file__).with_name("template.npz"))["part_id"].astype(np.int64)).to(dev)
    model = GaussNet(mp, **NET).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    tl = DataLoader(tr, batch_size=BATCH, shuffle=True, num_workers=a.workers, collate_fn=collate, drop_last=True,
                    pin_memory=True, generator=torch.Generator().manual_seed(a.seed))
    vl = DataLoader(va, batch_size=BATCH, shuffle=False, num_workers=min(2, a.workers), collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    spe = len(tl)
    total = a.max_steps if a.max_steps else (10 if a.smoke else a.epochs * spe)
    warm = min(200, max(1, total // 20))
    lr_at = lambda s: LR * (s + 1) / warm if s < warm else LR * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))  # noqa: E731
    step, ep0, best = 0, 0, float("inf")
    if (run / "last.pt").exists() and not a.fresh and not a.smoke:
        ck = torch.load(run / "last.pt", map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step, ep0, best = ck["step"], ck["epoch"] + 1, ck["best"]
        print(f"[train] resumed at epoch {ep0} step {step}")
    args = dict(vars(a), **NET)  # load_model 读 grid/side_cm/sub/n_dec/knn
    (run / "args.json").write_text(json.dumps(dict(args, n_params=nparam, n_train=len(tr), n_val=len(va), steps_per_epoch=spe, total=total), indent=1))
    print(f"[train] {a.run}: {nparam / 1e6:.1f} M params, {len(tr)} train / {len(va)} val frames, {spe} steps/epoch, total {total}", flush=True)
    logf = open(run / "log.csv", "a", newline=""); lw = csv.writer(logf)
    valf = run / "val.csv"
    t0 = time.time()
    ep = ep0
    while step < total:
        tr.epoch = ep
        model.train()
        for b in tl:
            if step >= total:
                break
            for gp in opt.param_groups:
                gp["lr"] = lr_at(step)
            b = to_device(b, dev)
            out = model(b)
            loss, parts = losses(out, b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            step += 1
            if step % 25 == 0 or a.smoke:
                el = time.time() - t0
                lw.writerow([step, ep, f"{loss.item():.5f}", *[f"{v:.5f}" for v in parts.values()], f"{lr_at(step):.2e}", f"{el:.0f}",
                             out["vstats"]["R"], f"{out['vstats']['trunc']:.4f}", f"{torch.cuda.max_memory_allocated() / 2**30:.2f}"])
                logf.flush()
                print(f"step {step} ep {ep} loss {loss.item():.4f} " + " ".join(f"{k} {v:.4f}" for k, v in parts.items())
                      + f" | {el / max(step - ep0 * spe, 1):.3f}s/step mem {torch.cuda.max_memory_allocated() / 2**30:.2f}G", flush=True)
        m = evaluate(model, vl, dev, part_id)
        m.update(epoch=ep, step=step, sec=round(time.time() - t0))
        new = not valf.exists()
        with open(valf, "a") as f:
            w = csv.DictWriter(f, fieldnames=list(m)); new and w.writeheader(); w.writerow(m)
        print("[val] " + " ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in m.items()), flush=True)
        ck = dict(model=model.state_dict(), opt=opt.state_dict(), step=step, epoch=ep, best=min(best, m["pt_mm"]), args=args,
                  mean_points=mp)
        if m["pt_mm"] < best:
            best = m["pt_mm"]; torch.save(ck, run / "best.pt")
            torch.save(dict(model=ck["model"], mean_points=mp, args=args), run / "weights.pt")
        torch.save(ck, run / "last.pt")
        ep += 1
    print(f"[train] done {step} steps in {time.time() - t0:.0f}s, best val pt {best:.4f} mm", flush=True)


if __name__ == "__main__":
    main()
