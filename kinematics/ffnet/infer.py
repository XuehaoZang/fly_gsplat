"""ffnet 推理：一段的第 2 步高斯 -> angles.csv 表 + 逐高斯类别（由 kinematics.run --method ffnet 调用）。

输入：<run>/<param_set>/f####/splatfacto/<时间戳>/{splat.ply, dataparser_transforms.json}（帧号 = 目录名），权重文件。
输出：(df, gauss)。df = adapter.Adapter.segment 的角度表；gauss = dict(fids, off, probs)：第 i 帧的高斯 = off[i]:off[i+1]，
      行序 = splat.ply；probs (N,4) float16 = body / wing_L / wing_R / floater 的概率。
需要 CUDA；每段 480 帧约 30 秒（RTX A5000）。
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .adapter import Adapter
from .data import apply_frame, canon_frame
from .net import collate, load_model, to_device
from .splat import frame_dir, frame_input, load_splat

BATCH = 16


def run_segment(param_dir: Path, weights: Path, fps: float, to_lab: np.ndarray):
    if not torch.cuda.is_available():
        raise SystemExit("ffnet needs CUDA (no GPU visible)")
    dev = torch.device("cuda")
    model = load_model(weights, dev)
    fids = sorted(int(p.name[1:]) for p in Path(param_dir).glob("f[0-9]*") if frame_dir(param_dir, int(p.name[1:])))
    if not fids:
        raise SystemExit(f"no splat.ply under {param_dir}")
    pred, probs, off, conf = {}, [], [0], {}
    t0 = time.time()
    for i in range(0, len(fids), BATCH):
        items, centres, Rs = [], [], []
        for f in fids[i:i + BATCH]:
            it, c = frame_input(*load_splat(frame_dir(param_dir, f)), to_lab)
            if getattr(model, "canon", False):  # A 路线：规范系里预测，输出转回（12-23）
                R = canon_frame(it["pos"], it["op"]); pos, cov = apply_frame(R, it["pos"].astype(np.float64), it["cov"].astype(np.float64))
                it = dict(it, pos=pos.astype(np.float32), cov=cov.astype(np.float32)); Rs.append(R)
            items.append(it); centres.append(c)
        with torch.no_grad():
            o = model(to_device(collate(items), dev))
        P = o["points"].cpu().numpy().astype(np.float64)
        if Rs:
            P = np.stack([P[k] @ Rs[k] for k in range(len(Rs))])
        pr = torch.softmax(o["logits"], -1).cpu().numpy()
        le = o["log_err"].cpu().numpy() if "log_err" in o else np.full(len(items), np.nan)  # 置信头：预测 log10(平均点误差 mm)
        for k, f in enumerate(fids[i:i + BATCH]):
            pred[f] = centres[k] + P[k] / 100  # 实验室系，米
            conf[f] = float(le[k])
            n = len(items[k]["op"])
            probs.append(pr[k, :n].astype(np.float16)); off.append(off[-1] + n)
    print(f"[ffnet] {len(fids)} frames, network {time.time() - t0:.0f}s")
    df = Adapter().segment(pred, fps, to_lab)
    df["ffnet_log_err"] = df["frame_id"].map(conf)  # 每帧置信（越小越可信；v2 权重没有置信头，值无意义）
    return df, dict(fids=np.array(fids), off=np.array(off), probs=np.concatenate(probs), log_err=np.array([conf[f] for f in fids]))
