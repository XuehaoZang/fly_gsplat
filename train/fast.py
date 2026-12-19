"""第 2 步的快速引擎（`train.run --engine fast`）：常驻进程里的精简 gsplat 循环，K 帧合批，算法 = ns-train splatfacto。

由 train.run 启动（每张 GPU 一个进程），不单独调用。CUDA_VISIBLE_DEVICES、OMP_NUM_THREADS 由启动方设好。
输入、输出、队列、进度文件都与 train.worker 相同：
    输入  <data_dir>/f####/{images, transforms.json, init_points.ply}，配置同 train.run（param_set、max_iters）
    输出  <out_root>/<name>/<param_set>/f####/splatfacto/<时间戳>/{splat.ply, dataparser_transforms.json, config.yml}
    进度  <progress_dir>/<tag>.jsonl，每帧一行（多了 batch、t_setup/t_train/t_export、gpu_mem_peak_mb）

与 ns-train 的关系（2026-12-18 A1b，sandbox/inproc/RESULT_A1b.md）：
- 超参数不手抄：task.train_cmd 的同一组命令行经 tyro 解析成 TrainerConfig，模型、优化器、调度器、密化参数都从它读；
- 每帧一次：nerfstudio dataparser（位姿归一化、种子点、dataparser_transforms.json）、读图、下采样、相机矩阵、
  与 SplatfactoModel.populate_modules 相同的初始化；
- 每步：gsplat.rasterization → 白底合成 → 0.8·L1 + 0.2·(1−SSIM) + 每 10 步的尺度正则 → DefaultStrategy 密化/剪枝/重置 → Adam
  （nerfstudio Optimizers，含 means 的指数衰减）；相机顺序用 nerfstudio 同一个 random.Random(train_cameras_sampling_seed)；
- 去掉的只有每步的 Python 开销与同步（psnr、writer、profiler、.item()）。
- 合批：K 帧的高斯沿一个远离所有相机光轴的方向错开放置、各配各的相机，合成一次 rasterization；每帧的损失、尺度正则、Adam、
  密化都按高斯独立计算，所以每帧算法不变，只是 kernel 发射次数被 K 摊薄（WSL2 上整机的发射吞吐是瓶颈，多进程不叠加）。
  750 步：ns-train 6 workers 6.8 s/帧 → K=8 1.5 s/帧，ffnet 角度差在 ns-train 自身重跑噪声内。
限制：只实现 sh_degree=0、白背景、种子点初始化、max_iters ≤ resolution_schedule（3000）；一批内各帧相机数和图像尺寸须相同。
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import random
import time
import traceback
from collections import OrderedDict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import tyro
import yaml
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy
from nerfstudio.configs.method_configs import AnnotatedBaseConfigUnion
from nerfstudio.data.datasets.base_dataset import InputDataset
from nerfstudio.engine.optimizers import Optimizers
from nerfstudio.models.splatfacto import get_viewmat, random_quat_tensor, resize_image
from nerfstudio.scripts.train import _set_random_seed
from nerfstudio.utils.rich_utils import CONSOLE
from pytorch_msssim import SSIM
from sklearn.neighbors import NearestNeighbors

from . import task
from .worker import claim_next

DEV = torch.device("cuda")


# ---------------------------------------------------------------- 配置（= ns-train 的命令行经 tyro 解析）
def base_config(cfg: dict, frame: int):
    return tyro.cli(AnnotatedBaseConfigUnion, args=task.train_cmd(cfg, frame)[1:])


def frame_config(base, cfg: dict, frame: int):
    config = copy.deepcopy(base)
    config.data = task.frame_dir(cfg, frame)
    config.pipeline.datamanager.data = config.data
    config.experiment_name = task.experiment_name(cfg, frame)
    config.timestamp = "{timestamp}"
    config.set_timestamp()
    return config


# ---------------------------------------------------------------- 每帧数据（nerfstudio dataparser，一次）
def load_frame(config):
    dp_cfg = copy.deepcopy(config.pipeline.datamanager.dataparser)
    dp_cfg.data = Path(config.pipeline.datamanager.data)
    outs = dp_cfg.setup().get_dataparser_outputs(split="train")
    ds = InputDataset(outs, scale_factor=config.pipeline.datamanager.camera_res_scale_factor)
    mc = config.pipeline.model
    assert config.max_num_iterations <= mc.resolution_schedule, "迭代数超过 resolution_schedule，分辨率会中途变化，fast 引擎未实现"
    d = 2 ** mc.num_downscales  # 整个训练都在 < resolution_schedule 步，下采样倍数固定
    imgs = [ds.get_image_float32(i) for i in range(len(ds))]  # [H,W,3]，灰度已扩成 3 通道
    gts = torch.stack([resize_image(im, d) if d > 1 else im for im in imgs]).to(DEV)  # [C,h,w,3]
    cams = copy.deepcopy(outs.cameras)
    cams.rescale_output_resolution(1 / d)
    viewmats = get_viewmat(cams.camera_to_worlds).to(DEV)  # [C,4,4]
    Ks = cams.get_intrinsics_matrices().to(DEV)  # [C,3,3]
    W, H = int(cams.width[0].item()), int(cams.height[0].item())
    assert gts.shape[1] == H and gts.shape[2] == W, (gts.shape, H, W)
    return outs, gts, viewmats, Ks, W, H


# ---------------------------------------------------------------- 初始化（= SplatfactoModel.populate_modules，sh_degree 0）
def init_params(outs, mc):
    assert mc.sh_degree == 0 and not mc.random_init, "fast 引擎只实现了 sh_degree=0、种子点初始化"
    assert mc.background_color == "white", "fast 引擎只实现了白色背景"
    means = outs.metadata["points3D_xyz"].clone()
    dist, _ = NearestNeighbors(n_neighbors=4, algorithm="auto", metric="euclidean").fit(means.numpy()).kneighbors(means.numpy())
    avg = torch.from_numpy(dist[:, 1:].astype(np.float32)).mean(dim=-1, keepdim=True)
    n = means.shape[0]
    return torch.nn.ParameterDict({
        "means": torch.nn.Parameter(means), "scales": torch.nn.Parameter(torch.log(avg.repeat(1, 3))),
        "quats": torch.nn.Parameter(random_quat_tensor(n)),
        "features_dc": torch.nn.Parameter(torch.logit(outs.metadata["points3D_rgb"].float() / 255, eps=1e-10)),
        "features_rest": torch.nn.Parameter(torch.zeros((n, 0, 3))),
        "opacities": torch.nn.Parameter(torch.logit(0.1 * torch.ones(n, 1)))}).to(DEV)


def make_strategy(mc, n_cams):
    return DefaultStrategy(
        prune_opa=mc.cull_alpha_thresh, grow_grad2d=mc.densify_grad_thresh, grow_scale3d=mc.densify_size_thresh,
        grow_scale2d=mc.split_screen_size, prune_scale3d=mc.cull_scale_thresh, prune_scale2d=mc.cull_screen_size,
        refine_scale2d_stop_iter=mc.stop_screen_size_at, refine_start_iter=mc.warmup_length, refine_stop_iter=mc.stop_split_at,
        reset_every=mc.reset_alpha_every * mc.refine_every, refine_every=mc.refine_every,
        pause_refine_after_reset=n_cams + mc.refine_every, absgrad=mc.use_absgrad, revised_opacity=False, verbose=False)


def offset_dir(cams_list):
    """与所有相机光轴夹角都尽量大的单位向量（OpenGL c2w，相机看 -Z）：沿它错开各帧，任何相机都看不到别的帧。"""
    axes = torch.cat([-c.camera_to_worlds[:, :3, 2] for c in cams_list])
    axes = axes / axes.norm(dim=-1, keepdim=True)
    cand = torch.randn(4096, 3, generator=torch.Generator().manual_seed(0))
    cand = cand / cand.norm(dim=-1, keepdim=True)
    return cand[(cand @ axes.T).abs().amax(dim=-1).argmin()]


# ---------------------------------------------------------------- 训练循环（K 帧合批；K=1 即单帧）
def train_batch(config, frames_data, params_list):
    """frames_data[j] = (gts[C,h,w,3], viewmats[C,4,4], Ks[C,3,3], W, H, cameras)。返回每帧的参数字典（已去偏移）。"""
    mc = config.pipeline.model
    K, C, W, H = len(frames_data), frames_data[0][0].shape[0], frames_data[0][3], frames_data[0][4]
    assert all(f[3] == W and f[4] == H and f[0].shape[0] == C for f in frames_data), "一批内相机数或图像尺寸不同"
    u = offset_dir([f[5] for f in frames_data]).to(DEV)
    centre = torch.cat([p["means"].detach() for p in params_list]).mean(0)
    cam_pos = torch.cat([f[5].camera_to_worlds[:, :3, 3] for f in frames_data]).to(DEV)
    D = 0.5 * float((cam_pos - centre).norm(dim=-1).median())  # 帧间距 = 相机距离的一半：出视锥，又不损 float32 精度
    offs = torch.arange(K, device=DEV, dtype=torch.float32)[:, None] * D * u  # [K,3]
    ns = torch.tensor([p["means"].shape[0] for p in params_list], device=DEV)
    params = torch.nn.ParameterDict({k: torch.nn.Parameter(torch.cat([p[k].detach() for p in params_list])) for k in params_list[0]})
    with torch.no_grad():
        params["means"].add_(torch.repeat_interleave(offs, ns, dim=0))
    params["fid"] = torch.nn.Parameter(torch.repeat_interleave(torch.arange(K, device=DEV, dtype=torch.float32), ns))
    vms = torch.stack([f[1] for f in frames_data]).clone()  # [K,C,4,4]：第 j 帧的 w2c 平移减去 R·o_j（场景与相机一起平移）
    vms[:, :, :3, 3] -= torch.einsum("kcij,kj->kci", vms[:, :, :3, :3], offs)
    Kss = torch.stack([f[2] for f in frames_data])
    gts = torch.stack([f[0] for f in frames_data])  # [K,C,h,w,3]

    opt = Optimizers(copy.deepcopy(config.optimizers), {k: [params[k]] for k in params if k != "fid"})
    opts = dict(opt.optimizers)
    opts["fid"] = torch.optim.SGD([params["fid"]], lr=0.0)  # 占位：让 strategy 的复制/分裂/删除同步 fid
    schedulers = list(opt.schedulers.values())
    strategy = make_strategy(mc, C)
    state = strategy.initialize_state(scene_scale=1.0)
    ssim = SSIM(data_range=1.0, size_average=False, channel=3)
    bg = torch.ones(3, device=DEV)
    lam = mc.ssim_lambda
    ratio_t = torch.tensor(mc.max_gauss_ratio, device=DEV)
    cam_rng = random.Random(config.pipeline.datamanager.train_cameras_sampling_seed)  # = FullImageDatamanager.sample_train_cameras
    order: list[int] = []
    checked = False
    for step in range(config.max_num_iterations):
        for o in opts.values():
            o.zero_grad(set_to_none=True)
        if not order:
            order = list(range(C))
            cam_rng.shuffle(order)
        ci = order.pop(0)
        render, alpha, info = rasterization(
            means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]).squeeze(-1), colors=torch.sigmoid(params["features_dc"]),
            viewmats=vms[:, ci], Ks=Kss[:, ci], width=W, height=H, packed=False, near_plane=0.01, far_plane=1e10,
            render_mode="RGB", sh_degree=None, sparse_grad=False, absgrad=strategy.absgrad, rasterize_mode=mc.rasterize_mode)
        if not checked:  # 串扰检查（一次）：第 j 帧的相机只能看见第 j 帧的高斯
            vis, fid_l = info["radii"] > 0, params["fid"].detach().long()
            cross = int(sum(vis[j][fid_l != j].sum() for j in range(K)))
            assert cross == 0, f"cross-talk: {cross} gaussians visible in other frames' cameras"
            checked = True
        strategy.step_pre_backward(params, opts, state, step, info)
        rgb = torch.clamp(render[..., :3] + (1 - alpha) * bg, 0.0, 1.0)  # [K,h,w,3]
        gt = gts[:, ci]
        l1 = torch.abs(gt - rgb).mean(dim=(1, 2, 3))  # 每帧各自的均值
        simloss = 1 - ssim(gt.permute(0, 3, 1, 2), rgb.permute(0, 3, 1, 2))
        loss = ((1 - lam) * l1 + lam * simloss).sum()
        if mc.use_scale_regularization and step % 10 == 0:
            se = torch.exp(params["scales"])
            pen = torch.maximum(se.amax(dim=-1) / se.amin(dim=-1), ratio_t) - mc.max_gauss_ratio
            fid_l = params["fid"].detach().long()
            cnt = torch.bincount(fid_l, minlength=K).clamp(min=1).float()
            loss = loss + 0.1 * (torch.zeros(K, device=DEV).index_add_(0, fid_l, pen) / cnt).sum()  # 每帧各自的均值
        loss.backward()
        for o in opts.values():  # = Optimizers.optimizer_scaler_step_some（scaler 关闭）
            if any(any(p.grad is not None for p in g["params"]) for g in o.param_groups):
                o.step()
        for s in schedulers:
            s.step()
        info["n_cameras"] = 1  # gsplat 用 n_cameras 放大 grad2d；每个高斯只在自己那一帧的一台相机里可见
        strategy.step_post_backward(params, opts, state, step, info, packed=False)
    torch.cuda.synchronize()
    fid_l = params["fid"].detach().long()
    out = []
    with torch.no_grad():
        for j in range(K):
            pj = {k: params[k].detach()[fid_l == j].clone() for k in params if k != "fid"}
            pj["means"] -= offs[j]
            out.append(pj)
    return out


# ---------------------------------------------------------------- 导出（字段、过滤与 ns-export gaussian-splat 相同）
def write_splat(path: Path, params) -> int:
    pos = params["means"].cpu().numpy().astype(np.float32)
    n = pos.shape[0]
    m: "OrderedDict[str, np.ndarray]" = OrderedDict()
    m["x"], m["y"], m["z"] = pos[:, 0], pos[:, 1], pos[:, 2]
    m["nx"] = m["ny"] = m["nz"] = np.zeros(n, dtype=np.float32)
    shs_0 = params["features_dc"].cpu().numpy()  # sh_degree 0：f_dc = features_dc（logit 颜色）
    for i in range(shs_0.shape[1]):
        m[f"f_dc_{i}"] = shs_0[:, i]
    m["opacity"] = params["opacities"].cpu().numpy()[:, 0]
    sc = params["scales"].cpu().numpy()
    for i in range(3):
        m[f"scale_{i}"] = sc[:, i]
    q = params["quats"].cpu().numpy()
    for i in range(4):
        m[f"rot_{i}"] = q[:, i]
    select = np.ones(n, dtype=bool)
    for t in m.values():
        select &= np.isfinite(t)
    select &= ~(m["opacity"] < -5.5373)
    count = int(select.sum())
    rec = np.empty(count, dtype=[(k, "<f4") for k in m])
    for k, t in m.items():
        rec[k] = t[select].astype(np.float32)
    header = (b"ply\nformat binary_little_endian 1.0\n" + f"comment Generated by Nerstudio {version('nerfstudio')}\n".encode()
              + b"comment Vertical Axis: z\n" + f"element vertex {count}\n".encode()
              + b"".join(f"property float {k}\n".encode() for k in m) + b"end_header\n")
    with open(path, "wb") as f:
        f.write(header)
        f.write(rec.tobytes())
    return count


# ---------------------------------------------------------------- 一批
def run_batch(base, cfg: dict, frames: list[int]) -> list[dict]:
    """训练 + 导出 K 帧；失败时抛异常。返回每帧的诊断记录（字段同 task.run，多了 batch 与分段耗时）。"""
    t0 = time.perf_counter()
    configs, data, plist = [], [], []
    for fr in frames:
        config = frame_config(base, cfg, fr)
        _set_random_seed(config.machine.seed)  # 与 ns-train 相同：每帧同一种子（随机四元数）
        outs, gts, viewmats, Ks, W, H = load_frame(config)
        plist.append(init_params(outs, config.pipeline.model))
        d = config.get_base_dir()
        d.mkdir(parents=True, exist_ok=True)
        outs.save_dataparser_transform(d / "dataparser_transforms.json")
        (d / "config.yml").write_text(yaml.dump(config), "utf8")
        configs.append(config)
        data.append((gts, viewmats, Ks, W, H, outs.cameras))
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    out = train_batch(configs[0], data, plist)
    t2 = time.perf_counter()
    recs = []
    for config, pj in zip(configs, out):
        d = config.get_base_dir()
        n_exported = write_splat(d / "splat.ply", pj)
        n_gaussians, ratio_median = task.scale_ratio_median(d / "splat.ply")
        assert n_gaussians == n_exported
        recs.append({"n_gaussians": n_gaussians, "scale_ratio_median": ratio_median, "splat_dir": str(d)})
    t3 = time.perf_counter()
    K = len(frames)
    for r in recs:
        r.update({"batch": K, "t_setup": (t1 - t0) / K, "t_train": (t2 - t1) / K, "t_export": (t3 - t2) / K,
                  "gpu_mem_peak_mb": torch.cuda.max_memory_allocated() / 2**20})
    del out, plist, data
    gc.collect()
    torch.cuda.empty_cache()
    return recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--queue-dir", type=Path, required=True)
    ap.add_argument("--progress-dir", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--batch", type=int, default=8, help="一次合批训练的帧数 K")
    args = ap.parse_args()
    if os.environ.get("OMP_NUM_THREADS"):
        torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    CONSOLE.quiet = True

    cfg = json.loads(args.config.read_text())
    pending, claimed = args.queue_dir / "pending", args.queue_dir / "claimed"
    progress = args.progress_dir / f"{args.tag}.jsonl"
    base = None

    def write(chunk, recs, wall):
        with open(progress, "a") as f:
            for (tid, fr), r in zip(chunk, recs):
                f.write(json.dumps({"task_id": tid, "frame": fr, "worker": args.tag, "engine": "fast", "wall_s": wall, **r}) + "\n")
        r = recs[0]
        extra = f" n={[x['n_gaussians'] for x in recs]}" if r["status"] == "ok" else " " + r.get("error", "")
        print(f"[{args.tag}] {[fr for _, fr in chunk]} -> {r['status']} ({wall:.2f} s/frame, batch {len(chunk)}){extra}", flush=True)

    while True:
        chunk = []
        while len(chunk) < args.batch and (p := claim_next(pending, claimed)) is not None:
            chunk.append((p.stem, json.loads(p.read_text())["frame"]))
        if not chunk:
            break
        done = [(tid, fr) for tid, fr in chunk if task.is_done(cfg, fr)]
        if done:
            write(done, [{"status": "skipped"}] * len(done), 0.0)
            chunk = [c for c in chunk if c not in done]
            if not chunk:
                continue
        t0 = time.perf_counter()
        try:
            if base is None:
                base = base_config(cfg, chunk[0][1])
            recs = [{"status": "ok", **r} for r in run_batch(base, cfg, [fr for _, fr in chunk])]
            write(chunk, recs, (time.perf_counter() - t0) / len(chunk))
        except Exception as e:  # noqa: BLE001  整批失败 → 逐帧重试，仍失败的帧记 failed
            print(f"[{args.tag}] batch {[fr for _, fr in chunk]} failed ({type(e).__name__}: {e}); retrying one by one", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            for tid, fr in chunk:
                t0 = time.perf_counter()
                try:
                    if base is None:
                        base = base_config(cfg, fr)
                    recs = [{"status": "ok", **run_batch(base, cfg, [fr])[0]}]
                except Exception as e1:  # noqa: BLE001
                    recs = [{"status": "failed", "error": f"{type(e1).__name__}: {e1}", "traceback": traceback.format_exc()}]
                    gc.collect()
                    torch.cuda.empty_cache()
                write([(tid, fr)], recs, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
