"""ffnet 训练数据：一次性缓存（build）+ 帧数据集与增强（Frames）。

缓存输入：合成段 outputs/synth16k_ds1/Expr113_<Mov>_ds1/<param_set>/f####/splatfacto/<时间戳>/splat.ply + data/synth16k/<段名>/gt.h5；
          姿态试验 outputs/pose_ds1/<试验名>/... + data/pose/<试验名>/gt.h5（posegen.py 生成、渲染器出图、第 1–2 步重建）。
          GT 角度和表面距离用 eval-synth 分支的 eval.synth（gt.compute_gt、layers._surface_dist、gt_part_labels），路径 FFNET_EVAL。
缓存输出：outputs/ffnet/cache/<段名>/ 下的 .npy（训练时 mmap 读）：
  g_pos (N,3) f32  高斯中心 − 帧中心，实验室系（+z 朝上），cm；g_cov (N,6) f32 协方差 xx,yy,zz,xy,xz,yz，(100 µm)²；g_op (N,) 不透明度
  g_lab (N,) u1    0 body / 1 wing_L / 2 wing_R / 3 floater（体外且离 GT 表面 > 150 µm；体内的高斯按最近部位标注）
  g_dist (N,) f32  到 GT 表面的距离（µm）；g_in (N,) bool 在体内；off (n+1,) 第 f 帧 = off[f]:off[f+1]
  pts (n,5100,3)   GT 表面点 − 帧中心，cm；centre (n,3) 帧中心（米）；ang (n,9) GT 角度；ok (n,) 该帧有 splat.ply

    python -m kinematics.ffnet.data --segs Mov044,Mov010,...,Expr119Mov004_v2s1__pose [--workers 4]

增强（只训练时；高斯和标签一起变换，精确，不需重渲染）：T = Rz(U(−180°,180°)) · R · diag(s_iso · s_aniso)；
  R：概率 0.5 绕随机轴转 U(0, 60°)；各向同性缩放概率 0.5 U(0.88, 1.12)；各向异性缩放概率 0.5（这些样本的辅助翅角损失不计）；
  丢弃：概率 0.5 随机丢 U(0, 0.35) 比例的高斯；不透明度：概率 0.5 整帧乘 U(0.55, 1)（真实 ds1 不透明度比合成低）。
姿态试验只取 GT pitch ≥ 0 的帧（去掉头朝下）——v2 的做法；第二代（train.py --min-pitch none）不过滤，全球面姿态都训。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

from ..io import DATA_TO_LAB
from .splat import CENTRE_MIN_OP, cov6, frame_dir, load_splat

ROOT = Path(__file__).resolve().parents[2]
EVAL = Path(os.environ.get("FFNET_EVAL", str(ROOT.parent / "fly_gsplat-eval-synth")))  # eval-synth 分支的工作树
RECON = ROOT / "outputs/synth16k_ds1"
GT = ROOT / "data/synth16k"
POSE_RECON = Path(os.environ.get("FFNET_POSE_RECON", str(ROOT / "outputs/pose_ds1")))  # posegen.py 的姿态试验：<name> = Expr119Mov004_v2s1__pose 等
POSE_GT = Path(os.environ.get("FFNET_POSE_GT", str(ROOT / "data/pose")))  # 第二代（2026-12-23 起）：FFNET_POSE_RECON=outputs/pose_g2 FFNET_POSE_GT=data/pose_g2 FFNET_CACHE=outputs/ffnet_g2/cache
OUT = Path(os.environ.get("FFNET_CACHE", str(ROOT / "outputs/ffnet/cache")))
PARAM = "ratio3_sh0_dense_ds1"
FLOATER_UM = 150.0  # = eval/synth/layers.py L2_MAX_UM
ANGLES = ["yaw", "pitch", "roll", "phi_L", "theta_L", "eta_L", "phi_R", "theta_R", "eta_R"]


def is_pose(name: str) -> bool:
    return name.endswith("__pose")


def gt_h5(name: str) -> Path:
    return (POSE_GT if is_pose(name) else GT) / name / "gt.h5"


def recon_dir(name: str) -> Path:
    return POSE_RECON / name if is_pose(name) else RECON / f"{name.split('__')[0]}_ds1"


def full_name(mov: str) -> str:
    """MovNNN（Expr113 合成段）-> 完整段名；姿态试验（...__pose）原样返回。"""
    if is_pose(mov):
        return mov
    m = sorted(GT.glob(f"Expr113_{mov}__tpl_*"))
    if len(m) != 1:
        raise SystemExit(f"{mov}: {m}")
    return m[0].name




def build(mov: str) -> str:
    sys.path.insert(0, str(EVAL))
    from eval.synth.gt import compute_gt
    from eval.synth.layers import _surface_dist, gt_part_labels
    t0 = time.time()
    name = full_name(mov)
    out = OUT / name
    if (out / "ok.npy").exists():
        return f"{name}: cached"
    out.mkdir(parents=True, exist_ok=True)
    h5 = gt_h5(name)
    pose = is_pose(name)
    if pose:  # 帧间不连续：compute_gt 的前缘投票不适用，逐帧用适配器从 GT 点算角度（与 compute_gt 的 GT 定义相同）
        from .adapter import Adapter
        ad = Adapter()
        gt = None
    else:
        gt = compute_gt(str(h5))
    glab = gt_part_labels(str(h5))
    code = np.where(glab == "wing_L", 1, np.where(glab == "wing_R", 2, 0)).astype(np.uint8)
    pdir = recon_dir(name) / PARAM
    pos, cov, op, lab, dist, off, inside = [], [], [], [], [], [0], []
    with h5py.File(h5, "r") as f:
        A = DATA_TO_LAB[f.attrs["up"]]
        n = int(f.attrs["n_frames"])
        X = f["surface/xyz_cm"][()].astype(np.float64) * 0.01
        NRM = f["surface/normal"][()].astype(np.float64)
    pts = np.zeros((n, X.shape[1], 3), np.float32)
    centre = np.zeros((n, 3))
    ok = np.zeros(n, bool)
    for fid in range(n):
        d = frame_dir(pdir, fid)
        S = X[fid]
        if d is None:
            centre[fid] = np.median(S @ A.T, 0)
            pts[fid] = ((S @ A.T - centre[fid]) * 100).astype(np.float32)
            off.append(off[-1])
            continue
        xyz, C, o = load_splat(d)
        nrm = NRM[fid] / np.linalg.norm(NRM[fid], axis=1, keepdims=True)
        tree = cKDTree(S)
        h = 0.5 * float(np.median(tree.query(S, k=2)[0][:, 1]))
        dd, j = _surface_dist(xyz, S, nrm, tree, h)
        dum = dd / 1e-6
        inn = np.einsum("ij,ij->i", xyz - S[j], nrm[j]) < 0  # 体内（相对最近表面点的外法向）
        lb = np.where((dum > FLOATER_UM) & ~inn, 3, code[j]).astype(np.uint8)  # 漂浮 = 体外且 > 150 µm
        xl = xyz @ A.T
        Cl = A[None] @ C @ A.T[None]
        c = np.median(xl[o > CENTRE_MIN_OP], 0)
        centre[fid] = c
        pos.append(((xl - c) * 100).astype(np.float32))
        cov.append((cov6(Cl) * 1e8).astype(np.float32))  # m² -> (100 µm)² = 1e-8 m²
        op.append(o.astype(np.float32)); lab.append(lb); dist.append(dum.astype(np.float32)); inside.append(inn)
        pts[fid] = ((S @ A.T - c) * 100).astype(np.float32)
        ok[fid] = True
        off.append(off[-1] + len(xyz))
    np.save(out / "g_pos.npy", np.concatenate(pos)); np.save(out / "g_cov.npy", np.concatenate(cov))
    np.save(out / "g_op.npy", np.concatenate(op)); np.save(out / "g_lab.npy", np.concatenate(lab))
    np.save(out / "g_dist.npy", np.concatenate(dist)); np.save(out / "off.npy", np.array(off, np.int64))
    np.save(out / "g_in.npy", np.concatenate(inside))
    np.save(out / "pts.npy", pts); np.save(out / "centre.npy", centre)
    if pose:
        ang = np.full((n, 9), np.nan)
        for fid in range(n):
            r = ad.frame(X[fid] @ A.T)  # 实验室系（gt.h5 的 up：4 相机 -z，3 相机 +z）
            ang[fid] = [r[k] for k in ANGLES]
    else:
        ang = gt[ANGLES].to_numpy(np.float64)
    np.save(out / "ang.npy", ang)
    np.save(out / "ok.npy", ok)
    L = np.concatenate(lab)
    P = np.concatenate(pos)
    msg = (f"{name}: {ok.sum()}/{n} frames, {len(L)} gauss ({len(L) / max(ok.sum(), 1):.0f}/frame), "
           f"labels b/L/R/float {np.bincount(L, minlength=4) / len(L)}, |gauss|max {np.abs(P).max():.3f} cm, "
           f"|pts|max {np.abs(pts).max():.3f} cm, {time.time() - t0:.0f}s")
    (out / "info.json").write_text(json.dumps(dict(name=name, msg=msg)))
    return msg


WING_ANG = slice(3, 9)


def canon_frame(pos: np.ndarray, op: np.ndarray) -> np.ndarray:
    """A 路线（12-23）：由输入高斯算一个确定的规范坐标系 R（3×3，行 = 规范轴在原系中的方向；p_canon = R p）。
    不透明度加权 PCA：e1 = 主轴、e2 = 次轴，符号由加权三阶矩（偏度）定正，e3 = e1 × e2。网络在规范系里预测，输出再转回去，
    使 f(Q x) = Q f(x) 对任意旋转 Q 成立（canonicalization 等变），全球面姿态只剩 PCA 的离散歧义要学。"""
    w = np.asarray(op, np.float64); w = w / max(w.sum(), 1e-9)
    p = np.asarray(pos, np.float64); c = w @ p; q = p - c
    C = (q * w[:, None]).T @ q
    _, V = np.linalg.eigh(C)  # ascending
    e1, e2 = V[:, 2], V[:, 1]
    if (w @ (q @ e1) ** 3) < 0: e1 = -e1
    if (w @ (q @ e2) ** 3) < 0: e2 = -e2
    return np.stack([e1, e2, np.cross(e1, e2)])


def apply_frame(R: np.ndarray, pos, cov, pts=None):
    """把 pos (N,3)、cov (N,6)、pts (P,3) 转到规范系。"""
    pos = pos @ R.T
    cov = cov6(R[None] @ m3(cov) @ R.T[None])
    return (pos, cov) if pts is None else (pos, cov, pts @ R.T)


def rand_rot(rng, max_deg):
    ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
    th = np.radians(rng.uniform(0, max_deg))
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def m3(c):
    xx, yy, zz, xy, xz, yz = c.T
    return np.stack([np.stack([xx, xy, xz], -1), np.stack([xy, yy, yz], -1), np.stack([xz, yz, zz], -1)], -2)


class Seg:
    def __init__(self, mov: str):
        self.name = full_name(mov)
        d = OUT / self.name
        mm = lambda k: np.load(d / f"{k}.npy", mmap_mode="r")  # noqa: E731
        self.pos, self.cov, self.op, self.lab, self.dist = mm("g_pos"), mm("g_cov"), mm("g_op"), mm("g_lab"), mm("g_dist")
        self.off, self.pts, self.centre, self.ang, self.ok = mm("off"), mm("pts"), np.load(d / "centre.npy"), np.load(d / "ang.npy"), np.load(d / "ok.npy")


class Frames(Dataset):
    def __init__(self, movs: list[str], step: int = 1, augment: bool = False, rot_deg=60.0, rot_p=0.5, scale=0.12,
                 drop_max=0.2, seed=0, frames=None, yaw_deg=0.0, min_pitch=None, op_lo=1.0, canon=False):
        self.canon = canon  # True：样本（增广之后）转到 canon_frame 的规范系，并带上 R（12-23 A 路线）
        self.segs = [Seg(m) for m in movs]
        self.items = [(i, f) for i, s in enumerate(self.segs) for f in (range(len(s.ok)) if frames is None else frames) if s.ok[f] and f % step == 0
                      and (min_pitch is None or s.ang[f, 1] >= min_pitch)]  # min_pitch：只要 GT 身体 pitch >= 该值的帧（2026-11-28，去掉头朝下的姿态试验帧）
        self.op_lo = op_lo  # < 1：概率 0.5 把整帧不透明度乘 U(op_lo, 1)（2026-11-28，真实 ds1 不透明度中位 0.31–0.37，训练数据 0.53）
        self.augment, self.rot_deg, self.rot_p, self.scale, self.drop_max = augment, rot_deg, rot_p, scale, drop_max
        self.seed = seed
        self.yaw_deg = yaw_deg  # >0：每个样本再绕实验室 z 轴（重力轴）转 U(-yaw_deg, yaw_deg)，翅角相对身体不变
        self.epoch = 0

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        si, f = self.items[i]
        s = self.segs[si]
        a, b = int(s.off[f]), int(s.off[f + 1])
        pos = np.array(s.pos[a:b], np.float64); cov = np.array(s.cov[a:b], np.float64)
        op = np.array(s.op[a:b], np.float32); lab = np.array(s.lab[a:b], np.int64)
        pts = np.array(s.pts[f], np.float64)
        ang = s.ang[f, WING_ANG].astype(np.float32)
        aux_ok = bool(np.isfinite(ang).all())  # build 把拍动平面翻转帧的翅角置 NaN
        ang = np.nan_to_num(ang)
        if self.augment:
            rng = np.random.default_rng((self.seed, self.epoch, i))
            T = np.eye(3)
            if rng.random() < self.rot_p:
                T = rand_rot(rng, self.rot_deg)
            S = np.ones(3)
            if rng.random() < 0.5:
                S *= rng.uniform(1 - self.scale, 1 + self.scale)
            if rng.random() < 0.5:
                S *= rng.uniform(1 - self.scale, 1 + self.scale, 3); aux_ok = False
            T = T @ np.diag(S)
            yd = self.yaw_deg
            if yd > 0:
                t = np.radians(rng.uniform(-yd, yd))
                T = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1.0]]) @ T
            pos = pos @ T.T; pts = pts @ T.T
            cov = cov6(T[None] @ m3(cov) @ T.T[None])
            if rng.random() < 0.5:
                keep = rng.random(len(pos)) >= rng.uniform(0, self.drop_max)
                pos, cov, op, lab = pos[keep], cov[keep], op[keep], lab[keep]
            if self.op_lo < 1 and rng.random() < 0.5:
                op = (op * rng.uniform(self.op_lo, 1.0)).astype(np.float32)
        d = dict(pos=pos.astype(np.float32), cov=cov.astype(np.float32), op=op, lab=lab, pts=pts.astype(np.float32),
                 ang=ang, aux_ok=aux_ok)
        if self.canon:
            R = canon_frame(pos, op)
            pos, cov, pts = apply_frame(R, pos, cov, pts)
            d.update(pos=pos.astype(np.float32), cov=cov.astype(np.float32), pts=pts.astype(np.float32), R=R.astype(np.float32))
        return d


def mean_points(ds: Frames) -> np.ndarray:
    if ds.canon:  # 规范系里的平均形状（关掉增广，抽样每 4 帧）
        aug, ds.augment = ds.augment, False
        acc = np.zeros((ds.segs[0].pts.shape[1], 3))
        idx = range(0, len(ds), 4)
        for i in idx:
            acc += ds[i]["pts"]
        ds.augment = aug
        return (acc / len(idx)).astype(np.float32)
    acc, n = 0.0, 0
    for s in ds.segs:
        acc = acc + np.asarray(s.pts[s.ok], np.float64).sum(0)
        n += int(s.ok.sum())
    return (acc / n).astype(np.float32)


TRAIN = ["Mov010", "Mov039", "Mov087", "Mov112", "Mov116", "Mov121", "Mov186", "Mov211", "Mov219", "Mov243", "Mov245",
         "Mov263", "Mov275", "Mov276", "Mov311", "Mov334", "Mov380"]
VAL = ["Mov044", "Mov132", "Mov341", "Mov354"]
assert not set(TRAIN) & set(VAL)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segs", required=True, help="逗号分隔：MovNNN（Expr113 合成段）或姿态试验名（...__pose）")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        for m in ex.map(build, a.segs.split(",")):
            print(m, flush=True)


if __name__ == "__main__":
    main()
