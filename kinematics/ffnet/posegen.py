"""MATLAB 外壳法的体角/翅角 -> 仿真 rollout（每帧一个独立姿态），供渲染器出训练数据；标签仍由渲染器从 MuJoCo 状态精确给出。

为什么需要：合成训练集只有 17 段仿真飞行，roll 最大 54°，网络在 roll 42–66° 的验证段上崩溃。真实实验（Expr113/119 的
*_cleaned.mat）姿态更广，把它们的体角和翅角摆进模型、再整体加 yaw/pitch/roll 偏移，就能渲染出大倾角、翅相对身体不变的新帧。
MATLAB 角度只决定"摆什么姿势"，不进入标签，所以它的误差不影响标签对错。

子命令（都在 acq / 本机跑，只需 numpy scipy mujoco）：
  （标定常数 posegen_calib.npz：胸节系 -> GT 体轴系的常数旋转 C、模型翅轴与 GT 的 φθη 常数差 bias、翅关节初值查表；
    由原型 learn.posegen calib 一次性求出，ffnet-proto 分支）
  extract  --root <.../Analysis> --expr 119 --out <dir> [--cats Unsorted] [--workers 8]
             每段 *_cleaned.mat -> 小 npz（平滑/原始 9 列角、忽略帧、fps）；列顺序按 defineConstants：
             PSI=1 BETA=2 PHIR,THETAR,ETAR=3..5 PHIL,THETAL,ETAL=6..8 RHO=9（体角 yaw/pitch/roll，右翅在前）
  make     --extract <dir> --templates <rollouts dir> --out <dir> [--per-movie 60 --seed 0]
             逐段筛帧 -> 抽 K 帧 -> 加体角偏移 -> 解翅关节 -> 写 <trial>.npz（rollout 格式，根位置固定使质心在原点）+ .targets.npz

渲染：python -m eval.render.run --rollout <trial>.npz --fps 16000 --n-frames <帧数> --pad 0 ...（control_dt = 1/16000，
        所以重采样不插值，第 f 帧就是第 f 个姿态）。注意这样的 gt.h5 帧间不连续：eval.synth.compute_gt 的前缘投票会报错，
        训练缓存要用 kinematics.ffnet.adapter 逐帧算角度（见 kinematics.ffnet.data）。
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent
CALIB = HERE / "posegen_calib.npz"
# defineConstants（0 起）：体角和翅角在 anglesLabFrameSmooth 里的列
PSI, BETA, PHIR, THETAR, ETAR, PHIL, THETAL, ETAL, RHO = range(9)
SIDES = {"left": "L", "right": "R"}
LE_SIGN = {"left": 1.0, "right": -1.0}  # = eval/synth/gt.py LE_SIGN
WING_JOINTS = {"left": ("wing_yaw_left", "wing_roll_left", "wing_pitch_left"),
               "right": ("wing_yaw_right", "wing_roll_right", "wing_pitch_right")}
COM_OFFSET_CM = np.array([-0.03697732, 0.00029205, -0.0142447])  # = eval/render/synthfly COM_OFFSET_CM
MODEL_XML = "data/synth16k/assets/model/fruitfly_synth.xml"
ANG_COLS = ["yaw", "pitch", "roll", "phi_L", "theta_L", "eta_L", "phi_R", "theta_R", "eta_R"]  # kinematics.ffnet.data 的 ang.npy


def wrap(x):
    return (np.asarray(x, float) + 180.0) % 360.0 - 180.0


def euler_to_R(yaw, pitch, roll):
    """点法 GT 体轴系（实验室系，+z 朝上）：列 = x 头向、y 左、z 背向；欧拉角定义同 kinematics.body。"""
    from ..body import y_body_from_roll
    yr, pr = math.radians(yaw), math.radians(pitch)
    x = np.array([math.cos(pr) * math.cos(yr), math.cos(pr) * math.sin(yr), math.sin(pr)])
    y = y_body_from_roll(x, roll)
    return np.stack([x, y, np.cross(x, y)], 1)


def body_frame(R):
    """拍动平面法向固定为 x_body 绕 y_body 转 −45°（身体系常量）。kinematics.body.stroke_plane_normal 在法向朝下时改转 +45°
    （JEB 规则，依赖重力）：头朝下超过约 45° 时翅角定义跳变，MATLAB 目标角（正常姿态下定义）就解不出来（2026-11-24 发现：
    pitch −60° 残差 24–50°）。翅关节只取决于翅相对身体的姿态，所以这里用不依赖重力的定义。"""
    from ..body import STROKE_PLANE_PITCH_DEG, BodyFrame
    from utils import geometry as geo
    x, y = R[:, 0], R[:, 1]
    n_sp = geo.rodrigues_rotate(x, y, math.radians(-STROKE_PLANE_PITCH_DEG))
    return BodyFrame(x, y, np.cross(x, y), n_sp, 0.0, 0.0, 0.0, np.zeros(3))


class Wings:
    """MuJoCo 正向运动学：翅关节角 + 根姿态 -> φθη（与 eval/synth/gt.py 同一组函数，翅轴用网格材料轴）。"""

    def __init__(self, model_xml, calib):
        import mujoco
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(model_xml))
        self.d = mujoco.MjData(self.m)
        self.calib = calib
        self.bid = {s: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"wing_{s}") for s in SIDES}
        self.jadr, self.rng = {}, {}
        for s, names in WING_JOINTS.items():
            ids = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
            self.jadr[s] = np.array([self.m.jnt_qposadr[i] for i in ids])
            lim = np.array([self.m.jnt_range[i] if self.m.jnt_limited[i] else [-math.pi, math.pi] for i in ids])
            pad = 0.1 * (lim[:, 1] - lim[:, 0])
            self.rng[s] = (lim[:, 0] - pad, lim[:, 1] + pad)
        self.axes = {s: calib[f"axes_{s}"] for s in SIDES}
        self.tree = {s: cKDTree(self._feat(calib[f"init_X_{s}"])) for s in SIDES}

    @staticmethod
    def _feat(X):
        X = np.radians(np.atleast_2d(X))
        return np.stack([np.cos(X[:, 0]), np.sin(X[:, 0]), X[:, 1], np.cos(X[:, 2]), np.sin(X[:, 2])], 1)

    def angles(self, side, q, x, bf):
        """q 完整 qpos（含根），x 三个翅关节角 -> (φ, θ, η) 度。"""
        from ..wing import eta_from_chord, phi_theta
        self.d.qpos[:] = q
        self.d.qpos[self.jadr[side]] = x
        self.mj.mj_kinematics(self.m, self.d)
        W = self.d.xmat[self.bid[side]].reshape(3, 3)
        span, chord = W @ self.axes[side][:, 0], LE_SIGN[side] * (W @ self.axes[side][:, 1])
        k = "wing_" + SIDES[side]
        p, t = phi_theta(span, bf, k)
        return np.array([p, t, eta_from_chord(chord, span, bf, k)])

    def solve(self, side, q, bf, target, n_init=6, tol=2.0):
        """目标 φθη（度，点法 GT 的定义）-> 翅关节角（弧度），残差 rms（度）。扣掉标定的常数偏差。"""
        tgt = np.asarray(target, float) + self.calib[f"bias_{side}"]
        lo, hi = self.rng[side]

        def fun(x):
            a = self.angles(side, q, x, bf)
            return np.array([wrap(a[0] - tgt[0]), a[1] - tgt[1], wrap(a[2] - tgt[2])])

        _, idx = self.tree[side].query(self._feat(tgt)[0], k=n_init)
        best = (None, 1e9)
        for i in np.atleast_1d(idx):
            x0 = np.clip(self.calib[f"init_Y_{side}"][i], lo + 1e-6, hi - 1e-6)
            r = least_squares(fun, x0, bounds=(lo, hi), x_scale=0.2, xtol=1e-9, ftol=1e-9)
            rms = float(np.sqrt(np.mean(r.fun ** 2)))
            if rms < best[1]:
                best = (r.x, rms)
            if rms < tol * 0.25:
                break
        return best


def world_to_sim(q, A):
    """gt.h5 的 qpos 在 easyWand 系（−z 朝上）；FK 在仿真系（+z 朝上）算：根姿态左乘 A（绕 x 转 180°，自逆）。"""
    q = q.copy()
    R = A @ Rot.from_quat(q[[4, 5, 6, 3]]).as_matrix()
    q[3:7] = Rot.from_matrix(R).as_quat()[[3, 0, 1, 2]]
    return q


# ---------------------------------------------------------------- extract
def _extract_one(args):
    import scipy.io as sio
    p, out = args
    p = Path(p)
    name = p.parent.name.replace("Expr_", "Expr").replace("_mov_", "_mov")
    dst = Path(out) / f"{name}.npz"
    if dst.exists():
        return f"{name}: cached"
    d = sio.loadmat(p, squeeze_me=True, struct_as_record=False, variable_names=["data"])["data"]
    np.savez_compressed(dst, smooth=np.asarray(d.anglesLabFrameSmooth, np.float32), raw=np.asarray(d.anglesLabFrame, np.float32),
                        ignore=np.asarray(d.ignoreFrames, int), fps=float(d.params.fps), expr=int(d.ExprNum), mov=int(d.MovNum),
                        large_pert=int(d.largePertFlag), source=str(p))
    return f"{name}: {len(d.anglesLabFrameSmooth)} frames"


def cmd_extract(a):
    from multiprocessing import Pool
    Path(a.out).mkdir(parents=True, exist_ok=True)
    files = []
    for cat in a.cats.split(","):
        files += sorted(glob.glob(os.path.join(a.root, cat, f"Expr_{a.expr}_mov_*", "*_cleaned.mat")))
    print(len(files), "cleaned.mat")
    with Pool(a.workers, maxtasksperchild=1) as pool:
        for m in pool.imap_unordered(_extract_one, [(f, a.out) for f in files]):
            print(m, flush=True)


# ---------------------------------------------------------------- make
SWAP_PERM = [PSI, BETA, PHIL, THETAL, ETAL, PHIR, THETAR, ETAR, RHO]


def matlab_targets(z, max_dev=15.0):
    """一段 MATLAB 结果 -> 每帧目标角（度，我们的 φθη 定义）和高置信掩码。

    MATLAB 的 φ 没有左右翅符号：右翅为正、左翅为负（我们的 φ 左右同号，所以左翅取负）。部分视频左右标签整段对调
    （例 Expr119 mov010：标为右翅的 φ 为负），按两只翅 φ 中位数的符号整段判断，对调时交换两组列。
    ignoreFrames 是被忽略的帧号列表（不是区间）。
    高置信 = 不在忽略帧 ±3 帧内、角度有限且在合理范围、原始值与平滑值之差 <= max_dev（原始值有限时）。"""
    s, r = z["smooth"].astype(float), z["raw"].astype(float)
    n = len(s)
    phi_med = (np.median(wrap(s[:, PHIR])), np.median(wrap(s[:, PHIL])))
    swapped = bool(phi_med[0] < 0 < phi_med[1])
    if swapped:
        s, r = s[:, SWAP_PERM], r[:, SWAP_PERM]
    ok = np.isfinite(s).all(1)
    bad = np.zeros(n, bool)
    for f in np.atleast_1d(z["ignore"]):
        bad[max(0, int(f) - 3):int(f) + 4] = True
    ok &= ~bad
    phiR, phiL = wrap(s[:, PHIR]), -wrap(s[:, PHIL])
    for ph in (phiR, phiL):
        ok &= (ph > -30) & (ph < 200)
    for c in (THETAR, THETAL):
        ok &= np.abs(s[:, c]) < 70
    for c in (ETAR, ETAL):
        ok &= (wrap(s[:, c]) > -20) & (wrap(s[:, c]) < 200)
    ok &= np.abs(s[:, BETA]) < 80
    dev = np.abs(wrap(r - s))
    ok &= ~(np.nan_to_num(dev, nan=0.0) > max_dev).any(1)
    t = dict(yaw=wrap(s[:, PSI]), pitch=s[:, BETA], roll=wrap(s[:, RHO]), phi_R=phiR, theta_R=s[:, THETAR], eta_R=wrap(s[:, ETAR]),
             phi_L=phiL, theta_L=s[:, THETAL], eta_L=wrap(s[:, ETAL]))
    return t, ok, swapped


def sample_offsets(rng, yaw, pitch, roll, p_roll, p_pitch):
    """体角偏移（度）：yaw 均匀；roll / pitch 以一定概率加大偏移，结果限制在 |roll| <= 80、|pitch| <= 75。"""
    dyaw = rng.uniform(-180, 180)
    droll = dpitch = 0.0
    if rng.random() < p_roll:
        for _ in range(20):
            droll = rng.choice([-1, 1]) * rng.uniform(25, 75)
            if abs(roll + droll) <= 80:
                break
        else:
            droll = 0.0
    if rng.random() < p_pitch:
        dpitch = float(np.clip(rng.normal(0, 20), -45, 45))
        if abs(pitch + dpitch) > 75:
            dpitch = 0.0
    return dyaw, dpitch, droll


def cmd_make(a):
    rng = np.random.default_rng(a.seed)
    calib = dict(np.load(CALIB))
    W = Wings(a.model, calib)
    Cm = calib["C"]
    # 非翅关节（头、腹、平衡棒等）的姿态模板：来自已有仿真 rollout（排除测试集 trial）
    excl = set()
    if a.split_csv:
        import csv
        # --split-use dev（默认）：排除 test 模板；test：只用 test 模板（留出测试集，12-23）
        excl = {r["trial_id"] for r in csv.DictReader(open(a.split_csv)) if r["split"] != a.split_use}
    tmpl = [p for p in sorted(glob.glob(os.path.join(a.templates, "*.npz"))) if Path(p).stem not in excl]
    print(len(tmpl), "template rollouts (excluded test:", len(excl), ")")
    tq = [np.load(p)["qpos"] for p in tmpl]
    z0 = np.load(tmpl[0])
    ref = {k: z0[k] for k in ("joint_names", "jnt_qposadr", "jnt_dofadr", "jnt_width")}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    files = sorted(f for d in a.extract.split(",") for f in glob.glob(os.path.join(d, "*.npz")))  # 多个模板库用逗号分隔
    if a.movies:
        keep = set(a.movies.split(","))
        files = [f for f in files if Path(f).stem in keep]
    if a.exclude:  # 防泄漏：验证/测试段的身体视频和翅模板视频（Expr113 的编号），逗号分隔，如 "Expr113_mov044,Expr113_mov341"
        bad = set(a.exclude.split(","))
        files = [f for f in files if Path(f).stem not in bad]
    if a.max_movies:  # 先按质量过滤，再在剩下的里等间隔取（覆盖整个实验时段）
        files = [f for f in files if matlab_targets(np.load(f))[1].mean() >= a.min_good]
        files = files[::max(1, math.ceil(len(files) / a.max_movies))][:a.max_movies]
        print(len(files), "movies selected")
    summary = []
    for fpath in files:
        z = np.load(fpath)
        name = Path(fpath).stem
        T, ok, swapped = matlab_targets(z)
        if ok.mean() < a.min_good:
            summary.append((name, int(ok.sum()), 0, "few good frames")); print(name, "skip: good", int(ok.sum()), "/", len(ok)); continue
        idx = np.nonzero(ok)[0]
        Tmean = {c: np.array([np.mean(T[f"phi_{c}"][idx]), np.mean(T[f"theta_{c}"][idx]), np.mean(T[f"eta_{c}"][idx])]) for c in ("L", "R")}
        # --wing-recenter：MATLAB 模板里同段左右 phi 均值可差 60–130°（约 84% 的段 |L-R| > 20°），真实数据（本流程、JEB）两翅均值相同；
        # 保留波形（幅度、相位），把每只翅的 phi / theta 均值换成本试验抽的共同均值（模板 theta 左右均值也差 12-14°，真实 1-3°，ctrl_119 / ctrl_009 / JEB 约 8-12）
        phi0 = rng.uniform(*a.wing_recenter) if a.wing_recenter else float("nan")
        theta0 = rng.uniform(6.0, 14.0) if a.wing_recenter else float("nan")
        cuts = np.linspace(0, len(idx), a.per_movie + 1).astype(int)  # 分层抽样：每层随机取一帧
        pick = [int(idx[rng.integers(cuts[i], max(cuts[i] + 1, cuts[i + 1]))]) for i in range(a.per_movie)]
        qpos, rows = [], []
        for f in [f for f in pick for _ in range(a.variants)]:  # 每个底帧 K 个变体（体角、非翅关节模板、翅增广各自重抽）
            yaw, pitch, roll = T["yaw"][f], T["pitch"][f], T["roll"][f]
            sphere = rng.random() < a.sphere_p
            if sphere:  # 全球面：yaw ±180、pitch ±90、roll ±180 内均匀（覆盖头朝下、倒飞、后空翻的任何姿态）
                dy = rng.uniform(-180, 180)
                dp = rng.uniform(-90, 90) - pitch
                dr = rng.uniform(-180, 180) - roll
            elif rng.random() < a.box_p:  # 绝对体角：yaw ±180、pitch ±box_pitch、roll ±box_roll 内均匀（翅相对身体不变）
                dy = rng.uniform(-180, 180)
                dp = rng.uniform(-a.box_pitch if a.box_pitch_min is None else a.box_pitch_min, a.box_pitch) - pitch
                dr = rng.uniform(-a.box_roll, a.box_roll) - roll
            else:
                dy, dp, dr = sample_offsets(rng, yaw, pitch, roll, a.p_roll, a.p_pitch)
            Rg = euler_to_R(yaw + dy, pitch + dp, roll + dr)
            Rr = Rg @ Cm.T  # root R；Rg = Rr @ C
            qr = Rot.from_matrix(Rr).as_quat()[[3, 0, 1, 2]]
            tqi = tq[rng.integers(len(tq))]
            q = tqi[rng.integers(0, len(tqi))].copy()
            q[0:3] = -Rr @ COM_OFFSET_CM  # 质心在原点，渲染器再把它移到相机光轴交点
            q[3:7] = qr
            bf = body_frame(Rg)
            tgt = {k: np.array([T[f"phi_{c}"][f], T[f"theta_{c}"][f], T[f"eta_{c}"][f]]) for k, c in SIDES.items()}
            if a.wing_recenter:
                for k, c in SIDES.items():
                    tgt[k][0] = phi0 + (tgt[k][0] - Tmean[c][0])
                    tgt[k][1] = theta0 + (tgt[k][1] - Tmean[c][1])
            amp, dphi, sc = (rng.uniform(0.8, 1.2), rng.uniform(-30, 30), rng.uniform(1.0, 1.5)) if a.wing_aug else (1.0, 0.0, 1.0)
            if a.wing_aug:  # 翅增广：拍动幅度 ×U(.8,1.2)（绕本段均值），左右 phi 偏置 U(-30,30)（L +d/2，R -d/2），theta/eta 偏离均值 ×U(1,1.5)
                for k, c in SIDES.items():
                    m = Tmean[c]
                    tgt[k] = np.array([m[0] + (tgt[k][0] - m[0]) * amp + (dphi / 2 if c == "L" else -dphi / 2),
                                       m[1] + (tgt[k][1] - m[1]) * sc, m[2] + (tgt[k][2] - m[2]) * sc])
            bad, res = False, {}
            for side in SIDES:
                x, r = W.solve(side, q, bf, tgt[side])
                res[side] = r
                if x is None or r > a.max_resid:
                    bad = True
                    break
                q[W.jadr[side]] = x
            if bad:
                continue
            qpos.append(q)
            rows.append(dict(src=f, dyaw=dy, dpitch=dp, droll=dr, yaw=yaw + dy, pitch=pitch + dp, roll=roll + dr, sphere=int(sphere), phi0=phi0, theta0=theta0,
                             wing_amp=amp, wing_dphi=dphi, wing_scale=sc,
                             **{f"phi_{k}": tgt[s_][0] for s_, k in SIDES.items()}, **{f"theta_{k}": tgt[s_][1] for s_, k in SIDES.items()},
                             **{f"eta_{k}": tgt[s_][2] for s_, k in SIDES.items()}, resid_L=res["left"], resid_R=res["right"], swapped=int(swapped)))
        if len(qpos) < 8:
            summary.append((name, int(ok.sum()), len(qpos), "solver failures")); print(name, "skip: solved", len(qpos)); continue
        qpos = np.array(qpos)
        F = len(qpos)
        trial = f"{name.replace('_mov', 'Mov')}{a.tag}__pose"
        meta = dict(trial_id=trial, body_trial=name, template_trial="posegen", split="train", arm="posegen", checkpoint="matlab",
                    checkpoint_sha256="", seed=a.seed, control_dt=1.0 / (a.control_fps or a.fps), reference_length=F, n_valid_frames=F,
                    ended_by="posegen", root_qposadr=0, base_freq_hz=float("nan"), source=str(z["source"]))
        np.savez(Path(a.out) / f"{trial}.npz", qpos=qpos, qvel=np.zeros((F, 42)), __meta__=json.dumps(meta), **ref)
        import pandas as pd
        pd.DataFrame(rows).to_csv(Path(a.out) / f"{trial}.targets.csv", index=False)
        r = pd.DataFrame(rows)
        print(f"{name}{' (L/R swapped)' if swapped else ''}: good {int(ok.sum())}/{len(ok)}, solved {F}/{a.per_movie}, resid median L/R "
              f"{r.resid_L.median():.2f}/{r.resid_R.median():.2f}, |roll| p50/max {r.roll.abs().median():.0f}/{r.roll.abs().max():.0f}", flush=True)
        summary.append((name, int(ok.sum()), F, "ok"))
    (Path(a.out) / "summary.json").write_text(json.dumps(summary))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make")
    p.add_argument("--model", default=MODEL_XML)
    sub.choices["make"].add_argument("--extract", required=True)
    sub.choices["make"].add_argument("--templates", default="data/synth16k/assets/rollouts")
    sub.choices["make"].add_argument("--split-csv", default="")
    sub.choices["make"].add_argument("--split-use", default="dev", choices=["dev", "test"], help="与 --split-csv 合用：用哪一半模板（test = 留出测试集）")
    sub.choices["make"].add_argument("--out", required=True)
    sub.choices["make"].add_argument("--per-movie", type=int, default=60)
    sub.choices["make"].add_argument("--seed", type=int, default=0)
    sub.choices["make"].add_argument("--fps", type=int, default=16000)
    sub.choices["make"].add_argument("--p-roll", type=float, default=0.5)
    sub.choices["make"].add_argument("--p-pitch", type=float, default=0.5)
    sub.choices["make"].add_argument("--min-good", type=float, default=0.3)
    sub.choices["make"].add_argument("--max-resid", type=float, default=4.0)
    sub.choices["make"].add_argument("--movies", default="")
    sub.choices["make"].add_argument("--max-movies", type=int, default=0)
    sub.choices["make"].add_argument("--exclude", default="")
    sub.choices["make"].add_argument("--variants", type=int, default=1, help="每个底帧生成几个体角变体")
    sub.choices["make"].add_argument("--box-p", type=float, default=0.0, help="变体按绝对体角均匀采样的概率（其余按 sample_offsets）")
    sub.choices["make"].add_argument("--box-pitch", type=float, default=80.0)
    sub.choices["make"].add_argument("--box-pitch-min", type=float, default=None, help="绝对体角 pitch 下限（默认 -box_pitch；2026-11-30 起 0 = 不生成头朝下）")
    sub.choices["make"].add_argument("--box-roll", type=float, default=80.0)
    sub.choices["make"].add_argument("--sphere-p", type=float, default=0.0, help="变体按全球面（pitch ±90、roll ±180）均匀采样绝对体角的概率（12-23 起；优先于 --box-p）")
    sub.choices["make"].add_argument("--wing-recenter", type=float, nargs=2, default=None, metavar=("LO", "HI"), help="每试验抽一个共同 phi 均值 U(LO,HI)，两翅各自保留波形、换均值（修 MATLAB 模板的左右 phi 偏置）；真实数据两翅均值约 95-110")
    sub.choices["make"].add_argument("--wing-aug", action="store_true", help="翅增广：幅度 ×U(.8,1.2)、左右 phi 偏置 U(-30,30)、theta/eta 偏离均值 ×U(1,1.5)")
    sub.choices["make"].add_argument("--tag", default="", help="试验名后缀（v2 数据：_v2s<seed>、_c3s<seed>），放在 __pose 之前")
    sub.choices["make"].add_argument("--control-fps", type=int, default=0, help="rollout 的 control_dt = 1/此值（默认 = --fps）")
    p = sub.add_parser("extract")
    p.add_argument("--root", required=True)
    p.add_argument("--expr", type=int, required=True)
    p.add_argument("--cats", default="Unsorted")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    {"make": cmd_make, "extract": cmd_extract}[a.cmd](a)


if __name__ == "__main__":
    main()
