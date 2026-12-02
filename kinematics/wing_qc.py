"""--wing-qc strict：翅角平滑前的 θ / η 坏点门控（沙箱 T3 round_11 的 evidence_eta_strict，数值原样移植）。

只屏蔽 θ、η；φ 不接受屏蔽，φ 平滑列由 run.smooth_wing_columns 走默认路径单独算，所以与 off 逐位相同。

输入（kinematics.run 内部的角度表，同 angles.csv 的列）：phi/theta/eta_{L,R}（原始，已是 unwrap_centered 表示）、
span_{L,R}_{x,y,z}、plate_n_{L,R}、segment_low_conf、wing_swapped、wing_masked_{L,R}；trusted = 调用方给的可用帧（run.compute_angles 自 2026-12-02 起传全真，段首段尾照常参与）。
ignore = ~trusted | wing_masked。屏蔽只落在 trusted ∧ ~wing_masked 且该角原始值有限的帧上。
输出：theta/eta 的屏蔽帧 -> run.smooth_wing_columns（PCHIP 补）；追加列 qc_*（见 qc_columns）。off 时不加列。

屏蔽 = 逐帧证据 E ∧ 局部谐波残差大 R：
- E：bits ∈ {1 两翅贴近 / segment 低置信；4 左右互换（前后各扩 1 帧）；8 平板高斯数比 ±T/2 中位数减半；16 翅展跳变}，bits ≠ 0。
  （没有「平板质量掉 25%」位：翻转时翅膀侧对相机，质量本来就掉，会把真实快速旋转当坏帧。）
- R：z > 4 且 |r| > rmin；rmin 中拍 θ 10° / η 15°，翻转期 θ 20° / η 30°。

局部谐波模型：窗口 [t−H, t+H]，H = round(0.75·T)；y(τ) = c0 + c1·τ + Σ_{k=1..3}(a_k cos kωτ + b_k sin kωτ)，
ω = 2π/T_loc，T_loc ∈ T×{0.80..1.20}（步长 0.05）按本窗口 φ 的稳健残差尺度最小选，同一 (t, 翅) 的 θ、η 用同一个 T_loc；
IRLS（Tukey bisquare c=4.685，尺度 1.4826·MAD，OLS 之后 5 次重加权）。左右翅各自独立拟合，不做左右比较。
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from threadpoolctl import threadpool_limits

from .run import wingbeat_period

WING_QC_MODES = ("off", "strict")

FALLBACK_WINGBEAT_HZ = 210.0      # 周期估计失败时 T = round(fps/210)：真实 10 段 200–222 Hz
HALF_WINDOW_PERIODS = 0.75        # H = round(0.75·T)：窗口总长 1.5 个周期（第 9 轮反馈 5c 的上限）
N_HARMONICS = 3                   # θ 的 8 字形是 2 次谐波，η 翻转比正弦陡，3 次够用；8 个参数 ≪ 窗口约 113 帧
TLOC_FACTORS = np.round(np.arange(0.80, 1.2001, 0.05), 2)  # 局部频率 ±20%：覆盖 175–265 Hz，9 档
BISQUARE_C = 4.685                # Tukey bisquare 的标准常数（正态下 95% 效率）
IRLS_ITERS = 5                    # OLS 之后的重加权次数
MAD_TO_SIGMA = 1.4826             # 正态下 MAD -> σ
MIN_VALID_FRAC = 0.6              # 窗口内有效帧 < 60% 不判（不屏蔽 / 不补）
REV_DERIV_FRAC = 0.3              # |dφ̂/dτ(0)| < 0.3·窗口 max -> 翻转期（正弦下约 19% 的时间）
Z_MIN = 4.0                       # 残差 > 4 个局部稳健 σ
R_MIN_MID = {"theta": 10.0, "eta": 15.0}   # 中拍 |r| 下限（度）：要抓的帧串翅展偏 > 10°；η 15° ≈ 2×法向误差 rms 7°
R_MIN_REV = {"theta": 20.0, "eta": 30.0}   # 翻转期：θ、η 变化快、模型差一帧就 10°，放宽一倍
E1_SPAN_ANGLE_DEG = 19.5          # 两翅展夹角 < 2·asin(1/6)=19.2°（翅尖距离 < 1 个弦长，弦长/翅展≈1/3），取 19.5°
E8_N_FRAC = 0.5                   # 平板高斯数比本翅 ±T/2 中位数减半
E16_MED_MULT = 3.0                # 翅展跳变：d > 3·局部中位数 + 5°（正弦峰值角速度只有平均的 π/2 倍）
E16_FLOOR_DEG = 5.0               # 翻转期 m 很小时的噪声底
ANGLES = ("phi", "theta", "eta")
GATED = ("theta", "eta")          # 只有这两个角可以被屏蔽
BIT_CLOSE, BIT_SWAP, BIT_FEWN, BIT_JUMP = 1, 4, 8, 16   # 位值沿用沙箱（位 2 = 平板质量已删，不重新编号，便于和 r11_qces 的 qc_evid & 29 对照）


def qc_columns() -> list[str]:
    """strict 追加的列。"""
    cols = [f"qc_mask_{a}_{s}" for s in "LR" for a in GATED]
    cols += [f"qc_evid_{s}" for s in "LR"]
    cols += [f"qc_z_{a}_{s}" for s in "LR" for a in GATED]
    cols += [f"qc_r_{a}_{s}" for s in "LR" for a in GATED]
    cols += [f"qc_rev_{s}" for s in "LR"] + [f"qc_Tloc_{s}" for s in "LR"] + ["qc_period"]
    return cols


# ---------------------------------------------------------------- 公共量
def _unit_rows(v: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def _angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """逐行单位向量夹角（度），任一为 NaN -> NaN。"""
    d = np.einsum("ij,ij->i", _unit_rows(a), _unit_rows(b))
    return np.degrees(np.arccos(np.clip(d, -1.0, 1.0)))


def segment_period(df: pd.DataFrame, fps: float, trusted: np.ndarray) -> int:
    """两翅展夹角（trusted、两翅展都有限）的 wingbeat_period；失败 -> round(fps/210)。"""
    alpha = _angle_deg(df[[f"span_L_{c}" for c in "xyz"]].to_numpy(float),
                       df[[f"span_R_{c}" for c in "xyz"]].to_numpy(float))
    ok = trusted & np.isfinite(alpha)
    fids = df["frame_id"].to_numpy()
    try:
        if ok.sum() < 3:
            raise ValueError("too few frames")
        return int(wingbeat_period({int(f): float(a) for f, a in zip(fids[ok], alpha[ok])}))
    except ValueError:
        return int(round(fps / FALLBACK_WINGBEAT_HZ))


def _windows(x: np.ndarray, h: int) -> np.ndarray:
    """(N,) -> (N, 2h+1)，越界补 NaN。"""
    pad = np.full(x.size + 2 * h, np.nan)
    pad[h: h + x.size] = x
    return sliding_window_view(pad, 2 * h + 1)


def _nanmedian_windows(x: np.ndarray, h: int) -> np.ndarray:
    w = _windows(np.asarray(x, dtype=float), h)
    out = np.full(x.size, np.nan)
    ok = np.isfinite(w).any(axis=1)
    out[ok] = np.nanmedian(w[ok], axis=1)
    return out


def _design(tau: np.ndarray, t_loc: float, tau_scale: float) -> np.ndarray:
    """(m,) -> (m, 2+2K)：[1, τ/τ_scale, cos kωτ, sin kωτ]（线性项缩放只为条件数，ŷ(0) 不变）。"""
    w = 2 * np.pi / t_loc
    cols = [np.ones_like(tau), tau / tau_scale]
    for k in range(1, N_HARMONICS + 1):
        cols += [np.cos(k * w * tau), np.sin(k * w * tau)]
    return np.stack(cols, axis=1)


def _design_deriv(tau: np.ndarray, t_loc: float, tau_scale: float) -> np.ndarray:
    w = 2 * np.pi / t_loc
    cols = [np.zeros_like(tau), np.full_like(tau, 1.0 / tau_scale)]
    for k in range(1, N_HARMONICS + 1):
        cols += [-k * w * np.sin(k * w * tau), k * w * np.cos(k * w * tau)]
    return np.stack(cols, axis=1)


def _robust_fit(Y: np.ndarray, V: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """批量 IRLS（Tukey bisquare）。Y、V：(n, m)（V = 进拟合的帧），X：(m, p)。
    返回 (β (n,p), 残差 (n,m)（非 V 处为 NaN）, 尺度 1.4826·MAD (n,))。"""
    Y0 = np.where(V, Y, 0.0)
    W = V.astype(float)
    for it in range(IRLS_ITERS + 1):
        XtW = X.T[None, :, :] * W[:, None, :]                       # (n, p, m)
        A = XtW @ X                                                  # (n, p, p)
        b = np.einsum("npm,nm->np", XtW, Y0)
        beta = np.einsum("npq,nq->np", np.linalg.pinv(A), b)
        R = np.where(V, Y0 - beta @ X.T, np.nan)
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # 全 NaN 行（有效帧不足）-> NaN
            med = np.nanmedian(R, axis=1)
            s = MAD_TO_SIGMA * np.nanmedian(np.abs(R - med[:, None]), axis=1)
        if it == IRLS_ITERS:
            break
        s_safe = np.where(np.isfinite(s) & (s > 0), s, np.inf)
        u = np.where(V, R, 0.0) / (BISQUARE_C * s_safe[:, None])
        W = np.where(V & (np.abs(u) < 1.0), (1.0 - u ** 2) ** 2, 0.0)
    return beta, R, s


def local_harmonic_residuals(
    ang: dict[str, np.ndarray], ign: np.ndarray, period: int
) -> dict[str, np.ndarray]:
    """见 _local_harmonic_residuals。BLAS 固定单线程：批量 matmul / pinv 的求和顺序随 OPENBLAS/OMP 线程数变，
    残差差约 1e-11，会让 z > 4、|r| > rmin、翻转期这几个阈值判据在边界帧上翻转（屏蔽帧集合随线程数变）。
    单线程时求和顺序只由数据和 numpy/BLAS 构建决定，与线程环境变量无关。"""
    with threadpool_limits(limits=1, user_api="blas"):
        return _local_harmonic_residuals(ang, ign, period)


def _local_harmonic_residuals(
    ang: dict[str, np.ndarray], ign: np.ndarray, period: int
) -> dict[str, np.ndarray]:
    """单只翅：每帧的残差 r、归一化残差 z（每个角）、翻转期 rev、T_loc。有效帧不足的帧全为 NaN / False。"""
    n = ign.size
    h = int(round(HALF_WINDOW_PERIODS * period))
    m = 2 * h + 1
    tau = np.arange(-h, h + 1, dtype=float)
    out = {"Tloc": np.full(n, np.nan), "rev": np.zeros(n, dtype=bool)}
    for a in GATED:
        out[f"r_{a}"], out[f"z_{a}"] = np.full(n, np.nan), np.full(n, np.nan)
    win = {}
    for a in ANGLES:
        y = np.asarray(ang[a], dtype=float)
        Y = _windows(np.where(ign, np.nan, y), h)
        win[a] = (y, Y, np.isfinite(Y))
    enough = win["phi"][2].sum(axis=1) >= MIN_VALID_FRAC * m
    rows = np.nonzero(enough)[0]
    if rows.size == 0:
        return out
    # φ：9 档 T_loc 各拟合一次，按稳健残差尺度选
    fits = []
    for f in TLOC_FACTORS:
        X = _design(tau, f * period, h)
        fits.append(_robust_fit(win["phi"][1][rows], win["phi"][2][rows], X))
    scales = np.stack([np.where(np.isfinite(fs[2]), fs[2], np.inf) for fs in fits], axis=1)
    best = np.argmin(scales, axis=1)
    x0 = _design(np.zeros(1), 1.0, 1.0)[0]  # τ=0 行与 T_loc 无关
    for j, f in enumerate(TLOC_FACTORS):
        sel = best == j
        if not sel.any():
            continue
        r_idx = rows[sel]
        t_loc = f * period
        out["Tloc"][r_idx] = t_loc
        X = _design(tau, t_loc, h)
        D = _design_deriv(tau, t_loc, h)
        for a in ANGLES:
            y, Y, V = win[a]
            if a == "phi":  # φ 只用来选 T_loc 和判翻转期，不产生 r / z
                beta = fits[j][0][sel]
                dphi = np.abs(beta @ D.T)                            # (k, m)
                d0 = np.abs(beta @ D[h])
                out["rev"][r_idx] = d0 < REV_DERIV_FRAC * dphi.max(axis=1)
                continue
            beta, _, s = _robust_fit(Y[r_idx], V[r_idx], X)
            ok_a = V[r_idx].sum(axis=1) >= MIN_VALID_FRAC * m
            s = np.where(ok_a, s, np.nan)
            r = y[r_idx] - beta @ x0
            good_s = np.isfinite(s) & (s > 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                z = np.where(good_s, np.abs(r) / np.where(good_s, s, 1.0), np.nan)  # σ=0 或无拟合 -> 不判
            out[f"r_{a}"][r_idx] = np.where(np.isfinite(s), r, np.nan)
            out[f"z_{a}"][r_idx] = z
    return out


# ---------------------------------------------------------------- 证据
def _jump_bracket(d: np.ndarray, period: int) -> np.ndarray:
    """E16：d[t] = ∠(span_t, span_{t+1})（长 N−1）。返回长 N 的帧标记。"""
    n = d.size + 1
    half = period // 2
    m = _nanmedian_windows(d, half)
    with np.errstate(invalid="ignore"):
        jumps = np.nonzero(np.isfinite(d) & (d > E16_MED_MULT * m + E16_FLOOR_DEG))[0]
    flag = np.zeros(n, dtype=bool)
    paired = np.zeros(jumps.size, dtype=bool)
    for i in range(jumps.size - 1):
        j1, j2 = jumps[i], jumps[i + 1]
        if j2 - j1 <= period / 4.0:
            flag[j1 + 1: j2 + 1] = True
            paired[i] = paired[i + 1] = True
    for j in jumps[~paired]:  # 孤立跳变：两端帧
        flag[j] = flag[j + 1] = True
    return flag


def evidence_bits(df: pd.DataFrame, s: str, period: int, span_angle: np.ndarray) -> np.ndarray:
    n = len(df)
    half = period // 2
    bits = np.zeros(n, dtype=np.int64)
    low = df["segment_low_conf"].astype(bool).to_numpy() if "segment_low_conf" in df else np.zeros(n, bool)
    with np.errstate(invalid="ignore"):
        bits[low | (span_angle < E1_SPAN_ANGLE_DEG)] |= BIT_CLOSE
        nn = df[f"plate_n_{s}"].to_numpy(float)
        bits[nn < E8_N_FRAC * _nanmedian_windows(nn, half)] |= BIT_FEWN
    sw = df["wing_swapped"].astype(bool).to_numpy() if "wing_swapped" in df else np.zeros(n, bool)
    sw3 = sw.copy()
    sw3[1:] |= sw[:-1]
    sw3[:-1] |= sw[1:]
    bits[sw3] |= BIT_SWAP
    span = df[[f"span_{s}_{c}" for c in "xyz"]].to_numpy(float)
    d = _angle_deg(span[:-1], span[1:])
    bits[_jump_bracket(d, period)] |= BIT_JUMP
    return bits


# ---------------------------------------------------------------- 组装
def compute_wing_qc(df: pd.DataFrame, fps: float, trusted: np.ndarray) -> tuple[dict, pd.DataFrame, int]:
    """-> ({side: {"theta_mask", "eta_mask"}}（给 run.smooth_wing_columns）, QC 列, 周期 T)。"""
    n = len(df)
    period = segment_period(df, fps, trusted)
    span_angle = _angle_deg(df[[f"span_L_{c}" for c in "xyz"]].to_numpy(float),
                            df[[f"span_R_{c}" for c in "xyz"]].to_numpy(float))
    cols: dict[str, np.ndarray] = {}
    qc: dict[str, dict] = {}
    for s in ("L", "R"):
        masked = df[f"wing_masked_{s}"].astype(bool).to_numpy() if f"wing_masked_{s}" in df else np.zeros(n, bool)
        ign = ~trusted | masked
        ang = {a: df[f"{a}_{s}"].to_numpy(float) for a in ANGLES}
        res = local_harmonic_residuals(ang, ign, period)
        bits = evidence_bits(df, s, period, span_angle)
        masks = {}
        for a in GATED:
            base = ~ign & np.isfinite(ang[a])
            rmin = np.where(res["rev"], R_MIN_REV[a], R_MIN_MID[a])
            with np.errstate(invalid="ignore"):
                big = (res[f"z_{a}"] > Z_MIN) & (np.abs(res[f"r_{a}"]) > rmin)
            masks[a] = base & (bits != 0) & big
            cols[f"qc_mask_{a}_{s}"] = masks[a]
            cols[f"qc_z_{a}_{s}"] = res[f"z_{a}"]
            cols[f"qc_r_{a}_{s}"] = res[f"r_{a}"]
        qc[s] = {"theta_mask": masks["theta"], "eta_mask": masks["eta"]}
        cols[f"qc_evid_{s}"] = bits
        cols[f"qc_rev_{s}"] = res["rev"]
        cols[f"qc_Tloc_{s}"] = res["Tloc"]
    cols["qc_period"] = np.full(n, period, dtype=np.int64)
    return qc, pd.DataFrame(cols, index=df.index)[qc_columns()], period
