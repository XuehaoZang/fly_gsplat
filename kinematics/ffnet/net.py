"""GaussNet：高斯 -> 5100 个有序表面点 + 逐高斯 4 类（body / wing_L / wing_R / floater）+ 6 个辅助翅角。

结构沿用 Lang Qin FFGS（origin/synth-trained:synth_trained/ffgs/model.py）的 3D 部分：
  体素化（voxelize：高斯 3σ 椭球 -> G³ 体素，10 通道）-> 3D 编码器（逐级 /2，每级留作特征层）-> fc -> 全局 h
  -> 粗点头（偏置 = 训练集平均形状）-> 逐点解码器 n_dec 步（各特征层三线性采样 + h + 点身份嵌入 + 点坐标 + 最近 k 个
     输入高斯的局部特征 -> MLP -> 位移）。
  分类头：每个高斯 [特征层采样, h, 自身协方差/不透明度, 最近预测点的相对位置/距离/身份嵌入] -> 4 类。
  角度头只作训练辅助，不交付。
单位：坐标 cm，相对立方体中心，实验室系（+z 朝上）；协方差 (100 µm)²。
权重文件（torch.save 的 dict）：model（state_dict）、mean_points、args（grid, side_cm, sub, n_dec, knn 等）；
train.py 的 best.pt 另含优化器状态，load_model 两种都能读。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CH = 10


def _offsets(R: int, device) -> torch.Tensor:
    r = torch.arange(-R, R + 1, device=device)
    return torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)


def cov6_to_mat(c: torch.Tensor) -> torch.Tensor:
    xx, yy, zz, xy, xz, yz = c.unbind(-1)
    return torch.stack([torch.stack([xx, xy, xz], -1), torch.stack([xy, yy, yz], -1), torch.stack([xz, yz, zz], -1)], -2)


@torch.no_grad()
def voxelize(pos: torch.Tensor, cov: torch.Tensor, op: torch.Tensor, bidx: torch.Tensor, B: int, G: int,
             side: float, k: int = 2, r_max: int = 6, chunk: int = 6000) -> tuple[torch.Tensor, dict]:
    """pos (M,3) cm 相对立方体中心；cov (M,6) (100 µm)²；op (M,)；bidx (M,) 样本号 -> (B, N_CH, G, G, G)。"""
    dev = pos.device
    D = side / (G - 1)
    d = D / k
    F = G * k
    lo = -side / 2 - D / 2  # 子格网格的起点（体素 0 覆盖子格 0..k-1）
    covm = cov6_to_mat(cov) * 1e-4 / (d * d)  # -> 子格单位²
    covm = covm + 1e-4 * torch.eye(3, device=dev)  # 数值正则（~0.75 µm）
    inv = torch.linalg.inv(covm)
    smax = torch.linalg.eigvalsh(covm)[:, -1].clamp(min=0).sqrt()  # 子格单位
    need = torch.ceil(3 * smax).long()
    need = need.clamp(min=1)
    trunc = float((need > r_max).float().mean().item()) if need.numel() else 0.0
    order = torch.argsort(need)  # 按大小分块，每块用自己的 R（小高斯不测大邻域）
    need_s = need[order].cpu()
    R_used = 0
    u0_all = (pos - lo) / d  # 子格坐标（连续）
    n_f = B * F ** 3
    occ = torch.zeros(n_f, device=dev)
    field = torch.zeros(n_f, device=dev)
    mass = torch.zeros(n_f, device=dev)
    mcov = torch.zeros(n_f, 6, device=dev)
    s = 0
    M = pos.shape[0]
    while s < M:
        R = int(min(r_max, need_s[s].item()))
        O = (2 * R + 1) ** 3
        m_max = max(256, int(chunk * 2197 / O))  # 每块的测试数大致恒定
        # 本块 = 从 s 起 need ≤ R 的高斯（R = r_max 时取到底），最多 m_max 个
        hi = M if R >= r_max else int(torch.searchsorted(need_s, torch.tensor(R), right=True).item())
        e_idx = order[s:min(hi, s + m_max)]
        s += e_idx.numel()
        R_used = max(R_used, R)
        off = _offsets(R, dev)
        u0 = u0_all[e_idx]
        idx = torch.floor(u0).long()[:, None, :] + off[None]  # (m,O,3)
        rel = idx.float() + 0.5 - u0[:, None, :]
        d2 = torch.einsum("moi,mij,moj->mo", rel, inv[e_idx], rel)
        inside = ((idx >= 0) & (idx < F)).all(-1)
        hit = (d2 <= 9.0) & inside
        centre = (off == 0).all(-1)  # 中心子格总算命中（小高斯）
        hit[:, centre] |= inside[:, centre]
        w = torch.where(hit, torch.exp(-0.5 * d2.clamp(max=80.0)), torch.zeros_like(d2))
        wn = w / w.sum(1, keepdim=True).clamp(min=1e-30)
        a = op[e_idx, None]
        flat = ((bidx[e_idx, None] * F + idx[..., 2]) * F + idx[..., 1]) * F + idx[..., 0]
        rows = hit.nonzero(as_tuple=True)
        fh = flat[rows]
        occ.index_fill_(0, fh, 1.0)
        field.index_add_(0, fh, (a * w)[rows])
        mm = (a * wn)[rows]
        mass.index_add_(0, fh, mm)
        mcov.index_add_(0, fh, mm[:, None] * cov[e_idx][rows[0]])
    R = R_used
    shp = (B, 1, F, F, F)
    pool = lambda x: torch.nn.functional.avg_pool3d(x, k)  # noqa: E731
    occ_v = pool(occ.reshape(shp))
    field_v = pool(field.reshape(shp))
    mass_v = pool(mass.reshape(shp)) * k ** 3
    mcov_v = pool(mcov.reshape(B, F, F, F, 6).permute(0, 4, 1, 2, 3)) * k ** 3
    cov_v = mcov_v / mass_v.clamp(min=1e-6)
    # 高斯中心计数（体素级，最近体素中心）
    j = torch.round((pos + side / 2) / D).long()
    ok = ((j >= 0) & (j < G)).all(-1)
    cnt = torch.zeros(B * G ** 3, device=dev)
    fl = ((bidx * G + j[:, 2]) * G + j[:, 1]) * G + j[:, 0]
    cnt.index_add_(0, fl[ok], torch.ones(int(ok.sum()), device=dev))
    vol = torch.cat([occ_v, torch.log1p(field_v), torch.log1p(mass_v), cov_v, torch.log1p(cnt.reshape(B, 1, G, G, G))], 1)
    return vol, dict(R=R, trunc=trunc, outside=float(1 - ok.float().mean().item()))


def conv3d_block(cin, cout, stride):
    return nn.Sequential(nn.Conv3d(cin, cout, 3, stride=stride, padding=1), nn.BatchNorm3d(cout), nn.ReLU(inplace=True))


def mlp(sizes, zero_last=False):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU(inplace=True)]
    layers = layers[:-1]
    m = nn.Sequential(*layers)
    if zero_last:
        with torch.no_grad():
            m[-1].weight.zero_(); m[-1].bias.zero_()
    return m


class GaussNet(nn.Module):
    def __init__(self, mean_points: torch.Tensor, grid: int = 32, side_cm: float = 0.7, sub: int = 2, hidden: int = 1024,
                 n_dec: int = 3, embed_dim: int = 32, refine_hidden: int = 256, knn: int = 8, n_cls: int = 4):
        super().__init__()
        self.grid, self.side, self.sub, self.knn = grid, side_cm, sub, knn
        P = mean_points.shape[0]
        self.n_points = P
        chans = [64, 64, 128, 128] + ([128] if grid > 32 else [])
        blocks, cin = [], N_CH
        for i, c in enumerate(chans):
            blocks.append(conv3d_block(cin, c, 1 if i == 0 else 2)); cin = c
        self.enc3d = nn.ModuleList(blocks)
        g_last = grid
        for _ in chans[1:]:
            g_last = (g_last + 1) // 2
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(chans[-1] * g_last ** 3, hidden), nn.ReLU(inplace=True), nn.Dropout(0.1))
        self.head_points = nn.Linear(hidden, P * 3)
        self.head_angles = nn.Linear(hidden, 6)
        self.head_conf = nn.Linear(hidden, 1)  # 12-23：预测该帧 log10(平均点误差 mm)，交付时作置信度/崩溃标记
        with torch.no_grad():
            self.head_points.weight.mul_(0.01)
            self.head_points.bias.copy_(mean_points.reshape(-1).float())
        lvl = sum(chans)
        self.point_embed = nn.Parameter(torch.randn(P, embed_dim) * 0.02)
        self.global_proj = nn.Linear(hidden, 128)
        self.g_proj = nn.Linear(chans[0], 32)  # 0 级体素特征 -> 每高斯 32 维（给邻域特征用）
        self.nb_mlp = mlp([12 + 32, 64, 64])
        in_dim = lvl + 128 + embed_dim + 3 + 128
        self.refiners = nn.ModuleList([mlp([in_dim, refine_hidden, refine_hidden, 3], zero_last=True) for _ in range(n_dec)])
        self.cls = mlp([lvl + 128 + 7 + 4 + embed_dim, 256, 128, n_cls])

    # --- 采样 ---
    def sample_levels(self, levels, pts):
        """同 FFGS.sample_levels：pts (B,P,3) cm -> (B,P,ΣC)。"""
        G, s = self.grid, self.side
        out = []
        for lvl, v in enumerate(levels):
            Gl = v.shape[-1]
            step = 2 ** lvl  # stride-2 conv（k3,p1）：第 l 级第 i 格中心 = 0 级体素 i·2^l
            j = (pts + s / 2) * (G - 1) / s / step
            u = -1.0 + 2.0 * j / max(Gl - 1, 1)
            f = F.grid_sample(v, u[:, None, None], mode="bilinear", padding_mode="border", align_corners=True)
            out.append(f[:, :, 0, 0].transpose(1, 2))
        return torch.cat(out, -1)

    def neighbours(self, pts, g):
        """pts (B,P,3)；g = dict(pos (B,M,3), cov (B,M,6), op (B,M), mask (B,M), inv (B,M,3,3), feat (B,M,32))
        -> (B,P,128) 最近 k 个高斯的 max+mean 聚合特征。"""
        with torch.no_grad():
            dist = torch.cdist(pts.detach(), g["pos"])
            dist = dist.masked_fill(~g["mask"][:, None, :], 1e3)
            idx = dist.topk(self.knn, dim=-1, largest=False).indices  # (B,P,k)
        B, P, k = idx.shape
        gather = lambda t: torch.gather(t, 1, idx.reshape(B, P * k, *([1] * (t.dim() - 2))).expand(-1, -1, *t.shape[2:])).reshape(B, P, k, *t.shape[2:])  # noqa: E731
        gp, gc, go, gi, gf = gather(g["pos"]), gather(g["cov"]), gather(g["op"]), gather(g["inv"]), gather(g["feat"])
        rel = (gp - pts[:, :, None]) / 0.01  # 100 µm 单位
        dn = rel.norm(dim=-1, keepdim=True)
        md = torch.einsum("bpki,bpkij,bpkj->bpk", rel, gi, rel)[..., None]
        x = torch.cat([rel, gc, go[..., None], dn, torch.log1p(md.clamp(min=0, max=1e4)), gf], -1)
        h = self.nb_mlp(x)
        return torch.cat([h.max(2).values, h.mean(2)], -1)

    def forward(self, batch: dict) -> dict:
        B = batch["B"]
        vol, vstats = voxelize(batch["pos"], batch["cov"], batch["op"], batch["bidx"], B, self.grid, self.side, self.sub)
        levels, z = [], vol
        for blk in self.enc3d:
            z = blk(z); levels.append(z)
        h = self.fc(z)
        pts = self.head_points(h).reshape(B, self.n_points, 3)
        out = {"points_coarse": pts}
        g = batch["g"]
        g["feat"] = self.g_proj(self.sample_levels(levels[:1], g["pos"]))
        gproj = self.global_proj(h)
        gP = gproj[:, None].expand(-1, self.n_points, -1)
        emb = self.point_embed[None].expand(B, -1, -1)
        for ref in self.refiners:
            feats = torch.cat([self.sample_levels(levels, pts), gP, emb, pts, self.neighbours(pts, g)], -1)
            pts = pts + ref(feats)
        out["points"] = pts
        # 分类：每个高斯
        with torch.no_grad():
            pd = pts.detach()
            dd = torch.cdist(g["pos"], pd)
            nn_d, nn_i = dd.min(-1)  # (B,M)
        near = torch.gather(pd, 1, nn_i[..., None].expand(-1, -1, 3))
        rel = (g["pos"] - near) / 0.01
        e = torch.gather(self.point_embed[None].expand(B, -1, -1), 1, nn_i[..., None].expand(-1, -1, self.point_embed.shape[1]))
        cf = torch.cat([self.sample_levels(levels, g["pos"]), gproj[:, None].expand(-1, g["pos"].shape[1], -1),
                        g["cov"], g["op"][..., None], rel, (nn_d / 0.01)[..., None], e], -1)
        out["logits"] = self.cls(cf)
        out["angles"] = self.head_angles(h) * 90.0
        out["log_err"] = self.head_conf(h)[:, 0]
        out["vstats"] = vstats
        return out


def load_model(weights: Path, dev) -> GaussNet:
    ck = torch.load(weights, map_location=dev)
    a = ck["args"]
    m = GaussNet(ck["mean_points"], grid=a["grid"], side_cm=a["side_cm"], sub=a["sub"], n_dec=a["n_dec"], knn=a["knn"]).to(dev)
    missing, unexpected = m.load_state_dict(ck["model"], strict=False)
    assert not unexpected and all(k.startswith("head_conf.") for k in missing), (missing, unexpected)  # v2 权重没有置信头
    m.canon = bool(a.get("canon", False))  # A 路线权重：输入要先 canon_frame，输出转回
    m.eval()
    return m


def collate(items: list[dict]) -> dict:
    """样本 dict(pos, cov, op[, lab, pts, ang, aux_ok]) 列表 -> 批（训练键缺省时只给推理需要的部分）。"""
    B = len(items)
    M = max(len(it["pos"]) for it in items)
    out = dict(B=B)
    out["pos"] = torch.from_numpy(np.concatenate([it["pos"] for it in items]))
    out["cov"] = torch.from_numpy(np.concatenate([it["cov"] for it in items]))
    out["op"] = torch.from_numpy(np.concatenate([it["op"] for it in items]))
    out["bidx"] = torch.cat([torch.full((len(it["pos"]),), b, dtype=torch.long) for b, it in enumerate(items)])
    pp = torch.full((B, M, 3), 10.0); pc = torch.zeros(B, M, 6); po = torch.zeros(B, M); pm = torch.zeros(B, M, dtype=torch.bool)
    pl = torch.full((B, M), -100, dtype=torch.long)
    for b, it in enumerate(items):
        n = len(it["pos"])
        pp[b, :n] = torch.from_numpy(it["pos"]); pc[b, :n] = torch.from_numpy(it["cov"]); po[b, :n] = torch.from_numpy(it["op"])
        pm[b, :n] = True
        if "lab" in it:
            pl[b, :n] = torch.from_numpy(it["lab"])
    out["g"] = dict(pos=pp, cov=pc, op=po, mask=pm)
    if "pts" in items[0]:
        out["lab"] = pl
        out["pts"] = torch.from_numpy(np.stack([it["pts"] for it in items]))
        out["ang"] = torch.from_numpy(np.stack([it["ang"] for it in items]))
        out["aux_ok"] = torch.tensor([it["aux_ok"] for it in items])
    if "R" in items[0]:
        out["R"] = torch.from_numpy(np.stack([it["R"] for it in items]))
    return out


def to_device(batch: dict, dev) -> dict:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(dev, non_blocking=True)
        elif isinstance(v, dict):
            out[k] = {kk: vv.to(dev, non_blocking=True) for kk, vv in v.items()}
        else:
            out[k] = v
    g = out["g"]
    g["inv"] = torch.linalg.inv(cov6_to_mat(g["cov"]) + 1e-3 * torch.eye(3, device=dev))  # (100 µm)² 单位，正则 ~3 µm
    return out
