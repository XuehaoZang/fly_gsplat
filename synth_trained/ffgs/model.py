"""v1 model: four silhouette crops -> ordered surface points + wing angles + root pose.

    crops (B, 4, S, S) in [0, 1] with 1 = fly
      -> shared 2D CNN per view (S/4 x S/4 feature maps)
      -> features and raw occupancy back-projected with the known calibration into a G^3 voxel
         cube centred on the triangulated silhouette centroid (a learned visual hull)
      -> 3D CNN -> global feature
      -> linear heads: P x 3 point offsets (cm, relative to the cube centre), 6 wing angles
         (deg / 90), root position (cm), root quaternion (normalised)

The point head's bias is initialised with the mean training shape, so the network starts from
the average fly and learns per-frame deformations.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv2d_block(cin: int, cout: int, stride: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def conv3d_block(cin: int, cout: int, stride: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv3d(cin, cout, 3, stride=stride, padding=1), nn.BatchNorm3d(cout), nn.ReLU(inplace=True))


class FFGS(nn.Module):
    def __init__(self, n_points: int, mean_points: torch.Tensor, grid: int = 32, side_cm: float = 0.7,
                 feat: int = 32, hidden: int = 1024, in_channels: int = 1, features: str = "cnn",
                 prior_channels: int = 0, prior_residual: bool = False, window: int = 1,
                 point_decoder: int = 0, embed_dim: int = 32, refine_hidden: int = 256,
                 gauss_head: bool = False, gauss_scale_cm: float = 0.006, stem: int = 0,
                 angle_head: str = "linear", enc2d: str = "base", angle_grad: str = "all",
                 angle_aux: bool = False):
        """features: "cnn" = 2D CNN features + raw occupancy back-projected; "hull" = only the raw
        input channels back-projected (a learned visual hull, nothing image-specific to overfit).
        prior_channels > 0 adds a voxel volume built from a prior point estimate (e.g. the previous
        frame's prediction, one occupancy channel per part group), concatenated to the volume input.
        prior_residual=True makes the point head predict a correction to a base shape: the prior points
        when given (per sample, prior_mask), otherwise the training-set mean shape. Without it the head
        predicts absolute points, and t_prior showed it cannot exploit the prior volume at all.
        gauss_head=True (needs point_decoder > 0) turns every labelled point into a full Gaussian: a shared MLP
        on the point's final features predicts its colour, anisotropic scale, rotation and opacity (outputs
        g_colors, g_scales, g_quats, g_opacities); at initialisation every Gaussian is the isotropic
        gauss_scale_cm blob with opacity 0.9 that the fixed-splat rendering loss uses.
        stem > 0 puts that many stride-2 blocks in front of the 2D encoder, for inputs at a higher pixel
        density: with the 2x colour input (512 px) and stem=1 the feature maps are 64 x 64 again, one cell = 4
        pixels of the real cameras, receptive field 43 input px = 0.91 mm (1x models: 21 px = 0.89 mm).
        angle_head: "linear" = one linear layer on the global feature (v1). "geo" (needs point_decoder > 0) = the
        six wing angles measured on the network's own final points (ffgs.kinematics, no gradient into the
        points) plus a correction that an MLP predicts from the global feature, the features pooled over the
        points of thorax, left wing and right wing, and the measured angles; the correction starts at zero, so
        the head starts as the measurement. Outputs `angles` (measurement + correction) and `angles_geo`.
        angle_grad (geo head only) says where the angle loss may send its gradient: "all" = into the encoders
        through the pooled local features and the global feature (v19: angle head 3.82 -> 1.91 deg, but the
        points got 11% worse); "global" = through the global feature only; "none" = nowhere, the head only
        reads the network out.
        angle_aux (geo head only): the linear head on the global feature is kept as an auxiliary output
        `angles_aux` with its own loss, so the encoders get the angle supervision they had with the linear head.
        enc2d: "base" = 5 conv blocks, 16-32 channels, receptive field 21 px (0.033 M parameters); "wide" = 7
        blocks, 32-128 channels, receptive field 37 px (0.46 M parameters); both stride 4, `feat` channels out."""
        super().__init__()
        self.n_points = n_points
        self.grid = grid
        self.side_cm = side_cm
        self.feat = feat
        self.in_channels = in_channels
        self.features = features
        self.prior_channels = prior_channels
        self.prior_residual = prior_residual
        self.window = int(window)
        self.point_decoder = int(point_decoder)
        self.gauss_head = bool(gauss_head)
        self.gauss_scale_cm = float(gauss_scale_cm)
        self.stem = int(stem)
        self.angle_head = str(angle_head)
        self.enc2d_kind = str(enc2d)
        self.angle_grad = str(angle_grad)
        self.angle_aux = bool(angle_aux) and self.angle_head == "geo"
        if self.angle_grad not in ("all", "global", "none"):
            raise ValueError(f"angle_grad {angle_grad!r}")
        if self.angle_head not in ("linear", "geo") or self.enc2d_kind not in ("base", "wide"):
            raise ValueError(f"angle_head {angle_head!r} / enc2d {enc2d!r}")
        if self.angle_head == "geo" and not self.point_decoder:
            raise ValueError("angle_head 'geo' needs the per-point decoder (point_decoder > 0)")
        if self.gauss_head and not self.point_decoder:
            raise ValueError("gauss_head needs the per-point decoder (point_decoder > 0)")
        if features == "cnn":
            stem_blocks = [conv2d_block(in_channels if k == 0 else 16, 16, 2) for k in range(self.stem)]
            cin = 16 if self.stem else in_channels
            if self.enc2d_kind == "wide":
                body = [conv2d_block(cin, 32, 1), conv2d_block(32, 64, 2), conv2d_block(64, 64, 1),
                        conv2d_block(64, 128, 2), conv2d_block(128, 128, 1), conv2d_block(128, 128, 1),
                        conv2d_block(128, feat, 1)]
            else:
                body = [conv2d_block(cin, 16, 1), conv2d_block(16, 32, 2), conv2d_block(32, 32, 1),
                        conv2d_block(32, feat, 2), conv2d_block(feat, feat, 1)]
            self.enc2d = nn.Sequential(*stem_blocks, *body)
            vol_channels = 4 * feat + 4
        else:
            self.enc2d = None
            vol_channels = 4 * in_channels
        vol_channels = vol_channels * self.window + prior_channels
        self.enc3d = nn.Sequential(
            conv3d_block(vol_channels, 64, 1), conv3d_block(64, 64, 2),     # 32 -> 16
            conv3d_block(64, 128, 2),                                          # -> 8
            conv3d_block(128, 128, 2),                                         # -> 4
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(128 * (grid // 8) ** 3, hidden), nn.ReLU(inplace=True),
                                nn.Dropout(0.1))
        self.head_points = nn.Linear(hidden, n_points * 3)
        if self.angle_head == "linear" or self.angle_aux:
            self.head_angles = nn.Linear(hidden, 6)
        self.head_root_pos = nn.Linear(hidden, 3)
        self.head_root_quat = nn.Linear(hidden, 4)
        with torch.no_grad():
            self.head_points.weight.mul_(0.01)
            if prior_residual:
                self.head_points.bias.zero_()
            else:
                self.head_points.bias.copy_(mean_points.reshape(-1).float())
            self.head_root_quat.bias.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0]))
        if self.point_decoder:
            # per-point refinement: each point samples the multi-scale 3D features and the pixel-aligned 2D
            # features at its current position, adds its own identity embedding, the global feature and its
            # position, and a shared MLP predicts a displacement; repeated point_decoder times
            self.point_embed = nn.Parameter(torch.randn(n_points, embed_dim) * 0.02)
            self.global_proj = nn.Linear(hidden, 128)
            in_dim = 64 + 64 + 128 + 128 + 128 + embed_dim + 3
            if features == "cnn":
                in_dim += 4 * feat
            self.refiners = nn.ModuleList()
            for _ in range(self.point_decoder):
                mlp = nn.Sequential(nn.Linear(in_dim, refine_hidden), nn.ReLU(inplace=True),
                                    nn.Linear(refine_hidden, refine_hidden), nn.ReLU(inplace=True),
                                    nn.Linear(refine_hidden, 3))
                with torch.no_grad():  # start as the identity refinement
                    mlp[-1].weight.zero_()
                    mlp[-1].bias.zero_()
                self.refiners.append(mlp)
            if self.gauss_head:  # colour 3, log-scale offset 3, quaternion 4, opacity logit 1
                self.gauss_mlp = nn.Sequential(nn.Linear(in_dim, refine_hidden), nn.ReLU(inplace=True),
                                               nn.Linear(refine_hidden, refine_hidden), nn.ReLU(inplace=True),
                                               nn.Linear(refine_hidden, 11))
                with torch.no_grad():
                    self.gauss_mlp[-1].weight.zero_()
                    self.gauss_mlp[-1].bias.copy_(torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.1972]))
        if prior_residual:
            self.register_buffer("mean_points_buf", mean_points.float().reshape(n_points, 3).clone())
        lin = torch.linspace(-side_cm / 2, side_cm / 2, grid)
        gz, gy, gx = torch.meshgrid(lin, lin, lin, indexing="ij")  # index order (z, y, x) -> volume (D, H, W)
        self.register_buffer("voxels", torch.stack([gx, gy, gz], -1).reshape(-1, 3), persistent=False)  # (G^3, 3)
        if self.angle_head == "geo":  # created last: every module above starts as in a linear-head model
            from .kinematics import WingKinematics
            kin = WingKinematics(torch.device("cpu"))
            self.kin_parts = ("thorax", "wing_left", "wing_right")
            for part in self.kin_parts:
                self.register_buffer(f"kin_index_{part}", torch.nonzero(kin.masks[part])[:, 0], persistent=False)
                self.register_buffer(f"kin_canon_{part}", kin.canon[part], persistent=False)
            for part in ("wing_left", "wing_right"):
                self.register_buffer(f"kin_Rq_{part}", kin.Rq[part], persistent=False)
            local = 64 + 64 + 128 + 128 + (4 * feat if features == "cnn" else 0)
            self.angle_mlp = nn.Sequential(nn.Linear(hidden + 3 * local + 6, 512), nn.ReLU(inplace=True),
                                           nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Linear(256, 6))
            with torch.no_grad():  # start as the measurement
                self.angle_mlp[-1].weight.zero_()
                self.angle_mlp[-1].bias.zero_()

    def project(self, X: torch.Tensor, Kc: torch.Tensor, R: torch.Tensor, t: torch.Tensor, size: int):
        """X (B, N, 3) world cm; Kc/R/t (B, 4, ...) -> normalised grid coords (B*4, N, 1, 2), depth (B, 4, N)."""
        Xc = torch.einsum("bcij,bnj->bcni", R, X) + t[:, :, None, :]  # (B, 4, N, 3)
        z = Xc[..., 2].clamp(min=1e-6)
        u = Kc[:, :, 0, 0, None] * Xc[..., 0] / z + Kc[:, :, 0, 2, None]
        v = Kc[:, :, 1, 1, None] * Xc[..., 1] / z + Kc[:, :, 1, 2, None]
        gxn = u / size * 2.0 - 1.0
        gyn = v / size * 2.0 - 1.0
        grid = torch.stack([gxn, gyn], -1)  # (B, 4, N, 2)
        B, C, N, _ = grid.shape
        return grid.reshape(B * C, N, 1, 2), z

    def voxelize_points(self, points_rel: torch.Tensor, channel: torch.Tensor, n_channels: int) -> torch.Tensor:
        """points_rel (B, P, 3) cm relative to the cube centre, channel (P,) long -> occupancy (B, C, G, G, G)
        on the same grid as `self.voxels` (nearest voxel, clamped to 1)."""
        B, P, _ = points_rel.shape
        G = self.grid
        idx = torch.round((points_rel + self.side_cm / 2) * (G - 1) / self.side_cm).long()  # (B, P, 3) as (x, y, z)
        inside = ((idx >= 0) & (idx < G)).all(-1)
        idx = idx.clamp(0, G - 1)
        flat = idx[..., 2] * G * G + idx[..., 1] * G + idx[..., 0]  # volume layout (z, y, x)
        flat = flat + channel[None, :] * G * G * G
        vol = torch.zeros(B, n_channels * G * G * G, device=points_rel.device, dtype=points_rel.dtype)
        vol.scatter_add_(1, flat, inside.to(points_rel.dtype))
        return vol.clamp(max=1.0).reshape(B, n_channels, G, G, G)

    def forward(self, inp: torch.Tensor, Kc: torch.Tensor, R: torch.Tensor, t: torch.Tensor,
                centre: torch.Tensor, prior_vol: torch.Tensor | None = None,
                prior_points: torch.Tensor | None = None, prior_mask: torch.Tensor | None = None) -> dict:
        """inp (B, 4, C_in, S, S) network input (see ffgs.inputs), 1 = fly; prior_vol (B, prior_channels,
        G, G, G) optional prior occupancy (zeros = no prior)."""
        if inp.dim() == 4:  # (B, 4, S, S) single-channel convenience
            inp = inp[:, :, None]
        W = 1
        if inp.dim() == 6:  # (B, W, 4, C_in, S, S) time window: every frame is back-projected into the
            B0, W = inp.shape[:2]  # voxel cube of the CURRENT frame (same centre), then stacked on channels
            inp = inp.reshape(B0 * W, *inp.shape[2:])
            Kc = Kc.reshape(B0 * W, *Kc.shape[2:])
            R = R.repeat_interleave(W, 0)
            t = t.repeat_interleave(W, 0)
            centre_w = centre.repeat_interleave(W, 0)
        else:
            centre_w = centre
        B, C, Cin, S, _ = inp.shape
        x = inp.reshape(B * C, Cin, S, S)
        X = centre_w[:, None, :] + self.voxels[None]  # (B, G^3, 3)
        grid, _ = self.project(X, Kc, R, t, S)
        G = self.grid
        if self.features == "cnn":
            f2d = self.enc2d(x)  # (B*4, feat, S/4, S/4), or S/8 with one stem block
            sampled = F.grid_sample(f2d, grid, mode="bilinear", padding_mode="zeros", align_corners=False)  # (B*4, feat, G^3, 1)
            occ = F.grid_sample(x[:, :1], grid, mode="bilinear", padding_mode="zeros", align_corners=False)  # (B*4, 1, G^3, 1)
            vol = torch.cat([sampled.reshape(B, C * self.feat, G, G, G), occ.reshape(B, C, G, G, G)], 1)
        else:
            occ = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)  # (B*4, Cin, G^3, 1)
            vol = occ.reshape(B, C * Cin, G, G, G)
        if W > 1:
            vol = vol.reshape(B // W, W * vol.shape[1], G, G, G)
            B = B // W
        if self.prior_channels:
            if prior_vol is None:
                prior_vol = torch.zeros(B, self.prior_channels, G, G, G, device=vol.device, dtype=vol.dtype)
            vol = torch.cat([vol, prior_vol], 1)
        levels = []
        z = vol
        for block in self.enc3d:
            z = block(z)
            levels.append(z)
        h = self.fc(z)
        points = self.head_points(h).reshape(B, self.n_points, 3)
        if self.prior_residual:
            base = self.mean_points_buf[None].expand(B, -1, -1)
            if prior_points is not None and prior_mask is not None:
                base = torch.where(prior_mask[:, None, None], prior_points, base)
            points = base + points
        out = {}
        if self.point_decoder:
            f2d_c = None
            if self.features == "cnn":
                f2d_c = f2d.reshape(B, W, C, *f2d.shape[1:])[:, W // 2]  # current frame (B, 4, feat, h, w)
            Kc_c = Kc.reshape(B, W, C, 3, 3)[:, W // 2]
            R_c = R.reshape(B, W, *R.shape[1:])[:, 0]
            t_c = t.reshape(B, W, *t.shape[1:])[:, 0]
            out["points_coarse"] = points
            gproj = self.global_proj(h)[:, None, :].expand(-1, self.n_points, -1)
            emb = self.point_embed[None].expand(B, -1, -1)
            for mlp in self.refiners:
                feats = [self.sample_levels(levels, points), gproj, emb, points]
                if f2d_c is not None:
                    feats.append(self.sample_pixels(f2d_c, points, centre, Kc_c, R_c, t_c, S))
                points = points + mlp(torch.cat(feats, -1))
            if self.gauss_head:
                pd = points.detach()  # the attributes read the features at the final positions
                feats = [self.sample_levels(levels, pd), gproj, emb, pd]
                if f2d_c is not None:
                    feats.append(self.sample_pixels(f2d_c, pd, centre, Kc_c, R_c, t_c, S))
                g = self.gauss_mlp(torch.cat(feats, -1))
                out["g_colors"] = torch.sigmoid(g[..., 0:3])
                out["g_scales"] = self.gauss_scale_cm * torch.exp(g[..., 3:6].clamp(-2.5, 2.5))
                out["g_quats"] = F.normalize(g[..., 6:10], dim=-1)
                out["g_opacities"] = torch.sigmoid(g[..., 10])
        if self.angle_head == "geo":
            angles, out["angles_geo"] = self.angles_from_points(points, h, levels, f2d_c, centre, Kc_c, R_c, t_c, S)
            if self.angle_aux:
                out["angles_aux"] = self.head_angles(h) * 90.0
        else:
            angles = self.head_angles(h) * 90.0
        root_pos = self.head_root_pos(h)
        root_quat = F.normalize(self.head_root_quat(h), dim=-1)
        out.update({"points": points, "angles": angles, "root_pos": root_pos, "root_quat": root_quat, "feature": h})
        return out

    def angles_from_points(self, points, h, levels, f2d_c, centre, Kc_c, R_c, t_c, S):
        """Angle head "geo": measurement on the final points + learned correction; returns both (B, 6) in degrees.
        Nothing here sends a gradient into the points: the measurement is detached (an angle loss that can move
        the thorax points learns to counter-rotate the thorax, journal 2026-09-25) and the features are sampled
        at detached positions, so the head trains the shared encoders through the features only."""
        from .kinematics import WingKinematics
        pd = points.detach()
        masks, n = {}, 0
        index = torch.cat([getattr(self, f"kin_index_{part}") for part in self.kin_parts])
        for part in self.kin_parts:
            k = getattr(self, f"kin_index_{part}").numel()
            masks[part] = torch.zeros(index.numel(), dtype=torch.bool, device=pd.device)
            masks[part][n:n + k] = True
            n += k
        sub = pd[:, index]  # thorax, left wing, right wing points, in this order
        kin = WingKinematics.from_tensors(masks, {part: getattr(self, f"kin_canon_{part}") for part in self.kin_parts},
                                          {part: getattr(self, f"kin_Rq_{part}") for part in ("wing_left", "wing_right")})
        with torch.no_grad():
            geo = torch.nan_to_num(kin.angles(sub.float())[0], nan=0.0, posinf=0.0, neginf=0.0)
        with torch.set_grad_enabled(self.angle_grad == "all" and torch.is_grad_enabled()):
            local = [self.sample_levels(levels, sub)]
            if f2d_c is not None:
                local.append(self.sample_pixels(f2d_c, sub, centre, Kc_c, R_c, t_c, S))
            local = torch.cat(local, -1)  # (B, n_sub, 384 [+ 4 feat])
            pooled = [local[:, masks[part]].mean(1) for part in self.kin_parts]
        if self.angle_grad == "none":
            h = h.detach()
        return geo + 90.0 * self.angle_mlp(torch.cat([h, *pooled, geo / 90.0], -1)), geo

    def sample_levels(self, levels: list, points: torch.Tensor) -> torch.Tensor:
        """Trilinear samples of every 3D encoder level at the points (B, P, 3) cm relative to the cube centre.
        Level l has G/2^l cells whose centres sit at the level-0 voxel centres 0, 2^l, 2*2^l, ..."""
        G, s = self.grid, self.side_cm
        feats = []
        for lvl, v in enumerate(levels):
            Gl = v.shape[-1]
            step = G // Gl  # 1, 2, 4, 8 level-0 voxels per cell
            j = (points + s / 2) * (G - 1) / (s * step)  # fractional cell index on this level
            u = -1.0 + 2.0 * j / max(Gl - 1, 1)
            grid = u[:, None, None]  # (B, 1, 1, P, 3), order (x, y, z) -> (W, H, D)
            f = F.grid_sample(v, grid, mode="bilinear", padding_mode="border", align_corners=True)
            feats.append(f[:, :, 0, 0].transpose(1, 2))  # (B, P, C_l)
        return torch.cat(feats, -1)

    def sample_pixels(self, f2d: torch.Tensor, points: torch.Tensor, centre: torch.Tensor, Kc: torch.Tensor,
                      R: torch.Tensor, t: torch.Tensor, S: int) -> torch.Tensor:
        """Pixel-aligned 2D features of the current frame at each point's projection in the 4 views."""
        B, C = f2d.shape[:2]
        grid, _ = self.project(centre[:, None, :] + points, Kc, R, t, S)  # (B*4, P, 1, 2)
        f = F.grid_sample(f2d.reshape(B * C, *f2d.shape[2:]), grid, mode="bilinear", padding_mode="zeros",
                          align_corners=False)  # (B*4, feat, P, 1)
        return f[..., 0].reshape(B, C * f.shape[1], -1).transpose(1, 2)  # (B, P, 4*feat)
