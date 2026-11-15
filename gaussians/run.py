"""第 3 步 gaussians：逐帧 splat.ply -> 物理单位特征表 + 轮廓清理。

    python -m gaussians.run --run <recon_dir> --data <第 1 步数据目录，含 f####/{images,transforms.json}> [--param-set ratio3_sh0_dense]

输入：<recon_dir>/<param_set>/f####/<method>/<时间戳>/{splat.ply, dataparser_transforms.json}，以及 --data 下各帧的相机和图像。
输出：同目录下的 gaussian_features_f####.csv 和 gaussian_features_f####_marked.csv（在特征表后面加 if_keep 列）。
     同一帧有多个时间戳目录时只处理最新的那个。
     每次都做轮廓清理：按各相机前景掩码去掉轮廓外的脏点（见 silhouette_clean.py），不删点，只标 if_keep。
旧的 floater 去除（--remove-floaters）见 git commit a9a0a6c。
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from .extract_features import compute_features
from .silhouette_clean import mark_silhouette

_FRAME_RE = re.compile(r"^f(\d+)$")


def discover_splats(param_dir: Path) -> dict[int, Path]:
    """frame_id -> 含 splat.ply 的最新时间戳目录。"""
    by_frame: dict[int, list[Path]] = {}
    for p in Path(param_dir).glob("f*/*/*/splat.ply"):
        m = _FRAME_RE.match(p.relative_to(param_dir).parts[0])
        if m:
            by_frame.setdefault(int(m.group(1)), []).append(p.parent)
    return {fid: sorted(dirs, key=lambda d: d.name)[-1] for fid, dirs in sorted(by_frame.items())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="重建结果目录，例如 outputs/ctrl_009/<run>")
    ap.add_argument("--param-set", default="ratio3_sh0_dense")
    ap.add_argument("--data", type=Path, required=True, help="第 1 步的数据目录（f####/images、transforms.json）")
    args = ap.parse_args()

    dirs = discover_splats(args.run / args.param_set)
    if not dirs:
        raise SystemExit(f"no splat.ply under {args.run / args.param_set}")
    print(f"[gaussians] {len(dirs)} frames f{min(dirs):04d}..f{max(dirs):04d}")

    n_dropped = n_total = 0
    for fid, d in dirs.items():
        df = compute_features(d / "splat.ply", d / "dataparser_transforms.json")
        df.to_csv(d / f"gaussian_features_f{fid:04d}.csv", index=False)
        marked = mark_silhouette(df.assign(if_keep=True), args.data / f"f{fid:04d}")
        marked.to_csv(d / f"gaussian_features_f{fid:04d}_marked.csv", index=False)
        n_dropped += int((~marked["if_keep"]).sum())
        n_total += len(df)

    print(f"[gaussians] {n_total} gaussians, dropped {n_dropped} ({100 * n_dropped / n_total:.1f}%) silhouette")


if __name__ == "__main__":
    main()
