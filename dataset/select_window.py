"""第 1 步 dataset (0)：选帧窗口。

    python -m dataset.select_window --sparse <单段目录或含多段的根目录> --out windows.csv [--only 5,14,15]

输入：单段 sparse 目录（含 Camera{c}*_sparse.mat），或根目录（递归找 Expr_*_mov_* 目录，批量）。
输出：每段一行 CSV：mov, n_frames, n_cams, cam{c}_runs, intersection_runs, frames_start, frames_end, status。
      frames 含 start 不含 end（可直接作 sparse_to_images --frames / 训练配置 frames）；status = ok / no_signal。

算法（常数来自 ctrl_009 valid480 的旧实现，原样搬）：
  1. 每台相机取 /frames/indIm 里 ndim==2 的帧（非退化空数组）为有效帧，按连续性切 run；
     每个 run 掐头尾各 MARGIN_FRAMES，长度 <= 2*MARGIN_FRAMES 的 run 作废。
  2. 各相机 trim 后的帧集合取交集；交集的最长连续段为信号段（不再二次 trim）。
  3. 信号段长度 > MIN_SIGNAL_FRAMES 才有信号，否则 no_signal；
     通过的从信号段居中取 TRAIN_FRAMES 帧：start = lo + (len - TRAIN_FRAMES)//2。
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import h5py

MARGIN_FRAMES = 160       # 16 kHz 下约 10 ms：入画/出画过渡帧，有检测也不可靠
MIN_SIGNAL_FRAMES = 480   # 信号段不超过这个长度就判无信号
TRAIN_FRAMES = 480        # 每段统一训练的帧数


def _valid_frames(sparse_file: Path) -> tuple[list[int], int]:
    with h5py.File(sparse_file, "r") as sp:
        refs = sp["/frames/indIm"][0]
        return [i for i in range(len(refs)) if sp[refs[i]].ndim == 2], len(refs)


def _runs(frames: list[int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for f in frames:
        if out and f == out[-1][1] + 1:
            out[-1] = (out[-1][0], f)
        else:
            out.append((f, f))
    return out


def _trim(runs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    return [(lo + MARGIN_FRAMES, hi - MARGIN_FRAMES) for lo, hi in runs if hi - lo + 1 > 2 * MARGIN_FRAMES]


def _fmt(runs: list[tuple[int, int]]) -> str:
    return ";".join(f"{a}-{b}" for a, b in runs)


def select_window(sparse_dir: Path) -> dict:
    files = sorted(Path(sparse_dir).glob("Camera*_sparse.mat"))
    if len(files) != 4:
        raise SystemExit(f"{sparse_dir}: expected 4 Camera*_sparse.mat, found {len(files)}")
    cam_runs, sets, n_frames = [], [], set()
    for f in files:
        valid, n = _valid_frames(f)
        n_frames.add(n)
        tr = _trim(_runs(valid))
        cam_runs.append(tr)
        sets.append({i for lo, hi in tr for i in range(lo, hi + 1)})
    inter = _runs(sorted(set.intersection(*sets)))
    best = max(inter, key=lambda r: r[1] - r[0]) if inter else None
    length = best[1] - best[0] + 1 if best else 0
    row = {"mov": Path(sparse_dir).name.split("mov_")[-1], "n_frames": "/".join(map(str, sorted(n_frames))),
           "n_cams": len(files), "intersection_runs": _fmt(inter)}
    for c, tr in enumerate(cam_runs, 1):
        row[f"cam{c}_runs"] = _fmt(tr)
    if length > MIN_SIGNAL_FRAMES:
        start = best[0] + (length - TRAIN_FRAMES) // 2
        row.update(frames_start=start, frames_end=start + TRAIN_FRAMES, status="ok")
    else:
        row.update(frames_start="", frames_end="", status="no_signal")
    return row


def find_segments(path: Path) -> list[Path]:
    if list(path.glob("Camera*_sparse.mat")):
        return [path]
    return sorted(p for p in path.rglob("Expr_*_mov_*") if p.is_dir() and list(p.glob("Camera*_sparse.mat")))


COLS = ["mov", "n_frames", "n_cams", "cam1_runs", "cam2_runs", "cam3_runs", "cam4_runs",
        "intersection_runs", "frames_start", "frames_end", "status"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sparse", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--only", default="", help="逗号分隔的 mov 编号（按整数比较），只处理这些段")
    a = ap.parse_args()
    segs = find_segments(a.sparse)
    if a.only:
        keep = {int(x) for x in a.only.split(",")}
        segs = [s for s in segs if int(s.name.split("mov_")[-1]) in keep]
    if not segs:
        raise SystemExit("no segments found")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in segs:
        r = select_window(s)
        rows.append(r)
        print(f"{s.name}: {r['status']} {r['frames_start']}-{r['frames_end']}", flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"{sum(r['status'] == 'ok' for r in rows)}/{len(rows)} ok -> {a.out}")


if __name__ == "__main__":
    main()
