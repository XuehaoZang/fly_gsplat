r"""Render a training/validation set of synthetic fly clips through the real four-camera rig.

Runs where MuJoCo can render with OpenGL (numpy, mujoco >= 3.8, h5py, imageio; originally on Windows):

    python scripts/render_clips.py --n-train 85 --n-val 11 --fps 1250 --workers 3

For every selected rollout it calls the standalone renderer `synth/render_synth.py`
(the package shipped on fly_gsplat's `synth-renderer` branch, checked out into `synth/`), renders through
the camera calibration `data/ctrl_009_002/f0200/transforms.json` (copied from fly_gsplat's main branch;
both steps in AGENTS.md section 4.5) and writes

    data/clips/<trial_id>/gt.h5                 ground truth (surface samples, angles, cameras)
    data/clips/<trial_id>/dataset/f%04d/...     fly_gsplat frame folders (4 PNGs per frame)
    data/clips/<trial_id>/render.log
    data/clips/manifest.json                    one entry per clip, updated after each clip
    data/render_done.json                       written when every selected clip is rendered

Re-running skips clips that already have a `.done` marker, so the job can be interrupted
and resumed. `--fps 1250` keeps every 4th native 5 kHz state (no interpolation).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYNTH = ROOT / "synth"
CALIBRATION = ROOT / "data" / "ctrl_009_002" / "f0200" / "transforms.json"


def journal(msg: str) -> None:
    line = f"- {datetime.now().isoformat(timespec='seconds')} [render] {msg}\n"
    with open(ROOT / "JOURNAL.md", "a", encoding="utf-8") as f:
        f.write(line)
    print(line.strip(), flush=True)


def select_clips(n_train: int, n_val: int, seed: int) -> list[dict]:
    rows = list(csv.DictReader(open(SYNTH / "data" / "rollouts" / "index.csv", encoding="utf-8")))
    rng = random.Random(seed)
    out = []
    for split, n in (("train", n_train), ("validation", n_val)):
        cand = [r for r in rows if r["split"] == split]
        rng.shuffle(cand)
        out += cand[:n]
    return out


def render_one(row: dict, out_dir: Path, fps: int) -> dict:
    trial = row["trial_id"]
    clip_dir = out_dir / trial
    done = clip_dir / ".done"
    if done.exists():
        return {"trial_id": trial, "split": row["split"], "status": "done", "skipped": True}
    clip_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(SYNTH / "render_synth.py"),
           "--rollout", str(SYNTH / "data" / "rollouts" / f"{trial}.npz"),
           "--out", str(clip_dir), "--calibration", str(CALIBRATION),
           "--fps", str(fps), "--no-video", "--no-h5-images", "--verify-frames", "0"]
    t0 = time.time()
    with open(clip_dir / "render.log", "w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=str(SYNTH), stdout=log, stderr=subprocess.STDOUT)
    rec = {"trial_id": trial, "split": row["split"], "status": "done" if proc.returncode == 0 else "failed",
           "returncode": proc.returncode, "seconds": round(time.time() - t0, 1)}
    if proc.returncode == 0 and (clip_dir / "gt.h5").exists():
        frames_csv = clip_dir / "dataset" / "frames.csv"
        rec["dataset_frames"] = sum(1 for _ in open(frames_csv, encoding="utf-8")) - 1 if frames_csv.exists() else 0
        done.write_text(json.dumps(rec))
    else:
        rec["status"] = "failed"
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=28)
    ap.add_argument("--n-val", type=int, default=5)
    ap.add_argument("--fps", type=int, default=1250)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "clips")
    ap.add_argument("--marker", type=Path, default=ROOT / "data" / "render_done.json", help="written when every clip is done")
    args = ap.parse_args()

    clips = select_clips(args.n_train, args.n_val, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    manifest = {"fps": args.fps, "calibration": str(CALIBRATION), "clips": {}}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    journal(f"start: {len(clips)} clips ({args.n_train} train + {args.n_val} val), fps {args.fps}, {args.workers} workers")

    t0 = time.time()
    n_ok = n_fail = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(render_one, row, args.out, args.fps): row for row in clips}
        for fut in as_completed(futs):
            rec = fut.result()
            manifest["clips"][rec["trial_id"]] = rec
            manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
            if rec["status"] == "done":
                n_ok += 1
            else:
                n_fail += 1
            if not rec.get("skipped"):
                journal(f"{rec['trial_id']} ({rec['split']}): {rec['status']} in {rec.get('seconds', 0)} s, "
                        f"{rec.get('dataset_frames', '?')} dataset frames [{n_ok} ok, {n_fail} failed]")
    total_frames = sum(int(r.get("dataset_frames", 0) or 0) for r in manifest["clips"].values() if r["status"] == "done")
    summary = {"n_ok": n_ok, "n_failed": n_fail, "total_dataset_frames": total_frames,
               "wall_s": round(time.time() - t0, 1), "finished": datetime.now().isoformat(timespec="seconds")}
    args.marker.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    journal(f"finished: {summary}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
