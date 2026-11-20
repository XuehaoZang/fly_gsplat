r"""Add per-pixel part-id images to already rendered clips (same environment as render_clips.py):

    python scripts/render_parts.py --clips data/clips_5k --workers 3

For every clip in <clips>/manifest.json the scene is rebuilt from gt.h5 (the stored SynthConfig, the
calibration and the world-space qpos of the longest fully visible run) and MuJoCo's segmentation pass
writes

    <clip>/dataset/f%04d/images/P<k>CAM<c>_parts.png   uint8 part id per pixel, 0 = background,
                                                       1..10 = PART_NAMES (thorax, head, antenna,
                                                       abdomen, wing_left, wing_right, haltere_l/r,
                                                       leg_left, leg_right), front-most part

next to the existing grey renders, which are left untouched. Each clip is verified on three frames:
nearly every part pixel must lie inside the grey silhouette (grey < 250). A `.parts_done` marker makes
the script resumable. The part id of a pixel is the front-most geom's part, so where a wing covers the
body the pixel is the wing (the grey image still shows the body through the membrane)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYNTH = ROOT / "synth"
CAMS = 4


def journal(msg: str) -> None:
    line = f"- {datetime.now().isoformat(timespec='seconds')} [render_parts] {msg}\n"
    with open(ROOT / "JOURNAL.md", "a", encoding="utf-8") as f:
        f.write(line)
    print(line.strip(), flush=True)


def render_clip(clip_dir: Path, calibration: Path, verify_frames: int = 3) -> dict:
    sys.path.insert(0, str(SYNTH))
    import h5py
    import imageio.v2 as imageio
    import numpy as np
    from render_synth import SynthConfig
    from synthfly.cameras import load_fly_gsplat_rig
    from synthfly.scene import FlyScene, SceneConfig

    done = clip_dir / ".parts_done"
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8")) | {"skipped": True}
    t0 = time.time()
    with h5py.File(clip_dir / "gt.h5", "r") as h5:
        cfg_json = json.loads(h5.attrs["config"])
        start, length = [int(v) for v in h5.attrs["fully_visible_longest_run"]]
        qpos = h5["frames/qpos"][start:start + length]  # world-space qpos (offset already applied)
        cam_names = [n.decode() if isinstance(n, bytes) else str(n) for n in h5.attrs["camera_names"]]
    cfg = SynthConfig()
    for k, v in cfg_json.items():
        setattr(cfg, k, v)
    cams = load_fly_gsplat_rig(calibration, cfg.units_scale)
    scene = FlyScene(SceneConfig(
        calibrated=cams, arena_side_cm=cfg.arena_side_cm, arena_center=tuple(cfg.arena_center_cm),
        body_gray=cfg.body_gray, membrane_alpha=cfg.membrane_alpha, offsamples=cfg.offsamples,
        show_legs=cfg.show_legs))
    if list(scene.camera_names) != list(cam_names):
        raise RuntimeError(f"{clip_dir.name}: camera order {scene.camera_names} differs from gt.h5 {cam_names}")
    frames_csv = clip_dir / "dataset" / "frames.csv"
    n_dataset = sum(1 for _ in open(frames_csv, encoding="utf-8")) - 1
    if n_dataset != length:
        raise RuntimeError(f"{clip_dir.name}: dataset has {n_dataset} frames, longest run is {length}")
    check = sorted({0, length // 2, length - 1})[:verify_frames]
    stats = []
    for k in range(length):
        scene.set_state(qpos[k])
        img_dir = clip_dir / "dataset" / f"f{k:04d}" / "images"
        for ci, cam in enumerate(scene.camera_names):
            part = scene.render_parts(cam)
            imageio.imwrite(str(img_dir / f"P{k}CAM{ci + 1}_parts.png"), np.ascontiguousarray(part))
            if k in check:
                gray = imageio.imread(str(img_dir / f"P{k}CAM{ci + 1}.png"))
                fg, core, pp = gray < 250, gray < 70, part > 0
                stats.append({"frame": k, "cam": ci + 1, "part_px": int(pp.sum()),
                              "inside_silhouette": float((fg & pp).sum() / max(pp.sum(), 1)),
                              "core_labelled": float((core & pp).sum() / max(core.sum(), 1)),
                              "silhouette_labelled": float((fg & pp).sum() / max(fg.sum(), 1)),
                              "parts_present": sorted(int(p) for p in np.unique(part))})
    scene.close()
    # two-sided check: labels lie inside the grey silhouette AND the whole dark body core is labelled
    # (the grey silhouette is wider than the labels by the 1 px blur ring, so its labelled fraction is only ~0.6-0.8)
    worst_in, worst_core = min(s["inside_silhouette"] for s in stats), min(s["core_labelled"] for s in stats)
    rec = {"trial_id": clip_dir.name, "frames": length, "seconds": round(time.time() - t0, 1),
           "min_inside_silhouette": worst_in, "min_core_labelled": worst_core,
           "min_silhouette_labelled": min(s["silhouette_labelled"] for s in stats), "checks": stats}
    if worst_in < 0.98 or worst_core < 0.99:
        rec["status"] = "failed"
        for png in (clip_dir / "dataset").glob("f*/images/*_parts.png"):  # never leave unverified labels behind
            png.unlink()
        return rec
    rec["status"] = "done"
    done.write_text(json.dumps(rec), encoding="utf-8")
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=Path, default=ROOT / "data" / "clips_5k")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=None, help="trial ids to process (default: every clip in the manifest)")
    args = ap.parse_args()
    manifest = json.loads((args.clips / "manifest.json").read_text(encoding="utf-8"))
    calibration = Path(manifest["calibration"])
    trials = [t for t, r in manifest["clips"].items() if r["status"] == "done" and (not args.only or t in args.only)]
    journal(f"start: {len(trials)} clips in {args.clips.name}, {args.workers} workers")
    t0 = time.time()
    n_ok = n_fail = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(render_clip, args.clips / t, calibration): t for t in trials}
        for fut in as_completed(futs):
            try:
                rec = fut.result()
            except Exception as e:  # noqa: BLE001
                rec = {"trial_id": futs[fut], "status": "failed", "error": f"{type(e).__name__}: {e}"}
            if rec["status"] == "done":
                n_ok += 1
            else:
                n_fail += 1
            if not rec.get("skipped"):
                journal(f"{rec['trial_id']}: {rec['status']} in {rec.get('seconds', 0)} s, {rec.get('frames', '?')} frames, "
                        f"part px inside silhouette min {rec.get('min_inside_silhouette', float('nan')):.4f}, "
                        f"dark core labelled min {rec.get('min_core_labelled', float('nan')):.4f}, "
                        f"silhouette labelled min {rec.get('min_silhouette_labelled', float('nan')):.3f}"
                        f"{' ' + rec['error'] if 'error' in rec else ''} [{n_ok} ok, {n_fail} failed]")
    summary = {"n_ok": n_ok, "n_failed": n_fail, "wall_s": round(time.time() - t0, 1), "requested": trials,
               "done": sorted(t for t in trials if (args.clips / t / ".parts_done").exists())}
    (args.clips / "parts_done.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    journal(f"finished: {summary}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
