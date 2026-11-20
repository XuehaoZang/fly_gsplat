r"""Add "ideal" colour images to already rendered clips (same environment as render_clips.py; needs the
renderer patched with scripts/synth_natural_look.patch, AGENTS.md section 4.5):

    python scripts/render_rgb.py --clips data/clips_5k --workers 3 [--scale 2]

Stage 7: the best images the simulator can give, as the input of the unchanged network. For every clip
in <clips>/manifest.json the scene is rebuilt from gt.h5 (calibration, world-space qpos of the longest
fully visible run) with `look="natural"`: the fly model's OWN materials (orange-brown body, red eyes, dark
veins, translucent bluish membrane), lit by the model's own lights and the camera headlight at 0.55 of
their intensity, on a WHITE background. At full intensity the lights over-expose: 30% of the wing pixels
clip to the white of the background; at 0.55 the membrane keeps a contrast of 96 grey levels (1st
percentile 52) and no body pixel clips. No blur, no noise, no white clip; 16x multisampling only resolves
the edges.

    <clip>/dataset/f%04d/images/P<k>CAM<c>_rgb.png      scale 1: the real cameras' pixel grid (1280x800)
    <clip>/dataset/f%04d/images/P<k>CAM<c>_rgb2x.png    scale 2: twice the pixel density (2560x1600),
                                                        same field of view (K scaled by 2)
    <clip>/dataset/f%04d/images/P<k>CAM<c>_rgbhl.png    --headlight-only: the camera headlight without the
                                                        model's world-fixed lights

The existing grey backlit renders and the ground truth are untouched, so the labels, the crops' origins
and the rendering-loss targets stay exactly those of the baseline runs. Each clip is verified on three
frames against its grey render (coloured pixels lie inside the grey silhouette, the dark body core is
covered). `.rgb_done` / `.rgb2x_done` markers make the script resumable."""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYNTH = ROOT / "synth"


def suffix(scale: int, world_lights: bool = True) -> str:
    return ("rgb" if scale == 1 else f"rgb{scale}x") + ("" if world_lights else "hl")


def journal(msg: str) -> None:
    line = f"- {datetime.now().isoformat(timespec='seconds')} [render_rgb] {msg}\n"
    with open(ROOT / "JOURNAL.md", "a", encoding="utf-8") as f:
        f.write(line)
    print(line.strip(), flush=True)


def render_clip(clip_dir: Path, calibration: Path, scale: int, offsamples: int, light_scale: float,
                world_lights: bool = True, verify_frames: int = 3) -> dict:
    sys.path.insert(0, str(SYNTH))
    import h5py
    import imageio.v2 as imageio
    import numpy as np
    from render_synth import SynthConfig
    from synthfly.cameras import load_fly_gsplat_rig
    from synthfly.scene import FlyScene, SceneConfig

    tag = suffix(scale, world_lights)
    done = clip_dir / f".{tag}_done"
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
    if scale != 1:  # same pose and field of view, `scale` times the pixel density (verified: cx' = s cx)
        cams = [dataclasses.replace(c, fx=c.fx * scale, fy=c.fy * scale, cx=c.cx * scale, cy=c.cy * scale,
                                    width=c.width * scale, height=c.height * scale) for c in cams]
    scene = FlyScene(SceneConfig(
        calibrated=cams, arena_side_cm=cfg.arena_side_cm, arena_center=tuple(cfg.arena_center_cm),
        offsamples=offsamples, show_legs=cfg.show_legs, look="natural", background=(1.0, 1.0, 1.0),
        light_scale=light_scale, world_lights=world_lights))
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
            rgb = scene.render_rgb(cam)
            imageio.imwrite(str(img_dir / f"P{k}CAM{ci + 1}_{tag}.png"), rgb)
            if k in check:
                gray = imageio.imread(str(img_dir / f"P{k}CAM{ci + 1}.png"))
                H, W = gray.shape
                # contrast to the white background at the real pixel grid (block mean for scale > 1)
                dark = (255.0 - rgb.astype(np.float32)).max(axis=2)
                dark = dark.reshape(H, scale, W, scale).mean(axis=(1, 3))
                fg_rgb, fg, core = dark > 8.0, gray < 250, gray < 70
                stats.append({"frame": k, "cam": ci + 1, "rgb_px": int(fg_rgb.sum()),
                              "inside_silhouette": float((fg & fg_rgb).sum() / max(fg_rgb.sum(), 1)),
                              "core_covered": float((core & fg_rgb).sum() / max(core.sum(), 1)),
                              "silhouette_covered": float((fg & fg_rgb).sum() / max(fg.sum(), 1)),
                              "mean_rgb_fly": [round(float(v), 1) for v in rgb.reshape(H, scale, W, scale, 3)
                                               .mean(axis=(1, 3))[fg_rgb].mean(axis=0)] if fg_rgb.any() else None})
    scene.close()
    worst_in, worst_core = min(s["inside_silhouette"] for s in stats), min(s["core_covered"] for s in stats)
    rec = {"trial_id": clip_dir.name, "frames": length, "scale": scale, "light_scale": light_scale,
           "world_lights": world_lights, "background": "white", "seconds": round(time.time() - t0, 1),
           "min_inside_silhouette": worst_in, "min_core_covered": worst_core,
           "min_silhouette_covered": min(s["silhouette_covered"] for s in stats), "checks": stats}
    if worst_in < 0.98 or worst_core < 0.99:
        rec["status"] = "failed"
        for png in (clip_dir / "dataset").glob(f"f*/images/*_{tag}.png"):  # never leave unverified images behind
            png.unlink()
        return rec
    rec["status"] = "done"
    done.write_text(json.dumps(rec), encoding="utf-8")
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=Path, default=ROOT / "data" / "clips_5k")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--scale", type=int, default=1, help="pixel-density factor relative to the real cameras (1 or 2)")
    ap.add_argument("--offsamples", type=int, default=16, help="multisampling of the edges (anti-aliasing, not blur)")
    ap.add_argument("--light-scale", type=float, default=0.55, help="factor on the model's ambient and diffuse light")
    ap.add_argument("--headlight-only", action="store_true",
                    help="switch the model's world-fixed lights off and keep the camera headlight (files *_rgbhl.png): "
                         "the shading then agrees with the rotation augmentation, which turns fly and cameras together")
    ap.add_argument("--only", nargs="*", default=None, help="trial ids to process (default: every clip in the manifest)")
    args = ap.parse_args()
    manifest = json.loads((args.clips / "manifest.json").read_text(encoding="utf-8"))
    calibration = Path(manifest["calibration"])
    tag = suffix(args.scale, not args.headlight_only)
    trials = [t for t, r in manifest["clips"].items() if r["status"] == "done" and (not args.only or t in args.only)]
    journal(f"start: {len(trials)} clips in {args.clips.name}, look natural, white background, light x{args.light_scale}"
            f"{' (headlight only)' if args.headlight_only else ''}, scale {args.scale}, "
            f"offsamples {args.offsamples}, {args.workers} workers")
    t0 = time.time()
    n_ok = n_fail = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(render_clip, args.clips / t, calibration, args.scale, args.offsamples, args.light_scale,
                            not args.headlight_only): t for t in trials}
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
                        f"coloured px inside grey silhouette min {rec.get('min_inside_silhouette', float('nan')):.4f}, "
                        f"dark core covered min {rec.get('min_core_covered', float('nan')):.4f}, "
                        f"silhouette covered min {rec.get('min_silhouette_covered', float('nan')):.3f}"
                        f"{' ' + rec['error'] if 'error' in rec else ''} [{n_ok} ok, {n_fail} failed]")
    summary = {"n_ok": n_ok, "n_failed": n_fail, "scale": args.scale, "wall_s": round(time.time() - t0, 1),
               "requested": trials, "done": sorted(t for t in trials if (args.clips / t / f".{tag}_done").exists())}
    (args.clips / f"{tag}_done.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    journal(f"finished: n_ok {n_ok}, n_failed {n_fail}, wall {summary['wall_s']} s")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
