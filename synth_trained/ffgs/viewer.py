"""Interactive Viser viewer: predicted vs ground-truth surface points of one validation clip.

    python -m ffgs.viewer --run v8 --data ~/fly_ffgs/data_fullp [--clip <index or trial>] [--port 8080]

Open http://localhost:8080 in the Windows browser (WSL2 forwards localhost). GUI: frame slider,
play button, toggles for prediction / ground truth, point size. Parts are coloured
(thorax grey, head olive, abdomen brown, wing_L blue, wing_R red, legs cyan/magenta); the ground
truth is drawn slightly desaturated. Camera frusta of the four views are drawn to scale.
Everything is in millimetres around the fly's triangulated centre.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .common import ROOT
from .data import FrameDataset
from .evaluate import load_run, predict

PART_RGB = {"thorax": (105, 105, 105), "head": (128, 128, 0), "antenna": (128, 128, 0), "abdomen": (139, 69, 19),
            "wing_left": (31, 119, 180), "wing_right": (214, 39, 40), "haltere_left": (0, 200, 200),
            "haltere_right": (200, 0, 200), "leg_left": (0, 200, 200), "leg_right": (200, 0, 200)}


def main(argv=None) -> None:
    import viser
    import viser.transforms as tf

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v8")
    ap.add_argument("--data", type=Path, default=Path("~/fly_ffgs/data_fullp").expanduser())
    ap.add_argument("--clip", default=None)
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args(argv)
    device = torch.device("cuda")
    model, ck, _ = load_run(ROOT / "runs" / args.run, device)
    ds = FrameDataset(args.data / "v1_val.h5", augment=False, input_mode=ck["cfg"].get("input_mode", "gray"),
                      window=int(ck["cfg"].get("window", 1)), window_stride=int(ck["cfg"].get("window_stride", 1)))
    part, names = ds.part_id, ds.part_names
    clip = int(np.bincount(ds.clip_index).argmax()) if args.clip is None else (int(args.clip) if args.clip.isdigit() else ds.clips.index(args.clip))
    idx = np.nonzero(ds.clip_index == clip)[0]
    print(f"clip {ds.clips[clip]}: {len(idx)} frames; predicting ...")
    from .evaluate import predict_clip
    preds = [p["points"] for p in predict_clip(model, ck, ds, idx, device)]
    col_pred = np.array([PART_RGB.get(names[i], (0, 0, 0)) for i in part], dtype=np.uint8)
    col_gt = (0.55 * col_pred + 0.45 * 255).astype(np.uint8)

    server = viser.ViserServer(port=args.port)
    server.scene.set_up_direction("+z")
    # cameras (world cm -> mm relative to the first frame's centre)
    c0 = ds.centre[idx[0]]
    for c in range(4):
        R_w2c, t = ds.R[c], ds.t[c]
        C = -R_w2c.T @ t  # camera centre, cm
        R_c2w = R_w2c.T  # OpenCV camera axes in world
        fov = 2 * np.arctan(ds.K[c][1, 2] / ds.K[c][1, 1])
        server.scene.add_camera_frustum(f"/cameras/cam{c + 1}", fov=float(fov), aspect=1280 / 800, scale=20.0,
                                        wxyz=tf.SO3.from_matrix(R_c2w).wxyz, position=(C - c0) * 10.0, color=(80, 80, 80))
    slider = server.gui.add_slider("frame", min=0, max=len(idx) - 1, step=1, initial_value=0)
    play = server.gui.add_checkbox("play", initial_value=False)
    fps = server.gui.add_slider("play fps", min=1, max=30, step=1, initial_value=8)
    show_pred = server.gui.add_checkbox("prediction", initial_value=True)
    show_gt = server.gui.add_checkbox("ground truth", initial_value=True)
    psize = server.gui.add_slider("point size (mm)", min=0.01, max=0.2, step=0.01, initial_value=0.05)
    info = server.gui.add_text("frame info", initial_value="")
    handles = {}

    def draw(k: int) -> None:
        it = ds[idx[k]]
        centre = it["centre"]
        pr = (centre + preds[k] - c0) * 10.0
        gt = (centre + it["points"] - c0) * 10.0
        handles["pred"] = server.scene.add_point_cloud("/prediction", pr.astype(np.float32), col_pred, point_size=psize.value,
                                                       visible=show_pred.value)
        handles["gt"] = server.scene.add_point_cloud("/ground_truth", gt.astype(np.float32), col_gt, point_size=psize.value,
                                                     visible=show_gt.value)
        err = np.linalg.norm(preds[k] - it["points"], axis=1) * 10.0
        info.value = (f"clip frame {ds.frame_index[idx[k]]}, mean err {err.mean():.3f} mm, "
                      f"wings {err[np.isin(part, [names.index('wing_left'), names.index('wing_right')])].mean():.3f} mm")

    @slider.on_update
    def _(_):
        draw(int(slider.value))

    for h in (show_pred, show_gt, psize):
        @h.on_update
        def _(_):
            draw(int(slider.value))

    draw(0)
    print(f"viewer at http://localhost:{args.port}  (Ctrl+C to stop)")
    while True:
        if play.value:
            slider.value = (int(slider.value) + 1) % len(idx)
            time.sleep(1.0 / max(1, int(fps.value)))
        else:
            time.sleep(0.1)


if __name__ == "__main__":
    main()
