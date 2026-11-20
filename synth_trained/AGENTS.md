# AGENTS.md: fly_synth_trained

This file and the two files in `docs/` are written for agents working on the fly_gsplat collaboration. They
are meant to be complete rather than short: everything needed to understand, run, retrain and extend this
line of work is written here. The authors' lab notebook and experiment folders are not part of this folder,
so the numbers quoted below are the record; they come from that notebook and were partly re-measured on
2026-11-19 with this folder's code (section 0).

| file | content |
|---|---|
| `AGENTS.md` (this file) | rules, data, network, training, evaluation, experiment history, other inputs, relation to gsplat-core, open problems, conventions |
| `docs/design_decisions.md` | why the output is an ordered, part-labelled point set; why Gaussian splatting was dropped |
| `docs/sim_to_real_ideas.md` | the sim-to-real work of 2026-11-18: structure, methods (with enough detail to reimplement the parts not shipped), findings |
| `README.md` | a short summary for people browsing the repository |

## 0. What this folder is

A feed-forward network that takes the four calibrated camera views of one frame of a flying fruit fly and
outputs 5100 surface points of the fly, each with a fixed identity and a part label, plus six wing angles and
the root pose. It is trained only on synthetic data with exact labels: simulated flights of the flybody
MuJoCo model, rendered through the real four-camera calibration of the collaborator's rig. Body and wing poses
are read off the points by rigid fits.

Origin: the project `fly_ffgs` (2026-09-24 to 2026-11-18). This folder holds:

- the code as it stood at the end of the synthetic-only phase (2026-09-28): network, training, data sets,
  evaluation, kinematics, visualisation;
- `scripts/synth_natural_look.patch`: the one change this work made to the renderer (the natural colour look);
- the reference model `v28` (weights only, float16, 52 MB): colour input, 85 training flights, validation
  point error 0.0266 mm, wing angles measured on the points 1.33 deg;
- added on 2026-11-19 from the later work: the degradation mixture for training (`ffgs/degrade.py`,
  `--degrade`), the transform for real frames of this rig (`ffgs/realview.py`), AdaBN (`ffgs/adabn.py`) and one
  prediction entry point (`ffgs/predict.py`);
- removed on 2026-11-19: two real-frame code paths of the September code that showed real frames to the network
  from the wrong side (section 1, rule 1), one of which also imported a module that is not shipped.

Not in this folder, as usual for a deep-learning repository: data. The renderer and the 96 simulated flights that
produced the training data are on the branch `synth-renderer` of fly_gsplat (folder `synth/`, commit 260c7ca);
the rendered clips and the data sets are regenerated from them (section 4.5); the real recordings are on the main
branch and on the collaborator's disk.

Verified on 2026-11-19 with this folder's code:

| check | result |
|---|---|
| v28, original training checkpoint, validation of the full set (1346 frames) | 0.026632 mm, identical to the value recorded at training time |
| v28, shipped weights-only float16 copy | 0.026599 mm; wing angles measured on the points 1.331 deg (original 1.329) |
| a model trained on the degradation mixture on 2026-11-18, scored at severity 0 / 1 | 0.0600 / 0.0643 mm, identical to its recorded values |
| `ffgs.predict` on the real recording through the opposite views | equal to the 2026-11-18 pipeline within 0.00014 mm |
| `ffgs.predict` on a 16 kHz rendered colour clip | equal to the earlier prediction within 0.0000016 mm |
| training with `--degrade` (single frame and time window) | runs, reports the degraded validation |

## 1. Rules

1. Real frames of this rig must go through the opposite-view transform: `python -m ffgs.predict ... --views
   opposite`. In the rig's calibration frame +z points down and the cameras look at the fly from below; the
   simulation was rendered with +z up, so every training image shows the fly from above. Without the transform
   every model reconstructs the real fly belly-up, and silhouette scores hardly notice (section 10,
   `docs/sim_to_real_ideas.md`).
2. A model reads only the input mode it was trained with. `v28` reads the natural colour render (`rgb`, three
   channels); it cannot read grey images (one channel), masks (two channels) or real video. For real or
   real-like input, train a grey model on the degradation mixture (section 10).
3. Rank changes only beyond the scatter of the recipe: four seeds of the 40-epoch reference recipe on the full
   set scatter by 3.5% (sd) on the point error, more on angles. Call a change better or worse only beyond 2 sd
   AND 5%. One 40-epoch run cannot resolve effects below about 7%.
4. Do not rank model refinements on the small set (`data_5kp`): every colour variant saturates at 0.043-0.045
   mm there. Rank on the full set (`data_fullp`).
5. Deliver the wing angles measured on the predicted points (`ffgs.kinematics.WingKinematics.angles`), not the
   linear angle head, which is 2-2.5 times worse in every model, even on training frames.
6. Never feed the network's own predictions back as an input: every recursive variant drifted (28-160 mm).
7. Rendering losses (Gaussian splatting) stay off (`--w-render 0`, the default): on labelled synthetic data they
   are biased or blind (`docs/design_decisions.md`). Silhouette IoU can be raised by spreading points; judge
   with point errors, pose errors and pictures.
8. Evaluate in eval mode (batch-norm). A past bug left the model in train mode after an evaluation and
   invalidated every real-frame number of the first stage.
9. Rotating fly and cameras together (`--rot-aug-deg 60 --rot-aug-p 0.5`) was the largest cheap gain. The main
   remaining synthetic error is banked attitudes (|bank| > 45 deg), which the training flights barely contain.
10. Keep the interfaces: a fixed, ordered, part-labelled point set as the output; angles read off the points;
    every loss term with its own weight; a time window, if any, as extra input frames, never as recursion.

## 2. Task and output

Four synchronised cameras (assumed 16 kHz; calibration `ctrl_009_002` of the collaborator's rig, 1280 x 800 px,
about 42 um per pixel at the fly) film a flying Drosophila against a white backlight. The wanted output is the
pose of the body and the three angles of each wing in every frame. The collaborator's pipeline (fly_gsplat,
branch gsplat-core) fits Gaussian splats frame by frame and derives the angles geometrically; this line learns
the mapping from the four images to the fly's surface instead.

The output is 5100 points per frame, in cm relative to a cube centre that is triangulated from the four
silhouette centroids. Point i is always the same material point of the fly and carries a part label (thorax,
head, antenna, abdomen, left / right wing, left / right haltere, left / right legs). The points are an
intermediate product: the product is the pose (body orientation, wing angles), read off the points by rigid
fits of the part templates. About two thirds to three quarters of the squared point error is points sliding
along the surface, which leaves the shape where it is, so the point error overstates the error of the object.
Why this representation and not a free point cloud, a mesh or joint angles: `docs/design_decisions.md`.

## 3. Folder map

```
AGENTS.md, README.md, docs/
ffgs/                      Python package (name kept from the project; "gs" = Gaussian splatting, no longer used)
  model.py                 the network (class FFGS), section 5
  train.py                 training loop, losses, augmentation, validation      python -m ffgs.train
  data.py                  data-set builder and FrameDataset                     python -m ffgs.data build | addrgb
  inputs.py                input modes (gray, mask2[kN], parts, rgb, rgb2x, rgbhl, rgbblur) and their augmentation
  degrade.py               real-like degradations of grey crops for training (--degrade), section 10
  realview.py              real frames of this rig through the opposite virtual cameras, section 10
  adabn.py                 re-estimates the batch-norm statistics on a new input, no labels, section 10
  predict.py               prediction on data-set rows or on frame folders      python -m ffgs.predict
  evaluate.py              evaluation on the synthetic validation split          python -m ffgs.evaluate
  kinematics.py            part rotations and the six wing angles from the labelled points (batched Kabsch)
  analyze.py, viewer.py    per-flight plots and panel videos; interactive 3D viewer (Viser)
  render.py                differentiable Gaussian rendering (gsplat) for the optional rendering loss and the IoU metric
  common.py                cameras, crops, triangulation, STATE.json / JOURNAL.md bookkeeping
  canonical_points.npz     rest-pose point sets of the parts; kinematics_calib.json: hinge frames of the wings
scripts/
  render_clips.py          simulated flights -> rendered clips (Windows environment with mujoco)
  render_parts.py          per-pixel part-id images for rendered clips
  render_rgb.py            natural colour images for rendered clips (input of v28)
  synth_natural_look.patch the colour look for the renderer of branch synth-renderer (section 4.5)
  attitude_eval.py         errors binned by body bank angle
synth/                     NOT tracked: the renderer and the flights, checked out from branch synth-renderer (4.5)
data/                      NOT tracked: the rig calibration (data/ctrl_009_002) and the rendered clips
                           (data/clips, data/clips_5k), section 4.5
runs/v28/                  best.pt (weights only), metrics.json (final metrics), val.csv (validation per epoch),
                           log.csv (training losses every 25 steps)
```

A training or evaluation run writes `runs/<run>/`, `STATE.json` (status per stage) and appends to `JOURNAL.md`
(an append-only log) in the folder root; neither file exists before the first run.

## 4. The synthetic training data

### 4.1 Flights

`synth/data/rollouts/*.npz` (branch synth-renderer) are 96 flights of the flybody fly model
(`synth/synthfly/model/fruitfly_synth.xml`, a copy of flybody's model), produced by a learned flight controller
(project fly_mimic) that follows a recorded body trajectory with the wingbeat template of a recorded flight. Each file holds the full MuJoCo state every
0.2 ms (5 kHz); the wingbeat is about 200 Hz, so a wingbeat has about 25 states. Names `Expr113_MovA__tpl_
Expr113_MovB` = body trajectory of movie A, wing template of movie B. `index.csv` holds the split: 85 training and
11 validation flights. Body bank (roll about the long axis) stays below about 44 deg in the training flights;
validation flight Mov341 reaches 65 deg and is where every model fails most.

### 4.2 Rendering

`scripts/render_clips.py` calls `synth/render_synth.py` for every selected flight. The renderer rebuilds the
MuJoCo scene with the four cameras of the real calibration (`data/ctrl_009_002/f0200/transforms.json` of the
fly_gsplat main branch, copied into this folder in section 4.5; metres are converted to the model's cm with a
factor 100), moves the whole trajectory so that the fly stays in view of all four
cameras ("fit" recentering inside a 3.5 cm arena), and renders 1280 x 800 px images. Frame rates: `--fps 5000`
keeps every state, `--fps 1250` every 4th state, other rates interpolate (wing hinges linearly, root quaternion by
slerp). Looks:

- backlit grey (the default; what the real rig records): every opaque material is the same dark grey
  (`body_gray` 0.16, about grey 53 after anti-aliasing), the wing membrane has alpha 0.55 (a closed shell, so two
  layers: grey 94 on white 255), a 1 px Gaussian blur, no noise, pixels at or above 250 set to 255, legs folded
  as in the model;
- natural colour (`scripts/render_rgb.py`; the input of v28): the model's own materials (orange-brown body, red
  eyes, dark veins, bluish membrane), lit by the model's lights and the camera headlight at 0.55 of their
  intensity (full intensity over-exposes the wings on white), white background, no blur, no noise, 16x
  multisampling for the edges; `--scale 2` doubles the pixel density with the same field of view;
- part ids (`scripts/render_parts.py`): the front-most part per pixel (0 background, 1..10 parts), verified
  against the grey silhouette.

The synthetic world has +z up and the cameras at their calibrated places, so the synthetic cameras see the fly
from above. The real cameras see it from below (rule 1).

### 4.3 Labels

Per frame: 5100 surface samples, drawn once on the model's meshes with a fixed seed (thorax 800, head 600, antenna
100, abdomen 800, wings 1000 each, halteres 100 each, legs 300 each) and moved rigidly with their mesh, so sample
i is the same material point in every frame of every flight. Part-id order: background, thorax, head, antenna,
abdomen, wing_left, wing_right, haltere_left, haltere_right, leg_left, leg_right. Further labels: the six wing
angles in degrees in the flybody hinge convention (wing rotation relative to the thorax = R(q_wing_base) Rz(yaw)
Rx(roll) Ry(pitch); stroke = yaw + 90, deviation = -roll, rotation = pitch + 45; see section 11 for the
difference to the JEB phi / theta / eta convention) and the root pose (position and quaternion). Per-camera
visibility of every sample is stored as well. `ffgs.kinematics` reproduces the label angles from the label
points to 1e-3 deg.

### 4.4 Data sets

`python -m ffgs.data build` writes `v1_train.h5` and `v1_val.h5`. Per frame: four 256 px crops, each centred on
that camera's silhouette centroid (pixels darker than 250); the crop origins; the 3D centre triangulated from the
four centroids (cm); the points relative to that centre (cm); the angles; the root pose relative to the centre;
the clip and frame indices; with `--parts` also the part-id crops. `python -m ffgs.data addrgb` writes the colour
crops of the same rows (same origins) into a side-car file `v1_*.rgb.h5`.

| set | flights train / val | frame rate | frames train / val | size on disk | used for |
|---|---|---|---|---|---|
| `data_fullp` | 85 / 11 | 1250 fps (every 4th state) | 12951 / 1346 | about 9 GB with parts and colour | the reference model and all final comparisons |
| `data_5kp` | 12 / 3 (val: Mov044, Mov132, Mov160) | 5 kHz (every state) | 7007 / 1597 | about 5.5 GB | time windows, quick tests (saturated, rule 4) |

### 4.5 Regenerating the data, step by step

Step 0 puts the two inputs of the rendering scripts into this folder, both ignored by git: the renderer with the
96 flights at `synth/` (commit 260c7ca, the tip of branch synth-renderer on 2026-11-19; 199 files, 50 MB) and the
rig calibration at `data/ctrl_009_002/f0200/transforms.json` (main branch). The patch then adds the natural colour
look, which only `scripts/render_rgb.py` needs. Each command works in bash and in PowerShell; tar ships with Linux
and with Windows 10 and later, patch is GNU patch (part of Git for Windows):

```
# 0. in the repository root (the parent of this folder), after `git fetch origin`
git archive -o synth_trained/synth.tar 260c7ca synth
git archive -o synth_trained/calib.tar origin/main data/ctrl_009_002/f0200/transforms.json
#    then in this folder (delete the two .tar files afterwards)
tar -xf synth.tar
tar -xf calib.tar
patch -p1 -d synth -i ../scripts/synth_natural_look.patch
```

This reproduces the renderer that made the training data exactly (checked file by file on 2026-11-19).

Environment for rendering: Windows (or any OS with OpenGL), Python with numpy, mujoco >= 3.8, h5py, imageio
(`synth/requirements.txt`). Everything else: a CUDA machine with PyTorch 2.1 (+CUDA 11.8), opencv, h5py,
scipy, matplotlib and gsplat 1.4 (gsplat only for `render.py`; the original setup used WSL2 Ubuntu 20.04 with the
conda environment of fly_gsplat). Paths below: `$DATA` = where the data sets go (the original setup used
`~/fly_ffgs`).

```
# 1. render the clips (about 30 min per 33 clips with 3 workers at 1250 fps; resumable)
python scripts/render_clips.py --n-train 85 --n-val 11 --fps 1250 --workers 3 --out data/clips
python scripts/render_clips.py --n-train 12 --n-val 3 --fps 5000 --workers 3 --out data/clips_5k --marker data/render_done_5k.json
# 2. part-id images (needed for the parts input and for every degradation of the wing membrane)
python scripts/render_parts.py --clips data/clips --workers 3
python scripts/render_parts.py --clips data/clips_5k --workers 3
# 3. colour images (needed for colour inputs such as v28)
python scripts/render_rgb.py --clips data/clips --workers 3
python scripts/render_rgb.py --clips data/clips_5k --workers 3
# 4. data sets (on the CUDA machine)
python -m ffgs.data build --clips data/clips --out $DATA/data_fullp --parts --tag full
python -m ffgs.data build --clips data/clips_5k --out $DATA/data_5kp --parts --tag 5kp
python -m ffgs.data addrgb --clips data/clips --data $DATA/data_fullp
python -m ffgs.data addrgb --clips data/clips_5k --data $DATA/data_5kp
```

The flight selection of `render_clips.py` is a seed-0 shuffle of the train and validation lists of `index.csv`
(`--seed`); with `--n-train 85 --n-val 11` it is simply all flights. Every script skips finished clips and writes
a marker per clip, so an interrupted run can be restarted; `render_parts.py` and `render_rgb.py` also verify their
output against the grey render (labelled and coloured pixels inside the grey silhouette, the dark body core
covered) and delete a clip's output that fails.

### 4.6 Input modes (`ffgs/inputs.py`)

| mode | channels | content | status |
|---|---|---|---|
| `gray` | 1 | 1 - grey/255 of the backlit crop | deployable on real video (with section 10) |
| `mask2[kN]` | 2 | masks at grey < 240 (after an N x N opening, default 7) and < 70 | deployable; the opening erases edge-on wings, no opening (`k1`) was 10% better |
| `parts` | 11 | grey + one-hot of 10 rendered parts | oracle (needs rendered labels), not deployable |
| `rgb` | 3 | natural colour | best synthetic input; no real counterpart |
| `rgb2x` | 3 | colour at twice the pixel density | 9.8% worse with the unchanged network; a tie with `--stem 1` |
| `rgbhl` | 3 | colour lit by the headlight only | 12.8% worse than `rgb` |
| `rgbblur` | 3 | colour blurred like the grey render | control experiment |

With training augmentation the mask modes jitter their thresholds, blur and opening.

## 5. The network (`ffgs/model.py`, configuration of v28)

```
4 views x (3, 256, 256) crops (C = 1 for grey, 2 for masks, 3 for colour)
  -> shared 2D encoder per view: 5 conv blocks (conv 3x3 + BN + ReLU) C-16 /1, 16-32 /2, 32-32 /1, 32-32 /2, 32-32 /1;
     stride 4, receptive field 21 px (0.9 mm)                                                          (4, 32, 64, 64)
  -> back-projection: a 32^3 voxel cube, 0.7 cm wide (voxel centres 0.23 mm apart), centred on the triangulated
     centre; every voxel centre is projected into every view with the exact camera (K, R, t of the crop) and the
     2D features and the raw input are sampled bilinearly; channels 4 x 32 + 4 = 132                (132, 32, 32, 32)
  -> 3D encoder: conv3d blocks 132-64 /1 (32^3), 64-64 /2 (16^3), 64-128 /2 (8^3), 128-128 /2 (4^3); all four outputs
     are kept as feature levels
  -> fc: flatten 128 x 4^3 = 8192 -> 1024, ReLU, dropout 0.1                                                global h
  -> heads on h: coarse points 1024 -> 5100 x 3 (linear, weights x 0.01 at start, bias = the mean shape of the
     training labels), wing angles 1024 -> 6 (x 90 deg), root position 1024 -> 3, root quaternion 1024 -> 4
  -> per-point decoder, 3 steps with separate MLPs: every point gathers the four 3D feature levels at its current
     position (64 + 64 + 128 + 128, trilinear), a projection of h (128), its own learned identity embedding (32),
     its position (3) and the pixel-aligned 2D features of the four views at its projection (4 x 32): 675 inputs
     -> 256 -> 256 -> 3 displacement; the last layer starts at zero, so each step starts as the identity
  -> outputs: points (5100 x 3, cm, relative to the cube centre), points_coarse, angles, root_pos, root_quat
```

| block | parameters | share |
|---|---|---|
| 2D encoder | 33,120 | 0.1% |
| 3D encoder | 1,003,392 | 3.8% |
| fc (8192 -> 1024) | 8,389,632 | 32.1% |
| coarse point head (1024 -> 15300) | 15,682,500 | 60.0% |
| point decoder (3 MLPs) + projection of h + identity embeddings | 718,857 + 131,200 + 163,200 | 3.9% |
| angle and root heads | 13,325 | 0.05% |
| total | 26,135,226 | |

How the design emerged: the back-projection uses the known calibration exactly, so the network never learns
camera geometry and the 3D CNN fuses the views where they agree; the global vector was the ceiling of the early
models (0.116 mm) and the per-point decoder, which lets every point read local features where it currently is,
halved the error (0.061 mm); a third decoder step added about 5% (probable, not established at the scatter). 92% of
the parameters sit in the two dense layers of the global path; the 2D encoder (33 k) was enough (a 0.46 M wide
encoder gained 2.2%, not established); the train / validation gap on the full set (0.029 / 0.0365 mm for a
40-epoch colour model) says the network and the training length are part of the limit there.

## 6. Training

### 6.1 The v28 recipe

```
python -m ffgs.train --run v28 --data $DATA/data_fullp --input-mode rgb --point-decoder 3 --epochs 80 \
    --rot-aug-deg 60 --rot-aug-p 0.5 --w-render 0
```

Defaults it relies on: batch 16; AdamW, learning rate 5e-4, weight decay 1e-4; linear warm-up over
min(200, steps / 20) steps, then cosine decay to 5% of the rate; gradient-norm clip 5.0; seed 0. Losses: L1 of the
final points in cm x 10, plus L1 of the coarse points with 0.2 of that weight; L1 of the angle head in deg / 90
x 1; root position L1 (cm) plus 1 - |q_pred . q_true| x 1; rendering loss 0. Validation on the full validation
split after every epoch; `best.pt` keeps the epoch with the lowest point error, `last.pt` the last epoch.
Cost: 64,720 steps, 176 min on one RTX 4080 SUPER (16 GB); 2.9 ms per frame at inference.

Augmentation (training only): every crop is shifted by up to 8 px with the intrinsics moved accordingly (the
geometry stays exact); a darkness gain 0.85-1.15 on the fly pixels; for half of the samples fly and cameras are
rotated together by up to 60 deg about the cube centre (images and labels stay exact, nothing is re-rendered).

Running: a run resumes from `runs/<run>/last.pt` by default; `--fresh` starts from scratch; resuming refuses
when an argument that changes the training differs from the checkpoint's (`--allow-changed-args` overrides);
`--smoke` runs 10 steps on 64 frames to test a code path; `--init RUN[:best|last]` initialises the weights from
another run (fresh starts only; the shipped weights-only `best.pt` works here, it cannot be resumed).

### 6.2 Every training flag

| flag | default | what it does | status |
|---|---|---|---|
| `--data`, `--run`, `--epochs`, `--batch`, `--lr`, `--wd`, `--seed`, `--workers` | | data folder, run name, schedule | recipe |
| `--input-mode` | gray | section 4.6 | recipe (`rgb` for v28, `gray` for real video) |
| `--point-decoder N` | 0 | N refinement steps of the per-point decoder | recipe: 3 in v28, 2 in most other runs |
| `--w-coarse` | 0.2 | weight of the coarse points relative to `--w-points` | recipe |
| `--w-points`, `--w-angles`, `--w-root` | 10, 1, 1 | loss weights | recipe |
| `--rot-aug-deg`, `--rot-aug-p` | 0, 0.5 | rotation augmentation of fly + cameras | recipe: 60, 0.5 |
| `--degrade`, `--degrade-ramp`, `--degrade-mode` | 0, 0, uniform | degradation mixture, section 10 | use for grey models meant for real video |
| `--init` | | initialise from another run | fine-tuning |
| `--grid`, `--side-cm`, `--feat`, `--hidden` | 32, 0.7, 32, 1024 | cube resolution and size, feature widths | fixed since the first model |
| `--w-render`, `--render-frames`, `--render-every`, `--scale-cm`, `--gauss-head` | 0, 4, 1, 0.006, off | Gaussian rendering loss and a per-point Gaussian head | rejected (`docs/design_decisions.md`) |
| `--angle-head geo`, `--angle-grad`, `--angle-aux` | linear, all, off | angle heads that measure the angles on the points (+ learned correction) | rejected: halve the angle-head error but cost the points 6-13% |
| `--w-geo`, `--w-consist` | 0, 0 | angle losses through the predicted points (true / detached thorax) | early gain on the global decoder; not in the recipe |
| `--window N`, `--window-stride S` | 1, 1 | N input frames S rows apart (non-recursive time window) | small gain, mostly roll; not in the recipe (2x training time) |
| `--prior`, `--prior-*` | off | previous estimate as an extra input (recursive) | abandoned: drifts (rule 6) |
| `--stem 1` | 0 | stride-2 stem for 2x pixel inputs | tie |
| `--enc2d wide` | base | 0.46 M-parameter 2D encoder | not established (-2.2%) |
| `--aug-streams` | off | own augmentation random stream per worker and epoch | worse (+12.6%) |
| `--parts-dropout` | 0 | drops part labels (parts input) | part of a rejected label-removal chain |
| `--features hull`, `--geom-jitter`, `--leg-blobs` | cnn, off, off | early real-data tricks (raw occupancy only; mask jitter; pasted leg blobs) | measured only with invalid real-frame numbers; do not rely on them |
| `--ckpt-every`, `--log-every`, `--max-steps`, `--fresh`, `--allow-changed-args`, `--smoke` | | bookkeeping | |

## 7. Evaluation, metrics and how to read numbers

Tools:

```
python -m ffgs.evaluate --run v28 --data $DATA/data_fullp --ckpt best      # metrics + plots in runs/v28/eval/
python -m ffgs.predict  --run v28 --data $DATA/data_fullp/v1_val.h5        # per-frame errors, npz of the predictions
python -m ffgs.analyze  --run v28 --data $DATA/data_fullp                  # per flight: angle traces, error breakdown, panel video
python -m ffgs.viewer   --run v28 --data $DATA/data_fullp                  # 3D viewer on localhost:8080
python scripts/attitude_eval.py --data $DATA/data_fullp --runs v28:best    # errors binned by |bank|
```

Metrics: point error = mean distance between predicted point i and true point i (mm), also per part; angles from
points = mean absolute error of the six wing angles measured on the predicted points (the deliverable); angle head
= the same for the linear head; thorax rot = rotation error of a rigid fit of the 800 thorax points (almost all of
it is roll about the long axis); root = position (mm) and rotation (deg) errors of the root head; IoU = silhouette
overlap of the points rendered as small Gaussians (gameable, rule 7).

Scatter and decision rule: four seeds of the 40-epoch colour recipe on the full set gave 0.0345, 0.0345, 0.0321,
0.0345 mm (sd 3.5%; angle head 4.6%, angles from points 6.0%, thorax rotation 7.4%); better or worse = beyond 2 sd
AND 5%. On `data_5kp` two seeds differ by 3.2% on the points but 13-23% on angles and thorax rotation, so only the
point error ranks runs there. The angle head jumps by up to 20% between epochs: compare the mean of the last three.

## 8. Results of v28

Validation, 11 unseen flights, 1346 frames: points 0.0266 mm (about 0.63 px; thorax 0.026, head 0.020, abdomen
0.028, wings 0.026 / 0.027, legs 0.034 mm); wing angles measured on the points 1.33 deg (linear head 3.33 deg);
root 0.056 mm / 4.7 deg; silhouette IoU 0.78. It beats the part-label oracle v15 (0.0278 mm) on 10 of 11 flights
without any labels in its input. Frames with |bank| > 45 deg: 0.238 mm / about 30 deg, the largest remaining error
(v15: 0.131 mm / 5.6 deg). The validation curve is flat over the last epochs (`runs/v28/val.csv`).

## 9. Experiment history

Numbers are validation point errors unless stated; "small set" = 12 training flights at 5 kHz, "full set" = 85 at
1250 fps; "40 ep" = 40 epochs. Run names are given where later text refers to them.

**Stage 1 (2026-09-24/25): the first model and the real frames.** Grey or mask input of 28 flights (3897 training
frames), global decoder, losses on points, angles, root pose and a Gaussian rendering loss (0.5): 0.14-0.18 mm,
angles 5-9 deg, in 16 min of training. On the real recording the first models collapsed to a mean-like fly, and a
series of variants tried to fix that: grey against masks, AdaBN, geometric jitter, "hull" features with an 11 px
opening, pasted leg blobs, fine-tuning on real frames with the rendering loss only, and a semi-supervised
silhouette loss on 160 unlabelled real frames (real silhouette coverage 0.37 -> 0.985). All real-frame numbers of
this stage are invalid twice over: the evaluation ran in train mode (rule 8) and the real frames were shown from
the wrong side (rule 1). The project owner then decided to stay on synthetic data until the method was stable.

**Synthetic-only reference (09-25).** All 85 flights (v8): 0.122 mm, angles 4.9 deg, root rotation 9.6 deg; a
second seed (v9) 0.124 mm.

**Stage 2 (09-25): angles through the points, and a temporal prior.** `ffgs/kinematics.py` made the wing angles a
differentiable function of the labelled points (batched Kabsch per part, the flybody hinge chain verified against
MuJoCo forward kinematics). Angle losses through the points (`--w-geo` against the truth, `--w-consist` against
the head): with weight 1 the network learned to counter-rotate the thorax to fake good angles (thorax error 6.4 ->
11.6 deg); with the true thorax for `l_geo`, a detached thorax for `l_consist` and weight 0.2 (v11): 0.116 mm,
angles from points 5.70 -> 4.76 deg, a genuine gain. Temporal prior (previous estimate as an extra voxel input,
small set): the network ignored it; a residual form (output = prior + correction) reached 0.092 mm when given the
true previous frame but diverged to 160 mm when chained on its own outputs; training with noisy, delayed and
perturbed priors still drifted to 28.8 mm. Recursion abandoned.

**Stage 3 (09-25): a non-recursive time window.** Three frames (t-2, t, t+2 at 5 kHz = +/-0.4 ms) back-projected
into the current cube: points -4%, angles -8% with the global decoder.

**Stage 4 (09-25): the per-point decoder.** v12 (`--point-decoder 2`, full set): 0.061 mm (v11 0.116), angles from
points 3.27 deg (1.90 with the true thorax). The old ceiling was the decoder. On top of it the +/-0.4 ms window gave
points -4.9%, angles from points -15%, at 1.8x training time; +/-0.8 ms the same.

**Stage 5 (09-26): rotation augmentation.** Fly and cameras rotated together: small set 0.080 -> 0.070 mm, angle
head -28%, root rotation 13.7 -> 8.2 deg; unseen full-set validation flights 0.110 -> 0.083 mm (-25%). Banked frames
still failed, for two reasons found by probing: an attitude-in-cube dependence (fixed by the augmentation) and
silhouettes of banked flight that this rig produces and the training set does not contain (only rendering such
attitudes fixes that). A side study found neither resolution nor texture to be the lever at the time (the renders
already use the real camera grid at about 42 um per pixel); the measured differences to the real images were the
edge profile, a hard recorder cut, and a synthetic fly 8-11% too large.

**Stage 6 (09-26): the best training input.** Part labels as input (oracle) -31% on the small set (thorax 9.0 ->
4.1 deg; labels fix the body orientation); masks without the 7x7 opening -10%; grey = masks without opening; 40-epoch
small-set runs are undertrained (a second schedule -12.6%). A chain that removes the labels step by step (parts ->
grey, four 8-epoch fine-tunes) ended worse than training grey directly (0.0759 against 0.0617). Full set: v13
(v12 + rotation augmentation + masks without opening) 0.0533; v14 (+ part labels) 0.0331; v15 (v14, 80 ep) 0.0278,
angles from points 1.38 deg, thorax 1.5 deg, banked frames 0.131 mm / 5.6 deg. Not deployable (rendered labels).

**Stage 7 (09-26/27): the best images the simulator can give.** The project owner defined the best training set by
image quality, not by labels: the model's own colours, white background, no blur, no noise. Small set, 40 ep:
backlit grey 0.0617 mm (thorax 8.6 deg) against natural colour 0.0430 (3.6 deg), -30%, better than the part labels
(0.0484); 83% of that gain is the look and 17% the sharpness (colour blurred like the grey render 0.0461); colour at
2x pixel density with the unchanged network 0.0472 (worse: stride 4 and a 32^3 cube cannot use it). The rendering
loss study of this stage is in `docs/design_decisions.md`. Full set, colour, 40 ep (v16): 0.0365 mm, -31.5% against
v13 on every flight, but +10% against the part-label model v14 (banked flight and legs).

**Stage 8 (09-27): time, resolution, light, schedule on colour.** Decisions of the project owner: a time window
need not be causal; the network may down-sample 2x inputs; the rendering loss leaves the default recipe. Small set,
colour: single frame 0.0438 / 0.0452 (two seeds); window +/-0.4 ms 0.0438 (tie, 2x time); 2x pixels with a stride-2
stem 0.0444 (tie); 79 epochs 0.0427 (-2.5%); headlight-only light 0.0485 (+12.8%). A probe showed the single-frame
errors to be slow biases (thorax orientation error correlation 0.93 / 0.86 / 0.80 at lags of 1 / 2 / 4 frames):
filters of the output gain at most 3-5% and the correlation does not predict a window gain. The small set had hit
its ceiling (0.043-0.045 for every variant). Capacity: train / validation 0.023 / 0.044 mm on the small set
(data-limited); the angle head is 2-3x worse than the angles from points even on training frames (one linear layer
on the global vector).

**Stages 9-10 (09-27/28): refinements on the full set (colour, rendering loss off).** Reference recipe at 40 ep:
four seeds 0.0345, 0.0345, 0.0321, 0.0345 mm. One change each: 80 epochs 0.0292 (v17, -13.9%: better); decoder 3
0.0322 (-5.0%: probable, not established); wide 2D encoder 0.0332 (-2.2%: not established); per-worker augmentation
streams 0.0382 (+12.6%: worse); the old rendering loss (v16) +7.6%: worse; "geo" angle heads that measure the angles
on the points and learn a correction halve the angle-head error (3.82 -> 1.91 deg) but cost the points 6-13%
(pooled +8.5%); the first explanation (the encoders lose the angle loss as an auxiliary task) was refuted by a run
that keeps that gradient path and was still worse; the mechanism is unknown. v28 = colour + decoder 3 + 80 epochs
= 0.0266 mm, the best model.

**Stage 11 (2026-11-18): from simulation to the real recording.** Summarised in `docs/sim_to_real_ideas.md`: the
up/down finding and its transform, the degradation ladder, stand-in recordings scored with labels, the hanging legs
and the semi-transparent rim as the main real gap, the limits of a label-free stage, and where time helps.

## 10. Other kinds of input: noise, grey images, real recordings

A trained network has no setting that switches it to another kind of input: its weights fit the input it was
trained on. What to do instead:

| input | what to do | evidence |
|---|---|---|
| another input mode (grey, masks) | train with that `--input-mode` | a colour model cannot read grey images (channel count) |
| noisy, blurred, darker, paler wings, recorder cut, smaller fly | train on the degradation mixture `--degrade 1.0 --degrade-ramp 20` (grey or mask input; data built with `--parts`) | a grey model trained on clean images is 2.3x worse at full severity (0.0572 -> 0.130 mm); trained on the mixture it loses 7% there (0.0600 clean, 0.0643) |
| real recordings of this rig | a grey model trained on the mixture; `ffgs.predict --frames-dir ... --views opposite` | without the transform the real fly comes out belly-up; the real gap is larger than this mixture (hanging legs, rim: `docs/sim_to_real_ideas.md`) |
| a model that never saw the new input | `ffgs.predict ... --adapt-bn N` (AdaBN) | clean-trained grey model at full severity 0.130 -> 0.108 mm (-16.5%), clean input +2.6%; a mixture-trained model gets worse (+6%): never combine |

```
# a grey model for real-like input (the recipe of the 2026-11-18 run f_ramp: 85 flights, 40 epochs, about 80 min)
python -m ffgs.train --run my_grey --data $DATA/data_fullp --input-mode gray --point-decoder 2 \
    --rot-aug-deg 60 --rot-aug-p 0.5 --w-render 0 --degrade 1.0 --degrade-ramp 20
# its numbers then: clean 0.0373 mm, severity 1 0.0452 mm on the small-set validation flights;
#                   clean 0.0486 mm, severity 1 0.0563 mm on the full-set validation flights
# score on degraded synthetic frames (labels known), optionally with AdaBN for a model trained without the mixture
python -m ffgs.predict --run my_grey --data $DATA/data_5kp/v1_val.h5 --degrade 1.0 [--adapt-bn 512]
# predict a real recording: frame folders f####/{images/P<n>CAM<c>.png, transforms.json}, i.e. gsplat-core step-1 output
python -m ffgs.predict --run my_grey --frames-dir <frame folder root> --frames 200 400 --views opposite
```

The degradations (`ffgs/degrade.py`) act on the grey crops when a sample is built and are all scaled by one
severity s in [0, 1]: the wing membrane becomes paler (alpha 0.55 down to 0.30 at s = 1, applied as T -> T^gamma
to the membrane transmittance on the wing pixels of the part-id crops, a 1 px rim included) and uneven (a smooth
random texture of up to +/-12%); the fly gets darker or lighter (gain 1 - 0.05 s .. 1 + 0.20 s, and +/-8% s per
camera); extra Gaussian blur up to 1.2 s px; Gaussian noise up to 5 s grey levels; a per-camera recorder cut
(pixels at or above 250 - 100 s U(0, 1) become white, as the real recorder stores only darker pixels); and a zoom of
images and labels about the cube centre by 1 - 0.15 s .. 1 + 0.05 s (the real fly is 8-11% smaller). The ranges were
set from measurements of the real frames (body grey 37 against 53, wing interior grey 111-120 against 94, recorder
cut 150-203). Training draws s per sample from U(0, S) so the easy levels stay in the mixture, S grows linearly over
`--degrade-ramp` epochs, and a time window gets one draw for all its frames with its own noise per frame. A run with
`--degrade` also scores the validation flights through the degradations at the end (`metrics.json`,
`degraded_val`); `ffgs.predict --degrade S` and the validation use a fixed draw per row (seed 1234).

`ffgs.predict` writes `runs/<run>/predict_<tag>.npz` (or `--out`): frame ids, points in world coordinates (cm),
cube centres, the six wing angles measured on the points and from the head, the part ids and names, and for
data-set rows the per-frame errors; it prints a JSON summary. Frame folders are cropped exactly like the training
data (silhouette centroid per camera, 256 px, triangulated centre); `--rgb-suffix _rgb` reads the colour render of a
simulated clip for colour models. AdaBN (`ffgs/adabn.py`) resets the running statistics of every batch-norm layer
and re-estimates them as a cumulative average over the first N frames of the input, with the rest of the network
in eval mode; weights unchanged, no labels.

## 11. Relation to fly_gsplat (gsplat-core)

- Input format: the frame folders this code reads (`f####/images/P<n>CAM<c>.png` on white 255 and
  `f####/transforms.json` in the nerfstudio format, OpenGL camera-to-world, metres) are exactly the output of
  gsplat-core step 1 (`dataset/`). `ffgs.common.cameras_from_transforms` converts them to OpenCV world-to-camera
  K, R, t in cm (x_cam = R x + t; R = diag(1, -1, -1) R_gl^T, t = -R c with c the camera centre x 100). Cameras
  are read in file order (CAM1..4).
- World frame and units: the easyWand calibration frame, in cm here and in metres in gsplat-core. In the real rig
  -z is up; gsplat-core uses `--up=-z` for real data and `--up=+z` for synthetic data, which matches this code's
  `--views opposite` and `--views as_is`. `realview.plan` derives the transform from the calibration of the
  folder (one rotation of the world by 180 deg about a horizontal axis, the opposite camera for every view, a roll
  of the views and a reordering, found from the rig's mirror symmetry: three cameras 120 deg apart plus one near
  the axis; for ctrl_009_002 the virtual cameras end 1.1-1.7 deg from the training cameras). A rig with another
  geometry needs its own check of that plan.
- Synthetic data: both projects use the same renderer and the same 96 flights. Before comparing on synthetic test
  segments, check that they are not among the 85 training flights listed in `synth/data/rollouts/index.csv` of
  the branch synth-renderer.
- Angle conventions differ. This code gives the flybody hinge angles of section 4.3, relative to the thorax frame
  of the model; gsplat-core gives JEB angles (phi / theta / eta relative to a stroke plane tilted 45 deg from the
  body axis, body yaw / pitch / roll from body and hinge axes). Both can be computed from the same quantities:
  this code provides the thorax rotation and the rigid fit of each wing (span and chord follow from the wing
  template), so a conversion to the JEB convention and an `angles.csv` writer are a small, well-defined task
  that has not been done.
- Accuracy is not comparable yet: gsplat-core reports smoothed per-angle RMSE in the JEB convention on 9 synthetic
  16 kHz test segments (median: body yaw 3.8, pitch 0.75, roll 5.1; wing phi 4.8 / 5.8, theta 5.2 / 3.9, eta 7.1 /
  6.5 deg); this code reports the mean absolute error of the six flybody angles per frame (v28: 1.33 deg on clean
  colour renders; grey models on real-like renders: section 10 and `docs/sim_to_real_ideas.md`). A comparison
  needs the same segments, the same convention and the same metric.
- Representation: gsplat-core reconstructs Gaussians per frame and then needs a motion-based segmentation into
  body and wings; here every point carries its part label and its identity across frames.

## 12. Open problems and candidate next steps

1. Pose coverage: banked attitudes (|bank| > 45 deg) are the largest synthetic error; render flights with such
   attitudes, or push the rotation augmentation towards them.
2. A deployable input with the colour model's accuracy: on the small set colour beats backlit grey by 30%, but real
   video is backlit grey. Candidates: distillation from a colour model into a grey one; a 2D part-segmentation
   front end.
3. Angle read-out: the angles measured on the points are 2-2.5x better than any learned head; a body frame from the
   whole body plus the two wing hinges halves the roll error (`docs/sim_to_real_ideas.md`, read-out).
4. Comparison with gsplat-core (section 11): JEB conversion, `angles.csv` writer, same synthetic test segments.
5. Real video: a grey model trained with the real gap included (legs, rim: `docs/sim_to_real_ideas.md`), and a
   few hand-labelled real frames to turn estimates into measurements.

## 13. Conventions and gotchas

- Units: cm everywhere inside the code (points, centres, the cube); mm in reported errors; degrees for angles.
- Cameras: x_cam = R x + t, pinhole K; crops shift the principal point (`common.crop_intrinsics`); pixel (i, j)
  covers [i, i+1) x [j, j+1).
- Frame rates: simulation 5 kHz, `data_fullp` 1250 fps, the real recording assumed 16 kHz. A time window's stride is
  counted in rows of the data set, so it means different times on different sets.
- `cfg["prior"]` must be set before `build_model`, or the prior channels are silently absent (old pitfall).
- Keep the linear angle head and its loss in joint training even though its output is not used: replacing it by a
  learned geo head cost the points (section 9, stages 9-10).
- `ffgs.evaluate` evaluates synthetic frames only; `--skip-real` is accepted for old command lines and does nothing.
- The checkpoint stores the rig's camera matrices (`K`, `R`, `t`), the part ids and names, the training
  configuration (`cfg`), the training arguments (`args`, with the original data path) and a code tag (`code`);
  `weights_note` explains the float16 storage; `load_state_dict` casts the weights back to float32.
