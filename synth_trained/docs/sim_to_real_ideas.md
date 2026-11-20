# Sim-to-real: ideas, methods and findings of 2026-11-18

On 2026-11-18 the project went from synthetic validation to the real recording (`ctrl_009_002`, frames 200-399,
16 kHz assumed, no labels). This file records the reasoning, the methods and the numbers. Three general parts are
shipped in this folder's code (the degradation mixture, the real-view transform, AdaBN); for every other method
below the description is meant to be complete enough to reimplement it.

| part | shipped here | section |
|---|---|---|
| degradation mixture: wing transparency and texture, darkness, blur, noise, recorder cut, size | `ffgs/degrade.py`, `ffgs.train --degrade` | 2 |
| real-view transform (the rig's cameras look from below) | `ffgs/realview.py`, `ffgs.predict --views opposite` | 1 |
| AdaBN | `ffgs/adabn.py`, `ffgs.predict --adapt-bn` | 8 |
| stand-in recordings | no | 3 |
| hanging legs and semi-transparent rim as degradations | no | 4 |
| label-free stage on real video | no | 5 |
| pose read-out through the wing hinges, time-aware read-out | no | 6 |
| time windows as input, smoothing | window: yes (`--window`); smoothing: no | 7 |

The question, as the project owner put it: a curriculum from clean simulation to real video that adapts to worse
and worse inputs while keeping what was learned on the good ones; time as one candidate ingredient; and the poses,
not point-by-point agreement, as the product.

## 1. Up and down: the rig looks at the fly from below

In the calibration frame of the real rig +z points down. The four cameras sit at z = +20 .. +37 cm and look
towards -z; the real fly's legs hang towards +z, towards the cameras; so the real cameras see the fly's ventral
side. The simulated scene was built with +z up and the same camera matrices, so every training image shows the
fly from its dorsal side. Every model reconstructed the real fly belly-up: the predicted ventral side pointed away
from the real legs in 92-98% of the frames, while silhouette coverage stayed high (0.91), because a belly-up fly
has nearly the same silhouettes.

The fix needs no re-rendering. Backlit images are shadows, so a camera on the opposite side of the fly, on the
same line of sight, records the mirror image (exact for parallel rays; the fly is 3 mm long at 20-37 cm). A real
frame is re-expressed in three steps (`ffgs/realview.py`):

1. opposite view: each camera becomes its mirror through the cube centre c: R' = diag(-1, 1, -1) R,
   t' = -R' (2c - C) with C the camera centre; the image is mirrored left-right and the principal point moves
   accordingly (cx' = S - cx - 2 fx rho / Z, cy' = cy + 2 fy omega / Z, with rho, omega the lateral offsets of c in
   the camera frame and Z its depth);
2. turn the world by 180 deg about a horizontal axis through c, which puts the virtual cameras back on the +z
   side with the fly dorsal side up (exact: images unchanged);
3. roll each view by 180 deg about its optical axis where needed and reorder the views, so that the four virtual
   cameras sit where the four training cameras sit. The rig (three cameras 120 deg apart plus one near the axis)
   is mapped onto itself by this; for ctrl_009_002 the axis azimuth is 179.5 deg, the view order 2, 1, 3, 4, all
   views rolled, and the virtual cameras end 1.1-1.7 deg from the training cameras.

The network's output in the turned world is turned back with the same rotation (`points_to_world`). On simulated
frames the turned true points project onto the transformed crops exactly. With the same checkpoints and no
training: belly the right way in 200 of 200 frames (before: 16 of 200), silhouette coverage 0.91 -> 0.97, the shape
residuals and the frame-to-frame jitter roughly halved, three models with different inputs agree on the wing
directions within 2-5 deg. The collaborator's gsplat-core also uses -z as up for real data. An earlier per-frame fit
from the collaborator's side (September 2026) chose the head end with +z as up and very probably had head and tail
swapped on this recording (its body axis pointed about 172 deg away from ours, 7-9 deg as an undirected line); the
current gsplat-core rule (head = the end that points up, decided per chain) agrees with the transform above.

## 2. The labelled ladder (stage A)

One severity s in [0, 1] scales every degradation of the clean grey render (definitions in `AGENTS.md` section
10). Each training sample draws its own s from U(0, S): the easy levels stay in the mixture, which is what keeps
the earlier knowledge, and S grows over the first epochs (`--degrade 1.0 --degrade-ramp 20`), which is the
curriculum. Control: the flat mixture (S = 1 from the first step).

| model (small set, grey, 40 ep) | clean | severity 1 |
|---|---|---|
| clean images only | 0.0572 mm | 0.1299 mm (2.3x) |
| growing range (curriculum) | 0.0600 | 0.0643 |
| flat mixture | 0.0613 | 0.0637 |

With exact labels on every rung the order buys nothing, as the literature predicts (curricula pay where labels are
missing); what matters is that the hard levels are in the mixture. The ranges were set from measurements of the
real frames; at s = 1 the grey-level histogram of the simulated fly pixels covers that of the real ones.

## 3. Stand-in recordings: scoring with labels what the real clip cannot score

On the real clip only self-consistency can be measured (points on the silhouette, rigidity of parts, smoothness),
and a training stage can optimise exactly those. A stand-in recording is a simulated validation flight degraded
with ONE fixed set of degradation parameters for all its frames, as one real recording has one fly and one camera
setting (only the sensor noise and the wing texture change from frame to frame). It can replace the real clip in
any procedure, without its labels, and then be scored with them.

- Clips: one validation flight (Mov073) rendered at 16 kHz (the real frame rate; 640 frames, 80 frames per
  wingbeat against 88 in the real clip), plus the three 5 kHz validation flights of the small set. Scoring sets:
  the frames an adaptation saw, later frames of the same flight, other flights.
- First draw ("v1"): membrane alpha 0.33, wing texture 0.10, gain 1.18, per-camera gains 1.05 / 0.95 / 1.00 / 0.97,
  extra blur 1.0 px, noise 4 grey levels, recorder cuts 160 / 180 / 200 / 170, zoom 0.90, four thin leg lines.
- Calibrated draw ("v3"), fitted to four measurements of the real frames:

| measurement | real clip | v3 |
|---|---|---|
| median grey at 1 / 2 / 3 / 4 / 5 px outside the dark body core | 106 / 143 / 169 / 227 / 248 | 111 / 144 / 166 / 215 / 248 |
| body grey p10 / p50 / p90 | 27 / 41 / 58 | 29 / 44 / 57 |
| wing membrane grey p10 / p50 / p90 | 98 / 128 / 166 | 113 / 132 / 163 |
| fine noise (std of grey minus its 3x3 median), wing / body | 2.9 / 3.7 | 3.5 / 2.9 |

  v3 = six real legs (section 4), rim 3 px at opacity 0.45, membrane alpha 0.35, gain 1.08, noise 3, blur 1.0, the
  cuts and zoom of v1. A real frame next to v3 at the same magnification is the quickest check of such a draw.
- A misreading to avoid: the soft edge of the real body was first taken for blur (about 2.5 px). The real images are
  sharp inside (wing veins, leg edges); the soft edge is a semi-transparent rim of bristles and thin cuticle. A
  blurred stand-in looked far blurrier than the real clip.
- A stand-in with other body proportions (trunk meshes stretched in the thorax frame by 0.92 / 1.00 / 1.12 along
  forward / lateral / up, wing hinges and legs moved with the surface, label points mapped the same way) cost only
  7%: the network follows another body shape without much loss.

## 4. What the real gap is made of: hanging legs and a rim

On the real clip the predictions of the mixture models were far less rigid than on any simulated rung (thorax 0.10
mm, wings 0.12-0.15 mm from their best rigid fit, against 0.03 / 0.05 mm in simulation). Comparing real frames with
stand-ins found two things the simulation did not show.

**Hanging legs.** The real fly lets six thick legs hang below the body; the model flies with folded legs.
Algorithm used (all lengths in cm of the model; z up in the simulated world): the six legs start at the coxa
positions of the model, in the thorax frame T1 (0.0317, +/-0.0209, -0.0272), T2 (-0.0144, +/-0.0241, -0.0425),
T3 (-0.0377, +/-0.0192, -0.0402), taken as the nearest label points of the folded legs and moved with the fly.
Axes: forward = head centre minus abdomen centre, ventral = leg-point centre minus thorax centre made orthogonal to
forward, left = forward x ventral, hang = 0.6 ventral + 0.4 world-down. Per leg (left = +1, right = -1; pair 0 / 1 / 2
= front / middle / hind) three segments: femur direction 0.9 hang + 0.6 side left + f forward + 0.25 n (f = 0.5,
0, -0.6), tibia hang + 0.2 side left - 0.5 forward (middle and hind only) + 0.3 n, tarsus = tibia + 0.35 n (n
standard normal, directions normalised); lengths 0.055-0.075, 0.055-0.075, 0.040-0.065; widths 0.010-0.014,
0.006-0.009, 0.003-0.005; greys 53-75, 60-100, 80-140; each leg present with probability 0.9. The same 3D segments
are drawn into all four views as anti-aliased lines (the image takes the minimum of image and line), the draw is
fixed per clip, and the labels do not change, so the network learns that legs are neither body nor wing. In the
training mixture legs appear with probability 0.8 s.

**Rim.** Every pixel outside the opaque parts (body and folded legs from the part-id crops, plus the drawn legs)
within w px of them gets at most the grey 255 - a (255 - 53); w = s U(0, 4) px and a U(0.3, 0.6) in the mixture,
w = 3 and a = 0.45 in the v3 stand-in. The inside of the fly stays sharp.

**Costs and gains, with labels.** On the 16 kHz stand-in the six legs raise the point error of the small-set
mixture model by 61% (0.054 -> 0.087 mm on unseen frames) and reproduce the real clip's signature: the fitted
thorax looks about 10% shorter and 10% deeper than the model's (for the mask model all four numbers of the real clip
are matched). On v3 (legs + rim) the mixture models are twice as bad as on clean validation. Adding the two as
labelled rungs (fine-tuning on the mixture plus legs and rim):

| model | v3, 16 kHz, unseen frames: points / body rotation / wing angles | v3, three 5 kHz flights: points | clean validation |
|---|---|---|---|
| small set, control (10 more epochs, no new rung) | 0.115 mm / 8.1 / 5.1 deg | 0.119-0.123 | 0.0588 |
| + legs | 0.074 / 5.1 / 3.6 | 0.085-0.087 | 0.0597 |
| + rim | 0.089 / 7.5 / 5.0 | 0.095-0.096 | 0.0596 |
| + legs and rim | 0.067 / 4.3 / 3.4 | 0.074-0.078 | 0.0609 |
| full set, mixture (40 ep) | 0.075 / 4.0 / 3.2 | 0.087-0.090 | 0.0373 (small-set val flights) |
| full set, + legs and rim (5 more epochs) | 0.056 / 3.8 / 3.1 | 0.065-0.066 | 0.0367 |

The same small-set runs, which never saw a real frame, also improve every label-free number on the real clip
(wing rigid residual 0.158 / 0.135 -> 0.102 / 0.082 mm, thorax turn per frame 1.61 -> 0.70 deg, second difference
of the points 0.025 -> 0.012 mm). The number of training flights matters as much: 85 instead of 12 flights halve
the body rotation error on v3 (4.0 against 9.4 deg). Still missing after legs and rim: the stand-in is easier than
the real clip by the label-free numbers (thorax rigid residual 0.03 against 0.07 mm for the best model); candidates
are the wing veins, the real leg posture, and a deformation of the fitted thorax in step with the wingbeat that the
real clip shows (0.03 mm, five times the simulated level) and nothing explains yet.

## 5. The label-free stage on real video (stage B)

Every training batch holds the labelled synthetic samples and, in the same forward pass (one set of batch-norm
statistics), three triplets of consecutive real frames (frames 200-359 for training, 360-399 held out). Three terms
need no labels:

- silhouette (weight 1): the mean distance-transform value of the real silhouette at the projected points (0
  inside) plus, per view, the mean distance from 256 sampled silhouette pixels to the nearest projected point; both
  divided by the crop size; the silhouette is the opened mask (grey < 240, 7x7 opening), so thin legs are excluded;
- rigidity (weight 10, cm): the mean distance of thorax and wing points to the best similarity fit (rotation, one
  scale, translation; Umeyama, no gradient through the fit) of their templates; an option replaces the thorax
  template by one shape per video, the mean affine stretch of the network's own predictions with the volume kept,
  re-estimated every epoch;
- temporal (weight 10, cm): the mean absolute second difference X(i+1) - 2 X(i) + X(i-1) of the world points over
  each triplet (in the real world frame, after turning back).

Fine-tuning: 10 epochs at learning rate 1e-4 from the small-set mixture model, 5 epochs from the full-set model;
control runs repeat the same fine-tuning without the real frames.

| run | where scored | result |
|---|---|---|
| small set, real clip | real held-out frames (label-free) | rigid residual thorax 0.106 -> 0.047 mm, wings 0.158 / 0.135 -> 0.092 / 0.082; thorax turn per frame 1.61 -> 0.34 deg; second difference 0.025 -> 0.007 mm; clean validation +8% |
| same | v3, 16 kHz (labels) | points 0.115 -> 0.083 mm (-28%), body rotation 8.1 -> 3.6 deg |
| same | v3, three 5 kHz flights (labels) | points -5 to -13%, no gain on body rotation or wing angles |
| small set, the v3 stand-in video itself | its own frames / later frames (labels) | points 0.142 -> 0.120 / 0.115 -> 0.091 mm; body rotation 13.4 -> 13.4 / 8.1 -> 6.4 deg, wing angles 8.7 -> 9.4 / 5.1 -> 4.6 deg; thorax rigid residual 0.006 mm; about 30% worse on a stand-in without legs and rim |
| same without the temporal term | later frames (labels) | body points worse than the control (0.119 -> 0.152 mm) |
| full set after legs and rim, real clip | v3 (labels), clean validation | no measurable gain (16 kHz 0.056 -> 0.057 mm; 5 kHz flights +2-8%); clean validation +4-10% |

Reading: the terms can be satisfied almost perfectly (a rigidity residual several times below any labelled
model) while the poses on the very frames they were fitted to do not improve; self-consistency is not accuracy. Without the temporal term the
silhouette term pulled the body outwards (the real silhouette with its rim is wider than the body). Learned on one
real clip of 200 frames and one body orientation, the gain carries over most to flights that resemble that clip.
For a difference that can be simulated, a labelled rung beats the label-free stage by a wide margin.

## 6. The pose read-out through the wing hinges, and the time-aware read-out

The body rotation from a rigid fit of the 800 thorax points is almost all roll error (grey model: 7.0 of 7.6 deg;
the thorax is a blob of 0.5 mm radius). Better determined: the long axis from thorax + head + abdomen (2200 points,
rigid to 0.02 mm in the labels), and the roll from the two wing hinges.

- Body template: every thorax, head and abdomen label point in the thorax frame, median over the training labels.
- Hinge: the point of each wing template that stays fixed in the thorax frame (least squares over the training
  labels, residual about 0; at y = +0.442 / -0.422 mm in the thorax frame). In a frame its position is s R_w p + c_w,
  with R_w, c_w the rigid fit of that wing, p the hinge in the wing template frame, and s the body scale (similarity
  fit of the body template; one scale per flight in the time-aware version).
- Body rotation: a weighted Kabsch fit of the body template plus the two hinges, the hinges carrying the share h of
  the weight (h = 0.8 per frame, 0.9 with averaging).
- Time-aware version: the predicted world points filtered along time (Savitzky-Golay, 15 frames, order 3, at 16
  kHz), and the hinge positions relative to the body centre averaged over one wingbeat (window from the
  autocorrelation of the wing sweep; 79-88 frames at 16 kHz, 23 at 5 kHz) before the fit.

| read-out | body rotation error | of which roll | wing angles |
|---|---|---|---|
| grey model, thorax fit | 7.6 deg | 7.0 | 4.5 deg |
| grey model, body + hinges per frame | 4.1 | 3.5 | 2.9 |
| grey model, hinges averaged over one wingbeat | 3.7 | 3.2 | 2.6 |
| colour model: thorax fit / per frame / averaged | | | 2.50 / 1.90 / 1.82 |

On the 16 kHz stand-ins (unseen frames, per frame -> time-aware): the small-set mixture model body 4.5 -> 3.4 deg,
wing angles 3.5 -> 2.7; the full-set mixture model 2.5 -> 1.3, 2.3 -> 1.5; a full-set mask model 3.8 -> 1.6 (roll
0.9), 5.3 -> 4.3. The read-out has a floor: on the TRUE points it returns the wingbeat-averaged attitude, about 1
deg from the momentary one, because the simulated thorax rolls with the wingbeat.

## 7. Where time helps and where it does not

- A blind average of the per-frame body rotation over up to four wingbeats gains nothing (roll 5.82 -> 5.69 deg): the
  error is a slow bias, not noise.
- Smoothness of the points: at 16 kHz the true second difference of the points is 0.0033 mm, the predictions have
  0.024 mm (sensor noise as on the real clip); a 15-frame filter removes all of it and the point error falls by only
  5-7%.
- What is constant in the body (the hinges): averaging over one wingbeat cuts the body rotation error by 25-55% and
  the wing angle error by 10-25% (section 6).
- Neighbouring frames as input (three grey frames 1.2 ms apart, the project owner's hypothesis that the colour-to-
  grey loss comes from the missing time input): on clean grey images points -5%, wing angles -8%, body rotation
  -10%, roll -17% against two single-frame seeds that differ by 1-3% (closing 20-40% of the grey-colour gap); on
  real-like input (both fine-tuned with legs and rim) -2% points, -6% wing angles, -8% body rotation weighted over
  four flights, better on two, equal on one, worse on one. Real but small.

## 8. AdaBN (measured 2026-11-19 with this folder's code)

Small-set validation flights, statistics re-estimated on the first 512 frames, scored on all 1597:

| model | clean | severity 1 |
|---|---|---|
| grey, trained on clean images: without / with AdaBN | 0.0572 / 0.0587 mm | 0.1299 / 0.1085 mm |
| grey, trained on the mixture: without / with AdaBN | 0.0600 / 0.0638 | 0.0643 / 0.0682 |

A stopgap for a model that never saw the input; it hurts a model trained on the mixture; training on the mixture is
far better (0.064 against 0.108 mm). Never combine them.

## 9. The real clip, as far as it can be judged

Model: grey, 85 flights, mixture plus legs and rim, time-aware read-out. On the 40 real frames no run trained on:
points on fly pixels 0.991, silhouette covered 0.989, rigid residual thorax 0.073 mm, wings 0.092 mm, thorax turn per
frame 1.27 deg (0.37 after the label-free stage). The reconstructed clip shows 2.3 wingbeats with stroke 37-176 deg,
deviation -11..24 deg, wing rotation 35-168 deg (flybody convention), nearly equal on both sides, body pitch
28.0 +/- 0.7 deg, an animal 0.87 (thorax) to 0.90 (wings) the size of the model. This model and an older mask model
trained months earlier agree within 3.0 deg on the wing angles and 1.6 deg on the body rotation. From the stand-ins
(labels), the expected accuracy is 0.056-0.066 mm on the points, 1.8-3.6 deg on the body rotation and 1.9-3.2 deg on
the wing angles with the time-aware read-out; probably worse on the real clip, which the label-free numbers show to be
harder than the best stand-in.

## 10. The point error and the outline

On the trunk 0.053 mm of point error consists of 0.023 mm along the surface normal and 0.045 mm along the surface
(wings: 0.069 = 0.032 + 0.055 mm); without correspondence (nearest true point) the trunk error is 0.036 mm at a point
spacing of 0.034 mm; part centres are known to 0.02-0.04 mm. The true trunk rolled by 5 deg about its long axis
differs from itself by 0.030 mm point by point and 0.025 mm without correspondence (10 deg: 0.059 against 0.037 mm):
an outline-only criterion cannot see the roll. See `docs/design_decisions.md`.

## 11. Open

Ten to twenty real frames with a few hand-placed landmarks (head, abdomen tip, wing tips, wing hinges) would turn
the estimates into measurements. Further rungs: wing veins, the real leg posture. The wingbeat-locked thorax
deformation of the real clip is unexplained. More real clips with other body orientations would be needed for the
label-free stage to be worth its cost. The real frame rate (16 kHz) is an assumption.
