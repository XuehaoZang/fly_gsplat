# Design decisions: the point set, and why there is no Gaussian splatting

Two structural choices of this line, with the reasons that were stated when they were made and the evidence
that came later. The sources are the project's lab notebook (the plan of 2026-09-24, the rendering-loss study of
2026-09-26/27, a point-error analysis of 2026-11-19), which is not shipped; everything needed is summarised here.

## 1. The output is an ordered, part-labelled set of surface points

**What it is.** 5100 points sampled once on the surface meshes of the fly model with a fixed seed (thorax 800,
head 600, antenna 100, abdomen 800, wings 1000 each, halteres 100 each, legs 300 each). Every point keeps its
index and its part label: point i is the same material point in every frame of every flight. The network
predicts their positions relative to the cube centre (cm); a coarse head starts from the mean shape and a
per-point decoder refines each point.

**Why this and not a free point cloud, a mesh or a set of joint angles:**

| reason | what it buys | evidence |
|---|---|---|
| exact supervision per point | the label of point i is known in every synthetic frame, so the loss is a plain L1 per point: no matching (Chamfer / EMD), no ambiguity | the per-point loss carries the whole training signal (section 2) |
| poses follow by geometry | known correspondence makes the rotation of every rigid part a least-squares fit of its template (Kabsch); the wing angles follow from the thorax and wing rotations | on the labels the angles are reproduced to 1e-3 deg; on predictions they are 2-2.5x better than any learned angle head (v28: 1.33 against 3.33 deg) |
| parts come for free | body, left wing and right wing are separated by their labels; no segmentation step | the collaborator's pipeline needs a motion-based segmentation for this |
| the same points over time | the trajectory of a point is the trajectory of a material point | makes temporal read-outs possible (wing hinges averaged over one wingbeat cut the body rotation error by 25-55%) |
| fits a feed-forward network | a fixed-size output; every point can carry a learned identity embedding | the per-point decoder that uses it halved the error (0.116 -> 0.061 mm) |
| one representation for every later use | renderable (each point as a small Gaussian), comparable with ground truth, convertible to angles in any convention | the same output fed the rendering-loss tests, the kinematics and the comparison with other pipelines |
| keeps the roll observable | a roll of the round body about its long axis moves points ALONG the surface and hardly changes the outline; per-point labels see it, an outline criterion does not | the true trunk rolled by 5 deg differs from itself by 0.030 mm point by point but only 0.025 mm as an outline, which is the resolution of the comparison |

**What the point error means.** On the trunk of the recommended grey model, 0.053 mm of point error consists of
0.023 mm along the surface normal and 0.045 mm along the surface; two thirds to three quarters of the squared
error is points sliding on the surface, which leaves the shape where it is. The outline of a part is known to
0.02-0.03 mm and its centre to 0.02-0.04 mm. The product is the pose (body orientation, wing angles); the point
error is a diagnostic that overstates the error of the object, but the per-point labels stay in the loss
because of the roll (last row above).

## 2. Why there is no Gaussian splatting in the final model

**What was planned.** The project started as "feed-forward Gaussian splatting" (hence the package name
`ffgs`): the predicted points were drawn as small Gaussians and compared with the input images by a
differentiable rendering loss (gsplat), weighted separately, so that the same model could later learn from
unlabelled real video through that image loss alone.

**What was tested** (2026-09-26/27, small set, colour or grey input, same recipe; a family counts as better
only beyond a 5% tie zone, twice the difference between two seeds):

| variant | the image loss compares | point error |
|---|---|---|
| fixed grey splats (the first hybrid) | the points as fixed isotropic grey Gaussians against the backlit grey crop | grey input 0.0617 mm; the same without the loss 0.0572 (the loss costs 7.3%); colour input 0.0430 |
| pure labelled point set | no image loss | colour input 0.0438 |
| Gaussian head (real splatting) | per point colour, anisotropic scale, rotation and opacity (0.24 M parameters), rendered against the colour image | colour input 0.0448 |

Colour: all three within the tie zone, so no splatting loss earns its place. Grey: the fixed splat loss is
harmful. On the full set the old rendering loss was again worse (+7.6%, beyond 2 sd and 5% of four seeds).

**Why it does not help here** (probe `gs_probe`, 24 validation frames, predicted points 0.07 mm off on average):

- The fixed grey splat loss is biased: its palette (grey 0 / 115) does not match the render (53 / 94), and
  the TRUE positions score worse than the predicted ones in 24 of 24 frames, so the loss pulls away from the
  true geometry.
- A splat loss with free appearance is unbiased but nearly blind: with colour, size and opacity fitted, the
  image error at the predicted positions is only 2.4% above that at the true positions, and the truth wins in
  half of the frames. At errors of about 1.6 px the appearance absorbs the geometry.
- With exact labels on every synthetic frame, the point loss already gives the full signal; a weak and partly
  wrong image signal only adds noise. Silhouette scores of rendered points can also be raised by spreading the
  points, which once looked like progress (stage 1).

**Decision** (the project owner, 2026-09-27): a pure labelled point set; `--w-render 0` is the default. The code stays
(`ffgs/render.py`, `--w-render`, `--gauss-head`).

**Scope.** Rejected only under ideal labelled synthetic conditions. Where labels are missing, an image loss is
the natural teacher, but the work of 2026-11-18 showed its limit: silhouette, rigidity and smoothness terms on a
real-like video were satisfied almost perfectly while the body orientation on the very frames they were fitted to
did not improve (`docs/sim_to_real_ideas.md`, section 5). If
splatting comes back, it should be an unbiased loss with fitted appearance on unlabelled frames, judged on
labelled stand-in recordings, not by its own image error.

## 3. Other structural choices, in one line each

- Back-project the 2D features into a voxel cube with the known calibration, so the network never learns camera
  geometry (AGENTS.md, section 5).
- Read the angles off the predicted points instead of trusting a learned head (rule 5 of AGENTS.md).
- Rotate fly and cameras together for augmentation: images and labels stay exact without re-rendering.
- Never feed predictions back as inputs: every recursive variant drifted (28-160 mm).
