# fly_synth_trained

Feed-forward reconstruction of a flying fruit fly from four calibrated camera views, trained only on
synthetic data with exact labels. Input: four 256 px crops of one frame. Output: 5100 ordered, part-labelled
surface points (plus wing angles and root pose); body and wing poses are read off the points by rigid fits.

This is the version of 2026-09-28 (end of the synthetic-only phase of the project `fly_ffgs`) with its
reference model `v28`: colour input, 85 training flights, validation point error 0.0266 mm, wing angles
measured on the points 1.33 deg. Added on 2026-11-19: training with real-like degradations, the transform for
the real rig (whose cameras look at the fly from below), AdaBN, and one prediction entry point.

| path | content |
|---|---|
| `AGENTS.md` | everything an agent needs: data, network, training, evaluation, experiment history, other inputs, open problems |
| `docs/design_decisions.md` | why an ordered, part-labelled point set, and why no Gaussian splatting |
| `docs/sim_to_real_ideas.md` | the sim-to-real ideas and findings of 2026-11-18 |
| `ffgs/` | the code (network, training, data sets, degradations, real-view transform, AdaBN, prediction, evaluation) |
| `scripts/` | rendering of the synthetic training data, the renderer's colour-look patch, attitude evaluation |
| `runs/v28/` | the model (`best.pt`, weights only, 52 MB) and its training records |

Quick start (CUDA machine with PyTorch 2.1 and gsplat 1.4; `$DATA` = the folder with the data sets built as in
`AGENTS.md` 4.5):

```
python -m ffgs.predict --run v28 --data $DATA/data_fullp/v1_val.h5
python -m ffgs.train --run my_run --data $DATA/data_fullp --input-mode rgb --point-decoder 3 --epochs 80 \
    --rot-aug-deg 60 --rot-aug-p 0.5 --w-render 0
```

No data in this folder: the renderer and the 96 simulated flights are on the branch `synth-renderer`
(`AGENTS.md` 4.5 shows how to regenerate the data sets). `v28` reads only the natural colour render. For grey,
noisy or real input see `AGENTS.md`, section 10.
