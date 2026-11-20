"""AdaBN: adapt a trained network to a new kind of input without labels.

The network normalises its 2D and 3D features with batch-normalisation layers whose running mean and variance
were measured on the training images. When the input changes (noise, a darker fly, another camera, a real
recording), those statistics no longer fit. AdaBN re-estimates them on frames of the new input: the weights stay
as they are, nothing is trained, no labels are needed, and it takes seconds. It cannot teach the network anything
it has not learned (for example the legs of a real fly), it only re-centres the features.

    from ffgs.adabn import adapt_bn
    n = adapt_bn(model, batches)   # batches: iterable of argument tuples for model(...), e.g. (inp, Kc, R, t, centre)

`python -m ffgs.predict ... --adapt-bn N` does this on the first N frames of the input before predicting.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def adapt_bn(model: nn.Module, batches) -> int:
    """Replace the running statistics of every batch-norm layer by their average over `batches` (a cumulative
    average, momentum None), with the rest of the network in eval mode (dropout off). Returns the number of
    samples used. The model is left in eval mode."""
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    saved = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    model.eval()
    for m in bns:
        m.train()
    n = 0
    with torch.no_grad():
        for args in batches:
            model(*args)
            n += int(args[0].shape[0])
    for m, momentum in zip(bns, saved):
        m.momentum = momentum
    model.eval()
    if n == 0:
        raise ValueError("adapt_bn: no batches")
    return n
