"""Offline feasibility study; no claim of native fused command execution."""
from pathlib import Path
import numpy as np

root = Path(__file__).parent
with np.load(root/'m1_activations.npz') as act:
    with np.errstate(invalid='ignore'):
        x = act['x'].view('e').astype('f')
    sigmoid = act['sigmoid'].view('e').astype('f')
    valid = np.isfinite(x) & (np.abs(x) <= 8)
    silu = (x[valid]*sigmoid[valid]).astype('e')
    with np.load(root/'vectors/act_silu.npz') as ref:
        diff = silu.view('H') != ref['standalone'][valid]
        print('SiLU via captured sigmoid vs M2 standalone:', diff.sum(), '/', len(diff), 'different')

rng = np.random.default_rng(42)
for k in (192, 768, 4096):
    x = rng.normal(size=(32, k)).astype('f')
    # Estimate the effect of moving each boundary through a half buffer.
    h = x.astype('e').astype('f')
    rms = x / np.sqrt(np.mean(x*x, axis=1, keepdims=True)+1e-6)
    squares = (h*h).astype('e').astype('f')
    scale = (1/np.sqrt(np.mean(squares, axis=1, keepdims=True)+1e-6)).astype('e')
    estimate = (h*scale).astype('e')
    soft = np.exp(x-x.max(axis=1, keepdims=True))
    soft /= soft.sum(axis=1, keepdims=True)
    numerator = np.exp(h-h.max(axis=1, keepdims=True)).astype('e').astype('f')
    approx = (numerator/numerator.sum(axis=1, keepdims=True)).astype('e')
    print(k, 'max |RMSNorm error|', np.max(abs(estimate-rms)),
          'max |softmax error|', np.max(abs(approx-soft)))
