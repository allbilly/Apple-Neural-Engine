"""Screen alternative GPT-2 octet trees against the pinned captures."""
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from silicon.layernorm_boundaries import evaluate


TREES = [''.join(p) for p in permutations('124')] + ['forward', 'reverse']


if __name__ == '__main__':
    root = Path(__file__).parent
    with np.load(root/'m1_layernorm_nonzero.npz') as original, np.load(root/'m1_layernorm_swaps.npz') as swaps:
        print(json.dumps({tree: evaluate(original, swaps, tree) for tree in TREES}))
