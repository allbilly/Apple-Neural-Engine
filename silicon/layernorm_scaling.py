"""Scale each GPT-2 LayerNorm group before merging it with the other three."""
import json
from pathlib import Path

import numpy as np

from silicon.gpt2_scratch import require
from silicon.layernorm_capture import verify
from silicon.layernorm_design import COUNT
from silicon.layernorm_groups import candidates, four
from silicon.whisper_center import half
from silicon.whisper_scaling import FACTORS, product


PRIORITY = [0, 6]
SCALES = [(name, precision) for name in FACTORS for precision in ('half', 'float', 'wide')]


def scaled_four(groups):
    """Insert the product variant axis after the four groups, before any lanes."""
    values = np.stack([product(groups, FACTORS[name], precision)
                       for name, precision in SCALES], axis=2)
    yield from four(values)


def predictions(x):
    """Each yielded array has one column per scale and one row per probe."""
    require(x.ndim == 2 and x.shape[1] == 768 and x.dtype == np.float64, 'expected width 768')
    for config, mean in candidates(x, scaled_four):
        yield config, half(mean)


def evaluate(data):
    measured = np.asarray(verify(data)['measured'])
    x = data['x'].reshape(32, 768).astype('d')
    centers = x[np.arange(32), measured]
    screen = dict(predictions(x[PRIORITY]))
    scores = []
    for config, values in predictions(x):
        require(np.array_equal(values[PRIORITY], screen[config]), 'batch-dependent prediction')
        hits = values == centers[:, None]
        for j, scale in enumerate(SCALES):
            scores.append((config+scale, int(hits[:, j].sum()), int(hits[PRIORITY, j].sum()),
                           values[:, j]))

    def summary(rows):
        if not rows:
            return None
        best = max(r[1] for r in rows)
        leaders = [r for r in rows if r[1] == best]
        details = []
        for config, _, _, values in leaders:
            positions = np.where(x[:, :COUNT] == values[:, None], np.arange(COUNT), -1).max(1)
            hits = positions == measured
            details.append(dict(config=config, predictions=positions.tolist(),
                                per_set=hits.reshape(4, 8).sum(1).tolist(),
                                misses=np.flatnonzero(~hits).tolist()))
        return dict(count=len(rows), matches=best, leaders=details)

    return dict(measured=measured.tolist(), priority=PRIORITY,
                priority_histogram=np.bincount([r[2] for r in scores], minlength=3).tolist(),
                overall=summary(scores), both=summary([r for r in scores if r[2] == 2]),
                descriptor_both=summary([r for r in scores if r[2] == 2 and r[0][-2] == 'descriptor']),
                best_by_stage={stage: {factor: max(n for cfg, n, _, _ in scores
                                                   if cfg[1] == stage and cfg[-2] == factor)
                                       for factor in FACTORS} for stage in ('first', 'middle', 'last')})


if __name__ == '__main__':
    with np.load(Path(__file__).with_name('m1_layernorm_nonzero.npz')) as archive:
        print(json.dumps(evaluate(archive)))
