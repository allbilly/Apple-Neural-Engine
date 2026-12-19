"""Single-swap controls for the two leading GPT-2 LayerNorm hypotheses."""
from hashlib import sha256
import json

import numpy as np

from silicon.gpt2_scratch import require
from silicon.layernorm_design import COUNT, RADIUS, vectors
from silicon.layernorm_groups import eight, finish, four
from silicon.whisper_center import half
from silicon.whisper_scaling import FACTORS, product

PLAN = '5c2d770dcaff3e1c084c06795d33819b51c8091cab3657be1d40da3917007052'
OUTPUT = '81409032540a029fff9718f1d6eaae7a9f76d8748f0ce5b081d81ca965fe7c23'

def predict(rows):
    x = rows.astype('d')
    groups = product(x.reshape(-1, 4, 192), FACTORS['upper'], 'half')
    merged = dict(four(groups))['01_12_12']
    contiguous = half(dict(finish(eight(merged, 2)))['lanes12_12'])
    groups = x.reshape(-1, 192, 4).transpose(0, 2, 1)
    scaled = product(eight(groups, 8), FACTORS['descriptor'], 'float')
    merged = dict(four(scaled))['reverse_11_24']
    interleaved = half(dict(finish(merged))['lanes1_12'])
    matches = x[None, :, :COUNT] == np.stack([contiguous, interleaved])[:, :, None]
    require(np.all(matches.sum(2) == 1), 'outside ladder')
    return matches.argmax(2).astype('u1')


def baseline(seed):
    rng = np.random.default_rng(seed)
    delta = rng.integers(1, 1537, size=351)/16
    return np.r_[1.5+np.arange(-RADIUS, RADIUS+1)/1024,
                 rng.permutation(np.r_[1.5+delta, 1.5-delta, 1.5])].astype('<f2')


def select(seed):
    row = baseline(seed)
    # Commutative pairs: groups 0/1 or 2/3 for the contiguous merge;
    # the first two operands of either triple for the interleaved tree.
    pairs = [(i, i+192) for i in range(COUNT, 576) if i//192 in (0, 2)]
    pairs += [(i, i+32) for i in range(COUNT, 736) if (i//32) % 8 in (0, 3, 6)]
    pairs = [(i, j) for i, j in pairs if row[i] != row[j]]
    rows = np.tile(row, (len(pairs)+1, 1))
    for k, (i, j) in enumerate(pairs, 1):
        rows[k, [i, j]] = row[[j, i]]
    positions = predict(rows).astype(int)
    change = positions[:, 1:]-positions[:, :1]
    used, chosen = set(), []
    for distance, axis, count in [(192, 1, 3), (32, 0, 3), (192, None, 1)]:
        eligible = [k for k, (i, j) in enumerate(pairs) if j-i == distance
                    and (not change[:, k].any() if axis is None else
                         change[axis, k] and not change[1-axis, k])]
        if axis is not None:
            eligible.sort(key=lambda k: -abs(change[axis, k]))
        for k in eligible:
            if used.isdisjoint(pairs[k]):
                chosen.append(pairs[k])
                used.update(pairs[k])
                count -= 1
                if not count:
                    break
        require(count == 0, 'insufficient separating swaps')
    return chosen


def design():
    x, gain, bias = vectors()
    rows = x.reshape(32, 768)
    swaps = []
    for group, seed in enumerate((501, 502, 503, 504)):
        start = group*8
        row = baseline(seed)*(-1 if group % 2 else 1)
        rows[start:start+8] = row
        chosen = select(seed)
        for k, (i, j) in enumerate(chosen, 1):
            rows[start+k, [i, j]] = row[[j, i]]
        swaps.append(chosen)
    return dict(x=x, gain=gain, bias=bias, swaps=np.array(swaps, '<u2'),
                names=np.array(['contiguous', 'interleaved']), zero_channels=predict(rows))


def fingerprint(data):
    h = sha256()
    for key in ('x', 'gain', 'bias', 'swaps', 'names', 'zero_channels'):
        h.update(data[key].tobytes())
    return h.hexdigest()


def analyze(data, measured, output):
    actual = np.asarray(measured, dtype=int).reshape(4, 8)
    changes = actual[:, 1:]-actual[:, :1]
    aligned = output.view('<u2').reshape(4, 8, 768).copy()
    for group, swaps in enumerate(data['swaps']):
        for row, (i, j) in enumerate(swaps, 1):
            aligned[group, row, [i, j]] = aligned[group, row, [j, i]]
    differences = (aligned[:, 1:] != aligned[:, :1]).sum(2)
    scores = {}
    for name, predicted in zip(data['names'], data['zero_channels']):
        p = predicted.astype(int).reshape(4, 8)
        delta = p[:, 1:]-p[:, :1]
        scores[str(name)] = dict(positions=int((p == actual).sum()),
                                 shifts=int((delta == changes).sum()),
                                 changed_flags=int(((delta != 0) == (changes != 0)).sum()))
    return dict(shifts=changes.tolist(), changed_words=differences.tolist(), scores=scores)


if __name__ == '__main__':
    data = design()
    print(json.dumps(dict(plan=fingerprint(data), predictions=data['zero_channels'].tolist())))
