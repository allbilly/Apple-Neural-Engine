"""Hold RMS fixed while inserting exact-zero centering witnesses."""
import numpy as np

from silicon.gpt2_scratch import require
from silicon.whisper_center import half, scale

PLAN = '72500c3ddce071c2de7cb091bc91a258a6953ec18bdc789a94a561408ad34ff1'
OUTPUT = '7e374819562af84893e2b70871cc7ad1673f3c143ee884219218b12db1bd1c5f'


def design():
    rows, gains = [], []
    for rms in (1, 8):
        for i in range(8):
            a = np.tile([59, 209, 8, 171, 147, 44, 28, 174], (24, 1))
            # Four equal quartets -> one doubled quartet and three zeros.
            a[0, i] *= 2
            a[1:4, i] = 0
            for layout, g in [(a, 1-2**-10), (a.T, 1-2**-11)]:
                rows.append(np.repeat(layout.ravel(), 4)*np.tile([1, 1, -1, -1], 192)*rms/128)
                gains.append(g/rms)
    x = np.stack(rows)
    r = np.repeat([1., 8.], 16)[:, None]
    require(np.all(x.mean(1) == 0) and np.all(x.var(1) == r[:, 0]**2), 'moments')
    g = np.array(gains)[:, None]
    models = dict(transfer=(0, g), uniform=(0, (1-2**-11)/r), exact=(0, 1/r),
                  positive=(r/2048, g), negative=(-r/2048, g))
    predicted = np.stack([scale(half(x-c), s).view('<f2')+np.float16(0)
                          for c, s in models.values()])
    gain = np.ones((1, 1, 1, 768), '<f2')
    return dict(x=x.astype('<f2').reshape(1, 1, 32, 768), gain=gain, bias=np.zeros_like(gain),
                names=np.array(list(models)), predicted=predicted)


def compare(d, pair):
    require(pair.shape == (2, 1, 1, 32, 768) and pair.dtype == '<f2' and
            pair[0].tobytes() == pair[1].tobytes() and np.isfinite(pair).all(), 'dual fill')
    x = d['x'].reshape(32, 768)
    y = pair[0].reshape(32, 768).view('<u2')
    def align(v):
        return v[::2].reshape(16, 24, 8, 4).swapaxes(1, 2).reshape(16, 768)
    require(np.array_equal(align(x), x[1::2]), 'alignment')
    errors = (d['predicted'].view('<u2') != y).sum((1, 2))
    return dict(errors=dict(zip(d['names'].tolist(), errors.tolist())),
                witness_bits=np.unique(y[x == 0]).tolist(), witnesses=int((x == 0).sum()),
                changed=(align(y) != y[1::2]).sum(1).tolist())
