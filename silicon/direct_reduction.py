"""Host-only H13 surface adapter. Decoded HWX records never become commands."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from silicon import reduction
from silicon.audit_h13 import require, surface, sweep


def catalog():
    hashes = json.loads(Path(__file__).with_name('h13_direct.json').read_text())
    result = {}
    for name, digest in hashes.items():
        op, spec = name.removeprefix('reduce_probe_').split('_ax')
        axes, dims = spec.removesuffix('_flat').split('_1x')
        axes = list(map(int, axes.split('_')))
        shape = [1, *map(int, dims.split('x'))]
        out = [1 if i in axes else n for i, n in enumerate(shape)]
        if spec.endswith('_flat'):
            out = [1]*len(axes)+[n for i, n in enumerate(shape) if i not in axes]
        result[name] = dict(case=name, operation='reduce_'+op, axes=axes,
                            extent=math.prod(shape[i] for i in axes),
                            ports=[surface(shape, 1), surface(out, 2)], tasks=1,
                            category='direct_stride_candidate', scratch_bytes=0,
                            banks=[[4, 5]], task_sha256=digest)
    return result


_PINNED = catalog()


def verify_corpus(root):
    rows = sweep(root)['cases']
    direct = {r['case']: r for r in rows if r['category'] == 'direct_stride_candidate'}
    require(direct.keys() == _PINNED.keys(), 'direct case set')
    for name, expected in _PINNED.items():
        require(all(direct[name][k] == v for k, v in expected.items()), name)


def capture(desc, x, fill, execute):
    """Pass only host memory to the simulator; x and result use raw FP16 bits."""
    require(isinstance(desc, dict) and isinstance(desc.get('case'), str)
            and desc == _PINNED.get(desc['case']), 'unreviewed direct descriptor')
    src, dst = _PINNED[desc['case']]['ports']
    require(x.dtype == '<u2' and list(x.shape) == src['shape'], 'raw FP16 input shape')
    require(fill in reduction.FILLS, 'destination fill')

    def allocate(port, byte):
        size = (port['total_bytes']+16383)//16384*16384
        buf = bytearray([byte])*size
        return buf, np.ndarray(port['shape'], '<u2', buf, strides=port['strides'])

    source, packed = allocate(src, 0)
    output, logical = allocate(dst, fill)
    packed[...] = x
    execute(source, output)
    return logical.copy()


def simulate(desc, x, fill):
    # Independent row-pitch addressing for the host reference.
    def execute(src, dst):
        def matrix(buf, port):
            n, c, h, w = port['shape']
            pitch = max(32, w)
            rows = np.frombuffer(buf, '<f2', n*c*h*pitch).reshape(-1, pitch)
            return rows[:, :w]

        a, b = desc['ports']
        values = matrix(src, a).reshape(a['shape']).astype('d')
        with np.errstate(all='ignore'):
            reduced = getattr(values, desc['operation'][7:])(axis=tuple(desc['axes']))
            target = matrix(dst, b)
            target[:] = reduced.reshape(target.shape)

    return capture(desc, x, fill, execute)


def protocol():
    sums = [d for d in catalog().values() if d['operation'] == 'reduce_sum']

    def submit(meta, x, fill):
        rows = np.moveaxis(x, meta['axis'], -1).reshape(4, -1).view('<u2')
        # Prefer a single surface for all four lanes. Never split a reduction.
        d = min((d for d in sums if d['extent'] >= rows.shape[1]),
                key=lambda d: (d['extent'], math.prod(d['ports'][1]['shape']) < 4,
                               -d['axes'][0],
                               d['ports'][0]['total_bytes']))
        shape = d['ports'][0]['shape']
        lanes = math.prod(shape)//d['extent']
        results = []
        for start in range(0, 4, lanes):
            chunk = rows[start:start+lanes]
            words = np.zeros((lanes, d['extent']), '<u2')
            words[:len(chunk), :rows.shape[1]] = chunk
            # Audited sum layouts have contiguous logical reduction axes or
            # singleton dimensions outside the channel axis.
            out = simulate(d, words.reshape(shape), fill)
            results.extend(out.ravel()[:len(chunk)])
        return dict(fill=fill, output_hex=np.asarray(results, '<u2').tobytes().hex(),
                    descriptor=d['case'], padding=d['extent']-rows.shape[1],
                    surfaces=math.ceil(4/lanes))

    return reduction.collect(submit, dict(kind='simulation', model='wide-sum',
                                          adapter='h13-direct-host'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    verify_corpus(args.root)
    bundle = protocol()
    report = reduction.compare(bundle)
    errors = report['model_mismatches']['wide-sum']
    print(json.dumps(dict(descriptors=len(_PINNED), cases=report['cases'],
                          outputs_per_fill=report['outputs'], wide_errors=len(errors),
                          fill_errors=len(report['fill_mismatches']),
                          padded_cases=sum(bool(r['runs'][0]['padding']) for r in bundle['records']),
                          hardware_submissions=0)))
    require(not (errors or report['fill_mismatches'] or report['control_mismatches']),
            'host replay mismatch')
