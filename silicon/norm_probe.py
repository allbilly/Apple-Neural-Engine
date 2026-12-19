"""Generate offline FP16 predictions or compare reviewed Asahi captures."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile

import numpy as np


def inputs():
    rng = np.random.default_rng(42)
    for width in (192, 768, 4096):
        yield f'normal{width}', rng.normal(size=(32, width)).astype('f').astype('<f2')
    for width in (3, 4, 5, 31, 32, 33, 127, 128, 129, 1023, 1024, 1025):
        x = np.zeros((10, width), '<f2')
        x[1] = -0.
        x[2, :3] = [2**-24, 2**-14 - 2**-24, 2**-14]
        x[3, :3] = [255.875, 256, -256]
        x[4, :3] = [65504, -65504, 1]
        x[5] = -18
        x[5, -1] = 0
        x[6, 0] = x[6, -1] = 17
        x[7] = 1
        x[7, 0] = 4096
        x[8] = -np.inf
        x[9, :3] = [np.nan, np.inf, -np.inf]
        yield f'edge{width}', x


def trace(x, rounded, square_table=None):
    """Reduce the last axis; stage values are widened after optional FP16 storage."""
    stages = {}

    def put(name, value):
        bits = value.astype('<f2')
        stages[name] = bits.view('<u2')
        return bits.astype('d') if rounded else value

    with np.errstate(all='ignore'):
        h = put('input', x.astype('d'))
        square = put('square', h*h if square_table is None else
                     square_table[x.view('<u2')].view('<f2'))
        put('rsqrt', 1/np.sqrt(h))
        if h.ndim == 2:
            put('reduce_mean', h.mean(-1, keepdims=True))
            mean = put('mean_square', square.mean(-1, keepdims=True))
            denom = put('epsilon_added', mean + 1e-6)
            scale = put('scale', 1/np.sqrt(denom))
            put('rmsnorm', h*scale)
            peak = put('reduce_max', h.max(-1, keepdims=True))
            shifted = put('shifted', h-peak)
            exp = put('exp', np.exp(shifted))
            total = put('sum_exp', exp.sum(-1, keepdims=True))
            put('softmax', exp/total)
    # Preserve signaling NaNs in the original input, before float conversion.
    stages['input'] = x.view('<u2')
    return stages


def tensors():
    unary = np.arange(65536, dtype='<u2').view('<f2')
    for name, x in [('unary', unary), *inputs()]:
        for model in ('wide', 'half'):
            for stage, bits in trace(x, model == 'half').items():
                yield f'{model}/{name}/{stage}', bits


def verify(saved):
    keys = set()
    for key, expected in tensors():
        keys.add(key)
        if key not in saved:
            raise ValueError(f'missing {key}')
        actual = saved[key]
        if actual.dtype != expected.dtype or not np.array_equal(actual, expected):
            raise ValueError(f'tensor mismatch: {key}')
    if set(saved) != keys:
        raise ValueError('unexpected tensor')


@np.errstate(invalid='ignore')
def difference(bits, other):
    a, b = (v.view('<f2').astype('d') for v in (bits, other))
    finite = np.isfinite(a) & np.isfinite(b)
    first = np.flatnonzero(bits != other)
    result = dict(shape=list(bits.shape), words=bits.size, differences=len(first),
                  first_flat=int(first[0]) if len(first) else None,
                  finite_to_nonfinite=int((np.isfinite(a) & ~np.isfinite(b)).sum()),
                  max_abs_finite=float(np.max(abs(a[finite]-b[finite]))) if finite.any() else None)
    if len(first):
        result.update(reference_hex=f'{bits.flat[first[0]]:04x}',
                      observed_hex=f'{other.flat[first[0]]:04x}')
    return result


def square_effect():
    """Isolate one measured stage; all downstream operations remain simulated."""
    with np.load(Path(__file__).with_name('m1_elementwise.npz'), allow_pickle=False) as saved:
        table = saved['sq']
        if (table.dtype != '<u2' or table.shape != (65536,) or
                not np.array_equal(saved['x'], np.arange(65536, dtype='<u2')) or
                not np.array_equal(table, saved['mul'])):
            raise ValueError('invalid M1 square controls')
    rows = {}
    for name, x in inputs():
        baseline = trace(x, True)
        measured = trace(x, True, square_table=table)
        for stage in ('square', 'mean_square', 'epsilon_added', 'scale', 'rmsnorm'):
            rows[f'{name}/{stage}'] = difference(baseline[stage], measured[stage])
    return rows


def compare(data):
    rows = {}
    for key, bits in data.items():
        model, case, stage = key.split('/')
        if model != 'wide':
            continue
        other = data[f'half/{case}/{stage}']
        rows[f'{case}/{stage}'] = difference(bits, other)
    return dict(source='offline', epsilon=1e-6, stages=rows,
                simulated_with_m1_square=square_effect())


def unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate manifest field')
    return obj


def _capture(path, manifest, reviewed_sha256, refs, partial):
    receipt = manifest.read_bytes()
    if hashlib.sha256(receipt).hexdigest() != reviewed_sha256:
        raise ValueError('unreviewed manifest')
    meta = json.loads(receipt, object_pairs_hook=unique_fields)
    required = dict(schema='freeane-norm-v1', source='hardware', device='apple,t8103',
                    placement='ANE', epsilon=1e-6, axis=-1, fills=[85, 170])
    hashes = {'archive_sha256', 'descriptor_set_sha256', 'placement_sha256'}
    fields = set(required) | hashes
    if partial:
        required['schema'] = 'freeane-norm-partial-v1'
        fields.update(('graph_kind', 'stages'))
    if (not isinstance(meta, dict) or set(meta) != fields
            or any(meta[k] != v for k, v in required.items())
            or any(not isinstance(meta[k], str) or not re.fullmatch('[0-9a-f]{64}', meta[k])
                   for k in hashes)):
        raise ValueError('invalid base M1 hardware provenance')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta['archive_sha256']:
        raise ValueError('capture digest mismatch')
    names = {key.split('/', 1)[1] for key in refs}
    if partial:
        stages = meta['stages']
        if (meta['graph_kind'] not in ('primitive', 'staged', 'end-to-end')
                or not isinstance(stages, list) or not stages
                or any(not isinstance(s, str) or s not in names or s.endswith('/input')
                       for s in stages) or len(set(stages)) != len(stages)):
            raise ValueError('invalid partial stage declaration')
        names = set(stages) | {s.split('/')[0]+'/input' for s in stages}
    expected = {f'{fill}/{name}.npy' for name in names for fill in ('55', 'aa')}
    with ZipFile(io.BytesIO(raw)) as archive:
        members = archive.namelist()
        if len(members) != len(expected) or set(members) != expected:
            raise ValueError('missing, duplicate or unexpected capture tensors')
    rows = {}
    with np.load(io.BytesIO(raw), allow_pickle=False) as saved:
        for name in sorted(names):
            ref = refs['wide/'+name]
            a, b = saved['55/'+name], saved['aa/'+name]
            if any(v.dtype != ref.dtype or v.shape != ref.shape for v in (a, b)):
                raise ValueError(f'invalid tensor layout: {name}')
            if not np.array_equal(a, b):
                raise ValueError(f'destination fill mismatch: {name}')
            if name.endswith('/input') and not np.array_equal(a, ref):
                raise ValueError(f'wrong input: {name}')
            rows[name] = {model: difference(refs[f'{model}/{name}'], a)
                          for model in ('wide', 'half')}
    return dict(manifest=meta, reviewed_sha256=reviewed_sha256, stages=rows)


def hardware_report(path, manifest, reviewed_sha256):
    return _capture(path, manifest, reviewed_sha256, dict(tensors()), partial=False)


def partial_report(captures):
    """Combine reviewed shards of one experiment without synthesizing missing stages."""
    refs = dict(tensors())
    names = {key.split('/', 1)[1] for key in refs}
    rows, receipts = {}, []
    for path, manifest, digest in captures:
        result = _capture(path, manifest, digest, refs, partial=True)
        meta = result['manifest']
        if receipts:
            first = receipts[0]['manifest']
            if any(meta[k] != first[k] for k in
                   ('graph_kind', 'descriptor_set_sha256', 'placement_sha256')):
                raise ValueError('incompatible partial receipts')
        if rows.keys() & set(meta['stages']):
            raise ValueError('duplicate measured stage')
        # Repeated inputs have already been checked bitwise against the corpus.
        rows.update(result.pop('stages'))
        receipts.append(result)
    if not receipts:
        raise ValueError('no partial captures')
    return dict(scope='partial', receipts=receipts, stages=rows,
                missing_stages=sorted(names - rows.keys()), full_capture_verified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true')
    mode.add_argument('--hardware-manifest', type=Path)
    mode.add_argument('--partial-manifest', type=Path)
    parser.add_argument('--also', nargs=3, action='append', default=[],
                        metavar=('ARCHIVE', 'MANIFEST', 'REVIEWED_SHA256'))
    parser.add_argument('--reviewed-sha256')
    args = parser.parse_args()
    if args.also and not args.partial_manifest:
        parser.error('--also requires --partial-manifest')
    if args.hardware_manifest or args.partial_manifest:
        if not args.reviewed_sha256:
            parser.error('hardware comparison requires --reviewed-sha256')
        try:
            if args.partial_manifest:
                captures = [(args.path, args.partial_manifest, args.reviewed_sha256)]
                captures.extend((Path(p), Path(m), d) for p, m, d in args.also)
                report = partial_report(captures)
            else:
                report = hardware_report(args.path, args.hardware_manifest, args.reviewed_sha256)
        except (ValueError, BadZipFile, OSError, EOFError) as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    if args.reviewed_sha256 is not None:
        parser.error('--reviewed-sha256 requires a hardware or partial manifest')
    if not args.verify:
        with args.path.open('xb') as f:
            np.savez_compressed(f, **dict(tensors()))
    with np.load(args.path) as saved:
        data = dict(saved)
    verify(data)
    with np.errstate(invalid='ignore'):
        print(json.dumps(compare(data), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
