"""Pack base-M1 captures for bulk_replay and benchmark Verilator over pipes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
from time import perf_counter_ns as now

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HEADER = struct.Struct('<III')
STATUS = struct.Struct('<6IQ')


def corpus():
    with np.load(ROOT/'silicon/m1_h13.npz') as data:
        for name in ('k192', 'k768', 'k1024', 'k4096', 'issue2'):
            w, x, y = (data[name+'_'+s] for s in ('w', 'x', 'y'))
            cols = [0, 1] if name == 'issue2' else [*range(8), 11, 18, 57, 191]
            for i in range(0, len(x), 32):
                yield f'{name}:{i}', w[cols], x[i:i+32], y[i:i+32, cols], False
    with np.load(ROOT/'silicon/m1_raw.npz') as data:
        cols = [0, 1, 6, 7, 62, 63, *range(64, 74)]
        yield 'raw:0', data['w'][cols], data['x'][:6], data['y'][:6, cols], True


def pack(w, x, expected, raw):
    """Apply the capture's power-of-two scaling, then pad K to physical pitch."""
    m, k = x.shape
    n = len(w)
    pitch = max(768, k)
    if not (1 <= m <= 32 and 2 <= n <= 32 and n % 2 == 0 and
            0 < k <= 4096 and pitch % 4 == 0 and w.shape == (n, k)
            and expected.shape == (m, n)):
        raise ValueError('invalid matrix tile')
    scale = np.ones(m, 'f')
    if not raw:
        bound = max(1, np.abs(w.astype('f')).sum(axis=1).max())
        peak = np.abs(x).max(axis=1)
        scale = np.exp2(np.floor(np.log2(32768/bound/np.where(peak, peak, 1))))
    a = np.zeros((m, pitch), '<f2')
    a[:, :k] = x * scale[:, None]
    b = np.zeros((pitch, n), '<f2')
    b[:k] = w.T
    ref = (expected * scale[:, None]).astype('<f2').view('<u2')
    return a, b, ref


def encode(w, x, expected, raw):
    a, b, ref = pack(w, x, expected, raw)
    return b''.join((HEADER.pack(*ref.shape, a.shape[1]), a.tobytes(),
                     b[:, ::2].T.tobytes(), b[:, 1::2].T.tobytes(), ref.tobytes()))


def digest(data):
    return sha256(data).hexdigest()


def describe(packet):
    m, n, k = HEADER.unpack_from(packet)
    return dict(shape=[m, n, k], vectors=m*n, bank_sha256=digest(packet[HEADER.size:]),
                input_sha256=digest(packet[HEADER.size:-2*m*n]),
                expected_sha256=digest(packet[-2*m*n:]))


def verify(packet, status, output):
    m, n, k = HEADER.unpack_from(packet)
    ref = np.frombuffer(packet[-2*m*n:], '<u2')
    got = np.frombuffer(output, '<u2')
    if len(got) != len(ref):
        raise ValueError('short output')
    errors = np.flatnonzero(ref != got)
    first = int(errors[0]) if len(errors) else 0xffffffff
    record = dict(cycles=status[0], passed=status[1], failed=status[2],
                  first_index=status[3], expected=status[4], actual=status[5],
                  output_sha256=digest(output))
    expected = (m*n-len(errors), len(errors), first,
                int(ref[first]) if len(errors) else 0, int(got[first]) if len(errors) else 0)
    if status[1:6] != expected or not 0 < status[0] < m*n*k//4+32:
        raise RuntimeError(f'RTL status disagrees with host: {record}, host={expected}')
    return record


def exchange(proc, packet, *, capture=None):
    m, n, _ = HEADER.unpack_from(packet)
    start = now()
    proc.stdin.write(packet)
    proc.stdin.flush()
    # Do not prefetch result bytes while waiting for the status header.
    header = proc.stdout.read1(STATUS.size)
    if len(header) != STATUS.size:
        raise RuntimeError('simulator exited before status')
    status = STATUS.unpack(header)
    read = now()
    output = proc.stdout.read(2*m*n)
    check = now()
    record = verify(packet, status, output)
    if capture is not None:
        capture[:] = np.frombuffer(output, '<f2').reshape(m, n)
    # The simulator reports time inside the start-to-done loop. The rest
    # of the request includes pipe overhead, BRAM writes and status return.
    return record, dict(load_and_ipc=read-start-status[-1], replay=status[-1],
                        readback=check-read, check=now()-check)


def benchmark(sim, cases, packets, runs):
    timings = {'cold': [], 'warm': []}
    records = {}
    for _ in range(runs):
        for mode in timings:
            start = now()
            if mode == 'cold':
                proc = subprocess.Popen([sim], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            elapsed = dict(pack=0, load_and_ipc=0, replay=0, readback=0, check=0)
            try:
                for name, *args in cases:
                    t = now()
                    packet = encode(*args)
                    elapsed['pack'] += now()-t
                    if packet != packets[name]:
                        raise RuntimeError(f'{name}: packet changed')
                    result, phases = exchange(proc, packet)
                    if result['failed'] or result != records.setdefault(name, result):
                        raise RuntimeError(f'{name}: replay mismatch {result}')
                    for key, value in phases.items():
                        elapsed[key] += value
                elapsed['total'] = now()-start
                timings[mode].append(elapsed)
            except BaseException:
                proc.kill()
                proc.wait()
                raise
        proc.stdin.close()
        proc.stdout.close()
        if proc.wait():
            raise RuntimeError('simulator failed')
    # Deliberately corrupt two odd-lane references; the computed bits must
    # stay identical to the successful run, including the last pair.
    last = cases[-1][0]
    bad = bytearray(packets[last])
    count = records[last]['passed']
    bad[-2*count+2] ^= 1
    bad[-2] ^= 1
    with subprocess.Popen([sim], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        failure, _ = exchange(proc, bad)
        if (failure['failed'], failure['first_index'], failure['output_sha256']) != (
                2, 1, records[last]['output_sha256']):
            raise RuntimeError(f'injection failed: {failure}')
    total = sum(r['passed'] for r in records.values())
    return dict(backend='Verilator', runs=runs, timing=summarize(timings, total), results=records,
                injected_failure=failure, executable_sha256=digest(sim.read_bytes()))


def summarize(timings, total):
    summary = {}
    for mode, samples in timings.items():
        metrics = {key+'_ms': [s[key]/1e6 for s in samples] for key in samples[0]}
        metrics['outputs_per_second'] = [total*1e9/s['total'] for s in samples]
        summary[mode] = {key: dict(zip(('p50', 'p95'), np.percentile(v, [50, 95]).tolist()))
                         for key, v in metrics.items()}
    return summary


def replay_rtl_hash():
    # Only files compiled into Vbulk_replay. The AXI wrapper is board-specific.
    rtl = sorted((ROOT/'rtl/core').glob('*.sv')) + [
        ROOT/'rtl/freeane/bulk_replay.sv', ROOT/'rtl/freeane/linear_engine.sv']
    return digest(b''.join(p.read_bytes() for p in rtl))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sim', type=Path)
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--image', type=Path, default=Path('build/bulk.bin'))
    parser.add_argument('--output', type=Path, default=Path('build/bulk-report.json'))
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('positive run count required')
    cases = list(corpus())
    packets = {name: encode(*matrices) for name, *matrices in cases}
    image = b''.join(packets.values())
    args.image.parent.mkdir(parents=True, exist_ok=True)
    args.image.write_bytes(image)
    tiles = {name: describe(p) for name, p in packets.items()}
    report = dict(tiles=tiles, vectors=sum(t['vectors'] for t in tiles.values()),
                  vector_sha256=digest(image), image_bytes=len(image),
                  rtl_sha256=replay_rtl_hash(),
                  revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
    if args.sim:
        report.update(benchmark(args.sim.resolve(), cases, packets, args.runs))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(f"{len(tiles)} tiles, {report['vectors']} outputs, sha256={report['vector_sha256']}")
    if args.sim:
        for mode, stats in report['timing'].items():
            print(mode, 'total ms', stats['total_ms'], 'outputs/s', stats['outputs_per_second'])
        print('injected failure:', report['injected_failure'])


if __name__ == '__main__':
    main()
