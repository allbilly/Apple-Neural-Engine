"""Compare a verified Verilator workload with paired cold/warm AXI sessions."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns, time_ns

from silicon.bulk_axi import readback, script
from silicon.bulk_replay import (ROOT, corpus, describe, digest, encode,
                                 replay_rtl_hash, summarize)

BOARD = ROOT/'fpga/ypcb_m1'
MODES = ('cold', 'warm')


def verify_baseline(base, packets):
    tiles = {name: describe(packet) for name, packet in packets.items()}
    image = b''.join(packets.values())
    fields = dict(backend='Verilator', tiles=tiles, rtl_sha256=replay_rtl_hash(),
                  image_bytes=len(image), vector_sha256=digest(image),
                  vectors=sum(t['vectors'] for t in tiles.values()))
    for key, expected in fields.items():
        if base.get(key) != expected:
            raise ValueError(f'incompatible Verilator {key}')
    if list(base['tiles']) != list(tiles) or set(base['results']) != set(tiles):
        raise ValueError('tile order or result set differs')
    for name, tile in tiles.items():
        result = base['results'][name]
        if (result['failed'] or result['passed'] != tile['vectors'] or
                result['output_sha256'] != tile['expected_sha256']):
            raise ValueError(f'invalid Verilator result: {name}')
    return tiles


def compare(base, records):
    if len(records) != len(base['tiles']):
        raise ValueError('incorrect result count')
    for name, record in zip(base['tiles'], records):
        expected = {**base['tiles'][name], **base['results'][name]}
        if record != expected:
            raise ValueError(f'{name} mismatch: {record}, expected {expected}')


def ratios(base, timing):
    return {mode: {p: base['timing'][mode]['total_ms'][p]/timing[mode]['total_ms'][p]
                   for p in ('p50', 'p95')} for mode in MODES}


def pair(command, cases, packets, base, directory, report):
    paths = []
    durations = {}
    for mode in MODES:
        start = perf_counter_ns()
        packed = {name: encode(*args) for name, *args in cases}
        if packed != packets:
            raise ValueError('input changed during benchmark')
        commands = directory/f'{mode}.commands'
        commands.write_text('\n'.join(script(packed.values()))+'\n')
        paths.extend([commands, directory/f'{mode}.readback'])
        durations[mode] = dict(pack=perf_counter_ns()-start)
    timing = directory/'timing'
    launch = time_ns()
    subprocess.run([*command, *paths, timing], check=True)
    rows = timing.read_text().splitlines()
    if len(rows) != 2:
        raise ValueError('missing transport timing')
    for mode, row, output in zip(MODES, rows, paths[1::2]):
        begin, transfer, execution, download = (int(x)*1000 for x in row.split())
        elapsed = durations[mode]
        elapsed.update(startup=begin-launch if mode == 'cold' else 0,
                       transfer=transfer, execution_and_poll=execution, readback=download)
        if min(elapsed.values()) < 0:
            raise ValueError('clock moved backwards')
        start = perf_counter_ns()
        try:
            records = readback(packets.values(), output)
            compare(base, records)
        except (ValueError, RuntimeError) as exc:
            report['failure'] = dict(mode=mode, raw_readback=output.read_text(), error=str(exc))
            raise
        elapsed['check'] = perf_counter_ns()-start
        elapsed['total'] = sum(elapsed.values())
        report['samples_ns'][mode].append(elapsed)
        report['results'] = dict(zip(packets, records))


def run(args, report):
    baseline = args.baseline.read_bytes()
    base = json.loads(baseline)
    cases = list(corpus())
    packets = {name: encode(*data) for name, *data in cases}
    mock = args.mock is not None
    report.update(backend='mock AXI' if mock else 'YPCB JTAG AXI',
                  revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                                                   cwd=ROOT, text=True).strip(),
                  baseline_sha256=digest(baseline), baseline_revision=base['revision'],
                  rtl_sha256=replay_rtl_hash(), samples_ns={mode: [] for mode in MODES},
                  bitstream_sha256=None, runs=args.runs)
    report['tiles'] = verify_baseline(base, packets)
    report.update(vectors=base['vectors'], vector_sha256=base['vector_sha256'],
                  verilator_timing=base['timing'], verilator_runs=base['runs'])
    if mock:
        command = ['tclsh', ROOT/'sim/freeane/mock_axi.tcl', *args.mock]
        report['fixture_sha256'] = [digest(path.read_bytes()) for path in args.mock]
    else:
        if not args.bitstream.stat().st_size:
            raise ValueError('empty bitstream')
        report['bitstream_sha256'] = digest(args.bitstream.read_bytes())
        command = [args.vivado, '-mode', 'batch', '-nolog', '-nojournal',
                   '-source', BOARD/'replay_axi.tcl', '-tclargs']
    for i in range(args.runs):
        report['pair'] = i+1
        with TemporaryDirectory(dir=args.output.parent) as tmp:
            pair(command, cases, packets, base, Path(tmp), report)
    report['timing'] = summarize(report['samples_ns'], base['vectors'])
    if not mock:
        report['speedup'] = ratios(base, report['timing'])
    report['verified'] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=Path('build/bulk-report.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--vivado', default='vivado')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--mock', nargs=2, type=Path, metavar=('COMMANDS', 'READBACK'))
    group.add_argument('--bitstream', type=Path, help='image already programmed on the board')
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('runs must be positive')
    inputs = [args.baseline, *(args.mock or [args.bitstream])]
    if args.output.resolve() in [p.resolve() for p in inputs]:
        parser.error('report cannot overwrite inputs')
    args.output.parent.mkdir(exist_ok=True, parents=True)
    report = dict(verified=False)
    try:
        run(args, report)
    except Exception as exc:
        report['error'] = str(exc)
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(report['backend'], 'verified', report['vectors'], 'outputs per run')
    for mode, stats in report['timing'].items():
        print(mode, 'ms', stats['total_ms'], 'outputs/s', stats['outputs_per_second'])
    if 'speedup' in report:
        print('Verilator / JTAG end-to-end latency:', report['speedup'])


if __name__ == '__main__':
    main()
