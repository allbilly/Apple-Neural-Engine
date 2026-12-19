"""Integration checks using `make test-axi` and `make benchmark-bulk` artifacts."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from silicon.benchmark_jtag import ratios


def invoke(tmp_path, mutation=None):
    dump = Path('build/axi.readback').read_text().splitlines()
    base = json.loads(Path('build/bulk-report.json').read_text())
    if mutation == 'workload':
        base['vector_sha256'] = '0'*64
    if mutation in ('stale', 'mismatch'):
        addr, word = dump[5].split()
        actual = int(word, 16) ^ 1
        dump[5] = f'{addr} {actual:08x}'
        if mutation == 'mismatch':
            pair = ((actual & 0xffff) << 16) | (int(word, 16) & 0xffff)
            dump[1:5] = ['0000000c 0000017f', '00000010 00000001',
                         '00000014 00000000', f'00000018 {pair:08x}']
    readback = tmp_path/'responses'
    baseline = tmp_path/'baseline.json'
    output = tmp_path/'report.json'
    readback.write_text('\n'.join(dump)+'\n')
    baseline.write_text(json.dumps(base))
    process = subprocess.run(
        [sys.executable, '-m', 'silicon.benchmark_jtag', '--baseline', baseline,
         '--mock', 'build/axi.commands', readback, '--runs', '2', '--output', output],
        text=True, capture_output=True)
    assert process.returncode == (1 if mutation else 0), process.stderr
    report = json.loads(output.read_text())
    assert 'speedup' not in report and report['bitstream_sha256'] is None
    assert report['verified'] == (mutation is None)
    return report


def test_mock_session(tmp_path):
    report = invoke(tmp_path)
    assert sum(r['passed'] for r in report['results'].values()) == 534
    for mode in ('cold', 'warm'):
        assert len(report['samples_ns'][mode]) == 2
        for sample in report['samples_ns'][mode]:
            assert sample['total'] == sum(v for k, v in sample.items() if k != 'total')
            assert (sample['startup'] > 0) == (mode == 'cold')
        for metric in ('pack_ms', 'transfer_ms', 'execution_and_poll_ms',
                       'readback_ms', 'check_ms', 'total_ms', 'outputs_per_second'):
            stats = report['timing'][mode][metric]
            assert stats['p95'] >= stats['p50'] > 0
    # A synthetic ratio check never interprets mock wall time as FPGA speed.
    slower = {m: {'total_ms': {'p50': 12, 'p95': 20}} for m in ('cold', 'warm')}
    faster = {m: {'total_ms': {'p50': 4, 'p95': 10}} for m in slower}
    assert ratios({'timing': slower}, faster) == {m: {'p50': 3, 'p95': 2} for m in slower}


@pytest.mark.parametrize(('mutation', 'message'), [
    ('workload', 'incompatible Verilator vector_sha256'),
    ('stale', 'RTL status disagrees with host'),
    ('mismatch', 'k192:0 mismatch'),
])
def test_reject_mismatch(tmp_path, mutation, message):
    report = invoke(tmp_path, mutation)
    assert message in report['error']
    assert 'timing' not in report
    if mutation != 'workload':
        assert report['failure']['mode'] == 'cold'
        assert report['failure']['raw_readback'] == (tmp_path/'responses').read_text()
