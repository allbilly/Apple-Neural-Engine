import json
from pathlib import Path
from statistics import median

from silicon import weight_composition as wc


def archive():
    return json.loads((Path(wc.__file__).parent / 'm1_weight_composition.json').read_text())


def test_physical_composition_archive():
    report = wc.validate(archive())
    summary = wc.summarize(report)
    rows = {row['name']: row for row in summary['configs']}
    assert list(rows) == [name for name, _ in wc.CONFIGS]
    assert rows['whole']['whole_ratio'] == 1
    # Every split composition is far cheaper than the single 72 MiB call.
    assert all(row['whole_ratio'] < 0.75 for name, row in rows.items()
               if name != 'whole')
    # 64+8 and 36+36 are within 10%; four tiles pay extra dispatch overhead.
    assert abs(rows['64+8']['run_us'] - rows['36+36']['run_us']) < 0.1 * rows['36+36']['run_us']
    assert rows['4x18']['run_us'] > rows['36+36']['run_us']
    # Below-cap tiles cost a similar time per MiB; small tiles pay more.
    for name, row in rows.items():
        if name == 'whole':
            continue
        widths = dict(wc.CONFIGS)[name]
        per_mib = [us / (width * wc.SHAPE[1] * 2 / 2**20)
                   for us, width in zip(row['per_tile_us'], widths)]
        assert all(30 < value < 55 for value in per_mib), (name, per_mib)


def test_alternating_buffers_are_consistently_slower():
    report = wc.validate(archive())
    reuse = report['reuse']
    ratios = []
    for index in range(reuse['rounds']):
        segment = slice(index * reuse['calls'], (index + 1) * reuse['calls'])
        ratios.append(median(reuse['alternating_ns'][segment]) /
                      median(reuse['single_ns'][segment]))
    assert len(ratios) == 8 and all(ratio > 1 for ratio in ratios)
    assert 1.05 < median(ratios) < 1.2
