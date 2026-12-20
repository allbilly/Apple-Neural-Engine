import json
from pathlib import Path

from silicon import weight_sweep as ws


def archive():
    return json.loads((Path(ws.__file__).parent / 'm1_weight_sweep.json').read_text())


def rows():
    return ws.summarize(ws.validate(archive()))


def test_physical_fine_sweep_archive():
    report = ws.validate(archive())
    assert report['blocks'] == ws.BLOCKS
    summary = ws.summarize(report)
    assert [row['MiB'] for row in summary] == [60, 62, 63, 64, 65, 66, 68]
    assert all(row['min_us'] <= row['run_us'] <= row['max_us'] for row in summary)


def test_slope_jumps_at_64_mib():
    summary = {row['MiB']: row for row in rows()}
    below = [summary[mib]['segment_us_per_MiB'] for mib in (62, 63, 64)]
    above = [summary[mib]['segment_us_per_MiB'] for mib in (65, 66, 68)]
    # 60-64 MiB is nearly flat; every segment above 64 MiB is several times steeper.
    assert max(below) < 100
    assert min(above) > 200
    assert min(above) > 4 * (sum(below) / len(below))
    # 64 MiB agrees with the independent matched-cliff archive (2.06 ms).
    assert 1970 < summary[64]['run_us'] < 2100


def test_k3072_sweep_keeps_the_knee_at_64_mib():
    report = ws.validate(json.loads(
        (Path(ws.__file__).parent / 'm1_weight_sweep_3072.json').read_text()))
    assert report['k'] == 3072
    summary = ws.summarize(report)
    assert len(summary) == 9
    below = [row['segment_us_per_MiB'] for row in summary[1:]
             if row['MiB'] <= 63.9375]
    above = [row['segment_us_per_MiB'] for row in summary[1:]
             if row['MiB'] > 63.9375]
    # Despite different N at the same byte size, the knee stays at 64 MiB.
    assert max(below) < 60
    assert min(above) > 100
    assert min(above) > 3 * max(below)
    # Both K values agree at the knee (2.06 vs 2.14 ms).
    k4096 = {row['MiB']: row for row in rows()}[64]['run_us']
    k3072 = {row['MiB']: row for row in summary}[64.125]['run_us']
    assert abs(k4096 - k3072) < 0.1 * k4096
