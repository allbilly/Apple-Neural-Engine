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
