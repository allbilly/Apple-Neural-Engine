import json
from pathlib import Path

from silicon import cap_geometry as cap


def archive():
    return json.loads((Path(cap.__file__).parent / 'm1_cap_geometry.json').read_text())


def rows():
    return {(row['n'], row['k']): row
            for row in cap.summarize(cap.validate(archive()))}


def test_physical_cap_plans_are_byte_limited():
    summary = rows()
    assert summary[(8704, 4096)]['widths'] == [8192, 512]
    assert summary[(11264, 3072)]['widths'] == [10912, 352]
    assert summary[(12288, 3072)]['widths'] == [10912, 1376]
    for row in summary.values():
        assert row['max_tile_MiB'] <= 64
        assert row['run_us'] > 0


def test_k3072_cap_is_not_8192_columns():
    summary = rows()
    row = summary[(11264, 3072)]
    # 8192 columns would be only 48 MiB at K=3072; the cap allows 10912.
    assert row['widths'][0] == 10912
    assert row['max_tile_MiB'] > 63
    # The next 32-column step would exceed the cap.
    assert (row['widths'][0] + 32) * 3072 * 2 > 64 * 2**20
    # The 64 MiB cap is tight for K=4096 too.
    assert (summary[(8704, 4096)]['widths'][0] + 32) * 4096 * 2 > 64 * 2**20
