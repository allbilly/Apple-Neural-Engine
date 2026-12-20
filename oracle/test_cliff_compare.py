from copy import deepcopy
import json
from pathlib import Path

import pytest

from silicon import cliff_compare


ROOT = Path(__file__).resolve().parents[1] / 'silicon'


def load(name):
    return json.loads((ROOT / name).read_text())


def rows(report):
    return {row['n']: row for row in cliff_compare.summarize(report)}


def test_matched_archive_isolates_tile_cap():
    report = cliff_compare.validate(load('m1_tm_cliff_matched.json'))
    by_n = rows(report)
    assert set(by_n) == {8192, 8704, 9216}
    assert by_n[8192]['capped']['tiles'] == 1
    assert by_n[8192]['uncapped']['tiles'] == 1
    assert by_n[8192]['capped_over_uncapped'] == pytest.approx(1.022, abs=0.002)
    assert by_n[8704]['capped']['tile_widths'] == [8192, 512]
    assert by_n[8704]['uncapped']['tile_widths'] == [8704]
    assert by_n[8704]['capped_over_uncapped'] == pytest.approx(0.736, abs=0.002)
    assert by_n[9216]['capped']['tile_widths'] == [8192, 1024]
    assert by_n[9216]['uncapped']['tile_widths'] == [9216]
    assert by_n[9216]['capped_over_uncapped'] == pytest.approx(0.535, abs=0.002)
    assert all(len(case['output_sha256']) == 64 and
               all(call['submissions'] == len(case['plans'][label]['tiles'])
                   for call in case['calls'][label])
               for case in report['cases'] for label in ('capped', 'uncapped'))


def test_historical_archive_is_distinct_and_kept_separate():
    historical = cliff_compare.validate(load('m1_tm_cliff_historical.json'))
    matched = cliff_compare.validate(load('m1_tm_cliff_matched.json'))
    assert historical['runtimes']['uncapped']['library_sha256'] != \
        matched['runtimes']['uncapped']['library_sha256']
    hist8100 = rows(historical)[8192]
    matched8100 = rows(matched)[8192]
    assert hist8100['uncapped']['median_us'] > 4_000
    assert matched8100['uncapped']['median_us'] < 2_200
    assert hist8100['capped_over_uncapped'] < 0.5
    assert matched8100['capped_over_uncapped'] > 1.0


@pytest.mark.parametrize('mutate,match', [
    (lambda r: r['cases'][0]['calls']['capped'].pop(), 'incomplete samples'),
    (lambda r: r['cases'][0]['plans']['uncapped'].update(tile_count=2), 'unexpected plan'),
    (lambda r: r['cases'][0]['plans']['capped']['tiles'][0].update(
        padded_weight_bytes=65 * 2**20), 'tile metadata'),
    (lambda r: r['runtimes'].clear(), 'runtime hashes'),
])
def test_validate_rejects_tampering(mutate, match):
    report = deepcopy(load('m1_tm_cliff_matched.json'))
    mutate(report)
    with pytest.raises(RuntimeError, match=match):
        cliff_compare.validate(report)
