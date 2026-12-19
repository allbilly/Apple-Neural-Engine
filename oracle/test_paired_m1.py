"""Exercise cross-host evidence checks without opening an ANE device."""
import ctypes as c
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from silicon import paired_m1 as paired


def test_archived_asahi_comparison():
    paired.validate(json.loads((paired.HERE / 'm1-asahi-paired.json').read_text()))


@pytest.mark.parametrize('stale', [False, True])
def test_resident_weight_switch(monkeypatch, stale):
    lib = Mock()
    lib.freeane_open.return_value = 1
    lib.freeane_prepare.side_effect = [11, 12]
    lib.freeane_submissions.side_effect = [0, 2, 2, 4, 4, 6]
    with np.load(paired.HERE / 'm1_h13.npz') as data:
        expected = data['k192_y']

    def submit(plan, m, x, y):
        assert m == 33
        out = expected[:, ::-1] if plan == 12 and not stale else expected
        c.memmove(y, out.tobytes(), out.nbytes)
        return 1

    lib.freeane_run.side_effect = submit
    monkeypatch.setattr(paired.c, 'CDLL', lambda path: lib)
    matrix = paired.matrix(Path('mock'))
    runs = matrix['runs']
    assert [r['plan'] for r in runs] == ['A', 'B', 'A']
    assert [bool(r['mismatches']) for r in runs] == [False, stale, False]
    if stale:
        assert runs[1]['expected'] != runs[1]['actual']
    assert lib.freeane_weight_free.call_count == 2
    lib.freeane_close.assert_called_once_with(1)
    ref = json.loads((paired.HERE / 'smollm2-decode.json').read_text())
    assert paired.digest(paired.PROMPT.encode()) == ref['prompt_sha256']
    ids = [row['sampled_token'] for row in ref['steps']]
    report = dict(runtime=paired.RUNTIME, llama=paired.LLAMA, matrix=matrix,
                  tokens=dict(cpu=dict(ids=ids, submissions=0), ane=dict(ids=ids.copy(), submissions=1),
                              model_sha256=ref['model_sha256'], prompt_sha256=ref['prompt_sha256']))
    if stale:
        with pytest.raises(RuntimeError, match='matrix mismatch'):
            paired.validate(report)
        return
    paired.validate(report)
    report['tokens']['ane']['ids'][-1] += 1
    with pytest.raises(RuntimeError, match='token mismatch'):
        paired.validate(report)
