import numpy as np
import pytest

from silicon import h13_ioreport as io


def test_frozen_inputs_and_splits():
    x, w = io.inputs()
    assert x.shape == (1, 32, 4096)
    assert np.all(x.sum(-1) == 31)
    for case in io.CASES:
        parts = list(io.tiles(w, case))
        assert [a.size * 2 for a in parts] == [n << 20 for n in case]
        assert np.array_equal(np.concatenate(parts), w[:sum(case)*128])


def test_capture_warmups_and_idle(tmp_path, monkeypatch):
    events = []

    class Sampler:
        def h13_begin(self):
            events.append('begin')
            return True

        def h13_end(self, path):
            events.append(path.split(b'-')[-1].decode())
            return True

    class Model:
        def __init__(self, w):
            self.w = w

        def predict(self, sample):
            events.append('predict')
            return {'output': sample['x'] @ self.w.T}

    monkeypatch.setattr(io, 'model', Model)
    monkeypatch.setattr(io.time, 'sleep', lambda _: events.append('idle'))
    x = np.ones((1, 2, 4), dtype=np.float32)
    w = np.arange(256 * 4, dtype=np.float32).reshape(256, 4)
    row = io.capture(Sampler(), tmp_path, (1, 1), x, w, 2)
    assert events == (['predict'] * 8 + ['begin'] + ['predict'] * 4 +
                      ['active.plist', 'begin', 'idle', 'idle.plist'])
    assert not row['placement_verified'] and not row['physical_tiling_verified']
    monkeypatch.setattr(Sampler, 'h13_begin', lambda _: False)
    with pytest.raises(RuntimeError, match='subscription'):
        io.capture(Sampler(), tmp_path, (1, 1), x, w, 2)
