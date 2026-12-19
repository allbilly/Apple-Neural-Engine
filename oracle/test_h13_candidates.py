from types import SimpleNamespace

import pytest

from silicon import h13_candidates as candidates


@pytest.mark.parametrize('code,log,status', [
    (65, 'unsupported-graph', 'rejected'), (65, 'unsupported-target', 'error'),
    (127, 'library missing', 'error'), (-11, '', 'error')])
def test_compiler_status(monkeypatch, code, log, status):
    monkeypatch.setattr(candidates.subprocess, 'run', lambda *a, **kw:
                        SimpleNamespace(returncode=code, stdout='', stderr=log))
    assert candidates.compile_case('graph', 'compiler', False, None)['status'] == status


def test_wrong_chip(monkeypatch):
    def run(cmd, **kwargs):
        cmd[2].mkdir()
        (cmd[2]/'model.hwx').write_bytes(bytes(12))
        return SimpleNamespace(returncode=0, stdout='', stderr='')
    monkeypatch.setattr(candidates.subprocess, 'run', run)
    with pytest.raises(ValueError, match='subtype'):
        candidates.compile_case('graph', 'bridge', True, None)
