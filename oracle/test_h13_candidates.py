from types import SimpleNamespace
import struct

import pytest

from silicon import h13_candidates as candidates


@pytest.mark.parametrize('width', [1, 256])
def test_matmul_inputs(width):
    control = candidates.matmul_graph(width, None)
    blob = candidates.weights_for(control)
    apple = candidates.weights_for(control, apple=True)
    assert struct.unpack_from('<IIQQ', apple, 64) == (0xDEADBEEF, 1, 2*width*width, 128)
    assert blob[128:] == apple[128:]
    assert struct.unpack_from('<IQQ', blob, 64) == (0xDEADBEEF, 2*width*width, 128)
    assert list(struct.iter_unpack('<e', blob[128:])) == [
        (float(i == j),) for i in range(width) for j in range(width)]
    assert '-> (product)' in control
    for op in ('silu', 'tanh', 'gelu', 'exp', 'erf', 'softplus'):
        graph = candidates.matmul_graph(width, op)
        assert graph.count(' = matmul(') == 1
        assert f' y = {op}(x = product' in graph and '-> (y)' in graph
        assert ('mode = string("EXACT")' in graph) == (op == 'gelu')
        assert candidates.weights_for(graph) == blob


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


def test_split_matmul(monkeypatch):
    def run(cmd, **kwargs):
        cmd[2].mkdir()
        for i in range(2):
            (cmd[2]/f'program-{i}.hwx').write_bytes(struct.pack('<III', i, 0, 4))
        return SimpleNamespace(returncode=0, stdout='', stderr='')
    monkeypatch.setattr(candidates.subprocess, 'run', run)
    result = candidates.compile_case(candidates.matmul_graph(1, None), 'bridge', True,
                                     lambda raw, target: dict(task_decode_errors=0,
                                                              task_descriptors=[raw[0]]))
    assert [i['descriptor']['task_descriptors'] for i in result['images'].values()] == [[0], [1]]


def test_rejected_control_retains_following_reports(monkeypatch, tmp_path):
    monkeypatch.setitem(candidates.sys.modules, 'mint_oracles', SimpleNamespace(parse_hwx=None))
    monkeypatch.setattr(candidates.sys, 'argv',
                        ['probe', '.', 'local', str(tmp_path), '--apple', 'bridge'])
    monkeypatch.setattr(candidates, 'graphs', lambda _: [
        ('matmul_k1_control', candidates.matmul_graph(1, None)),
        ('matmul_k1_exp', candidates.matmul_graph(1, 'exp'))])
    monkeypatch.setattr(candidates, 'compile_case',
                        lambda *args: dict(status='rejected', log='unsupported'))
    with pytest.raises(RuntimeError) as error:
        candidates.main()
    assert error.value.args[0] == [('matmul_k1_control', 'apple')]
    assert (tmp_path/'matmul_k1_exp.json').is_file()
