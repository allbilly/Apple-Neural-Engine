from collections import Counter
import plistlib
import struct
from types import SimpleNamespace

import pytest

from silicon import h13_batch, h13_bundle, h13_candidates
from silicon import h13_loader


def test_batch_matrix():
    rows = list(h13_batch.requests())
    assert Counter(n[0] for n, _, _ in rows) == {'B': 141, 'C': 8, 'D': 124}
    assert len({n for n, _, _ in rows}) == len({m for _, m, _ in rows}) == len(rows)
    reductions = [c for n, _, cases in rows if n.startswith('B') for c in cases]
    assert len(reductions) == 429
    assert {c['axis'] for c in reductions} == {0, 1, 2}
    graphs = {n: m for n, m, _ in rows}
    assert 'mode = string("EXACT")' in graphs['C_gelu_c64']
    assert '-> (centered, squared, variance, epsilon_arg, rsqrt)' in graphs['D_layernorm_staged']
    assert '-> (y)' in graphs['D_layernorm_whole']


@pytest.mark.parametrize('damage', ['missing', 'extra', 'altered', 'wrong_pin', 'symlink'])
def test_export_and_review(tmp_path, monkeypatch, damage):
    def run(cmd, **kw):
        cmd[2].mkdir()
        for i in range(2):
            (cmd[2]/f'part{i}.hwx').write_bytes(struct.pack('<III', i, 0, 4))
        return SimpleNamespace(returncode=0, stdout='', stderr='')

    def parse(raw, target):
        return dict(hwx_sha256=h13_bundle.digest(raw), task_decode_errors=[],
                    task_descriptors=[{'index': raw[0]}])

    monkeypatch.setattr(h13_candidates.subprocess, 'run', run)
    folder = tmp_path/'case'
    mil = h13_candidates.matmul_graph(1, 'gelu')
    result = h13_candidates.compile_case(mil, 'bridge', True, parse, bundle=folder)
    pin = result['manifest_sha256']
    assert h13_bundle.verify(folder, pin) == dict(case='case', tasks_per_image=[1, 1],
                                                 hardware_execution=False)
    assert (folder/'weights.bin').read_bytes() == h13_candidates.weights_for(mil, True)
    if damage == 'missing':
        (folder/'1.json').unlink()
    elif damage == 'extra':
        (folder/'other').touch()
    elif damage == 'altered':
        (folder/'0.hwx').write_bytes(b'bad')
    elif damage == 'symlink':
        (folder/'0.hwx').unlink()
        (folder/'0.hwx').symlink_to(folder/'1.hwx')
    else:
        pin = '0'*64
    with pytest.raises(ValueError):
        h13_bundle.verify(folder, pin)


def test_pinned_reader_and_compiler_status(tmp_path):
    source = tmp_path/'hwx.py'
    source.write_text('raise AssertionError')
    with pytest.raises(ValueError, match='unreviewed'):
        h13_loader.reader(source)
    raw = struct.pack('<III', 0, 0, 4)
    status = tmp_path/'model.hwx.status.plist'
    status.write_bytes(b'compiler metadata')
    desc = dict(hwx_sha256=h13_bundle.digest(raw), task_descriptors=[{}], task_decode_errors=0)
    folder = tmp_path/'example'
    pin = h13_bundle.export(folder, 'mil', b'', [('model.hwx', raw, desc)], tmp_path)
    assert (folder/'0.status.plist').read_bytes() == status.read_bytes()
    (folder/'0.status.plist').unlink()
    with pytest.raises(ValueError, match='inventory'):
        h13_bundle.verify(folder, pin)


@pytest.mark.parametrize('complete', [False, True])
def test_callback_metadata(tmp_path, monkeypatch, complete):
    raw = struct.pack('<III', 0, 0, 4)
    callback = tmp_path/'model.hwx.callback.plist'
    info = dict(ErrorList=[])
    if complete:
        info['NetworkStatusList'] = [{}]
    callback.write_bytes(plistlib.dumps(info))
    desc = dict(hwx_sha256=h13_bundle.digest(raw), task_descriptors=[{}],
                task_decode_errors=0, tensor_descriptors=[])
    folder = tmp_path/'sample'
    pin = h13_bundle.export(folder, 'mil', b'', [('model.hwx', raw, desc)], tmp_path)
    monkeypatch.setattr(h13_loader, 'inspect', lambda h, data, status, count, tensors:
                        dict(metadata=status, buffers={}, ports=[]))
    monkeypatch.setattr(h13_loader, 'validate', lambda *args: {})
    report = h13_loader.audit(folder, pin, SimpleNamespace(parse_container=lambda data: {}))
    assert not report['qualified']
    image, = report['images']
    assert image['callback_keys'] == sorted(info)
    assert image['metadata'] == (callback.read_bytes() if complete else None)
    (folder/'0.callback.plist').write_bytes(b'changed')
    with pytest.raises(ValueError, match='file hash'):
        h13_loader.audit(folder, pin, None)
