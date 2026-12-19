"""Synthetic importer fixtures only. No placement or numerical claims."""
from hashlib import sha256
import json
import subprocess
import sys

import numpy as np
import pytest

from silicon import import_sum64 as probe


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def fixture(tmp_path):
    desc = tmp_path/'descriptor.bin'
    trace = tmp_path/'placement.json'
    manifest = tmp_path/'rows.json'
    desc.write_bytes(b'synthetic-test-only')
    data = dict(probe.FIXED, descriptor_sha256=digest(desc), rows=[])
    evidence = dict(schema='freeane-placement-v1', device='apple,t8103',
                    descriptor_sha256=digest(desc), events={})
    for i, (values, output) in enumerate([([1]*64, '0054'), ([4096]+[1]*63, '106c'),
                                          ([4096, 1, -4096]*16+[0]*16, '0044')]):
        x = np.array(values, '<f2').tobytes()
        h = sha256(x).hexdigest()
        row = dict(input_hex=x.hex(), runs=[])
        for fill in (85, 170):
            event = f'test-{i}-{fill}'
            row['runs'].append(dict(event_id=event, input_sha256=h, fill=fill,
                                    submissions=1, output_hex=output))
            evidence['events'][event] = dict(placement='ANE', op='reduce_sum', inputs=1,
                                             status='completed', input_sha256=h, fill=fill)
        data['rows'].append(row)

    def save():
        trace.write_text(json.dumps(evidence))
        manifest.write_text(json.dumps(dict(data, placement_sha256=digest(trace))))
        return manifest, desc, trace, digest(manifest)
    return data, evidence, save


def test_cli(fixture):
    _, _, save = fixture
    m, d, t, h = save()
    cmd = [sys.executable, '-m', 'silicon.import_sum64', m, d, t, '--reviewed-sha256', h]
    report = json.loads(subprocess.check_output(cmd))
    assert report['distinguishing_rows'] == 2
    assert report['mismatches'] == {'wide-sum': 1, 'paper-mac': 1}
    assert report['rows'][1]['references'] == {'wide-sum': '6c10', 'paper-mac': '6c0f'}
    assert report['rows'][2]['actual'] == '4400'
    assert report['rows'][2]['references']['wide-sum'] == '4c00'


@pytest.mark.parametrize('index', range(3))
def test_tamper(fixture, index):
    args = fixture[2]()
    args[index].write_bytes(args[index].read_bytes()+b' ')
    with pytest.raises(ValueError):
        probe.compare(*args)


@pytest.mark.parametrize('field,value', [
    ('device', 'apple,t6001'), ('axis', 1), ('shape', [1, 64, 1, 1]),
    ('inputs', True), ('placement', 'CPU'), ('op', 'matmul'), ('rows', []),
    ('dtype', 'fp16-be')])
def test_metadata(fixture, field, value):
    data, _, save = fixture
    data[field] = value
    with pytest.raises(ValueError):
        probe.compare(*save())


@pytest.mark.parametrize('field,value', [
    ('placement', 'GPU'), ('op', 'add'), ('inputs', 2), ('status', 'queued'),
    ('input_sha256', '0'*64), ('fill', 170)])
def test_evidence(fixture, field, value):
    _, evidence, save = fixture
    evidence['events']['test-0-85'][field] = value
    with pytest.raises(ValueError):
        probe.compare(*save())


@pytest.mark.parametrize('field,value', [
    ('fill', 85), ('output_hex', '0055'), ('output_hex', '00'), ('event_id', 'test-0-85'),
    ('event_id', 'unknown'), ('submissions', 2), ('input_sha256', '0'*64)])
def test_run(fixture, field, value):
    data, _, save = fixture
    data['rows'][0]['runs'][1][field] = value
    with pytest.raises(ValueError):
        probe.compare(*save())
