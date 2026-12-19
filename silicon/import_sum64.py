"""Compare reviewed, independent T8103 reduce_sum captures without device access."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from silicon.audit_h13 import require
from silicon.reduction import FILLS, MODELS, predict_row


FIXED = dict(schema='freeane-sum64-v1', device='apple,t8103', placement='ANE',
             op='reduce_sum', inputs=1, shape=[1, 1, 1, 64], axis=3,
             output_shape=[1, 1, 1, 1], dtype='fp16-le')


def unique_object(items):
    obj = dict(items)
    require(len(obj) == len(items), 'duplicate JSON field')
    return obj


def exact(obj, expected, extra=()):
    require(type(obj) is dict and obj.keys() == set(expected).union(extra)
            and all(json.dumps(obj[k]) == json.dumps(v) for k, v in expected.items()),
            'invalid capture metadata or layout')


def raw(value, size):
    require(isinstance(value, str) and re.fullmatch('[0-9a-fA-F]{%d}' % (2*size), value),
            'invalid raw FP16 bytes')
    return bytes.fromhex(value)


def compare(manifest, descriptor, placement, reviewed_sha256):
    receipt = manifest.read_bytes()
    require(sha256(receipt).hexdigest() == reviewed_sha256, 'unreviewed manifest')
    data = json.loads(receipt, object_pairs_hook=unique_object)
    exact(data, FIXED, ('descriptor_sha256', 'placement_sha256', 'rows'))
    trace = placement.read_bytes()
    for key, content in [('descriptor_sha256', descriptor.read_bytes()), ('placement_sha256', trace)]:
        require(content and sha256(content).hexdigest() == data[key], f'invalid {key}')
    require(data['descriptor_sha256'] != data['placement_sha256'], 'missing separate placement evidence')
    evidence = json.loads(trace, object_pairs_hook=unique_object)
    exact(evidence, dict(schema='freeane-placement-v1', device=FIXED['device'],
                         descriptor_sha256=data['descriptor_sha256']), ('events',))
    events = evidence['events']
    require(type(events) is dict, 'missing placement events')
    require(type(data['rows']) is list and data['rows'], 'missing input rows')
    seen = set()
    rows = []
    for index, row in enumerate(data['rows']):
        exact(row, {}, ('input_hex', 'runs'))
        x = raw(row['input_hex'], 128)
        digest = sha256(x).hexdigest()
        require(type(row['runs']) is list and len(row['runs']) == 2, 'expected two fills')
        outputs = []
        for run, fill in zip(row['runs'], FILLS):
            exact(run, dict(fill=fill, input_sha256=digest, submissions=1),
                  ('event_id', 'output_hex'))
            event = run['event_id']
            require(isinstance(event, str) and event.strip() and event not in seen,
                    'missing or reused placement event')
            seen.add(event)
            exact(events.get(event), dict(placement='ANE', op='reduce_sum', inputs=1,
                                          status='completed', input_sha256=digest, fill=fill))
            outputs.append(int.from_bytes(raw(run['output_hex'], 2), 'little'))
        require(outputs[0] == outputs[1], f'destination fills disagree at row {index}')
        refs = {model: predict_row(x, model) for model in MODELS}
        rows.append(dict(index=index, input_sha256=digest, actual=f'{outputs[0]:04x}',
                         references={k: f'{v:04x}' for k, v in refs.items()},
                         matches={k: outputs[0] == v for k, v in refs.items()}))
    require(seen == events.keys(), 'unmatched placement events')
    return dict(reviewed_sha256=reviewed_sha256, descriptor_sha256=data['descriptor_sha256'],
                placement_sha256=data['placement_sha256'], rows=rows,
                mismatches={m: sum(not r['matches'][m] for r in rows) for m in MODELS},
                distinguishing_rows=sum(len(set(r['references'].values())) > 1 for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'descriptor', 'placement'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--reviewed-sha256', required=True)
    args = parser.parse_args()
    try:
        report = compare(**vars(args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
