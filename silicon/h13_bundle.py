"""Retain Apple compiler output for offline review only. Never submit it."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

SCHEMA = 'freeane-apple-h13-v1'


def digest(raw):
    return sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()


def export(folder, mil, weights, images, output=None):
    files = {'model.mil': mil.encode(), 'weights.bin': weights}
    sources = []
    for index, (source, raw, decoded) in enumerate(images):
        sources.append(source)
        files[f'{index}.hwx'] = raw
        files[f'{index}.json'] = encoded(decoded)
        if output is not None:
            for kind in ('status', 'callback'):
                status = output/(source+f'.{kind}.plist')
                if status.is_file():
                    files[f'{index}.{kind}.plist'] = status.read_bytes()
    manifest = encoded(dict(schema=SCHEMA, case=folder.name, hardware_execution=False,
                            sources=sources, files={k: digest(v) for k, v in files.items()}))
    folder.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        (folder/name).write_bytes(data)
    (folder/'manifest.json').write_bytes(manifest)
    pin = digest(manifest)
    verify(folder, pin)
    return pin


def verify(folder, reviewed_sha256):
    from silicon.h13_candidates import weights_for
    if folder.is_symlink() or any(p.is_symlink() or not p.is_file() for p in folder.iterdir()):
        raise ValueError('unexpected bundle entry')
    raw = (folder/'manifest.json').read_bytes()
    if digest(raw) != reviewed_sha256:
        raise ValueError('manifest hash')
    m = json.loads(raw)
    if (raw != encoded(m) or m['schema'] != SCHEMA or m['case'] != folder.name
            or m['hardware_execution'] is not False or not isinstance(m['sources'], list)
            or not m['sources'] or len(set(m['sources'])) != len(m['sources'])):
        raise ValueError('invalid offline manifest')
    names = {'model.mil', 'weights.bin'}
    for i in range(len(m['sources'])):
        names.update((f'{i}.hwx', f'{i}.json'))
        for kind in ('status', 'callback'):
            if f'{i}.{kind}.plist' in m['files']:
                names.add(f'{i}.{kind}.plist')
    if names != set(m['files']) or names | {'manifest.json'} != {p.name for p in folder.iterdir()}:
        raise ValueError('bundle inventory')
    files = {name: (folder/name).read_bytes() for name in names}
    if any(digest(data) != m['files'][name] for name, data in files.items()):
        raise ValueError('file hash')
    if weights_for(files['model.mil'].decode(), apple=True) != files['weights.bin']:
        raise ValueError('weight serialization')
    counts = []
    for i in range(len(m['sources'])):
        hwx = files[f'{i}.hwx']
        desc = json.loads(files[f'{i}.json'])
        if (len(hwx) < 12 or struct.unpack_from('<I', hwx, 8)[0] != 4
                or desc['hwx_sha256'] != digest(hwx) or desc['task_decode_errors']
                or not isinstance(desc['task_descriptors'], list) or not desc['task_descriptors']):
            raise ValueError('invalid H13 image or decode')
        counts.append(len(desc['task_descriptors']))
    return dict(case=folder.name, tasks_per_image=counts, hardware_execution=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('reviewed_sha256')
    args = parser.parse_args()
    print(json.dumps(verify(args.folder, args.reviewed_sha256)))
