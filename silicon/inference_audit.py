"""Offline inventory of pinned GPT-2 and Whisper inference replay streams."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
import zlib


def read(path):
    return json.loads(path.read_text())


def check(condition, name):
    if not condition:
        raise ValueError(name)


def audit(root, receipt):
    pin = '388a6e689c13ac64e3b7ce9c60b2bb941270c252'
    check(subprocess.check_output(['git', '-C', root, 'rev-parse', 'HEAD'],
                                  text=True).strip() == pin, root)
    sys.path.insert(0, str(root))
    from gpt2.hwx import parse_tasks
    from whisper.encoder_kernel import reconstruct

    streams = {}

    def add(name, raw, digest, meta, layout, evidence, mil=''):
        check(sha256(raw).hexdigest() == digest, name)
        tasks = parse_tasks(raw, meta['td_size'], meta['td_count'])
        records = []
        for t in tasks:
            regs = t['registers']
            selectors = [(w >> s) & 31 for w in t['header'][8:]
                         for s in range(0, 24, 6) if w & (32 << s)]
            records.append([t['offset'], t['size'], selectors,
                            regs.get(0x17800), regs.get(0x17810)])
        stream = streams.setdefault(digest, dict(bytes=len(raw), tasks=records, uses=[]))
        check(stream['tasks'] == records, name)
        stream['uses'].append(dict(name=name, layout=layout, evidence=evidence,
                                   ops=Counter(re.findall(r' = (\w+)\(', mil))))

    g = root/'gpt2'
    report = read(receipt)
    check(report['backend'] == 'ane' and report['status'] == 'PASS', receipt)
    for path in sorted(g.glob('kernels/*/meta.json')):
        m = read(path)
        name = m['kernel']
        result = report['results'][name]
        check(all(v['max_abs'] == 0 for v in result.values()), name)
        program = g/m['program']
        check(program.stat().st_size == m['tsk_size'], name)
        add(name, program.read_bytes(), program.stem, m,
            {k: m[k] for k in ('buffers', 'io', 'bank_map')}, result,
            path.with_name('model.mil').read_text())

    w = root/'whisper'
    for name in ('tiny-en-encoder', 'tiny-en-encoder-fast'):
        folder = w/'kernels'/name
        m, data = reconstruct(w/'models/hf-tiny.en/model.safetensors', folder)
        evidence = {'macOS': read(folder/'proof.json')['runtime_validation']['status']}
        digest = m['payloads']['commands']['sha256']
        if name.endswith('-fast'):
            r = read(w/'results/asahi-fast-20261007.json')
            check(r['payload_sha256']['commands'] == digest, name)
            evidence['Asahi'] = r['status']
        add(name, data['commands'], digest, m, m['layout'], evidence,
            zlib.decompress((folder/'model.mil.zlib').read_bytes()).decode())

    for size in ('tiny', 'base', 'small'):
        name = f'pr3905-asahi-{size}-20261008'
        r = read(w/f'results/{name}.json')
        folder = w/'build'/name/'payloads'
        layout = read(w/f'kernels/pr3905/{size}/meta.json')['layout']
        native = (folder/'native-layout.txt').read_text()
        thread = layout['thread']
        check(r['task_count'] == thread['td_count'], name)
        add(name, (folder/'commands.bin').read_bytes(), r['payload_sha256']['commands']['sha256'],
            thread, dict(native=native, ports=layout['ports']), r['status'])

    paired = read(w/'results/asahi-paired-20261008.json')
    for p in paired['programs']:
        name = p['name']
        shape = f"{p['input_features']}-{p['output_features']}"
        m = read(w/f'kernels/tiny-en-paired/{shape}/meta.json')
        raw = (w/f'build/asahi-paired-payloads-20261008/{name}/commands.bin').read_bytes()
        check(m['td_count'] == p['task_count'], name)
        add(name, raw, p['payload_sha256']['commands'], m, m['layout'], paired['status'])
    return streams


if __name__ == '__main__':
    print(json.dumps(audit(*(Path(p).resolve() for p in sys.argv[1:]))))
