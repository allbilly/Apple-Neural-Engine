"""Check compiler-level SiLU fusion against the original Batch C artifact."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from silicon.audit_h13 import require
from silicon.h13_activation import ARCHIVE


def review(path):
    with np.load(ARCHIVE) as data, ZipFile(path) as bundle:
        meta = json.loads(str(data['metadata']))
        require(sha256(path.read_bytes()).hexdigest() == meta['artifact_zip_sha256'],
                'wrong Batch C artifact')
        cases = {c['case']: c for c in meta['cases']}

        def graph(name, offset):
            case = cases[name]
            folder, leaf = case['rel_path'][:-5].split('/')
            base = f'{folder}/bundles/{leaf}/0.'
            desc = json.loads(bundle.read(base+'json'))
            image = bundle.read(base+'hwx')
            require(sha256(image).hexdigest() == desc['hwx_sha256'] == case['hwx_sha256']
                    and not desc['task_decode_errors'], name)
            section = desc['constant_section']
            payload = image[offset:offset+section['size']]
            require(sha256(payload).hexdigest() == section['sha256'], 'constant section')
            tasks = [{int(addr, 16): int(word, 16) for block in task['blocks'].values()
                      for addr, word in block['words'].items()}
                     for task in desc['task_descriptors']]
            x = data[name+'__x'].ravel()
            np.testing.assert_array_equal(x, np.arange(65536, dtype='<u2'))
            return tasks, payload, data[name+'__'+name].ravel()

        unary, constants, table = graph('C_silu_c64', 0x4280)
        require(len(unary) == 1 and not any(constants[128:]), 'standalone LUT')
        for k, size, count in ((1, 64, 1), (256, 8192, 16)):
            first, weights, control = graph(f'matmul_k{k}_control', 0x4480)
            second, fused, actual = graph(f'matmul_k{k}_silu', 0x4480)
            require(len(first) == len(second) == 2 and first[0] == second[0], 'task layout')
            a, b = first[1], second[1]
            expected = dict(a)
            require(a[0xc804] == 0x00101c00 and a[0x1f888] == size, 'control task')
            expected[0xc804] |= 0x20000
            expected[0x1f888] += 128
            for i in range(1, count):
                expected[0x1f848+4*i] += 128*i
                expected[0x1f888+4*i] += 128
            require(b == expected, 'unexpected matmul task changes')
            require(len(weights) == count*size and fused == b''.join(
                constants[:128] + weights[i:i+size] for i in range(0, len(weights), size)),
                'expected standalone LUT followed by unchanged weights per bank')
            np.testing.assert_array_equal(actual, table[control])
            print(f'K={k} fused SiLU PASS: LUT banks={count}, outputs={actual.size}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifact', type=Path)
    review(parser.parse_args().artifact)
