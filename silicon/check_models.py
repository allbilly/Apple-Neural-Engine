"""Run identical greedy inference on HW and oracle, replay a real projection."""
import argparse
import ctypes
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from verify_asahi import run

prompt = ("The history of the printing press begins with movable type in East Asia. "
          "By the fifteenth century, metal type and oil-based ink made books cheap enough for ordinary")
parser = argparse.ArgumentParser()
parser.add_argument('hardware', type=Path)
parser.add_argument('oracle', type=Path)
parser.add_argument('models', type=Path, nargs='+')
parser.add_argument('--tokens', type=int, default=8)
args = parser.parse_args()
for model in args.models:
    with tempfile.TemporaryDirectory() as directory:
        trace = Path(directory)/'projection'
        outputs = []
        for i, binary in enumerate((args.hardware, args.oracle)):
            env = os.environ.copy()
            env.pop('FREEANE_TRACE', None)
            env.pop('FREEANE_LAYER_TRACE', None)
            env['LD_PRELOAD'] = str(Path('build/trace.so').resolve())
            if i == 0:
                env['FREEANE_TRACE'] = str(trace)
            result = subprocess.run([binary, '-m', model, '-n', str(args.tokens), prompt],
                                    capture_output=True, env=env, check=True)
            count = re.search(rb'FreeANE: ([1-9]\d*) device submissions', result.stderr)
            assert count, result.stderr[-1000:]
            if i == 0:
                assert b'FreeANE simulation:' not in result.stderr
            else:
                assert b'FreeANE simulation: ORACLE (no hardware)' in result.stderr
            ids = list(map(int, re.findall(rb'FreeANE sampled token: (\d+)', result.stderr)))
            assert len(ids) == args.tokens, ids
            outputs.append((result.stdout, int(count[1]), ids))
            print(model.name, binary, outputs[-1][1:], flush=True)
        assert outputs[0] == outputs[1]
        with trace.open('rb') as f:
            m, n, k = np.fromfile(f, 'i', 3)
            w = np.fromfile(f, 'e', n*k).reshape(n, k)
            x = np.fromfile(f, 'f', m*k).reshape(m, k)
            y = np.fromfile(f, 'f').reshape(m, n)
        for backend in ('oracle', 'rtl'):
            result = run(ctypes.CDLL(f'build/{backend}.so'), w, x)
            assert result.tobytes() == y.tobytes()
            print(backend, (m, n, k), y.size, 'exact', flush=True)
