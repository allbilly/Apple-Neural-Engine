"""Compare pinned FreeANE public API results and greedy tokens on physical M1 hosts."""
import argparse
import ctypes as c
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

from silicon.verify_asahi import compare


RUNTIME = '2fb695284a5e3935ee5d0cda830c4332d1551bc6'
LLAMA = '7c36cef952d9fbb9c6041d88e5c613237d904ddc'
HERE = Path(__file__).resolve().parent
PROMPT = ('The history of the printing press begins with movable type in East Asia. '
          'By the fifteenth century, metal type and oil-based ink made books cheap enough for ordinary')


def require(ok, label):
    if not ok:
        raise RuntimeError(label)


def digest(data):
    return sha256(data).hexdigest()


def matrix(library):
    """Keep both plans alive to test the same-shape resident weight cache."""
    lib = c.CDLL(str(library.resolve()))
    ptr = c.c_void_p
    lib.freeane_open.restype = ptr
    lib.freeane_close.argtypes = lib.freeane_weight_free.argtypes = [ptr]
    lib.freeane_close.restype = lib.freeane_weight_free.restype = None
    lib.freeane_prepare.argtypes = [ptr, c.c_int, c.c_int, ptr]
    lib.freeane_prepare.restype = ptr
    lib.freeane_run.argtypes = [ptr, c.c_int, ptr, ptr]
    lib.freeane_submissions.argtypes = [ptr]
    lib.freeane_submissions.restype = c.c_uint64
    with np.load(HERE / 'm1_h13.npz', allow_pickle=False) as data:
        w, x, y = (data['k192_' + key] for key in 'wxy')
    require(w.shape == (192, 192) and x.shape == y.shape == (33, 192)
            and w.dtype == 'e' and x.dtype == y.dtype == 'f'
            and all(a.flags.c_contiguous for a in (w, x, y)), 'unexpected vector layout')
    weights = [w, w[::-1].copy()]
    expected = [y, y[:, ::-1].copy()]
    device = lib.freeane_open()
    require(device, 'FreeANE open failed')
    plans, results = [], []
    try:
        for weight in weights:
            plan = lib.freeane_prepare(device, *weight.shape, weight.ctypes.data)
            require(plan, 'prepare failed')
            plans.append(plan)
        for i in (0, 1, 0):
            out = np.full_like(y, np.nan)
            before = lib.freeane_submissions(device)
            start = time.perf_counter_ns()
            ok = lib.freeane_run(plans[i], len(x), x.ctypes.data, out.ctypes.data)
            elapsed = time.perf_counter_ns() - start
            submissions = lib.freeane_submissions(device) - before
            require(ok and submissions == 2, 'expected two successful batches')
            metrics = compare(out, expected[i])
            if metrics['mismatches']:
                a, b = out.view('I').ravel(), expected[i].view('I').ravel()
                first = int(np.flatnonzero(a != b)[0])
                metrics.update(first=first, actual=hex(int(a[first])), expected=hex(int(b[first])))
            results.append(dict(plan='AB'[i], submissions=submissions, elapsed_ns=elapsed,
                                output_sha256=digest(out), **metrics))
    finally:
        for plan in plans:
            lib.freeane_weight_free(plan)
        lib.freeane_close(device)
    return dict(input_sha256=digest(x), weights_sha256=list(map(digest, weights)), runs=results)


def tokens(llama, plugins, tmp):
    reference = json.loads((HERE / 'smollm2-decode.json').read_text())
    model = Path.home() / '.cache/freeane/models/SmolLM2-135M-Instruct-F16.gguf'
    with model.open('rb') as f:
        h = sha256()
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    require(h.hexdigest() == reference['model_sha256'] and
            digest(PROMPT.encode()) == reference['prompt_sha256'], 'model or prompt mismatch')
    # Observe IDs at the sampler, before detokenization. Leave the checkout untouched.
    source = (llama / 'examples/simple/simple.cpp').read_text()
    marker = 'new_token_id = llama_sampler_sample(smpl, ctx, -1);'
    require(source.count(marker) == 1, 'sampler source changed')
    cpp = tmp / 'observe.cpp'
    cpp.write_text(source.replace(marker, marker + '\n            fprintf(stderr, "token-id=%d\\n", new_token_id);'))
    result = dict(model_sha256=h.hexdigest(), prompt_sha256=reference['prompt_sha256'],
                  expected=[step['sampled_token'] for step in reference['steps']])
    for backend in ('cpu', 'ane'):
        dest = tmp / backend
        dest.mkdir()
        for file in plugins.glob('lib*'):
            if file.is_file() and (backend == 'ane' or 'freeane' not in file.name.lower()):
                shutil.copy2(file, dest / file.name)
        subprocess.run(['c++', '-std=c++17', '-I', llama / 'include', '-I', llama / 'ggml/include',
                        cpp, '-L', dest, '-lllama', '-lggml', '-lggml-base', f'-Wl,-rpath,{dest}',
                        '-o', dest / 'observe'], check=True)
        run = subprocess.run([dest / 'observe', '-m', model, '-n', '8', PROMPT], cwd=dest,
                             capture_output=True, text=True, timeout=180)
        require(run.returncode == 0, run.stderr[-1500:])
        counts = re.findall(r'FreeANE: (\d+) device submissions', run.stderr)
        require(('FreeANE' not in run.stderr if backend == 'cpu' else
                 sum(map(int, counts)) > 0 and 'FreeANE simulation:' not in run.stderr),
                f'{backend} placement check failed')
        result[backend] = dict(ids=list(map(int, re.findall(r'token-id=(\d+)', run.stderr))),
                               submissions=sum(map(int, counts)))
    return result


def validate(report):
    t = report['tokens']
    reference = json.loads((HERE / 'smollm2-decode.json').read_text())
    require((report['runtime'], report['llama']) == (RUNTIME, LLAMA), 'revision mismatch')
    require(t['model_sha256'] == reference['model_sha256'] and
            t['prompt_sha256'] == reference['prompt_sha256'], 'model or prompt mismatch')
    require(t['ane']['ids'] == t['cpu']['ids'] == [s['sampled_token'] for s in reference['steps']],
            'token mismatch')
    require(t['ane']['submissions'] > 0 and t['cpu']['submissions'] == 0, 'backend mismatch')
    with np.load(HERE / 'm1_h13.npz', allow_pickle=False) as data:
        w, x, y = (data['k192_' + key] for key in 'wxy')
    m = report['matrix']
    require(m['input_sha256'] == digest(x) and m['weights_sha256'] == [digest(w), digest(w[::-1].copy())],
            'matrix inputs differ')
    require([r['plan'] for r in m['runs']] == ['A', 'B', 'A'], 'weight switch missing')
    for r in m['runs']:
        expected = y if r['plan'] == 'A' else y[:, ::-1].copy()
        require(r['submissions'] == 2 and not r['mismatches'] and r['output_sha256'] == digest(expected),
                'matrix mismatch')


def main():
    if sys.argv[1:2] == ['--compare']:
        require(len(sys.argv) == 4, 'usage: --compare ASAHI.json MACOS.json')
        for path, chip in zip(sys.argv[2:], ('apple,t8103', 'Apple M1')):
            report = json.loads(Path(path).read_text())
            require(report['chip'] == chip, f'expected {chip}')
            validate(report)
        print('Both reports match: A/B/A output bits, prompt, model and eight token IDs')
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runtime', type=Path)
    parser.add_argument('llama', type=Path)
    args = parser.parse_args()
    for root, rev in ((args.runtime, RUNTIME), (args.llama, LLAMA)):
        require(subprocess.check_output(['git', '-C', root, 'rev-parse', 'HEAD'], text=True).strip() == rev
                and not subprocess.check_output(['git', '-C', root, 'status', '--porcelain', '-uno']),
                f'expected clean pinned checkout: {root}')
    ci = args.runtime.resolve() / '.ci'
    apple = platform.system() == 'Darwin'
    if apple:
        chip = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()
        require(chip == 'Apple M1' and platform.machine() == 'arm64', 'expected native base M1')
    else:
        require(b'apple,t8103' in Path('/proc/device-tree/compatible').read_bytes().split(b'\0'),
                'expected T8103')
        chip = 'apple,t8103'
    with tempfile.TemporaryDirectory() as directory, (Path.home() / 'ane.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        tmp = Path(directory)
        lib = tmp / ('probe.dylib' if apple else 'probe.so')
        archive = ci / 'build/libfreeane.a'
        flags = (['-dynamiclib', '-Wl,-force_load,' + str(archive), '-framework', 'Foundation',
                  '-framework', 'IOSurface', '-framework', 'CoreFoundation', '-lobjc'] if apple else
                 ['-shared', '-Wl,--whole-archive', archive, '-Wl,--no-whole-archive', '-pthread'])
        subprocess.run(['c++', *flags, '-o', lib], check=True)
        report = dict(runtime=RUNTIME, llama=LLAMA, chip=chip, os=platform.platform(),
                      compiler=subprocess.check_output(['c++', '--version'], text=True).splitlines()[0],
                      archive_sha256=digest(archive.read_bytes()), matrix=matrix(lib),
                      tokens=tokens(args.llama.resolve(), ci / 'dl/bin', tmp))
    print(json.dumps(report, indent=2))
    validate(report)


if __name__ == '__main__':
    main()
