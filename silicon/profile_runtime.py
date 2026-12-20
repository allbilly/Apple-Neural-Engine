"""Build a separate timing probe from the reviewed Linux FreeANE source."""
import subprocess
import sys
from pathlib import Path

PREFIX = """
#include <chrono>
using Clock = std::chrono::steady_clock;
static thread_local Clock::time_point start;
static thread_local double times[3];
using SubmitObserver = void (*)(long long);
static thread_local SubmitObserver observer;
extern "C" void observe_submit(SubmitObserver callback) { observer = callback; }
static void reset_times() {
    for (auto &t : times) t = 0;
    start = Clock::now();
}
static void mark(int phase) {
    auto end = Clock::now();
    times[phase] += std::chrono::duration<double, std::micro>(end-start).count();
    start = end;
}
static void finish_submit() {
    auto before = start;
    mark(1);
    if (observer) {
        observer(std::chrono::duration_cast<std::chrono::nanoseconds>(start-before).count());
        // Reading profile_last must not be charged to conversion.
        start = Clock::now();
    }
}
extern "C" double phase_us(int i) { return times[i]; }
"""

TILED_PLAN_INFO = """
extern "C" int freeane_plan_info(const freeane_weight * p, long long * out, int cap) {
    if (!p || cap < 4) return 0;
    out[0] = p->n;
    out[1] = p->k;
    out[2] = (long long)p->count;
    out[3] = (long long)p->chunks;
    int tiles = (int)((cap - 4) / 9);
    if ((size_t)tiles > p->count) tiles = (int)p->count;
    for (int i = 0; i < tiles; ++i) {
        const auto &t = p->tiles[i];
        long long *q = out + 4 + i * 9;
        q[0] = t.col; q[1] = t.inner; q[2] = t.n; q[3] = t.k;
        q[4] = t.pitch_n; q[5] = t.pitch_k; q[6] = t.split;
        q[7] = (long long)t.pitch_n * t.pitch_k * 2;
        q[8] = (long long)t.weights.bo.size;
    }
    return 4 + 9 * tiles;
}
"""

SINGLE_PLAN_INFO = """
extern "C" int freeane_plan_info(const freeane_weight * p, long long * out, int cap) {
    if (!p || cap < 13) return 0;
    out[0] = p->n;
    out[1] = p->k;
    out[2] = 1;
    out[3] = 1;
    out[4] = 0; out[5] = 0; out[6] = p->n; out[7] = p->k;
    out[8] = p->pitch_n; out[9] = p->pitch_k; out[10] = 0;
    out[11] = (long long)p->pitch_n * p->pitch_k * 2;
    out[12] = (long long)p->weights.bo.size;
    return 13;
}
"""


def build_source(root, inspect=False):
    root = Path(root)
    source = (root / 'src/freeane.cpp').read_text()
    tiled = 'static int run_tile(' in source
    if tiled:
        start = 'static int run(const freeane_weight * p, int m, const Input * x, float * y) {\n'
        submit = ('submit request {', 'mark(0);\n        submit request {')
        finish = ('++d->submissions;', 'finish_submit();\n        ++d->submissions;')
        converted = 'm -= rows;\n        ++step;'
        reset = start
        reset_probe = start + '    reset_times();\n'
        mark = 'mark(2);\n        ' + converted
    else:
        submit = ('submit request {', 'mark(0);\n        submit request {')
        finish = ('++d->submissions;', 'finish_submit();\n        ++d->submissions;')
        converted = 'x += rows*p->k;\n        y +='
        reset = 'while (m) {'
        reset_probe = 'reset_times();\n    while (m) {'
        mark = 'mark(2);\n        ' + converted
    for anchor, probe in [
        (reset, reset_probe),
        submit,
        finish,
        (converted, mark),
    ]:
        if source.count(anchor) != 1:
            raise RuntimeError(f'Unexpected FreeANE source at {anchor}')
        source = source.replace(anchor, probe)
    if inspect:
        source += TILED_PLAN_INFO if tiled else SINGLE_PLAN_INFO
    return PREFIX + source


def build(root, output, inspect=False):
    root, output = Path(root), Path(output)
    extra = [root/'src'/name for name in ('device.cpp', 'h13g_linear.cpp', 'matmul.cpp')
             if (root/'src'/name).exists()]
    subprocess.run(['c++', '-O3', '-shared', '-fPIC', '-Wl,-z,defs', '-I', root/'include',
                    '-I', root/'src', *extra, '-x', 'c++', '-', '-o', output],
                   input=build_source(root, inspect), text=True, check=True)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    inspect = '--inspect' in args
    args = [arg for arg in args if arg != '--inspect']
    if len(args) != 2:
        raise SystemExit('usage: profile_runtime.py [--inspect] FREEANE OUTPUT')
    build(args[0], args[1], inspect=inspect)


if __name__ == '__main__':
    main()
