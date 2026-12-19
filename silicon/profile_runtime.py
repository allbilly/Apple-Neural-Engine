"""Build a separate timing probe from the reviewed Linux FreeANE source."""
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
source = (root / 'src/freeane.cpp').read_text()
tiled = 'static int run_tile(' in source
reset = 'for (size_t i = 0; i < p->count; ++i) {\n        const auto &tile' if tiled else 'while (m) {'
converted = 'm -= rows;\n        if (m) {' if tiled else 'x += rows*p->k;\n        y +='
for anchor, probe in [
    (reset, 'reset_times();\n    ' + reset),
    ('submit request {', 'mark(0);\n        submit request {'),
    ('++d->submissions;', 'finish_submit();\n        ++d->submissions;'),
    (converted, 'mark(2);\n        ' + converted),
]:
    if source.count(anchor) != 1:
        raise RuntimeError(f'Unexpected FreeANE source at {anchor}')
    source = source.replace(anchor, probe)

prefix = """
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
extra = [root/'src'/name for name in ('device.cpp', 'h13g_linear.cpp', 'matmul.cpp')
         if (root/'src'/name).exists()]
subprocess.run(['c++', '-O3', '-shared', '-fPIC', '-Wl,-z,defs', '-I', root/'include',
                '-I', root/'src', *extra, '-x', 'c++', '-', '-o', sys.argv[2]],
               input=prefix+source, text=True, check=True)
