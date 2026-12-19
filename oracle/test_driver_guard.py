"""Compile the kernel guard routines against fake pages and registers."""
from pathlib import Path
import subprocess


def test_guard(tmp_path):
    source = Path(__file__).resolve().parents[1]/'silicon/guard/host_test.c'
    exe = tmp_path/'guard'
    subprocess.run(['cc', '-std=c11', '-Wall', '-Werror', '-O2', source, '-o', exe], check=True)
    assert subprocess.check_output([exe]).count(b': PASS') == 7
