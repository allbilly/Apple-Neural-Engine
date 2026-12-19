"""FreeANE success/failure semantics, shape limits and batch boundaries."""
import ctypes as c
from pathlib import Path
import sys
import numpy as np
from verify_asahi import run

lib = c.CDLL(str(Path(sys.argv[1]).resolve()))
for m, n, k in [(1, 16384, 192), (31, 192, 192), (32, 192, 192), (512, 192, 192)]:
    w = np.zeros((n, k), 'e')
    w[:, 0] = 0.5
    x = np.ones((m, k), 'f')
    x[:, 0] = 1 + np.arange(m) % 4
    y = run(lib, w, x)
    assert (y == x[:, :1]/2).all()
    print('exact:', m, n, k)

for value in [32752, -32752, 32768, -32768]:
    w = np.zeros((192, 192), 'e')
    w[:, 0] = value
    try:
        result = run(lib, w, np.ones((1, 192), 'f'))
    except RuntimeError as exc:
        if abs(value) != 32768 or str(exc) != 'submission failed':
            raise
        print('rejected:', value)
    else:
        assert abs(value) == 32752 and (result == value).all()
        print('exact:', value)
