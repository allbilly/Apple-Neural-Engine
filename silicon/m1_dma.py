"""Local M1 DMA command encoder and independent physical readback check."""
from dataclasses import dataclass
import struct

import numpy as np


@dataclass(frozen=True)
class Batch:
    commands: bytes
    inputs: bytes
    weights: bytes
    initial: bytes
    stride: int
    shape: tuple[int, int]

    def compare(self, readback, expected):
        """Expected is a matrix of raw fp16 words, including signed zeros."""
        words = np.asarray(expected)
        if words.shape != self.shape or words.dtype != np.dtype('<u2'):
            raise ValueError('expected little-endian uint16 matrix')
        surface = bytearray(self.initial)
        for i, row in enumerate(words):
            offset = 64 + i * self.stride
            surface[offset:offset + row.nbytes] = row.tobytes()
        if len(readback) != len(surface):
            raise ValueError('physical readback length')
        if surface != readback:
            first = next(i for i, (a, b) in enumerate(zip(surface, readback)) if a != b)
            raise ValueError(f'physical mismatch at byte {first}')


def encode(x, w, *, gain=0x3c00, bias=0, relu=False):
    """Pack MxK inputs and NxK resident weights into one row-major batch."""
    if any(a.ndim != 2 or a.dtype != np.dtype('<f2') for a in (x, w)):
        raise ValueError('expected little-endian fp16 matrices')
    m, k = x.shape
    n = len(w)
    if not (m and n and w.shape[1] == k and 0 < k <= 4096 and k % 32 == 0
            and m*n <= 1 << 18 and (max(m, n)-1)*2*k <= 0xffe000):
        raise ValueError('unsupported matrix shape')
    if type(relu) is not bool or any(type(v) is not int or not 0 <= v <= 65535
                                     for v in (gain, bias)):
        raise ValueError('invalid epilogue')
    stride = (2*n + 63) & ~63
    size = 128 + m*stride
    if size > (1 << 24) - 64:
        raise ValueError('output allocation too large')
    commands = bytearray()
    for i in range(m):
        for j in range(n):
            more = i*n+j+1 < m*n
            commands.extend(struct.pack('<5IHHI36x', 0x31454e41,
                                        0x1000000+i*2*k, 0x2000000+j*2*k,
                                        0x3000040+i*stride+j*2, k//32,
                                        gain, bias, relu | (more << 1)))
    return Batch(bytes(commands), x.tobytes(), w.tobytes(), b'\xa5'*size,
                 stride, (m, n))
