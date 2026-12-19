"""Explicit tiled DMA / SRAM cost model for the two-channel reference RTL.

This is a design-space estimate. The M1 time estimate is separately fitted
to prepared calls and does not assume the M1 implements this schedule.
"""
import argparse
import json
import math
from pathlib import Path


def schedule(m, n, k, sram, bandwidth):
    if not (1 <= m <= 512 and 192 <= n <= 16384 and 192 <= k <= 4096 and
            n % 32 == k % 32 == 0 and bandwidth > 0):
        raise ValueError('unsupported shape or bus width')
    K, N = max(k, 768), max(n, 768)
    # Keep a full input batch resident. Ping-pong buffers hold adjacent
    # columns of transposed weights and the matching output tile.
    inputs = 32*K*2
    tile = min(N, ((sram-inputs)//(4*(K+32)))//32*32)
    if tile < 32:
        raise ValueError('insufficient SRAM for one 32-column tile pair')
    bus = compute = read = write = 0
    free = [0, 0]
    for batch in range(0, m, 32):
        rows = min(32, m-batch)
        read += inputs
        bus = max(bus, compute) + math.ceil(inputs/bandwidth)
        # Read ahead one tile; the bus serializes DMA in both directions.
        ready = []
        for start in range(0, N, tile):
            cols = min(tile, N-start)
            slot = len(ready) % 2
            size = 2*K*cols
            read += size
            bus = max(bus, free[slot]) + math.ceil(size/bandwidth)
            ready.append((bus, cols))
            if len(ready) >= 2:
                t, width = ready[-2]
                compute = max(compute, t) + rows*width*K//8 + 5
                write += 2*rows*width
                bus = max(bus, compute) + math.ceil(2*rows*width/bandwidth)
                free[1-slot] = bus
        t, width = ready[-1]
        compute = max(compute, t) + rows*width*K//8 + 5
        write += 2*rows*width
        bus = max(bus, compute) + math.ceil(2*rows*width/bandwidth)
    assert read == math.ceil(m/32)*(inputs+2*N*K) and write == 2*m*N
    return dict(tile_columns=tile, resident_bytes=inputs+4*tile*(K+32),
                dma_read=read, dma_write=write, reference_cycles=bus)


def estimate(m, n, k, coefficients):
    K, N = max(k, 768), max(n, 768)
    return (math.ceil(m/32)*(coefficients['submit'] + coefficients['weight_MB']*2*K*N/1e6
                             + coefficients['batch_io_MB']*64*(K+N)/1e6)
            + m*(coefficients['input_Melements']*k + coefficients['output_Melements']*n)/1e6)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('shape', type=int, nargs=3, metavar='DIM')
    parser.add_argument('--sram', type=int, default=2**20)
    parser.add_argument('--bytes-per-cycle', type=int, default=32)
    parser.add_argument('--calibration', type=Path)
    args = parser.parse_args()
    report = schedule(*args.shape, args.sram, args.bytes_per_cycle)
    if args.calibration:
        fit = json.loads(args.calibration.read_text())
        report['estimated_prepared_us'] = estimate(*args.shape, fit['coefficients_us'])
    print(json.dumps(report))
