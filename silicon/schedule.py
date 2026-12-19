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


def features(m, n, k):
    K, N = max(k, 768), max(n, 768)
    batches = math.ceil(m/32)
    # run_linear copies rows*N halves back but converts only rows*n.
    return dict(submit=batches, weight_MB=batches*2*K*N/1e6,
                batch_io_MB=batches*64*(K+N)/1e6,
                input_Melements=m*k/1e6, output_Melements=m*n/1e6,
                readback_Melements=m*N/1e6)


def estimate(m, n, k, coefficients):
    terms = features(m, n, k)
    # Older calibrations folded readback into the conversion coefficient.
    return sum(value * coefficients[key] for key, value in terms.items()
               if key != 'readback_Melements' or key in coefficients)


def prepared_estimates(m, n, k, coefficients):
    """Keep the single-call estimate visible even outside the measured range."""
    result = dict(estimated_prepared_us=estimate(m, n, k, coefficients))
    if 2*max(n, 768)*max(k, 768) > 64*2**20:
        left = n//64*32
        result.update(
            warning='Above 64 MiB per weight buffer; the single-call fit can underestimate latency.',
            split_columns=[left, n-left],
            estimated_split_us=sum(estimate(m, width, k, coefficients)
                                   for width in (left, n-left)))
    return result


def fit_latency(samples):
    """Nonnegative fit minimizing squared relative error on training cases."""
    import numpy as np
    train = [s for s in samples if not s['held_out']]
    if not train or any(s['median_us'] <= 0 for s in train):
        raise ValueError('positive training measurements required')
    rows = [features(s['m'], s['n'], s['k']) for s in train]
    matrix = np.array([list(row.values()) for row in rows])
    matrix /= np.array([s['median_us'] for s in train])[:, None]
    target = np.ones(len(train))
    # With only six terms, enumerate all nonempty active sets.
    width = matrix.shape[1]
    best = np.zeros(width)
    for mask in range(1, 1 << width):
        active = [i for i in range(width) if mask & (1 << i)]
        coef = np.zeros(width)
        coef[active] = np.linalg.lstsq(matrix[:, active], target, rcond=None)[0]
        if (np.all(coef >= 0) and
                np.linalg.norm(matrix @ coef - target) < np.linalg.norm(matrix @ best - target)):
            best = coef
    return dict(zip(rows[0], best.tolist()))


def meets_targets(stats):
    return stats['p50'] < .05 and stats['p95'] < .10 and stats['maximum'] < .20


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
        report.update(prepared_estimates(*args.shape, fit['coefficients_us']))
    print(json.dumps(report))
