"""Scalar model of the measured raw base-M1 linear profile."""
from oracle.m2_mac import LIMIT, NEG_INF, POS_INF, product_units, units_to_fp16


def linear_dot(x, w):
    total = 0
    infinity = None
    for a, b in zip(x, w):
        p = product_units(int(a), int(b))
        if abs(p) >= LIMIT:
            if infinity is not None and infinity != (p < 0):
                return 0
            infinity = p < 0
        elif infinity is None:
            total += p
            if total < -LIMIT or total >= LIMIT:
                infinity = total < 0
    if infinity is not None:
        return NEG_INF if infinity else POS_INF
    return units_to_fp16(total)
