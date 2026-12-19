import pytest

from silicon.receipt_check import check_log


def test_receipt_requires_parity_and_layout():
    name = 'add-s42-czd.txt'
    log = ('stream: 2000 requests, 2 srcs, 1 dsts, seed 42, order czd\n'
           '  src[0] 16384 B\n  src[1] 16384 B\n  dst[0] 16384 B\n'
           'parity: 2000/2000 zc, 0/0 pipeline, 2000/2000 pipe3 digests equal\n')
    assert check_log(name, log) == ('add', '42')
    for before, after in [('2000/2000', '1999/2000'), ('16384', '32768'),
                          ('seed 42', 'seed 9'), ('parity:', 'STUCK\nparity:')]:
        with pytest.raises(ValueError):
            check_log(name, log.replace(before, after))
