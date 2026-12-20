import pytest
from silicon.tm_timeline import bounds, coreglass, parse
from silicon.tm_trial import audit


def test_physical_tm_trial():
    result = audit()
    lo, hi = result['clock_hz']
    assert 23_998_000 < lo < 24_000_000 < hi < 24_002_000
    assert result['on']['busy_ns'] == 7882861
    assert result['off']['busy_ns'] == 3134084
    assert [i for i, ns in enumerate(result['host_ns']) if ns > 1_000_000] == [1, 3]
    assert max(result['event_ticks'][:12]) < 800 < min(result['event_ticks'][12:])


def snapshot():
    rows = []
    for job in range(1, 5):
        for i, kind in enumerate('BPEEF'):
            line = i-2 if kind == 'E' else -1
            tick = (job*1000-2500+line) % 2**32 if line >= 0 else 0
            info = 0x05010003 if line >= 0 else 0
            rows.append(f'{len(rows)} {job} {job*1000000+i} 1 4 {kind} {line} {info} {tick} 0')
    return '# overwritten=0 head=20\n# seq id ns nid tasks kind line info tick rc\n' + '\n'.join(rows)


def test_clock_bounds():
    jobs = parse(snapshot())
    assert parse(snapshot(), 5) == jobs[1:]
    with pytest.raises(ValueError):
        parse(snapshot(), 6)
    for line in (0, 1):
        result = bounds(jobs, line, 2_000_000)
        assert result['min_hz'] < 1_000_000 < result['max_hz']
        assert result['wraps'] == 1
    with pytest.raises(ValueError, match='ambiguous'):
        bounds(jobs, 0, 10**13)
    with pytest.raises(ValueError, match='inconsistent'):
        bounds(jobs, 0, 500_000)


def test_coreglass():
    dump = coreglass(snapshot(), 10)
    assert dump.splitlines()[2:] == ['4 4000000 4000001 4000004 4 0',
                                    '3 3000000 3000001 3000004 4 0']
    with pytest.raises(ValueError):
        coreglass(snapshot(), 15)
    with pytest.raises(ValueError):
        coreglass(snapshot().replace('F -1 0 0 0', 'F -1 0 0 -5'))


@pytest.mark.parametrize('old,new', [('overwritten=0', 'overwritten=1'), ('E 0', 'S 0'),
                                      ('E 1', 'E 0'), ('F -1 0 0 0', 'F -1 0 0 -5'),
                                      ('P -1', 'B -1'), (str(0x05010003), '0')])
def test_reject_bad_trace(old, new):
    with pytest.raises(ValueError):
        parse(snapshot().replace(old, new, 1))
