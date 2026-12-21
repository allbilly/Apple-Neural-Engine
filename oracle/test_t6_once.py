"""Simulated files only: never load or remove a module in tests."""
import pytest

from silicon import t6_once as t


ENGINE = '26bc04000-26bc27fff : 26bc04000.ane engine\n'
PAGE = '26b90c000-26b90ffff : 26bc04000.ane ane-t6-once\n'


def test_dma_check_only(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(t, 'DMA', tmp_path/'probe/ane.ko')
    monkeypatch.setattr(t, 'LOG', tmp_path/'old')
    monkeypatch.setattr(t, 'DMA_LOG', tmp_path/'new')
    t.LOG.touch()
    (tmp_path/'cliff-capped.so').write_bytes(b'fixture')
    monkeypatch.setattr(t, 'CAPPED_HASH', t.sha256(b'fixture').hexdigest())
    calls = []
    monkeypatch.setattr(t, 'image', lambda *args: calls.append(args))
    monkeypatch.setattr(t, 'preflight', lambda: dict(stats='N', profile_submit='N',
                                                    profile_events='N', poll_sleep_us='1'))
    monkeypatch.setattr(t, 'remove', lambda: pytest.fail('unexpected module removal'))
    monkeypatch.setattr(t, 'insert', lambda *args: pytest.fail('unexpected module insertion'))
    t.check_dma(tmp_path)
    assert calls == [(t.DMA, t.DMA_HASH, t.DMA_ID, tmp_path/'dma.ko')]
    assert 'no module swap' in capsys.readouterr().out
    t.DMA_LOG.touch()
    with pytest.raises(RuntimeError, match='already recorded'):
        t.check_dma(tmp_path)
    (tmp_path/'cliff-capped.so').write_bytes(b'changed')
    with pytest.raises(RuntimeError, match='wrong capped'):
        t.check_dma(tmp_path)


def test_counter_page():
    t.check_page(ENGINE, False)
    t.check_page(ENGINE + PAGE, True)
    for text, mapped in [('', False), (ENGINE + PAGE, False), (ENGINE, True),
                         (ENGINE + '26b90ffff-26b910000 : conflict', False),
                         (ENGINE + PAGE + PAGE, True)]:
        with pytest.raises(RuntimeError):
            t.check_page(text, mapped)


@pytest.mark.parametrize('case', ['zero', 'start', 'stop', 'bad', 'mask', 'insert',
                                  'fault', 'io_error'])
def test_one_attempt(tmp_path, monkeypatch, case):
    mod = tmp_path / 'module'
    params = mod / 'parameters'
    params.mkdir(parents=True)
    power = tmp_path / 'power'
    power.mkdir()
    pair = tmp_path / 'pair'
    for key, path in dict(MOD=mod, PARAMS=params, DEV=tmp_path, CONTROL=power/'control',
                          PAIR=pair).items():
        monkeypatch.setattr(t, key, path)
    (power/'control').write_text('auto')
    (power/'runtime_status').write_text('active')
    (tmp_path/'ane_stats').write_text('in_flight 0\n')
    value = dict(start='fff00000fff', stop='fff').get(case, '0')
    pair.write_text('bad\n' if case == 'bad' else
                    f'# mask=0x0 status=0x8\ncfg ANE_PERF_CONFIG {value}\n')
    calls, logs, reads = [], [], []
    original = {'stats': 'N'}
    state = [t.BASE_ID]

    def remove():
        calls.append('remove')
        state[0] = None
        for p in params.iterdir():
            p.unlink()
        params.rmdir()
        mod.rmdir()

    def insert(path, args):
        calls.append(path.name)
        if path.name == 'trial.ko' and case == 'insert':
            raise RuntimeError('insert failed')
        if path.name == 'baseline.ko':
            assert args == original
            state[0] = t.BASE_ID
            return
        assert args == t.TRIAL_ARGS
        state[0] = t.TRIAL_ID
        params.mkdir(parents=True)
        for key, val in args.items():
            (params/key).write_text('256' if case == 'mask' and key == 'perf_mask' else val)

    def drain():
        if reads and case == 'fault':
            raise RuntimeError('fault')

    real_open = t.Path.open

    def opened(path, *args, **kwargs):
        if path == pair:
            reads.append(path)
            assert (params/'perf_snapshot').read_text().strip() == 'Y'
            if case == 'io_error':
                raise OSError('read failed')
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(t.Path, 'open', opened)
    monkeypatch.setattr(t, 'insert', insert)
    monkeypatch.setattr(t, 'remove', remove)
    monkeypatch.setattr(t.os, 'sync', lambda: None)
    monkeypatch.setattr(t, 'identity', lambda: state[0])
    monkeypatch.setattr(t, 'bound', lambda expected: t.check(expected == state[0], 'ID'))
    monkeypatch.setattr(t, 'baseline', lambda: original)
    real_text = t.text
    monkeypatch.setattr(t, 'text', lambda path: (
        ENGINE + (PAGE if state[0] == t.TRIAL_ID else '') if path == '/proc/iomem'
        else real_text(path)))
    if case in ('zero', 'start', 'stop'):
        t.experiment(tmp_path, original, logs.append, drain)
        assert any('Config 0x' in msg for msg in logs)
    else:
        with pytest.raises((RuntimeError, OSError)):
            t.experiment(tmp_path, original, logs.append, drain)
    assert len(reads) == (0 if case in ('mask', 'insert') else 1)
    if case in ('fault', 'io_error'):
        assert calls == ['remove', 'trial.ko']
        assert 'Reboot' in logs[-1]
    else:
        assert calls[-1] == 'baseline.ko'
        assert state[0] == t.BASE_ID
