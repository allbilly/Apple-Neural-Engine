"""Simulated files only: never load or remove a module in tests."""
import pytest

from silicon import t6_once as t


def test_physical_dma_miss():
    from silicon import t6_probe
    record = t.json.loads(t.Path(t.__file__).with_name('m1_t6_dma_once.json').read_text())
    assert record['module_sha256'] == t.DMA_HASH and record['fixture_sha256'] == t.FIXTURE_HASH
    assert 'prediction_met=False' in t.validate_dma(record)
    assert t6_probe.score(record['events'], record['counters'], record['start_ns'],
                          record['output_sha256']) == dict(
        start=0, end=0, verdict='both-zero', prediction_met=False, stop=True)
    with pytest.raises(SystemExit, match='no retries'):
        t.main()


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
    assert 'verified on disk' in capsys.readouterr().out
    t.DMA_LOG.touch()
    with pytest.raises(RuntimeError, match='already recorded'):
        t.check_dma(tmp_path)
    (tmp_path/'cliff-capped.so').write_bytes(b'changed')
    with pytest.raises(RuntimeError, match='wrong capped'):
        t.check_dma(tmp_path)


@pytest.mark.parametrize('case', ['ok', 'flat', 'insert', 'plan', 'fault', 'output', 'bad_ring'])
def test_dma_swap(tmp_path, monkeypatch, case):
    """No real files, driver or shared library. Exercise the actual one-call path."""
    mod = tmp_path/'mod'
    params = mod/'parameters'
    power = tmp_path/'power'
    power.mkdir()
    for k, v in dict(MOD=mod, PARAMS=params, CONTROL=power/'control', DEV=tmp_path,
                     TM=tmp_path/'tm', PERF=tmp_path/'perf', PAIR=tmp_path/'pair').items():
        monkeypatch.setattr(t, k, v)
    original = {'stats': 'N'}
    actions, logs = [], []
    monkeypatch.setattr(t, 'preflight', lambda: original)
    monkeypatch.setattr(t, 'bound', lambda expected: t.check(expected == t.DMA_ID, 'wrong id'))
    monkeypatch.setattr(t, 'check_page', lambda raw, mapped: t.check(mapped, 'unmapped'))
    real_text = t.text
    monkeypatch.setattr(t, 'text', lambda p: '' if p == '/proc/iomem' else real_text(p))
    monkeypatch.setattr(t, 'OUTPUT_HASH', t.sha256(b'\xff' * 131072).hexdigest())

    def insert(path, args):
        actions.append(path.name)
        if path.name == 'baseline.ko':
            assert args == original
            (power/'runtime_status').write_text('suspended')
            return
        if case == 'insert':
            raise RuntimeError('insert')
        assert args['probe_pid'] == str(t.os.getpid())
        params.mkdir(parents=True)
        for key, value in dict(args, probe_start_ns='0').items():
            (params/key).write_text(value)
        (power/'runtime_status').write_text('active')
        (tmp_path/'ane_stats').write_text('busy_ns 0\njobs 0\nin_flight 0')
        t.TM.write_text('# overwritten=0 head=0\n# seq id ns nid tasks kind line info tick rc')
        t.PERF.write_text('# captured=0 lost=0 capacity=64 head=0')

    class Fake:
        count = 0

        def freeane_open(self):
            return 1

        def freeane_prepare(self, device, n, k, data):
            assert (n, k) == (1024, 4096)
            return 2

        def freeane_plan_info(self, plan, info, length):
            info[:] = [1024, 4096, 1, 1, 0, 0, 1024, 4096, 1024, 4096, 0, 8388608, 8388608]
            return 0 if case == 'plan' else 13

        def freeane_submissions(self, device):
            return self.count

        def freeane_run(self, plan, m, x, out):
            assert m == 32 and plan == 2 and not self.count
            self.count += 1
            actions.append('run')
            if case == 'fault':
                return 0
            if case == 'output':
                out[0] = 0
            (tmp_path/'ane_stats').write_text('busy_ns 40\njobs 1\nin_flight 0')
            (params/'probe_start_ns').write_text('12')
            rows = [('B', -1, 0, 0), ('P', -1, 0, 0), ('E', 0, 0x3400000, 1),
                    ('E', 1, 0x3400000, 1), ('E', 0, 0x5400003, 2),
                    ('E', 1, 0x5400003, 2), ('F', -1, 0, 0)]
            t.TM.write_text(t.TM.read_text().replace('head=0', 'head=7') + ''.join(
                f'\n{j} 1 {10*j+10} 64 4 {kind} {line} {info} {tick} 0'
                for j, (kind, line, info, tick) in enumerate(rows)))
            if case != 'bad_ring':
                t.PERF.write_text('# captured=1 lost=0 capacity=64 head=1\n'
                                  'sample 0 id 1 ns 65 mask 0x100 status 0x8 paired 1\n'
                                  's8 ANE_DMA_READ_BYTES 0\nd8 ANE_DMA_READ_BYTES ' +
                                  ('0' if case == 'flat' else '20000'))
            return 1

        def freeane_weight_free(self, plan):
            actions.append('free')

        def freeane_close(self, device):
            actions.append('close')

    monkeypatch.setattr(t, 'insert', insert)
    monkeypatch.setattr(t, 'remove', lambda: actions.append('remove'))
    args = (tmp_path, original, (Fake(), t.c.create_string_buffer(8912896)), logs.append, lambda: None)
    if case in ('ok', 'flat'):
        t.dma_swap(*args)
        assert ('both-zero' if case == 'flat' else 'increase') in logs[-2]
    else:
        with pytest.raises(RuntimeError):
            t.dma_swap(*args)
    assert actions.count('run') == int(case not in ('insert', 'plan'))
    if case in ('fault', 'output', 'bad_ring'):
        assert actions.count('remove') == 1 and 'baseline.ko' not in actions
        assert 'Reboot' in logs[-1]
    else:
        assert actions[-1] == 'baseline.ko' and 'Rollback verified' in logs[-1]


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
