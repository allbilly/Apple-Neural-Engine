import struct

import pytest

from silicon import qualify_local as q


def test_module_note():
    raw = struct.pack('<III4s', 4, 20, 3, b'GNU\0') + bytes(range(20))
    assert q.build_id(raw) == bytes(range(20)).hex()
    for bad in (raw[:-1], raw+b'x', bytes(36)):
        with pytest.raises(ValueError):
            q.build_id(bad)


def test_identity_cannot_override_source_review():
    base = dict(reference=dict(build_id='same', vermagic='test SMP'),
                revision=q.BASE, byte_match=True)
    profile = dict(base, revision=q.PROFILE)
    report = q.assess('same', 'test', base, profile, None, 'DMA')
    assert not report['qualified'] and not report['hardware_submissions']
    assert set(report['source_review']) == {'submission', 'completion', 'dma'}
    assert report['blockers'] == list(report['source_review'].values())
    mismatch = q.assess('other', 'wrong', dict(base, byte_match=False),
                        profile, 'unsupported ABI', 'identity')
    assert len(mismatch['blockers']) == 9 and not mismatch['qualified']
    with pytest.raises(ValueError, match='unreviewed'):
        q.assess('same', 'test', base, dict(profile, revision='unknown'), None, 'DMA')
