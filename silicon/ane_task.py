"""Decode H13 ANE task descriptors.

The register layout is the one documented by the `allbilly/ane` project
(``examples/*.py`` register classes and ``how_to_parse_hex_blob.md``).  This
module only decodes a host-side buffer for inspection and evidence: this
repository's FPGA is not a native ANE, and a native descriptor must never be
submitted to the local replay DMA (``rtl/dma/m1_dma.sv``).

``decode`` takes at least ``TD_SIZE`` bytes of a little-endian task-descriptor
buffer and returns named fields.  Unknown or inconsistent stream headers are
reported in ``problems`` instead of being silently interpreted.
"""
import struct

TD_SIZE = 0x274
_WORD = struct.Struct('<I')

# Stream header offsets and the ANE register base each one addresses.
STREAMS = {
    'kernel':      (0x028, 0x1f800),
    'common':      (0x124, 0x00000),
    'source':      (0x168, 0x13800),
    'l2':          (0x1dc, 0x04800),
    'pe':          (0x228, 0x08800),
    'ne':          (0x23c, 0x0c800),
    'destination': (0x254, 0x17800),
}

# Named registers inside each stream's payload, from allbilly/ane's
# `reg` classes.  Values are byte offsets in the task descriptor buffer.
REGISTERS = {
    'in_dim': 0x128, 'pad0': 0x12c, 'ch_cfg': 0x130, 'cin': 0x134, 'cout': 0x138,
    'out_dim': 0x13c, 'conv_cfg': 0x144, 'group_conv_cfg': 0x14c,
    'tile_cfg': 0x150, 'cfg': 0x15c, 'task_info': 0x160, 'dpe': 0x164,
    'src_dma_config': 0x16c, 'src_base': 0x174, 'src_row_stride': 0x178,
    'src_plane_stride': 0x17c, 'src_depth_stride': 0x180,
    'src_group_stride': 0x184, 'src_fmt': 0x1a4,
    'l2_cfg': 0x1e0, 'source_cfg': 0x1e4, 'source_base': 0x1e8,
    'source_channel_stride': 0x1ec, 'source_row_stride': 0x1f0,
    'result_cfg': 0x210, 'result_base': 0x214,
    'conv_result_channel_stride': 0x218, 'conv_result_row_stride': 0x21c,
    'pe_cfg': 0x22c, 'bias_scale': 0x230, 'pre_scale': 0x234, 'final_scale': 0x238,
    'kernel_cfg': 0x240, 'mac_cfg': 0x244, 'matrix_vector_bias': 0x248,
    'acc_bias': 0x24c, 'post_scale': 0x250,
    'dst_dma_config': 0x258, 'dst_base': 0x25c, 'dst_row_stride': 0x260,
    'dst_plane_stride': 0x264, 'dst_depth_stride': 0x268,
    'dst_group_stride': 0x26c, 'dst_fmt': 0x270,
}


def word(data, offset):
    if offset + 4 > len(data):
        raise ValueError(f'task descriptor is short at {offset:#x}')
    return _WORD.unpack_from(data, offset)[0]


def stream_header(value):
    """A stream header: ANE register base in [25:0], payload words minus one in [31:26]."""
    return dict(base=value & 0x03ffffff, words=(value >> 26) + 1)


def w0(value):
    return dict(tid=value & 0xf, nid=(value >> 16) & 0x1ff, eon=(value >> 25) & 1)


def w8(value):
    # Five-bit bases with a one-bit enable after each.  REGISTER_PROGRMMING.md
    # gives wbase six bits, but its own example comment packs wbase=4 and
    # wbe=1 at bits 12 and 17; the five-bit field is the consistent reading.
    return dict(rbase0=value & 0x1f, rbe0=(value >> 5) & 1,
                rbase1=(value >> 6) & 0x1f, rbe1=(value >> 11) & 1,
                wbase=(value >> 12) & 0x1f, wbe=(value >> 17) & 1,
                el0_en=(value >> 24) & 1)


def dimensions(value):
    return dict(h=(value >> 16) & 0xffff, w=value & 0xffff)


def ch_cfg(value):
    return dict(in_fmt=value & 3, pad0=(value >> 2) & 3, out_fmt=(value >> 4) & 3)


def conv_cfg(value):
    return dict(kw=value & 0x1f, kh=(value >> 5) & 0x1f, sx=(value >> 13) & 0xf,
                px=(value >> 17) & 0xf, ox=(value >> 28) & 3, oy=(value >> 30) & 3)


def fmt(value):
    return dict(fmt_mode=value & 0xf, truncate=(value >> 4) & 0xf,
                mem_fmt=(value >> 12) & 0xf, interleave=(value >> 24) & 0xf)


def decode(data):
    if len(data) < TD_SIZE:
        raise ValueError(f'short task descriptor: {len(data)} bytes, need {TD_SIZE}')
    problems = []
    streams = {}
    for name, (offset, expected_base) in STREAMS.items():
        header = stream_header(word(data, offset))
        end = offset + 4 + 4*header['words']
        if header['base'] != expected_base:
            problems.append(f'{name}: base {header["base"]:#x}, expected {expected_base:#x}')
        if end > len(data):
            problems.append(f'{name}: payload ends at {end:#x}, past {len(data):#x}')
        streams[name] = {**header, 'offset': offset, 'end': end}
    reg = {name: word(data, offset) for name, offset in REGISTERS.items()}
    return dict(
        task=dict(
            w0=w0(word(data, 0x00)), w1=word(data, 0x04), w2=word(data, 0x08),
            w3=word(data, 0x0c), w4=word(data, 0x10), w5=word(data, 0x14),
            w6=word(data, 0x18), w7=word(data, 0x1c), w8=w8(word(data, 0x20)),
            w9=word(data, 0x24),
        ),
        streams=streams,
        common=dict(in_dim=dimensions(reg['in_dim']), ch_cfg=ch_cfg(reg['ch_cfg']),
                    cin=reg['cin'], cout=reg['cout'],
                    out_dim=dimensions(reg['out_dim']), conv_cfg=conv_cfg(reg['conv_cfg']),
                    group_conv_cfg=reg['group_conv_cfg'], cfg=reg['cfg'],
                    task_info=reg['task_info']),
        source=dict(src_dma_config=reg['src_dma_config'], base=reg['src_base'],
                    row_stride=reg['src_row_stride'], plane_stride=reg['src_plane_stride'],
                    depth_stride=reg['src_depth_stride'],
                    group_stride=reg['src_group_stride'], fmt=fmt(reg['src_fmt'])),
        l2=dict(l2_cfg=reg['l2_cfg'], source_cfg=reg['source_cfg'],
                source_base=reg['source_base'],
                source_channel_stride=reg['source_channel_stride'],
                source_row_stride=reg['source_row_stride'],
                result_cfg=reg['result_cfg'], result_base=reg['result_base'],
                conv_result_channel_stride=reg['conv_result_channel_stride'],
                conv_result_row_stride=reg['conv_result_row_stride']),
        pe=dict(pe_cfg=reg['pe_cfg'], bias_scale=reg['bias_scale'],
                pre_scale=reg['pre_scale'], final_scale=reg['final_scale']),
        ne=dict(kernel_cfg=reg['kernel_cfg'], mac_cfg=reg['mac_cfg'],
                matrix_vector_bias=reg['matrix_vector_bias'],
                acc_bias=reg['acc_bias'], post_scale=reg['post_scale']),
        destination=dict(dst_dma_config=reg['dst_dma_config'], base=reg['dst_base'],
                         row_stride=reg['dst_row_stride'],
                         plane_stride=reg['dst_plane_stride'],
                         depth_stride=reg['dst_depth_stride'],
                         group_stride=reg['dst_group_stride'],
                         fmt=fmt(reg['dst_fmt'])),
        problems=problems,
    )
