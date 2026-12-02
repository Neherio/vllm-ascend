# Derived from CANNBotDSL attention samples, CANN Open Software License Agreement Version 2.0.
"""Offline compiler for the interleaved rotary tail of BF16 Q [M, 64, 512]."""

from cannbotdsl import (
    Buffer,
    MemLoc,
    RegLayout,
    TensorSpec,
    compile,
    dtypes,
    get_block_idx,
    host,
    jit,
    kernel,
    make_layout,
    mem_copy,
    range_constexpr,
    tile_slice,
    vf,
)
from cannbotdsl import reg as rr
from cannbotdsl.ring_buffer import RingBuffer


class QueryTailRope:
    def __init__(self, rows):
        self.rows = rows

    @jit
    def rotate(self, packed, cos, sin):
        with vf(mode="simd"):
            mask = rr.full_mask()
            index = rr.varange(0, dtypes.uint32)
            even_lane = rr.vbitwise_and(rr.vshl(index, 1, mask=mask), rr.vdups(63, dtypes.uint32, mask=mask), mask=mask)
            odd_lane = rr.vadds(even_lane, 1, mask=mask)
            c = rr.vreinterpret(rr.vload(cos, 0), dtypes.uint32)
            s = rr.vreinterpret(rr.vload(sin, 0), dtypes.uint32)
            ce = rr.vreinterpret(rr.vgather_reg(c, even_lane), dtypes.float32)
            co = rr.vreinterpret(rr.vgather_reg(c, odd_lane), dtypes.float32)
            se = rr.vreinterpret(rr.vgather_reg(s, even_lane), dtypes.float32)
            so = rr.vreinterpret(rr.vgather_reg(s, odd_lane), dtypes.float32)
            high = rr.vdups(0xFFFF0000, dtypes.uint32, mask=mask)
            for group in range(8):
                for step in range_constexpr(4):
                    offset = (group * 4 + step) * 64
                    pair = rr.vload(packed, offset)
                    even = rr.vreinterpret(rr.vshl(pair, 16, mask=mask), dtypes.float32)
                    odd = rr.vreinterpret(rr.vbitwise_and(pair, high, mask=mask), dtypes.float32)
                    re = rr.vsub(rr.vmul(even, ce, mask=mask), rr.vmul(odd, se, mask=mask), mask=mask)
                    im = rr.vadd(rr.vmul(odd, co, mask=mask), rr.vmul(even, so, mask=mask), mask=mask)
                    lo = rr.vcast(
                        re, dtypes.bfloat16, mask=mask, rounding=rr.RoundingMode.RN, reg_layout=RegLayout.ZERO
                    )
                    hi = rr.vcast(im, dtypes.bfloat16, mask=mask, rounding=rr.RoundingMode.RN, reg_layout=RegLayout.ONE)
                    result = rr.vbitwise_or(
                        rr.vreinterpret_lanes(lo, dtypes.uint32), rr.vreinterpret_lanes(hi, dtypes.uint32), mask=mask
                    )
                    rr.vstore(packed, offset, result, mask)
            rr.vmem_bar("vst_vld")

    @kernel
    def project_tail_buffered(self, q, cos, sin):
        q_ub = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((64, 64)), depth=2)
        cos_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 64)))
        sin_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 64)))
        for step in range((self.rows + 63) // 64):
            row = get_block_idx() + step * 64
            if row < self.rows:
                tail = tile_slice(q, (64, 64), (row, 7))
                mem_copy(q_ub.next_write(), tail)
                mem_copy(cos_ub, tile_slice(cos, (1, 64), (row, 0)))
                mem_copy(sin_ub, tile_slice(sin, (1, 64), (row, 0)))
                block = q_ub.next_read()
                self.rotate(block.view(dtype=dtypes.uint32), cos_ub, sin_ub)
                mem_copy(tail, block)

    @host
    def apply(self, q, cos, sin):
        self.project_tail_buffered[64](q, cos, sin)


def compile_prolog_rope(rows):
    """Compile the three contiguous tensor arguments used by the decode adapter."""
    if rows not in (96, 128, 192, 256):
        raise ValueError(f"unsupported Decode Q RoPE bucket {rows}")
    table = TensorSpec((rows, 64), dtypes.float32)
    return compile(QueryTailRope(rows).apply, TensorSpec((rows * 64, 512), dtypes.bfloat16), table, table)
