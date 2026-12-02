# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Build-time CANNBotDSL inverse RoPE and MXFP8 producer for the DeepGEMM Wo projection."""

import cannbotdsl as dsl
from cannbotdsl import Buffer, RegLayout, dtypes, make_layout
from cannbotdsl.lang.control_flow import range as device_range
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_ctrl, set_ctrl
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.reg.cast import RoundingMode
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import MemLoc

TILE_ROWS = 16
HEADS = 64
HEAD_DIM = 512
ROPE_DIM = 64
NOPE_DIM = HEAD_DIM - ROPE_DIM
SCALE_WORDS_PER_HEAD = HEAD_DIM // 64
WIDTH = HEADS * HEAD_DIM


@kernel
class InverseRopeMxQuant:
    def __init__(self):
        self.input = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((TILE_ROWS, HEAD_DIM)), depth=1)
        rope_layout = make_layout((TILE_ROWS, ROPE_DIM))
        self.cos = RingBuffer(MemLoc.UB, dtypes.float32, rope_layout, depth=1)
        self.sin = RingBuffer(MemLoc.UB, dtypes.float32, rope_layout, depth=1)
        self.rope = Buffer(MemLoc.UB, dtypes.float32, rope_layout)
        self.quantized = Buffer(MemLoc.UB, dtypes.uint16, make_layout((TILE_ROWS, HEAD_DIM // 2)))
        self.scales = RingBuffer(MemLoc.UB, dtypes.uint8, make_layout((TILE_ROWS, HEAD_DIM // 32)), depth=1)
        self.reciprocals = Buffer(MemLoc.UB, dtypes.uint16, make_layout((TILE_ROWS * HEAD_DIM // 16,)))
        self.transposed = Buffer(MemLoc.UB, dtypes.int16, make_layout((SCALE_WORDS_PER_HEAD, TILE_ROWS)))

    def __call__(self, x, cos, sin, payload, scales):
        ctrl = get_ctrl()
        # Use finite saturating E4M3 conversion for this kernel only.
        fp8_control = 1 << 48
        set_ctrl(ctrl - (ctrl // fp8_control % 2) * fp8_control)
        tasks = x.shape[0] // TILE_ROWS * HEADS
        for task in device_range(get_block_idx(), tasks, get_block_num()):
            head = task % HEADS
            row = (task // HEADS) * TILE_ROWS
            col = head * HEAD_DIM
            mem_copy(self.input.next_write(), x[row : row + TILE_ROWS, col : col + HEAD_DIM])
            mem_copy(self.cos.next_write(), cos[row : row + TILE_ROWS, 0:ROPE_DIM])
            mem_copy(self.sin.next_write(), sin[row : row + TILE_ROWS, 0:ROPE_DIM])
            values = self.input.next_read()
            self.rotate(values, self.cos.next_read(), self.sin.next_read())
            self.quantize(values, self.scales.next_write())
            mem_copy(payload[row : row + TILE_ROWS, col // 2 : (col + HEAD_DIM) // 2], self.quantized)
            self.transpose_pairs(self.scales.next_read())
            word = head * SCALE_WORDS_PER_HEAD
            mem_copy(scales[word : word + SCALE_WORDS_PER_HEAD, row : row + TILE_ROWS], self.transposed)
        set_ctrl(ctrl)

    @jit
    def rotate(self, values, cos, sin):
        with vf(mode="simd"):
            full = reg.full_mask()
            for row in device_range(0, TILE_ROWS, 1):
                lane = reg.vload_unpack(values, row * HEAD_DIM + NOPE_DIM, unpack_mode=reg.UnpackMode.B16_TO_B32)
                reg.vstore(self.rope, row * ROPE_DIM, reg.vcast(lane, dtypes.float32, mask=full), full)
            reg.vmem_bar(mode="vst_vld")
            for row in device_range(0, TILE_ROWS, 1):
                even, odd = reg.vload_deinterleave(self.rope, row * ROPE_DIM)
                c, _ = reg.vload_deinterleave(cos, row * ROPE_DIM)
                s, _ = reg.vload_deinterleave(sin, row * ROPE_DIM)
                re = reg.vadd(reg.vmul(even, c, mask=full), reg.vmul(odd, s, mask=full), mask=full)
                im = reg.vsub(reg.vmul(odd, c, mask=full), reg.vmul(even, s, mask=full), mask=full)
                result, _ = reg.vinterleave(re, im)
                reg.vstore_pack(
                    values,
                    row * HEAD_DIM + NOPE_DIM,
                    reg.vcast(result, dtypes.bfloat16, mask=full, rounding=RoundingMode.RN),
                    full,
                    pack_mode=reg.PackMode.B32_TO_B16,
                )
            reg.vmem_bar(mode="vst_vld")

    @jit
    def quantize(self, values, scales):
        with vf(mode="simd"):
            m16 = reg.create_mask("all", elem_bits=16)
            m32 = reg.create_mask("all", elem_bits=32)
            self.group_exponents(values, scales, m16)
            reg.vmem_bar(mode="vst_vld")
            for half in device_range(0, TILE_ROWS * HEAD_DIM // 128, 1):
                v = reg.vload(values, half * 128)
                reciprocal = reg.vload_broadcast(self.reciprocals, half * 8, mode="datablock")
                scaled = reg.vmul(v, reg.vreinterpret(reciprocal, dtypes.bfloat16), mask=m16)
                even = reg.vcast(scaled, dtypes.float32, mask=m16, reg_layout=RegLayout.ZERO)
                odd = reg.vcast(scaled, dtypes.float32, mask=m16, reg_layout=RegLayout.ONE)
                a = reg.vcast(even, dtypes.float8_e4m3fn, mask=m32, reg_layout=RegLayout.ZERO, saturate=True)
                b = reg.vcast(odd, dtypes.float8_e4m3fn, mask=m32, reg_layout=RegLayout.ZERO, saturate=True)
                low = reg.vbitwise_and(
                    reg.vreinterpret_lanes(a, dtypes.uint32), reg.vdups(255, dtypes.uint32, mask=m32), mask=m32
                )
                high = reg.vshl(reg.vreinterpret_lanes(b, dtypes.uint32), 8, mask=m32)
                pair = reg.vreinterpret_lanes(reg.vbitwise_or(low, high, mask=m32), dtypes.uint16)
                reg.vstore_pack(self.quantized, half * 64, pair, m32, pack_mode=reg.PackMode.B32_TO_B16)

    @jit
    def group_exponents(self, values, scales, m16):
        """Produce one E8M0 exponent per 32 BF16 values and its BF16 reciprocal."""
        first_bytes = reg.create_mask("vl16", elem_bits=8)
        first_words = reg.create_mask("vl16", elem_bits=16)
        lanes = reg.varange(0, dtypes.uint8)
        keep = reg.veqs(
            reg.vbitwise_and(lanes, reg.vdups(1, dtypes.uint8, mask=first_bytes), mask=first_bytes),
            0,
            mask=first_bytes,
        )
        stream = reg.vsqueeze_and_storeunalign_init(scales)
        for chunk in device_range(0, TILE_ROWS * HEAD_DIM // 256, 1):
            even, odd = reg.vload_deinterleave(values, chunk * 256)
            exponent_mask = reg.vdups(0x7F80, dtypes.uint16, mask=m16)
            e0 = reg.vbitwise_and(reg.vreinterpret(even, dtypes.uint16), exponent_mask, mask=m16)
            e1 = reg.vbitwise_and(reg.vreinterpret(odd, dtypes.uint16), exponent_mask, mask=m16)
            maximum = reg.vreduce_max_datablock(reg.vmax(e0, e1, mask=m16), mask=m16)
            exponent = reg.vmaxs(reg.vshr(maximum, 7, mask=m16), 8, mask=m16)
            biased_scale = reg.vsub(exponent, reg.vdups(8, dtypes.uint16, mask=m16), mask=m16)
            byte = reg.vcast(biased_scale, dtypes.uint8, mask=m16, reg_layout=RegLayout.ZERO)
            reg.vsqueeze_and_storeunalign(scales, 0, byte, stream, mask=keep)
            inverse = reg.vshl(reg.vsub(reg.vdups(262, dtypes.uint16, mask=m16), exponent, mask=m16), 7, mask=m16)
            inverse = reg.vselect(
                reg.vdups(0, dtypes.uint16, mask=m16), inverse, cond_mask=reg.veqs(exponent, 8, mask=m16)
            )
            repeated, _ = reg.vinterleave(inverse, inverse)
            reg.vstore(self.reciprocals, chunk * 16, repeated, first_words)
        reg.vsqueeze_and_storeunalign_finalize(scales, 0, stream)

    @jit
    def transpose_pairs(self, scales):
        # Sixteen tokens by eight adjacent E8M0 pairs fit in one 256-byte register.
        with vf(mode="simd"):
            mask = reg.create_mask("all", elem_bits=16)
            lanes = reg.varange(0, dtypes.uint16)
            rows = reg.vbitwise_and(lanes, reg.vdups(15, dtypes.uint16, mask=mask), mask=mask)
            source = reg.vadd(reg.vshl(rows, 3, mask=mask), reg.vshr(lanes, 4, mask=mask), mask=mask)
            words = reg.vreinterpret_lanes(reg.vload(scales, 0), dtypes.uint16)
            columns = reg.vgather_reg(words, source)
            reg.vstore(self.transposed, 0, reg.vreinterpret(columns, dtypes.int16), mask)


@host
def launch(x, cos, sin, payload, scales):
    producer = InverseRopeMxQuant()
    producer[64](x, cos, sin, payload, scales)


def compile_epilogue(rows: int):
    if rows < TILE_ROWS or rows % TILE_ROWS:
        raise ValueError(f"expected a positive multiple of {TILE_ROWS} rows, got {rows}")
    spec = dsl.TensorSpec
    return dsl.compile(
        launch,
        spec((rows, WIDTH), dtypes.bfloat16),
        spec((rows, ROPE_DIM), dtypes.float32),
        spec((rows, ROPE_DIM), dtypes.float32),
        spec((rows, WIDTH // 2), dtypes.uint16),
        spec((WIDTH // 64, rows), dtypes.int16),
    )
