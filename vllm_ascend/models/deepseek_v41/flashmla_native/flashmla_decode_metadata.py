"""Build FlashMLA paged decode inputs inside the vLLM Ascend adapter."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _map_rows(
    indices,
    lengths,
    pages,
    out,
    row,
    owner,
    live,
    Width: tl.constexpr,
    Padded: tl.constexpr,
    Block: tl.constexpr,
    PageSize: tl.constexpr,
    PageCount: tl.constexpr,
    IdxRowStride: tl.constexpr,
    IdxColStride: tl.constexpr,
    LenStride: tl.constexpr,
    PageRowStride: tl.constexpr,
    PageColStride: tl.constexpr,
    HasLengths: tl.constexpr,
    candidates=None,
    CandidateWidth: tl.constexpr = 0,
    CandidateRow: tl.constexpr = 0,
    CandidateBlock: tl.constexpr = 0,
    CandidateTile: tl.constexpr = 0,
    PageTile: tl.constexpr = 0,
):
    col = tl.arange(0, Block)
    valid = (col < Width) & live
    if HasLengths:
        valid = valid & (col < tl.load(lengths + row * LenStride, live, 0))
    index_ptr = indices + row * IdxRowStride + col * IdxColStride
    if CandidateBlock:
        # Preserve the logical TopK for reuse/PP even for slots masked by this long KV plane.
        compact = tl.load(index_ptr, col < Width, -1).to(tl.int32)
        in_range = (compact >= 0) & (compact < CandidateWidth * CandidateBlock)
        slot = tl.where(in_range, compact // CandidateBlock, 0)
        slots = tl.arange(0, CandidateTile)
        candidate_row = tl.load(candidates + row * CandidateRow + slots, slots < CandidateWidth, -1)
        # Keep integer IDs bit-exact through Ascend's FP32 vector gather.
        candidate = tl.gather(candidate_row.to(tl.float32, bitcast=True), slot, 0).to(tl.int32, bitcast=True)
        logical = tl.where(in_range & (candidate >= 0), candidate * CandidateBlock + compact % CandidateBlock, -1)
        tl.store(index_ptr, logical, col < Width)
    else:
        logical = tl.load(index_ptr, valid, -1).to(tl.int32)
    block_id = tl.maximum(logical, 0) // PageSize
    valid = valid & (logical >= 0) & (block_id < PageCount)
    if PageTile:
        cols = tl.arange(0, PageTile)
        table = tl.load(pages + owner * PageRowStride + cols * PageColStride, cols < PageCount, 0).to(tl.int32)
        safe_block = tl.where(valid, block_id, 0)
        page = tl.gather(table.to(tl.float32, bitcast=True), safe_block, 0).to(tl.int32, bitcast=True)
    else:
        page = tl.load(pages + owner * PageRowStride + block_id * PageColStride, valid, 0).to(tl.int32)
    physical = tl.where(valid & (page > 0), page * PageSize + logical % PageSize, -1)
    tl.store(out + row * Padded + col, physical, col < Padded)


@triton.jit
def _prepare(
    ends,
    slots,
    positions,
    swa_indices,
    swa_lengths,
    swa_pages,
    swa_out,
    safe_positions,
    invalid_out,
    long_lengths,
    LongTopK: tl.constexpr,
    Tokens: tl.constexpr,
    Requests: tl.constexpr,
    ReqBlock: tl.constexpr,
    EndStride: tl.constexpr,
    SlotStride: tl.constexpr,
    PosStride: tl.constexpr,
    HasSlots: tl.constexpr,
    SwaWidth: tl.constexpr,
    SwaPadded: tl.constexpr,
    SwaBlock: tl.constexpr,
    SwaPageSize: tl.constexpr,
    SwaPageCount: tl.constexpr,
    SwaIdxRow: tl.constexpr,
    SwaIdxCol: tl.constexpr,
    SwaLen: tl.constexpr,
    SwaPageRow: tl.constexpr,
    SwaPageCol: tl.constexpr,
    SwaHasLengths: tl.constexpr,
):
    req = tl.arange(0, ReqBlock)
    limits = tl.load(ends + req * EndStride, req < Requests, 0).to(tl.int32)
    last = tl.load(ends + (Requests - 1) * EndStride).to(tl.int32)
    for row in range(tl.program_id(0), Tokens, tl.num_programs(0)):
        owner = tl.minimum(tl.sum(((req < Requests) & (row >= limits)).to(tl.int32), 0), Requests - 1)
        live = row < last
        if HasSlots:
            live = live & (tl.load(slots + row * SlotStride) >= 0)
        pos = tl.load(positions + row * PosStride).to(tl.int32)
        tl.store(safe_positions + row, tl.where(live, pos, 0))
        tl.store(invalid_out + row, live == 0)
        tl.store(long_lengths + row, tl.where(live, LongTopK, 0))
        _map_rows(
            swa_indices,
            swa_lengths,
            swa_pages,
            swa_out,
            row,
            owner,
            live,
            SwaWidth,
            SwaPadded,
            SwaBlock,
            SwaPageSize,
            SwaPageCount,
            SwaIdxRow,
            SwaIdxCol,
            SwaLen,
            SwaPageRow,
            SwaPageCol,
            SwaHasLengths,
        )


def _spec(indices, lengths, pages, page_size, tokens):
    indices = indices[:tokens].reshape(tokens, -1)
    lengths = lengths[:tokens].reshape(-1) if lengths is not None else None
    width = indices.shape[1]
    padded = triton.cdiv(width, 64) * 64
    spec = (
        width,
        padded,
        triton.next_power_of_2(max(1, padded)),
        page_size,
        pages.shape[1],
        *indices.stride(),
        lengths.stride(0) if lengths is not None else 0,
        *pages.stride(),
        lengths is not None,
    )
    output = indices.new_empty((tokens, padded), dtype=torch.int32)
    return indices, indices if lengths is None else lengths, pages, output, spec


def prepare_swa_rows(positions, query_start_loc, slots, swa, long_topk):
    tokens = positions.numel()
    ends = query_start_loc[1:]
    indices, lengths, pages, physical, spec = _spec(*swa, tokens)
    safe_positions = positions.new_empty(tokens, dtype=torch.int32)
    invalid = positions.new_empty(tokens, dtype=torch.bool)
    long_lengths = positions.new_empty(tokens, dtype=torch.int32)
    _prepare[(min(tokens, 32),)](
        ends,
        ends if slots is None else slots,
        positions,
        indices,
        lengths,
        pages,
        physical,
        safe_positions,
        invalid,
        long_lengths,
        long_topk,
        tokens,
        ends.numel(),
        triton.next_power_of_2(ends.numel()),
        ends.stride(0),
        slots.stride(0) if slots is not None else 0,
        positions.stride(0),
        slots is not None,
        *spec,
    )
    return physical, safe_positions, invalid, long_lengths
