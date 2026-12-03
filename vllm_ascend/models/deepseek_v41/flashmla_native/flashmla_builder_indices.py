"""Physical page rows for the vLLM Ascend FlashMLA adapter."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.deepseek_v41.flashmla_native.flashmla_decode_metadata import _map_rows, _spec


@triton.jit
def _flashmla_build_swa_rows(
    ends,
    slots,
    positions,
    indices,
    lengths,
    pages,
    physical,
    safe_positions,
    invalid_out,
    long_lengths,
    write_slots,
    StoreWriteSlots: tl.constexpr,
    LongTopK: tl.constexpr,
    tokens,
    requests,
    source_rows,
    slot_rows,
    ReqBlock: tl.constexpr,
    EndStride: tl.constexpr,
    SlotStride: tl.constexpr,
    PosStride: tl.constexpr,
    Width: tl.constexpr,
    Padded: tl.constexpr,
    Block: tl.constexpr,
    PageSize: tl.constexpr,
    PageCount: tl.constexpr,
    IdxRow: tl.constexpr,
    IdxCol: tl.constexpr,
    LenStride: tl.constexpr,
    PageRow: tl.constexpr,
    PageCol: tl.constexpr,
    HasLengths: tl.constexpr,
):
    req = tl.arange(0, ReqBlock)
    limits = tl.load(ends + req * EndStride, req < requests, 0).to(tl.int32)
    last = tl.load(ends + (requests - 1) * EndStride).to(tl.int32)
    for row in range(tl.program_id(0), tokens, tl.num_programs(0)):
        owner = tl.minimum(tl.sum(((req < requests) & (row >= limits)).to(tl.int32), 0), requests - 1)
        slot = tl.load(slots + row * SlotStride, row < slot_rows, -1)
        if StoreWriteSlots:
            tl.store(write_slots + row, slot.to(tl.int32))
        live = (row < source_rows) & (row < last) & (slot >= 0)
        pos = tl.load(positions + row * PosStride, live, 0).to(tl.int32)
        tl.store(safe_positions + row, tl.where(live, pos, 0))
        tl.store(invalid_out + row, live == 0)
        tl.store(long_lengths + row, tl.where(live, LongTopK, 0))
        _map_rows(
            indices,
            lengths,
            pages,
            physical,
            row,
            owner,
            live,
            Width,
            Padded,
            Block,
            PageSize,
            PageCount,
            IdxRow,
            IdxCol,
            LenStride,
            PageRow,
            PageCol,
            HasLengths,
        )


@triton.jit
def _flashmla_map_shared_long_rows(
    ends,
    seq_lens,
    owners,
    candidates,
    indices,
    lengths,
    pages,
    physical,
    tokens,
    requests,
    ReqBlock: tl.constexpr,
    EndStride: tl.constexpr,
    SeqStride: tl.constexpr,
    Width: tl.constexpr,
    Padded: tl.constexpr,
    Block: tl.constexpr,
    PageSize: tl.constexpr,
    PageCount: tl.constexpr,
    IdxRow: tl.constexpr,
    IdxCol: tl.constexpr,
    LenStride: tl.constexpr,
    PageRow: tl.constexpr,
    PageCol: tl.constexpr,
    HasLengths: tl.constexpr,
    HasOwners: tl.constexpr,
    CandidateWidth: tl.constexpr,
    CandidateRow: tl.constexpr,
    CandidateBlock: tl.constexpr,
    CandidateTile: tl.constexpr,
    PageTile: tl.constexpr,
):
    if not HasOwners:
        req = tl.arange(0, ReqBlock)
        limits = tl.load(ends + req * EndStride, req < requests, 0).to(tl.int32)
    last = tl.load(ends + (requests - 1) * EndStride).to(tl.int32)
    for row in range(tl.program_id(0), tokens, tl.num_programs(0)):
        if HasOwners:
            row_owner = tl.load(owners + row).to(tl.int32)
            # MQA assigns padding a distinct owner >= requests.
            live = (row < last) & (row_owner >= 0) & (row_owner < requests)
            owner = tl.where(live, row_owner, 0)
        else:
            owner = tl.minimum(tl.sum(((req < requests) & (row >= limits)).to(tl.int32), 0), requests - 1)
            live = row < last
        live = live & (tl.load(seq_lens + owner * SeqStride) > 0)
        _map_rows(
            indices,
            lengths,
            pages,
            physical,
            row,
            owner,
            live,
            Width,
            Padded,
            Block,
            PageSize,
            PageCount,
            IdxRow,
            IdxCol,
            LenStride,
            PageRow,
            PageCol,
            HasLengths,
            candidates,
            CandidateWidth,
            CandidateRow,
            CandidateBlock,
            CandidateTile,
            PageTile,
        )


def _geometry(indices, lengths, pages, page_size, tokens):
    indices = indices[:tokens].flatten(1)
    lengths = lengths[:tokens].reshape(-1) if lengths is not None else None
    width = indices.shape[-1]
    padded = triton.cdiv(width, 64) * 64
    spec = (
        width,
        padded,
        triton.next_power_of_2(padded),
        page_size,
        pages.shape[1],
        *indices.stride(),
        lengths.stride(0) if lengths is not None else 0,
        *pages.stride(),
        lengths is not None,
    )
    return indices, indices if lengths is None else lengths, spec


def reserve_swa_rows(buffers,max_tokens,padded,tokens,device):
    if padded not in buffers:
        buffers[padded] = (
            torch.empty((max_tokens, padded), device=device, dtype=torch.int32),
            torch.empty(max_tokens, device=device, dtype=torch.int32),
            torch.empty(max_tokens, device=device, dtype=torch.bool),
            torch.empty(max_tokens, device=device, dtype=torch.int32),
        )
    return tuple(value[:tokens] for value in buffers[padded])


def build_swa_rows(req, buffers, max_tokens, long_topk, *, write_slots=None):
    tokens = req.num_input_tokens
    positions = req.positions[:tokens]
    slots = req.flat_slot_mapping[:tokens]
    ends = req.query_start_loc[1:]
    pages = req.block_table
    indices, lengths, spec = _geometry(
        req.ori_sparse_indices,
        req.ori_topk_length,
        pages,
        req.storage_block_size,
        tokens,
    )
    padded = spec[1]
    physical, safe_positions, invalid, long_lengths = reserve_swa_rows(buffers,max_tokens,padded,tokens,positions.device)
    source_rows = min(slots.numel(), positions.numel(), indices.shape[0], lengths.shape[0])
    _flashmla_build_swa_rows[(min(tokens, 32),)](
        ends,
        slots,
        positions,
        indices,
        lengths,
        pages,
        physical,
        safe_positions,
        invalid,
        long_lengths,
        slots if write_slots is None else write_slots,
        write_slots is not None,
        long_topk,
        tokens,
        ends.numel(),
        source_rows,
        slots.numel(),
        triton.next_power_of_2(ends.numel()),
        ends.stride(0),
        slots.stride(0),
        positions.stride(0),
        *spec,
    )
    return physical, safe_positions, invalid, long_lengths


def map_long_rows(indices, lengths, metadata, page_size, tokens, *, candidates=None, block_size=0, owners=None):
    """Map the indexer's TopK using the long KV group's batch coordinates."""
    pages = metadata.block_table
    ends = metadata.query_start_loc[1 : pages.shape[0] + 1]
    seq_lens = metadata.seq_lens
    indices, lengths, pages, physical, spec = _spec(indices, lengths, pages, page_size, tokens)
    programs, candidate_tile, page_tile = min(tokens, 32), 0, 0
    if candidates is not None:
        from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

        init_device_properties_triton()
        programs = min(tokens, get_vectorcore_num())
        candidate_tile = triton.next_power_of_2(candidates.shape[1])
        # Long-context backends may provision much wider tables than a decode row actually reads.
        if pages.shape[1] <= 4 * indices.shape[1]:
            page_tile = triton.next_power_of_2(pages.shape[1])
    _flashmla_map_shared_long_rows[(programs,)](
        ends,
        seq_lens,
        owners,
        candidates,
        indices,
        lengths,
        pages,
        physical,
        tokens,
        ends.numel(),
        triton.next_power_of_2(ends.numel()),
        ends.stride(0),
        seq_lens.stride(0),
        *spec,
        owners is not None,
        candidates.shape[1] if candidates is not None else 0,
        candidates.stride(0) if candidates is not None else 0,
        block_size,
        candidate_tile,
        page_tile,
    )
    return physical


def shared_long_rows(
    indices, lengths, metadata, page_size, tokens, scope, *, candidates=None, block_size=0, owners=None
):
    if scope is None:
        return map_long_rows(
            indices, lengths, metadata, page_size, tokens, candidates=candidates, block_size=block_size, owners=owners
        )

    cache, index_source, kv_source = scope
    # Each index source rewrites the logical TopK. Its readers may have different SWA groups.
    inputs = (indices, lengths, metadata.block_table, metadata.query_start_loc, metadata.seq_lens)
    key = (
        index_source,
        kv_source,
        page_size,
        tokens,
        tuple(None if t is None else (t.data_ptr(), t.shape, t.stride()) for t in inputs),
    )
    if candidates is not None or key not in cache:
        cache[key] = map_long_rows(
            indices, lengths, metadata, page_size, tokens, candidates=candidates, block_size=block_size, owners=owners
        )
    return cache[key]
