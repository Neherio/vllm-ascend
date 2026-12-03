"""Eager native KV adapter for the r148 V4.1 attention implementation."""

import ctypes
import logging
import math
import threading

import torch
import torch.nn.functional as F
from flash_mla import (
    flash_mla_sparse_fwd,
    flash_mla_with_kvcache,
    fused_norm_rope_attn_rope_cast,
    get_mla_metadata,
)

from vllm_ascend.models.deepseek_v41.flashmla_native.native_kv import gather, idle_dp_step

_logger = logging.getLogger(__name__)
_launch_thread = threading.local()
_ACL_RT_THREAD_LEVEL = 0
_ACL_ERROR_RT_INVALID_DEVICEID = 107001
_fused_rope_tables = {}
_fused_launches = set()
_flashmla_builder_launches = set()


def fused_rope_table(cos, sin):
    """Share one packed FP32 table for each of the model's RoPE configurations."""
    key = (id(cos), id(sin))
    if key not in _fused_rope_tables:
        _fused_rope_tables[key] = torch.cat((cos[:, 0, 0, ::2], sin[:, 0, 0, ::2]), dim=-1)
    return _fused_rope_tables[key]


def _validate_first_launch(device):
    if getattr(_launch_thread, "ready", False):
        return
    runtime = ctypes.CDLL("libascendcl.so")
    runtime.aclrtPeekAtLastError.argtypes = [ctypes.c_int]
    runtime.aclrtPeekAtLastError.restype = ctypes.c_int
    runtime.aclrtGetLastError.argtypes = [ctypes.c_int]
    runtime.aclrtGetLastError.restype = ctypes.c_int
    runtime.aclGetRecentErrMsg.argtypes = []
    runtime.aclGetRecentErrMsg.restype = ctypes.c_char_p
    pending = runtime.aclrtPeekAtLastError(_ACL_RT_THREAD_LEVEL)
    if pending:
        message = (runtime.aclGetRecentErrMsg() or b"").decode(errors="replace")
        if (
            pending != _ACL_ERROR_RT_INVALID_DEVICEID
            or "Failed to convert the driver device ID 0 to user device ID" not in message
        ):
            raise RuntimeError(f"ACL error pending before the first FlashMLA launch ({pending}): {message}")
        # Single-device ranks can inherit the startup probe of physical card 0.
        # Check the active device and leave FlashMLA's post-launch check in place.
        torch.npu.synchronize(device)
        cleared = runtime.aclrtGetLastError(_ACL_RT_THREAD_LEVEL)
        if cleared not in (0, pending) or runtime.aclrtPeekAtLastError(_ACL_RT_THREAD_LEVEL):
            raise RuntimeError(f"Unexpected ACL status while clearing the startup probe ({cleared})")
        _logger.warning("Cleared ACL startup device topology error %s before first FlashMLA launch", pending)
    _launch_thread.ready = True


def _masked(indices, length):
    indices = indices.reshape(indices.shape[0], -1).to(torch.int32)
    if length is not None:
        columns = torch.arange(indices.shape[-1], device=indices.device, dtype=torch.int32)
        indices = indices.masked_fill(columns >= length.reshape(-1, 1), -1)
    return indices


def _pad(indices):
    return F.pad(indices, (0, -indices.shape[-1] % 64), value=-1).contiguous()


def _segments(pages, size, first, end, output_base):
    first_block, last_block = first // size, (end + size - 1) // size
    indexes = torch.arange(first_block, last_block, device=pages.device, dtype=torch.int32)
    start = (first - indexes * size).clamp_min(0)
    stop = (end - indexes * size).clamp_max(size)
    return torch.stack(
        (pages[first_block:last_block].to(torch.int32), start, stop, indexes * size + start - first + output_base), 1
    )


def _prefill_segments(cache, pages, size, first, end):
    if cache is None:
        return _segments(pages, size, first, end, 0)
    # Only reuse a descriptor built from the same physical page table row.
    # KV payload and reindexed TopK remain specific to each attention layer.
    key = (pages.data_ptr(), pages.shape, pages.stride(), size, first, end)
    if key not in cache:
        cache[key] = (pages, _segments(pages, size, first, end, 0))
    return cache[key][1]


def _prefill_gather_buffer(workspace, q, long_cache, long_tables, geometry, total, refresh):
    if workspace is None:
        return q.new_empty((total, q.shape[-1])), False
    previous = workspace.pop("gathered", None)
    if long_cache is None:
        return q.new_empty((total, q.shape[-1])), False
    key = (
        torch.npu.current_stream().npu_stream,
        q.dtype,
        q.shape[-1],
        geometry,
        tuple((t.data_ptr(), t.shape, t.stride()) for t in (long_cache, long_tables)),
    )
    if not refresh and previous is not None and previous[0] == key:
        workspace["gathered"] = previous
        return previous[3], True
    del previous
    buffer = q.new_empty((total, q.shape[-1]))
    workspace["gathered"] = (key, long_cache, long_tables, buffer)
    return buffer, False


def _rebase(indices, first, end, output_base):
    valid = (indices >= first) & (indices < end)
    return torch.where(valid, indices - first + output_base, -1)


def _cpu_ints(cpu_copy, device_copy, size):
    return (device_copy if cpu_copy is None else cpu_copy)[:size].tolist()


def _fused_output(kernel, q, rope, sink, scale, ratio, mode, **cache):
    positions, rope_table, groups, direct_woa = rope
    values, packed_scales, *_ = kernel(
        enable_q_norm=False,
        rms_norm_eps=0.0,
        token_positions=positions,
        is_rope_neox_style=False,
        rope_dim=rope_table.shape[-1],
        cos_sin_cache=rope_table,
        n_wv_group=groups,
        num_per_channels=32,
        use_tma_aligned_col_major_sf=True,
        round_sf=True,
        use_packed_ue8m0=True,
        q=q.contiguous(),
        sm_scale=scale,
        attn_sink=sink,
        **cache,
    )
    # The existing CANN WoA consumes adjacent pairs of E8M0 bytes.
    act_scale = packed_scales
    if not direct_woa:
        act_scale = packed_scales.contiguous().view(torch.uint8).unflatten(-1, (-1, 2))
    call = (mode, ratio, direct_woa)
    if call not in _fused_launches:
        _logger.info(
            "FlashMLA fused %s first launch: ratio=%s tokens=%s woa_backend=%s",
            mode,
            ratio,
            q.shape[0],
            "DeepGEMM packed" if direct_woa else "CANN",
        )
        _fused_launches.add(call)
    return values, act_scale


def _decode_long_rows(indices, lengths, metadata, page_size, tokens, scope):
    from vllm_ascend.models.deepseek_v41.flashmla_native.flashmla_builder_indices import map_long_rows

    if scope is None:
        return map_long_rows(indices, lengths, metadata, page_size, tokens)

    cache, index_source, kv_source = scope
    # A source rewrites the shared logical TopK buffer upon entry. Its readers
    # share the result even when their sliding windows use different cache groups.
    inputs = (indices, lengths, metadata.block_table, metadata.query_start_loc, metadata.seq_lens)
    key = (
        index_source,
        kv_source,
        page_size,
        tokens,
        tuple(None if t is None else (t.data_ptr(), t.shape, t.stride()) for t in inputs),
    )
    physical = cache.get(key)
    if physical is None:
        physical = map_long_rows(indices, lengths, metadata, page_size, tokens)
        cache[key] = physical
    return physical


def forward(
    q,
    swa_cache,
    long_cache,
    metadata,
    long_idx,
    long_length,
    sink,
    scale,
    window,
    *,
    full_decode=False,
    fusion_rope=None,
    prefill_segments=None,
    refresh_long=True,
    long_index_scope=None,
    force_sparse_decode=False,
):
    # Idle ranks participate in the EP wave using a placeholder batch without
    # live KV. Keep the model wave intact without issuing an attention launch.
    if idle_dp_step():
        return torch.zeros_like(q)
    swa = metadata.swa
    requests = swa.num_actual_reqs or swa.num_reqs
    tokens = q.shape[0]
    decode = force_sparse_decode or full_decode or (swa.num_prefills == 0 and swa.num_decodes >= requests)
    has_long = long_cache is not None and long_idx is not None
    long_meta = metadata.attention if has_long else None
    if decode:
        rows = swa.flashmla_decode_rows
        long_topk = math.prod(long_idx.shape[1:]) if has_long else 0
        have_rows = (
            rows is not None and rows[0].shape[0] >= tokens and (not has_long or swa.flashmla_long_topk == long_topk)
        )
        if force_sparse_decode and (swa.causal or long_cache is not None or swa.ori_mask_mode != 0 or not have_rows):
            # The draft's window includes the entire proposal block.
            raise RuntimeError("Native DSpark SWA requires noncausal, ratio-0 physical decode metadata")
        ratio = long_meta.compress_ratio if has_long else 0
        if have_rows:
            swa_physical, positions, invalid, long_lengths = (row[:tokens] for row in rows)
            launch = (full_decode, ratio)
            if launch not in _flashmla_builder_launches:
                _flashmla_builder_launches.add(launch)
                _logger.info("FlashMLA builder rows used: full_decode=%s ratio=%d tokens=%d", *launch, tokens)
        else:
            from vllm_ascend.models.deepseek_v41.flashmla_native.flashmla_decode_metadata import prepare_swa_rows

            positions = fusion_rope[0] if fusion_rope is not None else swa.positions[:tokens]
            swa_physical, positions, invalid, long_lengths = prepare_swa_rows(
                positions,
                swa.query_start_loc,
                swa.flat_slot_mapping,
                (swa.ori_sparse_indices, swa.ori_topk_length, swa.block_table, swa_cache.shape[1]),
                long_topk,
            )
        long_physical = (
            _decode_long_rows(long_idx, long_length, long_meta, long_cache.shape[1], tokens, long_index_scope)
            if has_long
            else None
        )
        _validate_first_launch(q.device)
        if fusion_rope is not None:
            _, rope_table, groups, direct_woa = fusion_rope
            values, act_scale = _fused_output(
                fused_norm_rope_attn_rope_cast.decode,
                q,
                (positions, rope_table, groups, direct_woa),
                sink,
                scale,
                ratio,
                "Decode" if full_decode else "Decode eager",
                k_cache=swa_cache,
                indices_in_kvcache=swa_physical,
                extra_k_cache=long_cache if has_long else None,
                extra_indices_in_kvcache=long_physical,
                # Keep shared long indices and apply row validity for this SWA group.
                extra_topk_length=long_lengths if has_long else None,
            )
            return values, act_scale, invalid

        tile, _ = get_mla_metadata()
        output = flash_mla_with_kvcache(
            q.unsqueeze(1),
            swa_cache,
            None,
            None,
            q.shape[-1],
            tile,
            softmax_scale=scale,
            is_fp8_kvcache=True,
            indices=swa_physical.unsqueeze(1),
            attn_sink=sink,
            extra_k_cache=long_cache if has_long else None,
            extra_indices_in_kvcache=long_physical.unsqueeze(1) if has_long else None,
        )[0].squeeze(1)
        return output.masked_fill(invalid[:, None, None], 0)

    swa_len = swa.ori_topk_length
    swa_idx = _masked(swa.ori_sparse_indices[:tokens], swa_len[:tokens] if swa_len is not None else None)
    if has_long:
        long_idx = _masked(long_idx[:tokens], long_length[:tokens] if long_length is not None else None)
        long_tables = long_meta.block_table

    q_locs = _cpu_ints(swa.query_start_loc_cpu, swa.query_start_loc, requests + 1)
    lens = _cpu_ints(swa.seq_lens_cpu, swa.seq_lens, requests)
    lengths, first_rows, long_ends = [], [], []
    for i, end in enumerate(lens):
        first = max(0, end - (q_locs[i + 1] - q_locs[i]) - window + 1)
        long_end = end // long_meta.compress_ratio if has_long else 0
        lengths.append(end - first + long_end)
        first_rows.append(first)
        long_ends.append(long_end)
    geometry = tuple(tuple(values) for values in (q_locs, lens, first_rows, long_ends, lengths))
    gathered, reuse_long = _prefill_gather_buffer(
        prefill_segments,
        q,
        long_cache if has_long else None,
        long_tables if has_long else None,
        geometry,
        sum(lengths),
        refresh_long,
    )
    base = 0
    parts = []
    for i, (end, first, long_end, count) in enumerate(zip(lens, first_rows, long_ends, lengths, strict=True)):
        start_q, end_q = q_locs[i : i + 2]
        if start_q == end_q:
            base += count
            continue
        swa_count = end - first
        cache_rows = swa_cache.shape[1]
        gather(
            swa_cache,
            _prefill_segments(prefill_segments, swa.block_table[i], cache_rows, first, end),
            gathered[base : base + swa_count],
        )
        sw_rebased = _rebase(swa_idx[start_q:end_q], first, end, base)
        if has_long:
            if long_end and not reuse_long:
                gather(
                    long_cache,
                    _prefill_segments(prefill_segments, long_tables[i], long_cache.shape[1], 0, long_end),
                    gathered[base + swa_count : base + count],
                )
            cmp_rebased = _rebase(long_idx[start_q:end_q], 0, long_end, base + swa_count)
            sw_rebased = torch.cat((sw_rebased, cmp_rebased), -1)
        parts.append(sw_rebased)
        base += count
    indices = _pad(torch.cat(parts, 0)).unsqueeze(1)
    _validate_first_launch(q.device)
    if fusion_rope is not None:
        ratio = long_meta.compress_ratio if has_long else 0
        positions, table, groups, _ = fusion_rope
        positions = positions.to(dtype=torch.int32).contiguous()
        values, act_scale = _fused_output(
            fused_norm_rope_attn_rope_cast.prefill,
            q,
            (positions, table, groups, False),
            sink,
            scale,
            ratio,
            "Prefill",
            kv=gathered.unsqueeze(1),
            indices=indices,
        )
        return values, act_scale, None
    return flash_mla_sparse_fwd(q.contiguous(), gathered.unsqueeze(1), indices, scale, attn_sink=sink)[0]
