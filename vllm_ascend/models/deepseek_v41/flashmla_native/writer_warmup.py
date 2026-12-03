# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile the native Decode KV writers before the service captures or replays graphs."""

import torch

from vllm_ascend.attention.dsa_v41 import FLASHMLA_FP4_ROW_BYTES
from vllm_ascend.models.deepseek_v41.flashmla_native.native_kv import warmup_fused_norm_rope_write
from vllm_ascend.models.deepseek_v41.model import DeepseekV41SWAAttention


def prepare_decode_writers(model, positions_dtype, max_rows):
    for attn in model.modules():
        if not isinstance(attn, DeepseekV41SWAAttention) or not hasattr(attn.rotary_emb, "flashmla_fused_table"):
            continue
        swa = attn.dsa_attn.swa_cache_layer.kv_cache
        if swa.dtype != torch.uint8 or swa.ndim != 4 or swa.shape[-1] != 528:
            continue
        # Main and draft SWA forward use the metadata builder's safe INT32 positions.
        warmup_fused_norm_rope_write(528, swa.shape[1], attn.kv_norm.variance_epsilon, torch.int32, max_rows=max_rows)
        if getattr(attn, "compressor", None) is None:
            continue
        long = attn.long_kv_cache.kv_cache
        if long.dtype == torch.uint8 and long.ndim == 4 and long.shape[-1] == FLASHMLA_FP4_ROW_BYTES:
            # C2 metadata writes INT64 pair-start positions; C1 uses the regular
            # position buffer. Take the actual physical page height after binding.
            dtype = torch.int64 if attn.role.compress_ratio == 2 else positions_dtype
            warmup_fused_norm_rope_write(
                FLASHMLA_FP4_ROW_BYTES,
                long.shape[1],
                attn.compressor.norm.variance_epsilon,
                dtype,
                return_norm=True,
                max_rows=max_rows,
            )
            attn.fused_long_writer_ready = True
