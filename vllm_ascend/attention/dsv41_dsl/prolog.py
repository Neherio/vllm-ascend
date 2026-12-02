# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare Q and publish the local SWA cache on independent decode streams."""

from functools import lru_cache

import torch


@lru_cache(maxsize=16)
def _load_rope(device, rows):
    # Providers own a native library handle. Keep it alive across graph replays
    # and share it across layers on the same rank.
    try:
        from dsv41_dsl_kernels import load
    except ModuleNotFoundError as exc:
        if exc.name == "dsv41_dsl_kernels":
            return None
        raise
    return load("prolog_q_rope", rows)


def try_decode_prolog(impl, attn, hidden, cos, sin, swa, aux):
    """Return rotated Q and indexer QR, or None before dispatch for unsupported inputs."""
    rows = hidden.shape[0]
    if (
        rows not in (96, 128, 192, 256)
        or hidden.device.type != "npu"
        or hidden.dtype != torch.bfloat16
        or hidden.shape[-1] != 5120
        or swa.num_prefills
        or swa.num_decodes != swa.num_reqs
        or swa.global_metadata is not None
        or attn.packed_cache_ops is None
        or (attn.n_heads, attn.n_local_heads, attn.head_dim, attn.rope_head_dim, attn.q_lora_rank)
        != (64, 64, 512, 64, 1280)
        or cos.dtype != torch.float32
        or sin.dtype != torch.float32
        or cos.numel() != rows * 64
        or sin.shape != cos.shape
        or not cos.is_contiguous()
        or not sin.is_contiguous()
    ):
        return None
    v1 = attn.dsa_attn.dsa_attn.impl
    qa, kv_proj, qb = v1.cv_wq_a, v1.cv_wkv, v1.cv_wq_b
    if (
        not qa.can_share_mxfp8_input(attn.wkv, group_size=32)
        or not qb.can_share_mxfp8_input(attn.wq_a, group_size=32)
        or kv_proj._has_communication
        or qb._mxfp8_quant_method.dynamic_mx_quant_scale_alg != 0
    ):
        return None
    rotate = _load_rope(hidden.device, rows)
    if rotate is None:
        return None

    main = torch.npu.current_stream()
    hidden_fp8, hidden_scale = qa.quantize(hidden)
    aux.wait_stream(main)
    with torch.npu.stream(aux):
        kv = kv_proj.matmul(hidden_fp8, hidden_scale, bias=attn.wkv.bias)
        hidden_fp8.record_stream(aux)
        hidden_scale.record_stream(aux)
        kv = attn.kv_norm(kv).view(rows, 1, attn.head_dim)
        impl._apply_rotary(attn, kv, cos, sin)
        impl._write_swa_cache(attn, swa, kv.squeeze(1))

    q_a = qa.matmul(hidden_fp8, hidden_scale, bias=attn.wq_a.bias)
    if impl.role.is_index_source and attn.indexer.fused_prologue_qw is None:
        qr = attn.q_norm(q_a)
        quantized, scale = qb.quantize(qr)
    else:
        quantized, scale, _ = torch.ops.npu.npu_rms_norm_dynamic_mx_quant(
            q_a, attn.q_norm.weight, epsilon=attn.eps, scale_alg=0, dst_type=torch.float8_e4m3fn
        )
        qr = (quantized, scale)
    q = qb.matmul(quantized, scale, bias=attn.wq_b.bias).view(rows, 64, 512)
    rotate(q.view(rows * 64, 512), cos.view(rows, 64), sin.view(rows, 64))
    main.wait_stream(aux)
    return q, qr
