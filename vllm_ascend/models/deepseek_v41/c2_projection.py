"""Packed BF16 C2 score and KV projection with FP32 accumulation."""

from functools import cache

import torch

from vllm_ascend.ops.deepgemm import compile_deepgemm_kernels, load_deepgemm

# Exact production verification and prefill sizes checked with checkpoint weights.
C2_PROJECTION_ROWS = (128, 256, 512, 1024)


@cache
def warmup_c2_projection(device, max_tokens):
    rows_to_compile = tuple(m for m in C2_PROJECTION_ROWS if m <= max_tokens)
    if not rows_to_compile:
        return rows_to_compile
    with compile_deepgemm_kernels(device) as dg:
        weight = torch.empty((1024, 5120), dtype=torch.bfloat16)
        for rows in rows_to_compile:
            x = torch.empty((rows, 5120), dtype=torch.bfloat16)
            out = torch.empty((rows, 1024), dtype=torch.float32)
            dg.bf16_gemm_nt(x, weight, out)
    return rows_to_compile


@torch.library.custom_op("dsv41_decode::c2_project", mutates_args=(), device_types="npu")
def c2_project(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    out = x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32)
    if x.shape[0]:
        load_deepgemm().bf16_gemm_nt(x, weight, out)
    return out


@c2_project.register_fake
def _fake(x, weight):
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32)
