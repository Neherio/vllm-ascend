"""DeepGEMM Q-A/SWA-KV projection with K32 MXFP8 scales."""

import json
from pathlib import Path

import torch
from vllm.config import get_current_vllm_config

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ops.deepgemm import load_deepgemm
from vllm_ascend.ops.dsv41_deepgemm_mhc import mega_mhc_into


def prepare_qkv(attn, module_key, weights_dir, weight_map):
    from safetensors import safe_open

    qa, kv = attn.wq_a, attn.wkv
    d = qa.weight.device
    matrices = []
    scales = []
    for proj, n, name in ((qa, 1280, "wq_a"), (kv, 512, "wkv")):
        w = proj.weight.detach()
        if w.dtype != torch.float8_e4m3fn or tuple(w.shape) != (n, 5120):
            raise ValueError(f"QKV weight layout {module_key} {name} {w.shape} {w.dtype}")
        key = f"{module_key}.attn.{name}.scale"
        with safe_open(weights_dir / weight_map[key], framework="pt", device="cpu") as shard:
            raw = shard.get_tensor(key)
        if raw.element_size() != 1 or tuple(raw.shape) != (n // 32, 160):
            raise ValueError(f"QKV raw E8M0 layout {key} {raw.shape} {raw.dtype}")
        sf = raw.view(torch.uint8).repeat_interleave(32, dim=0)
        matrices.append(w.view(torch.uint8))
        scales.append(sf)
    packed = torch.cat(matrices, dim=0).contiguous().view(torch.float8_e4m3fn)
    sf = torch.cat(scales, dim=0).contiguous().view(torch.int16).T.contiguous().T
    if d.type == "cpu":
        packed = packed.npu()
        sf = sf.to(packed.device)
    if sf.device != packed.device:
        sf = sf.to(packed.device)
    attn.register_buffer("front_qkv_nt", packed, persistent=False)
    attn.register_buffer("front_qkv_sf", sf, persistent=False)


def project_bf16_qkv(x, w, sf):
    from tile_kernels.quant import per_token_cast

    m, k = x.shape
    if m == 0:
        return x.new_empty((0, w.shape[0]))
    aligned = ((m + 31) // 32) * 32
    if aligned != m:
        padded = x.new_zeros((aligned, k))
        padded[:m].copy_(x)
        x = padded
    a = per_token_cast(
        x, fmt="e4m3", num_per_channels=32, round_sf=True, use_packed_ue8m0=True, use_tma_aligned_col_major_sf=True
    )
    y = x.new_empty((aligned, w.shape[0]))
    load_deepgemm().fp8_fp4_gemm_nt(a, (w, sf), y, recipe=(1, 1, 32))
    return y[:m]


@torch.library.custom_op("vllm_ascend::dsv41_mhc_qkv", mutates_args=())
def mhc_qkv(
    x: torch.Tensor,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    projection: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    iterations: int,
    w: torch.Tensor,
    sf: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    args = (x, residual, pre, post, comb, projection, scale, base, gamma, norm_eps, hc_eps, iterations)
    m, k = x.shape
    if m in (192, 256):
        a = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        a_sf = torch.empty_strided((m, k // 64), (1, m), device=x.device, dtype=torch.int16)
        hidden, y, post_out, comb_out, pre_out = mega_mhc_into(*args, out_fp8=a, out_gemm_scale=a_sf)
        out = x.new_empty((m, w.shape[0]))
        load_deepgemm().fp8_fp4_gemm_nt((a, a_sf), (w, sf), out, recipe=(1, 1, 32))
    else:
        hidden, y, post_out, comb_out, pre_out = mega_mhc_into(*args)
        out = project_bf16_qkv(y, w, sf)
    return hidden, y, post_out, comb_out, pre_out, out


@mhc_qkv.register_fake
def _fake(x, residual, pre, post, comb, projection, scale, base, gamma, norm_eps, hc_eps, iterations, w, sf):
    return (
        torch.empty_like(residual),
        torch.empty_like(x),
        torch.empty_like(post),
        torch.empty_like(comb),
        torch.empty_like(pre),
        x.new_empty((x.shape[0], w.shape[0])),
    )


def normalize_q_for_projection(q, norm, *, return_bf16):
    from tile_kernels.quant import norm_forward_and_per_token_cast

    (values, packed_scale), normalized, _, _ = norm_forward_and_per_token_cast(
        q,
        norm.weight,
        norm.variance_epsilon,
        fmt="e4m3",
        num_per_channels=32,
        round_sf=True,
        use_packed_ue8m0=True,
        with_out_bf16=return_bf16,
    )
    # TileKernels packs two UE8M0 scale bytes into int16. CANN Q-B and
    # IndexerQW consume the same bytes as [tokens, K / 64, 2].
    scale = packed_scale.view(torch.uint8).view(*packed_scale.shape, 2)
    return values, scale, normalized


@torch.library.custom_op("vllm_ascend::dsv41_strided_kv_norm", mutates_args=())
def normalize_strided_kv(kv: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    from tile_kernels.quant import norm_forward

    return norm_forward(kv, weight, eps)[0]


@normalize_strided_kv.register_fake
def _fake_strided_kv(kv, weight, eps):
    return kv.new_empty(kv.shape)


def prepare_layers(layers, kind="layers"):
    config = get_ascend_config()
    if not config.enable_deepgemm_qkv_projection:
        if config.enable_tilekernels_qkv_norm:
            raise ValueError("TileKernels Q/KV normalization requires enable_deepgemm_qkv_projection")
        return
    runtime = get_current_vllm_config()
    if not config.multistream_dsv4_dsa_overlap or runtime.parallel_config.tensor_parallel_size != 1:
        raise ValueError("The combined V4.1 Q-A/KV projection requires TP1 and multistream_dsv4_dsa_overlap")
    model = runtime.model_config
    weights_dir = Path(model.model)
    index_name = "model.safetensors.index.json"
    if not weights_dir.is_dir():
        from transformers.utils.hub import cached_file

        index_path = cached_file(model.model, index_name, revision=model.revision, local_files_only=True)
        weights_dir = Path(index_path).parent
    weight_map = json.loads((weights_dir / index_name).read_text())["weight_map"]
    for ordinal, layer in enumerate(layers):
        if hasattr(layer, "self_attn"):
            idx = layer.layer_idx if kind == "layers" else ordinal
            prepare_qkv(layer.self_attn, f"{kind}.{idx}", weights_dir, weight_map)
            if config.enable_tilekernels_qkv_norm:
                projection = layer.self_attn.dsa_attn.dsa_attn.impl.cv_wq_b
                scheme = projection._mxfp8_quant_method
                if projection._has_communication or scheme is None or scheme.group_size != 32:
                    raise ValueError("TileKernels Q normalization requires an unsharded K32 MXFP8 Q-B")
                layer.self_attn.use_tilekernels_qkv_norm = True
