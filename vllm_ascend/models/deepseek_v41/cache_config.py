# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Framework-side V4.1 cache placements within a shared allocation."""

from dataclasses import replace
from itertools import chain, zip_longest

import torch
from vllm.config import VllmConfig

# Both supported versions expose planning helpers in kv_cache_planning.
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    UniformTypeKVCacheSpecs,
)

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSlidingWindowMLASpec,
    declared_kwarg,
)
from vllm_ascend.device.hardware_profile import (
    HardwareCapability,
    get_current_hardware_profile,
)

STATE_RING_ROWS = 32

# Fixed dimensions accepted by the packaged mixed-quant attention ABI.
# The actual head sizes come from the model config; these bounds reject
# unsupported layouts before allocating caches, rather than override config.
MLA_HEAD_DIM = 512
INDEX_HEAD_DIM = 128
INDEX_FOLD_ROWS = 8


def uses_a5_packed_cache() -> bool:
    """Select the V4.1 cache ABI from the detected hardware profile."""
    return get_current_hardware_profile().supports(HardwareCapability.DSV41_PACKED_CACHE)


def use_flashmla_native_cache(vllm_config: VllmConfig) -> bool:
    additional_config = getattr(vllm_config, "additional_config", None) or {}
    if not additional_config.get("flashmla_native_kernel_path"):
        return False
    parallel = vllm_config.parallel_config
    finegrained_tp = get_ascend_config().finegrained_tp_config
    if (
        not uses_a5_packed_cache()
        or vllm_config.cache_config.block_size != 128
        or parallel.tensor_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.use_sequence_parallel_moe
        or finegrained_tp.oproj_tensor_parallel_size > 1
    ):
        raise ValueError(
            "FlashMLA native cache requires Ascend A5, block_size=128 and TP=PCP=DCP=1 "
            "without sequence parallelism or output-projection TP"
        )
    return True


def make_swa_cache_spec(
    *, block_size, window_size, head_size, dtype, cache_dtype, bounded_replay=False, flashmla_native=False
):
    if uses_a5_packed_cache():
        if head_size != MLA_HEAD_DIM:
            raise ValueError(f"A5 DeepSeek V4.1 requires head size {MLA_HEAD_DIM}, got {head_size}")
        # FP8 values followed by one BF16 scale per 32 values.
        head_size += (head_size // 32) * torch.bfloat16.itemsize
        dtype = torch.uint8
        if flashmla_native:
            head_size = MLA_HEAD_DIM + MLA_HEAD_DIM // 32
            cache_dtype = "dsv41_flashmla_swa_fp8_e8m0"
        else:
            cache_dtype = "a5_mxfp8_bf16_scale"
    return AscendSlidingWindowMLASpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=head_size,
        dtype=dtype,
        sliding_window=window_size,
        cache_dtype_str=cache_dtype,
        model_version="deepseek_v41",
        alignment=None,
        **declared_kwarg(AscendSlidingWindowMLASpec, "bounded_replay", bounded_replay),
    )


def make_mla_cache_spec(*, block_size, head_size, compress_ratio, flashmla_native=False):
    if uses_a5_packed_cache():
        if head_size != MLA_HEAD_DIM:
            raise ValueError(f"A5 DeepSeek V4.1 requires head size {MLA_HEAD_DIM}, got {head_size}")
        # Two FP4 values per byte, followed by one BF16 scale per 16 values.
        head_size = head_size // 2 + (head_size // 16) * torch.bfloat16.itemsize
        dtype = torch.uint8
        scale_dtype = torch.bfloat16
        if flashmla_native:
            head_size = MLA_HEAD_DIM // 2 + MLA_HEAD_DIM // 16
    else:
        dtype = torch.bfloat16
        scale_dtype = torch.int8
    return AscendMLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=head_size,
        dtype=dtype,
        tokens_per_state=compress_ratio,
        model_version="deepseek_v41",
        scale_dtype=scale_dtype,
        **declared_kwarg(
            AscendMLAAttentionSpec, "cache_dtype_str", "dsv41_flashmla_long_fp4_e4m3" if flashmla_native else None
        ),
    )


def make_index_cache_spec(*, block_size, head_size, compress_ratio):
    if uses_a5_packed_cache():
        if head_size != INDEX_HEAD_DIM:
            raise ValueError(f"A5 DeepSeek V4.1 requires head size {INDEX_HEAD_DIM}, got {head_size}")
        scale_dim = head_size // 32
        head_size //= 2
        dtype = torch.uint8
        scale_dtype = torch.uint8
    else:
        dtype = torch.int8
        scale_dim = 1
        scale_dtype = torch.float16
    return AscendMLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=head_size,
        dtype=dtype,
        tokens_per_state=compress_ratio,
        model_version="deepseek_v41",
        scale_dim=scale_dim,
        scale_dtype=scale_dtype,
    )


def make_blocked_c2_index_spec(block_size):
    return AscendMLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=INDEX_HEAD_DIM // 2 + INDEX_HEAD_DIM // 32,
        tokens_per_state=2,
        dtype=torch.uint8,
        model_version="deepseek_v41",
        cache_dtype_str="dsv41_c2_mqa_blocked",
    )


def make_folded_index_cache_spec(*, block_size):
    """QSLI candidate-source view: eight K/scale rows per 544-byte row."""
    if block_size % INDEX_FOLD_ROWS:
        raise ValueError("A5 folded index page must contain full 8-token groups")
    return AscendMLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=INDEX_FOLD_ROWS * (INDEX_HEAD_DIM // 2 + INDEX_HEAD_DIM // 32),
        dtype=torch.uint8,
        tokens_per_state=INDEX_FOLD_ROWS,
        model_version="deepseek_v41",
    )


def is_deepseek_v41_cache(specs_or_groups):
    if isinstance(specs_or_groups, dict):
        specs = list(specs_or_groups.values())
    else:
        specs = []
        for item in specs_or_groups:
            spec = getattr(item, "kv_cache_spec", item)
            if isinstance(spec, UniformTypeKVCacheSpecs):
                specs.extend(spec.kv_cache_specs.values())
            else:
                specs.append(spec)
    return any(getattr(spec, "model_version", None) == "deepseek_v41" for spec in specs)


def _layer_number(name):
    return int(name.rsplit(".layers.", 1)[1].split(".", 1)[0])


def _draft_layer_number(name):
    return int(("." + name).rsplit(".mtp.", 1)[1].split(".", 1)[0])


def get_layer_tuples(specs):
    """Return DSV4-style ordered layer tuples and their physical page sizes."""
    mla = {name for name, spec in specs.items() if isinstance(spec, AscendMLAAttentionSpec)}
    state = sorted((name for name, spec in specs.items() if isinstance(spec, CircularBufferSpec)), key=_layer_number)
    swa = {name for name, spec in specs.items() if isinstance(spec, AscendSlidingWindowMLASpec)}

    full = sorted((name for name in mla if name.endswith(".long_kv_cache")), key=_layer_number)
    target_swa = sorted((name for name in swa if ".mtp." not in f".{name}"), key=_layer_number)
    draft_swa = sorted((name for name in swa if ".mtp." in f".{name}"), key=_draft_layer_number)

    # A reduced backbone may contain only the initial SWA layers. Without
    # full-context source slots, each SWA layer needs its own physical slot.
    if not full and len(swa) == len(specs):
        names = target_swa + draft_swa
        return [specs[name].unpadded_page_size_bytes for name in names], [(name,) for name in names]

    layer_tuples: list[tuple[str, ...]] = []
    page_sizes: list[int] = []
    for slot_idx, kv_name in enumerate(full):
        prefix = kv_name.rsplit(".", 1)[0]
        index_name = prefix + ".indexer.k_cache"
        folded_name = index_name + "_folded"
        blocked_name = index_name + "_blocked"
        companions = [name for name in (folded_name, blocked_name) if name in specs]
        index_spec = specs[index_name]
        kv_spec = specs[kv_name]
        aliases = ([state[slot_idx]] if slot_idx < len(state) else []) + target_swa[slot_idx :: len(full)]
        kv_bytes = kv_spec.unpadded_page_size_bytes
        index_bytes = index_spec.unpadded_page_size_bytes
        companion_bytes = sum(specs[name].unpadded_page_size_bytes for name in companions)
        if slot_idx < len(draft_swa):
            aliases.append(draft_swa[slot_idx])
        capacity = max(
            kv_bytes + index_bytes + companion_bytes,
            *(specs[name].unpadded_page_size_bytes for name in aliases),
        )
        layer_tuples.append((kv_name, index_name, *companions, *aliases))
        page_sizes.append(capacity)
    return page_sizes, layer_tuples


def _compact_c2_index_page_sizes(specs, page_sizes, slots, *, grouped=False):
    """Identify native C2 pages sharing a 128 KiB slot with a contiguous state ring."""
    compact = {}
    for size, names in zip(page_sizes, slots):
        if size != 128 * 1024:
            continue
        for name in names:
            if not name.endswith(".indexer.k_cache"):
                continue
            long_name = name.removesuffix(".indexer.k_cache") + ".long_kv_cache"
            kv = specs[long_name]
            idx = specs[name]
            dense_name = name + "_blocked"
            compact_name = dense_name if dense_name in specs else name
            plane = specs[compact_name]
            if grouped and plane.page_size_bytes != plane.unpadded_page_size_bytes:
                # A stage-local repacking can pair different scheduler slots.
                continue
            if idx.tokens_per_state == 2 and getattr(kv, "cache_dtype_str", None) == "dsv41_flashmla_long_fp4_e4m3":
                compact[compact_name] = plane.unpadded_page_size_bytes
    return compact


def group_cache_specs(specs):
    """Merge full-context resources and pad layer tuples without mutating inputs."""
    if specs and all(isinstance(spec, AscendSlidingWindowMLASpec) for spec in specs.values()):
        return [UniformTypeKVCacheSpecs.from_specs({name: spec}) for name, spec in specs.items()]
    page_sizes, layer_tuples = get_layer_tuples(specs)
    compact = _compact_c2_index_page_sizes(specs, page_sizes, layer_tuples)
    padded = {}
    for page_size, layer_tuple in zip(page_sizes, layer_tuples):
        kv_name, index_name, *rest = layer_tuple
        folded_name = index_name + "_folded"
        blocked_name = index_name + "_blocked"
        has_folded = folded_name in rest
        has_blocked = blocked_name in rest
        aliases = rest[1:] if has_folded or has_blocked else rest
        kv_bytes = specs[kv_name].unpadded_page_size_bytes
        index_bytes = specs[index_name].unpadded_page_size_bytes
        if has_blocked:
            # The legacy split page fits behind long KV. The blocked page takes the
            # compact tail formerly assigned to split K; the ring keeps its full stride.
            blocked_bytes = specs[blocked_name].unpadded_page_size_bytes
            padded[kv_name] = replace(specs[kv_name], page_size_padded=page_size - index_bytes - blocked_bytes)
            padded[index_name] = replace(specs[index_name], page_size_padded=index_bytes)
            padded[blocked_name] = replace(specs[blocked_name], page_size_padded=blocked_bytes)
        else:
            padded[kv_name] = replace(
                specs[kv_name], page_size_padded=page_size - index_bytes if index_name in compact else kv_bytes
            )
            padded[index_name] = replace(
                specs[index_name],
                page_size_padded=index_bytes if has_folded or index_name in compact else page_size - kv_bytes,
            )
        if has_folded:
            padded[folded_name] = replace(specs[folded_name], page_size_padded=page_size - kv_bytes - index_bytes)
        padded.update((name, replace(specs[name], page_size_padded=page_size)) for name in aliases)

    mla_names = [name for name, spec in padded.items() if isinstance(spec, AscendMLAAttentionSpec)]
    state_names = [name for name, spec in padded.items() if isinstance(spec, CircularBufferSpec)]
    # A decoder-only PP stage has no compression state buffers.
    groups = [
        UniformTypeKVCacheSpecs.from_specs({name: padded[name] for name in names})
        for names in (mla_names, state_names)
        if names
    ]

    # Transpose the physical tuples. Each scheduler SWA group takes one layer
    # from every tuple, so its members use distinct slots at the same block ID.
    swa_columns = [
        [
            name
            for name in layer_tuple
            if isinstance(padded[name], AscendSlidingWindowMLASpec) and ".mtp." not in f".{name}"
        ]
        for layer_tuple in layer_tuples
    ]
    # Stage-local SWA counts need not be divisible by the number of KV sources.
    for names in zip_longest(*swa_columns):
        groups.append(UniformTypeKVCacheSpecs.from_specs({name: padded[name] for name in names if name is not None}))

    draft_names = [
        name
        for layer_tuple in layer_tuples
        for name in layer_tuple
        if isinstance(padded[name], AscendSlidingWindowMLASpec) and ".mtp." in f".{name}"
    ]
    if draft_names:
        groups.append(UniformTypeKVCacheSpecs.from_specs({name: padded[name] for name in draft_names}))
    return groups


def make_cache_groups(grouped_specs):
    return [KVCacheGroupSpec(layer_names=list(s.kv_cache_specs), kv_cache_spec=s) for s in grouped_specs]


def _specs_from_groups(groups):
    specs = {}
    for group in groups:
        for name in group.layer_names:
            group_spec = group.kv_cache_spec
            specs[name] = (
                group_spec.kv_cache_specs[name] if isinstance(group_spec, UniformTypeKVCacheSpecs) else group_spec
            )
    return specs


def _get_worker_layer_tuples(groups):
    """Pack scheduler groups whose width may exceed the stage's KV source count."""
    specs = _specs_from_groups(groups)
    if specs and all(isinstance(spec, AscendSlidingWindowMLASpec) for spec in specs.values()):
        # Preserve main's independent slots for SWA-only backbones and drafts.
        _, slots = get_layer_tuples(specs)
        return [max(specs[name].page_size_bytes for name in names) for names in slots], slots
    _, source_tuples = get_layer_tuples(specs)
    # A column's entries need distinct slots; different columns may alias.
    columns = [
        [tuple(name for name in names if isinstance(specs[name], AscendMLAAttentionSpec)) for names in source_tuples]
    ]
    columns.extend(
        [(name,) for name in group.layer_names if not isinstance(specs[name], AscendMLAAttentionSpec)]
        for group in groups
    )
    slots = [tuple(chain.from_iterable(parts)) for parts in zip_longest(*columns, fillvalue=())]
    page_sizes = [
        max(
            sum(specs[name].page_size_bytes for name in names if isinstance(specs[name], AscendMLAAttentionSpec)),
            *(specs[name].page_size_bytes for name in names),
        )
        for names in slots
    ]
    return page_sizes, slots


def get_deepseek_v41_pool_bytes_per_block(groups):
    sizes, slots = _get_worker_layer_tuples(groups)
    return sum(sizes) + sum(
        _compact_c2_index_page_sizes(_specs_from_groups(groups), sizes, slots, grouped=True).values()
    )


def get_deepseek_v41_kv_cache_config(
    vllm_config: VllmConfig,
    groups: list[KVCacheGroupSpec],
    num_blocks: int,
) -> KVCacheConfig:
    """Place stage-local resource pages within one shared backing pool."""
    specs = _specs_from_groups(groups)
    page_sizes, layer_tuples = _get_worker_layer_tuples(groups)
    compact = _compact_c2_index_page_sizes(specs, page_sizes, layer_tuples, grouped=True)
    # A separate run of compact index pages preserves the compressor ring stride.
    compact_offset = num_blocks * sum(page_sizes)
    backing_size = compact_offset + num_blocks * sum(compact.values())
    tensors: list[KVCacheTensor] = []
    slot_offset = 0
    for page_size, layer_names in zip(page_sizes, layer_tuples):
        # Long KV, split indexer and optional folded indexer are consecutive
        # within a page. State/SWA groups reuse that page from its beginning.
        component_offset = 0
        for name in layer_names:
            spec = specs[name]
            is_mla = isinstance(spec, AscendMLAAttentionSpec)
            if name in compact:
                stride = compact[name]
                offset = compact_offset
                compact_offset += num_blocks * stride
            else:
                stride = page_size
                offset = slot_offset + (component_offset if is_mla else 0)
            tensors.append(
                KVCacheTensor(
                    size=backing_size,
                    layers=[name],
                    offset=offset,
                    layer_stride=num_blocks * stride,
                    block_stride=stride,
                )
            )
            if is_mla:
                component_offset += spec.unpadded_page_size_bytes
        slot_offset += num_blocks * page_size
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
        prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
    )
