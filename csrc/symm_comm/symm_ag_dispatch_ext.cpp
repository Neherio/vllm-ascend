// Host pybind11 / PyTorch NPU extension for fused P3-2 + Unpack/Sort/Gather:
// symm_ag_dispatch_kernel.

#include <cstdint>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <acl/acl.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

namespace py = pybind11;

namespace {

static constexpr uint32_t kNumMaxRanks = 8;
static constexpr uint32_t kMaxTopK = 16;
static constexpr uint32_t kMaxExperts = 512;
static constexpr uint32_t kMaxPairs = 3072;
static constexpr uint32_t kMaxDataBytes = 16384;
static constexpr uint32_t kL2SectorBytes = 128;
static constexpr uint64_t kDataOffset = 34816;
static constexpr uint32_t kDefaultNumBlocks = 64;

struct alignas(8) SymmAgDispatchArgs {
    uint64_t x_fp8;
    uint64_t x_sf;
    uint64_t topk_ids;
    uint64_t topk_weights;
    uint64_t sorted_x;
    uint64_t dyn_scale;
    uint64_t expanded_row_idx;
    uint64_t expert_tokens;
    uint64_t topk_weights_bf16;
    uint64_t peer_ptrs[kNumMaxRanks];
    uint32_t rank_idx;
    uint32_t num_ranks;
    uint32_t m_pad;
    uint32_t m_loc;
    uint32_t hidden;
    uint32_t top_k;
    uint32_t num_experts;
    uint32_t max_m_pad;
    uint32_t ids_is_int64;
    uint32_t quant_mode;
};
static_assert(sizeof(SymmAgDispatchArgs) == 176, "SymmAgDispatchArgs ABI size mismatch");

inline uint64_t align_up_u64(uint64_t x, uint64_t a) {
    return ((x + a - 1ull) / a) * a;
}

void check_acl(aclError err, const char* expr) {
    if (err == ACL_SUCCESS) {
        return;
    }
    const char* msg = aclGetRecentErrMsg();
    throw std::runtime_error(
        std::string(expr) + " failed with ACL error " + std::to_string(static_cast<int>(err)) +
        ": " + (msg ? msg : "unknown"));
}

struct KernelState {
    std::mutex mu;
    aclrtBinHandle bin_handle = nullptr;
    aclrtFuncHandle func_handle = nullptr;
    std::string loaded_path;
};

KernelState& get_kernel_state() {
    static auto* state = new KernelState();
    return *state;
}

void load_kernel(const std::string& bin_path) {
    auto& st = get_kernel_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (st.func_handle != nullptr) {
        if (st.loaded_path == bin_path) {
            return;
        }
        aclrtBinaryUnLoad(st.bin_handle);
        st.bin_handle = nullptr;
        st.func_handle = nullptr;
        st.loaded_path.clear();
    }
    if (!std::filesystem::is_regular_file(bin_path)) {
        throw std::runtime_error("Ascend kernel binary not found: " + bin_path);
    }
    check_acl(aclrtBinaryLoadFromFile(bin_path.c_str(), nullptr, &st.bin_handle),
              "aclrtBinaryLoadFromFile");
    check_acl(aclrtBinaryGetFunction(st.bin_handle, "symm_ag_dispatch_kernel", &st.func_handle),
              "aclrtBinaryGetFunction");
    st.loaded_path = bin_path;
}

int64_t get_symm_ag_dispatch_buffer_bytes(
    int64_t num_ranks,
    int64_t max_m_pad,
    int64_t hidden,
    int64_t top_k
) {
    if (num_ranks <= 0 || num_ranks > static_cast<int64_t>(kNumMaxRanks)) {
        throw std::invalid_argument("num_ranks must be in [1, 8]");
    }
    if (max_m_pad <= 0) {
        throw std::invalid_argument("max_m_pad must be positive");
    }
    if (hidden <= 0 || (hidden % 1024) != 0) {
        throw std::invalid_argument("hidden must be a positive multiple of 1024");
    }
    if (top_k <= 0 || top_k > static_cast<int64_t>(kMaxTopK)) {
        throw std::invalid_argument("top_k must be in [1, 16]");
    }
    const uint64_t data_row_bytes = static_cast<uint64_t>(hidden + hidden / 32);
    if (data_row_bytes > kMaxDataBytes) {
        throw std::invalid_argument("data_row_bytes exceeds kMaxDataBytes");
    }
    const uint64_t data_row_stride = align_up_u64(data_row_bytes, kL2SectorBytes);
    const uint64_t rank_data_stride = align_up_u64(static_cast<uint64_t>(max_m_pad) * data_row_stride, kL2SectorBytes);
    const uint64_t data_slot_bytes = static_cast<uint64_t>(num_ranks) * rank_data_stride;

    const uint64_t max_meta_half_bytes = align_up_u64(static_cast<uint64_t>(max_m_pad * top_k) * 4ull, 256ull);
    const uint64_t rank_meta_stride = align_up_u64(max_meta_half_bytes * 2ull, kL2SectorBytes);
    const uint64_t meta_slot_bytes = static_cast<uint64_t>(num_ranks) * rank_meta_stride;

    const uint64_t slot_bytes = meta_slot_bytes + data_slot_bytes;
    return static_cast<int64_t>(kDataOffset + 2ull * slot_bytes);
}

void symm_ag_dispatch(
    const torch::Tensor& x_fp8,
    const torch::Tensor& x_sf,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& sorted_x,
    const torch::Tensor& dyn_scale,
    const torch::Tensor& expanded_row_idx,
    const torch::Tensor& expert_tokens,
    const torch::Tensor& topk_weights_bf16,
    const std::vector<int64_t>& peer_ptrs,
    int64_t rank_idx,
    int64_t num_ranks,
    int64_t m_pad,
    int64_t num_experts,
    int64_t max_m_pad,
    int64_t num_blocks
) {
    auto& st = get_kernel_state();
    aclrtFuncHandle func = nullptr;
    {
        std::lock_guard<std::mutex> lock(st.mu);
        if (st.func_handle == nullptr) {
            throw std::runtime_error("Kernel not loaded; call load_kernel(bin_path) first");
        }
        func = st.func_handle;
    }

    TORCH_CHECK(num_ranks > 0 && num_ranks <= static_cast<int64_t>(kNumMaxRanks), "num_ranks must be in [1, 8]");
    TORCH_CHECK(rank_idx >= 0 && rank_idx < num_ranks, "rank_idx out of range");
    TORCH_CHECK(static_cast<int64_t>(peer_ptrs.size()) == num_ranks, "peer_ptrs size mismatch");
    TORCH_CHECK(m_pad > 0 && m_pad <= max_m_pad, "m_pad must be in [1, max_m_pad]");
    TORCH_CHECK(num_experts > 0 && num_experts <= static_cast<int64_t>(kMaxExperts), "num_experts must be in [1, 512]");
    TORCH_CHECK(num_blocks >= 4 && num_blocks <= 64, "num_blocks must be in [4, 64]");

    TORCH_CHECK(x_fp8.dim() == 2 && x_fp8.is_contiguous() && x_fp8.element_size() == 1,
                "x_fp8 must be contiguous 2D 1-byte tensor");
    TORCH_CHECK(x_sf.is_contiguous() && x_sf.element_size() == 1,
                "x_sf must be contiguous 1-byte tensor");
    TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.is_contiguous() &&
                (topk_ids.scalar_type() == torch::kInt64 || topk_ids.scalar_type() == torch::kInt32),
                "topk_ids must be contiguous 2D int64 or int32");
    TORCH_CHECK(topk_weights.dim() == 2 && topk_weights.is_contiguous() &&
                topk_weights.scalar_type() == torch::kFloat32,
                "topk_weights must be contiguous 2D float32");

    const int64_t m_loc = x_fp8.size(0);
    const int64_t hidden = x_fp8.size(1);
    const int64_t top_k = topk_ids.size(1);
    const int64_t sf_bytes = hidden / 32;
    const int64_t m_glob = num_ranks * m_pad;
    const int64_t total_pairs = m_glob * top_k;

    TORCH_CHECK(hidden > 0 && (hidden % 1024) == 0 && (hidden + sf_bytes) <= static_cast<int64_t>(kMaxDataBytes),
                "invalid hidden");
    TORCH_CHECK(top_k > 0 && top_k <= static_cast<int64_t>(kMaxTopK), "invalid top_k");
    TORCH_CHECK(m_loc >= 0 && m_loc <= m_pad, "m_loc must be in [0, m_pad]");
    TORCH_CHECK(total_pairs > 0 && total_pairs <= static_cast<int64_t>(kMaxPairs), "total_pairs exceeds kMaxPairs");
    TORCH_CHECK(x_sf.numel() == m_loc * sf_bytes, "x_sf numel mismatch");
    TORCH_CHECK(topk_ids.size(0) == m_loc && topk_weights.size(0) == m_loc && topk_weights.size(1) == top_k,
                "topk_ids / topk_weights shape mismatch");

    TORCH_CHECK(sorted_x.dim() == 2 && sorted_x.is_contiguous() && sorted_x.element_size() == 1 &&
                sorted_x.size(0) == total_pairs && sorted_x.size(1) == hidden,
                "sorted_x shape/dtype mismatch");
    TORCH_CHECK(dyn_scale.is_contiguous() && dyn_scale.element_size() == 1 &&
                dyn_scale.numel() == total_pairs * sf_bytes,
                "dyn_scale shape/dtype mismatch");
    TORCH_CHECK(expanded_row_idx.dim() == 1 && expanded_row_idx.is_contiguous() &&
                expanded_row_idx.scalar_type() == torch::kInt32 && expanded_row_idx.size(0) == total_pairs,
                "expanded_row_idx shape/dtype mismatch");
    TORCH_CHECK(expert_tokens.dim() == 1 && expert_tokens.is_contiguous() &&
                expert_tokens.scalar_type() == torch::kInt64 && expert_tokens.size(0) == num_experts,
                "expert_tokens shape/dtype mismatch");
    TORCH_CHECK(topk_weights_bf16.dim() == 2 && topk_weights_bf16.is_contiguous() &&
                topk_weights_bf16.scalar_type() == torch::kBFloat16 &&
                topk_weights_bf16.size(0) == m_glob && topk_weights_bf16.size(1) == top_k,
                "topk_weights_bf16 shape/dtype mismatch");

    SymmAgDispatchArgs args{};
    args.x_fp8 = reinterpret_cast<uint64_t>(x_fp8.data_ptr());
    args.x_sf = reinterpret_cast<uint64_t>(x_sf.data_ptr());
    args.topk_ids = reinterpret_cast<uint64_t>(topk_ids.data_ptr());
    args.topk_weights = reinterpret_cast<uint64_t>(topk_weights.data_ptr());
    args.sorted_x = reinterpret_cast<uint64_t>(sorted_x.data_ptr());
    args.dyn_scale = reinterpret_cast<uint64_t>(dyn_scale.data_ptr());
    args.expanded_row_idx = reinterpret_cast<uint64_t>(expanded_row_idx.data_ptr());
    args.expert_tokens = reinterpret_cast<uint64_t>(expert_tokens.data_ptr());
    args.topk_weights_bf16 = reinterpret_cast<uint64_t>(topk_weights_bf16.data_ptr());
    for (int64_t r = 0; r < num_ranks; ++r) {
        TORCH_CHECK(peer_ptrs[r] != 0, "peer_ptrs[r] must be non-zero");
        args.peer_ptrs[r] = static_cast<uint64_t>(peer_ptrs[r]);
    }
    args.rank_idx = static_cast<uint32_t>(rank_idx);
    args.num_ranks = static_cast<uint32_t>(num_ranks);
    args.m_pad = static_cast<uint32_t>(m_pad);
    args.m_loc = static_cast<uint32_t>(m_loc);
    args.hidden = static_cast<uint32_t>(hidden);
    args.top_k = static_cast<uint32_t>(top_k);
    args.num_experts = static_cast<uint32_t>(num_experts);
    args.max_m_pad = static_cast<uint32_t>(max_m_pad);
    args.ids_is_int64 = (topk_ids.scalar_type() == torch::kInt64) ? 1u : 0u;
    args.quant_mode = 0;

    const aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    check_acl(
        aclrtLaunchKernelWithHostArgs(
            func,
            static_cast<uint32_t>(num_blocks),
            stream,
            nullptr,
            &args,
            sizeof(args),
            nullptr,
            0),
        "aclrtLaunchKernelWithHostArgs");
}

void symm_ag_dispatch_bf16(
    const torch::Tensor& hidden_states,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& sorted_x,
    const torch::Tensor& dyn_scale,
    const torch::Tensor& expanded_row_idx,
    const torch::Tensor& expert_tokens,
    const torch::Tensor& topk_weights_bf16,
    const std::vector<int64_t>& peer_ptrs,
    int64_t rank_idx,
    int64_t num_ranks,
    int64_t m_pad,
    int64_t num_experts,
    int64_t max_m_pad,
    int64_t scale_alg,
    int64_t num_blocks
) {
    aclrtFuncHandle func = nullptr;
    {
        auto& st = get_kernel_state();
        std::lock_guard<std::mutex> lock(st.mu);
        func = st.func_handle;
    }
    if (func == nullptr) {
        throw std::runtime_error("symm_ag_dispatch_kernel is not loaded; call load_kernel(bin_path) first");
    }

    TORCH_CHECK(num_ranks > 0 && num_ranks <= static_cast<int64_t>(kNumMaxRanks), "invalid num_ranks");
    TORCH_CHECK(rank_idx >= 0 && rank_idx < num_ranks, "invalid rank_idx");
    TORCH_CHECK(static_cast<int64_t>(peer_ptrs.size()) == num_ranks, "peer_ptrs size mismatch");
    TORCH_CHECK(m_pad > 0 && m_pad <= max_m_pad, "m_pad must be in [1, max_m_pad]");
    TORCH_CHECK(num_experts > 0 && num_experts <= static_cast<int64_t>(kMaxExperts), "invalid num_experts");
    TORCH_CHECK(scale_alg == 0 || scale_alg == 1, "scale_alg must be 0 or 1");
    TORCH_CHECK(num_blocks > 0 && num_blocks <= 64, "num_blocks must be in [1, 64]");

    TORCH_CHECK(hidden_states.dim() == 2 && hidden_states.is_contiguous() &&
                hidden_states.scalar_type() == torch::kBFloat16,
                "hidden_states must be contiguous 2D bfloat16");
    TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.is_contiguous() &&
                (topk_ids.scalar_type() == torch::kInt64 || topk_ids.scalar_type() == torch::kInt32),
                "topk_ids must be contiguous 2D int32/int64");
    TORCH_CHECK(topk_weights.dim() == 2 && topk_weights.is_contiguous() &&
                topk_weights.scalar_type() == torch::kFloat32,
                "topk_weights must be contiguous 2D float32");

    const int64_t m_loc = hidden_states.size(0);
    const int64_t hidden = hidden_states.size(1);
    const int64_t top_k = topk_ids.size(1);
    const int64_t sf_bytes = hidden / 32;
    const int64_t m_glob = num_ranks * m_pad;
    const int64_t total_pairs = m_glob * top_k;

    TORCH_CHECK(hidden > 0 && (hidden % 1024) == 0 && (hidden + sf_bytes) <= static_cast<int64_t>(kMaxDataBytes),
                "invalid hidden");
    TORCH_CHECK(top_k > 0 && top_k <= static_cast<int64_t>(kMaxTopK), "invalid top_k");
    TORCH_CHECK(m_loc >= 0 && m_loc <= m_pad, "m_loc must be in [0, m_pad]");
    TORCH_CHECK(total_pairs > 0 && total_pairs <= static_cast<int64_t>(kMaxPairs), "total_pairs exceeds kMaxPairs");
    TORCH_CHECK(topk_ids.size(0) == m_loc && topk_weights.size(0) == m_loc && topk_weights.size(1) == top_k,
                "topk_ids / topk_weights shape mismatch");

    TORCH_CHECK(sorted_x.dim() == 2 && sorted_x.is_contiguous() && sorted_x.element_size() == 1 &&
                sorted_x.size(0) == total_pairs && sorted_x.size(1) == hidden,
                "sorted_x shape/dtype mismatch");
    TORCH_CHECK(dyn_scale.is_contiguous() && dyn_scale.element_size() == 1 &&
                dyn_scale.numel() == total_pairs * sf_bytes,
                "dyn_scale shape/dtype mismatch");
    TORCH_CHECK(expanded_row_idx.dim() == 1 && expanded_row_idx.is_contiguous() &&
                expanded_row_idx.scalar_type() == torch::kInt32 && expanded_row_idx.size(0) == total_pairs,
                "expanded_row_idx shape/dtype mismatch");
    TORCH_CHECK(expert_tokens.dim() == 1 && expert_tokens.is_contiguous() &&
                expert_tokens.scalar_type() == torch::kInt64 && expert_tokens.size(0) == num_experts,
                "expert_tokens shape/dtype mismatch");
    TORCH_CHECK(topk_weights_bf16.dim() == 2 && topk_weights_bf16.is_contiguous() &&
                topk_weights_bf16.scalar_type() == torch::kBFloat16 &&
                topk_weights_bf16.size(0) == m_glob && topk_weights_bf16.size(1) == top_k,
                "topk_weights_bf16 shape/dtype mismatch");

    SymmAgDispatchArgs args{};
    args.x_fp8 = reinterpret_cast<uint64_t>(hidden_states.data_ptr());
    args.x_sf = 0;
    args.topk_ids = reinterpret_cast<uint64_t>(topk_ids.data_ptr());
    args.topk_weights = reinterpret_cast<uint64_t>(topk_weights.data_ptr());
    args.sorted_x = reinterpret_cast<uint64_t>(sorted_x.data_ptr());
    args.dyn_scale = reinterpret_cast<uint64_t>(dyn_scale.data_ptr());
    args.expanded_row_idx = reinterpret_cast<uint64_t>(expanded_row_idx.data_ptr());
    args.expert_tokens = reinterpret_cast<uint64_t>(expert_tokens.data_ptr());
    args.topk_weights_bf16 = reinterpret_cast<uint64_t>(topk_weights_bf16.data_ptr());
    for (int64_t r = 0; r < num_ranks; ++r) {
        TORCH_CHECK(peer_ptrs[r] != 0, "peer_ptrs[r] must be non-zero");
        args.peer_ptrs[r] = static_cast<uint64_t>(peer_ptrs[r]);
    }
    args.rank_idx = static_cast<uint32_t>(rank_idx);
    args.num_ranks = static_cast<uint32_t>(num_ranks);
    args.m_pad = static_cast<uint32_t>(m_pad);
    args.m_loc = static_cast<uint32_t>(m_loc);
    args.hidden = static_cast<uint32_t>(hidden);
    args.top_k = static_cast<uint32_t>(top_k);
    args.num_experts = static_cast<uint32_t>(num_experts);
    args.max_m_pad = static_cast<uint32_t>(max_m_pad);
    args.ids_is_int64 = (topk_ids.scalar_type() == torch::kInt64) ? 1u : 0u;
    args.quant_mode = (scale_alg == 0) ? 1u : 2u;

    const aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    check_acl(
        aclrtLaunchKernelWithHostArgs(
            func,
            static_cast<uint32_t>(num_blocks),
            stream,
            nullptr,
            &args,
            sizeof(args),
            nullptr,
            0),
        "aclrtLaunchKernelWithHostArgs");
}

} // namespace

PYBIND11_MODULE(_symm_ag_dispatch_ext, m) {
    m.doc() = "Standalone Ascend 950DT SHMEM fused MXFP8+TopK AllGather + Unpack/Sort/Gather extension";
    m.def("load_kernel", &load_kernel, py::arg("bin_path"));
    m.def("get_symm_ag_dispatch_buffer_bytes", &get_symm_ag_dispatch_buffer_bytes,
          py::arg("num_ranks"), py::arg("max_m_pad"), py::arg("hidden"), py::arg("top_k"));
    m.def("symm_ag_dispatch", &symm_ag_dispatch,
          py::arg("x_fp8"),
          py::arg("x_sf"),
          py::arg("topk_ids"),
          py::arg("topk_weights"),
          py::arg("sorted_x"),
          py::arg("dyn_scale"),
          py::arg("expanded_row_idx"),
          py::arg("expert_tokens"),
          py::arg("topk_weights_bf16"),
          py::arg("peer_ptrs"),
          py::arg("rank_idx"),
          py::arg("num_ranks"),
          py::arg("m_pad"),
          py::arg("num_experts"),
          py::arg("max_m_pad"),
          py::arg("num_blocks") = kDefaultNumBlocks);
    m.def("symm_ag_dispatch_bf16", &symm_ag_dispatch_bf16,
          py::arg("hidden_states"),
          py::arg("topk_ids"),
          py::arg("topk_weights"),
          py::arg("sorted_x"),
          py::arg("dyn_scale"),
          py::arg("expanded_row_idx"),
          py::arg("expert_tokens"),
          py::arg("topk_weights_bf16"),
          py::arg("peer_ptrs"),
          py::arg("rank_idx"),
          py::arg("num_ranks"),
          py::arg("m_pad"),
          py::arg("num_experts"),
          py::arg("max_m_pad"),
          py::arg("scale_alg") = 0,
          py::arg("num_blocks") = kDefaultNumBlocks);
}
