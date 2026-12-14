// Host pybind11 / PyTorch NPU extension for standalone P3-2 validation:
// symm_pack_allgather_kernel.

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
static constexpr uint32_t kMaxRowBytes = 16384;
static constexpr uint32_t kL2SectorBytes = 128;
static constexpr uint64_t kDataOffset = 2048;
static constexpr uint32_t kDefaultNumBlocks = 64;

struct alignas(8) SymmPackAllGatherArgs {
    uint64_t x_fp8;
    uint64_t x_sf;
    uint64_t topk_ids;
    uint64_t topk_weights;
    uint64_t packed_global;
    uint64_t peer_ptrs[kNumMaxRanks];
    uint32_t rank_idx;
    uint32_t num_ranks;
    uint32_t m_pad;
    uint32_t m_loc;
    uint32_t hidden;
    uint32_t top_k;
    uint32_t row_bytes;
    uint32_t max_m_pad;
    uint32_t ids_is_int64;
    uint32_t _pad;
};
static_assert(sizeof(SymmPackAllGatherArgs) == 144, "SymmPackAllGatherArgs ABI size mismatch");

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
    check_acl(aclrtBinaryGetFunction(st.bin_handle, "symm_pack_allgather_kernel", &st.func_handle),
              "aclrtBinaryGetFunction");
    st.loaded_path = bin_path;
}

int64_t compute_row_bytes(int64_t hidden, int64_t top_k) {
    if (hidden <= 0 || (hidden % 1024) != 0) {
        throw std::invalid_argument("hidden must be a positive multiple of 1024");
    }
    if (top_k <= 0 || top_k > static_cast<int64_t>(kMaxTopK)) {
        throw std::invalid_argument("top_k must be in [1, 16]");
    }
    const int64_t h4 = hidden / 4;
    const int64_t sf4 = (hidden / 32) / 4;
    const int64_t raw_i32 = h4 + sf4 + 2 * top_k;
    const int64_t row_i32 = ((raw_i32 + 15) / 16) * 16;
    const int64_t row_bytes = row_i32 * 4;
    if (row_bytes > static_cast<int64_t>(kMaxRowBytes)) {
        throw std::invalid_argument("row_bytes exceeds kMaxRowBytes");
    }
    return row_bytes;
}

int64_t get_symm_ag_buffer_bytes(int64_t num_ranks, int64_t max_m_pad, int64_t hidden, int64_t top_k) {
    if (num_ranks <= 0 || num_ranks > static_cast<int64_t>(kNumMaxRanks)) {
        throw std::invalid_argument("num_ranks must be in [1, 8]");
    }
    if (max_m_pad <= 0) {
        throw std::invalid_argument("max_m_pad must be positive");
    }
    const uint64_t row_bytes = static_cast<uint64_t>(compute_row_bytes(hidden, top_k));
    const uint64_t rank_slot_raw = static_cast<uint64_t>(max_m_pad) * row_bytes;
    const uint64_t rank_slot_bytes = ((rank_slot_raw + kL2SectorBytes - 1) / kL2SectorBytes) * kL2SectorBytes;
    const uint64_t slot_bytes = static_cast<uint64_t>(num_ranks) * rank_slot_bytes;
    return static_cast<int64_t>(kDataOffset + 2ull * slot_bytes);
}

void symm_pack_allgather(
    const torch::Tensor& x_fp8,
    const torch::Tensor& x_sf,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& packed_global,
    const std::vector<int64_t>& peer_ptrs,
    int64_t rank_idx,
    int64_t num_ranks,
    int64_t m_pad,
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
    TORCH_CHECK(num_blocks > 0 && num_blocks <= 64, "num_blocks must be in [1, 64]");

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
    TORCH_CHECK(packed_global.dim() == 2 && packed_global.is_contiguous() &&
                packed_global.scalar_type() == torch::kBFloat16,
                "packed_global must be contiguous 2D bfloat16");

    const int64_t m_loc = x_fp8.size(0);
    const int64_t hidden = x_fp8.size(1);
    const int64_t top_k = topk_ids.size(1);
    const int64_t row_bytes = compute_row_bytes(hidden, top_k);

    TORCH_CHECK(m_loc >= 0 && m_loc <= m_pad, "m_loc must be in [0, m_pad]");
    TORCH_CHECK(x_sf.numel() == m_loc * (hidden / 32), "x_sf numel mismatch");
    TORCH_CHECK(topk_ids.size(0) == m_loc && topk_weights.size(0) == m_loc && topk_weights.size(1) == top_k,
                "topk_ids / topk_weights shape mismatch");
    TORCH_CHECK(packed_global.size(0) == num_ranks * m_pad &&
                packed_global.size(1) * 2 == row_bytes,
                "packed_global shape mismatch");

    SymmPackAllGatherArgs args{};
    args.x_fp8 = reinterpret_cast<uint64_t>(x_fp8.data_ptr());
    args.x_sf = reinterpret_cast<uint64_t>(x_sf.data_ptr());
    args.topk_ids = reinterpret_cast<uint64_t>(topk_ids.data_ptr());
    args.topk_weights = reinterpret_cast<uint64_t>(topk_weights.data_ptr());
    args.packed_global = reinterpret_cast<uint64_t>(packed_global.data_ptr());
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
    args.row_bytes = static_cast<uint32_t>(row_bytes);
    args.max_m_pad = static_cast<uint32_t>(max_m_pad);
    args.ids_is_int64 = (topk_ids.scalar_type() == torch::kInt64) ? 1u : 0u;
    args._pad = 0;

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

PYBIND11_MODULE(_symm_pack_allgather_ext, m) {
    m.doc() = "Standalone Ascend 950DT SHMEM fused MXFP8+TopK Pack + AllGather extension (P3-2)";
    m.def("load_kernel", &load_kernel, py::arg("bin_path"));
    m.def("compute_row_bytes", &compute_row_bytes, py::arg("hidden"), py::arg("top_k"));
    m.def("get_symm_ag_buffer_bytes", &get_symm_ag_buffer_bytes,
          py::arg("num_ranks"), py::arg("max_m_pad"), py::arg("hidden"), py::arg("top_k"));
    m.def("symm_pack_allgather", &symm_pack_allgather,
          py::arg("x_fp8"),
          py::arg("x_sf"),
          py::arg("topk_ids"),
          py::arg("topk_weights"),
          py::arg("packed_global"),
          py::arg("peer_ptrs"),
          py::arg("rank_idx"),
          py::arg("num_ranks"),
          py::arg("m_pad"),
          py::arg("max_m_pad"),
          py::arg("num_blocks") = kDefaultNumBlocks);
}
