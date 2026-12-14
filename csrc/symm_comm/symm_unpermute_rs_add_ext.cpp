// Host pybind11 / PyTorch NPU extension for standalone Step A validation of
// P3-1 fused kernel: symm_unpermute_rs_add_kernel.
//
// Zero NPU/ACL initialization on module import; binary is loaded lazily on
// first launch (or explicitly via load_kernel).

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <optional>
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
static constexpr uint32_t kMaxHidden = 5120;
static constexpr uint32_t kVecBF16 = 128;
static constexpr uint32_t kL2SectorBytes = 128;
static constexpr uint64_t kDataOffset = 2048;
static constexpr uint32_t kDefaultNumBlocks = 64;

struct alignas(8) SymmUnpermuteRsAddArgs {
    uint64_t permuted_tokens;
    uint64_t sorted_indices;
    uint64_t probs;
    uint64_t shared_out;
    uint64_t output;
    uint64_t peer_ptrs[kNumMaxRanks];
    uint32_t rank_idx;
    uint32_t num_ranks;
    uint32_t m_pad;
    uint32_t m_loc;
    uint32_t hidden;
    uint32_t top_k;
    uint32_t max_m_pad;
    uint32_t _pad;
};
static_assert(sizeof(SymmUnpermuteRsAddArgs) == 136, "Args ABI size mismatch with device kernel");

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

void load_kernel_locked(KernelState& st, const std::string& bin_path) {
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
    check_acl(aclrtBinaryGetFunction(st.bin_handle, "symm_unpermute_rs_add_kernel", &st.func_handle),
              "aclrtBinaryGetFunction");
    st.loaded_path = bin_path;
}

void load_kernel(const std::string& bin_path) {
    auto& st = get_kernel_state();
    std::lock_guard<std::mutex> lock(st.mu);
    load_kernel_locked(st, bin_path);
}

int64_t get_symm_buffer_bytes(int64_t num_ranks, int64_t max_m_pad, int64_t hidden) {
    if (num_ranks <= 0 || num_ranks > static_cast<int64_t>(kNumMaxRanks)) {
        throw std::invalid_argument("num_ranks must be in [1, 8]");
    }
    if (max_m_pad <= 0) {
        throw std::invalid_argument("max_m_pad must be positive");
    }
    if (hidden <= 0 || hidden > static_cast<int64_t>(kMaxHidden) || (hidden % kVecBF16) != 0) {
        throw std::invalid_argument("hidden must be a positive multiple of 128 and <= 5120");
    }
    const uint64_t slot_raw = static_cast<uint64_t>(max_m_pad) *
                              static_cast<uint64_t>(num_ranks) *
                              static_cast<uint64_t>(hidden) * sizeof(uint16_t);
    const uint64_t slot_bytes = ((slot_raw + kL2SectorBytes - 1) / kL2SectorBytes) * kL2SectorBytes;
    return static_cast<int64_t>(kDataOffset + 2ull * slot_bytes);
}

void symm_unpermute_reduce_scatter_add(
    const torch::Tensor& permuted_tokens,
    const torch::Tensor& sorted_indices,
    const torch::Tensor& probs,
    const std::optional<torch::Tensor>& shared_out_opt,
    const torch::Tensor& output,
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

    if (num_ranks <= 0 || num_ranks > static_cast<int64_t>(kNumMaxRanks)) {
        throw std::invalid_argument("num_ranks must be in [1, 8]");
    }
    if (rank_idx < 0 || rank_idx >= num_ranks) {
        throw std::invalid_argument("rank_idx out of range");
    }
    if (static_cast<int64_t>(peer_ptrs.size()) != num_ranks) {
        throw std::invalid_argument("peer_ptrs length must equal num_ranks");
    }
    if (m_pad <= 0 || m_pad > max_m_pad) {
        throw std::invalid_argument("m_pad must be in [1, max_m_pad]");
    }
    if (num_blocks <= 0 || num_blocks > 64) {
        throw std::invalid_argument("num_blocks must be in [1, 64]");
    }

    TORCH_CHECK(permuted_tokens.dim() == 2 && permuted_tokens.is_contiguous() &&
                permuted_tokens.scalar_type() == torch::kBFloat16,
                "permuted_tokens must be contiguous 2D bfloat16");
    TORCH_CHECK(sorted_indices.dim() == 1 && sorted_indices.is_contiguous() &&
                sorted_indices.scalar_type() == torch::kInt32,
                "sorted_indices must be contiguous 1D int32");
    TORCH_CHECK(probs.dim() == 2 && probs.is_contiguous() &&
                probs.scalar_type() == torch::kBFloat16,
                "probs must be contiguous 2D bfloat16");
    TORCH_CHECK(output.dim() == 2 && output.is_contiguous() &&
                output.scalar_type() == torch::kBFloat16,
                "output must be contiguous 2D bfloat16");

    const int64_t m_global = num_ranks * m_pad;
    const int64_t top_k = probs.size(1);
    const int64_t hidden = permuted_tokens.size(1);
    const int64_t m_loc = output.size(0);

    TORCH_CHECK(probs.size(0) == m_global,
                "probs.size(0) must equal num_ranks * m_pad");
    TORCH_CHECK(top_k >= 1 && top_k <= static_cast<int64_t>(kMaxTopK),
                "top_k must be in [1, 16]");
    TORCH_CHECK(permuted_tokens.size(0) == m_global * top_k,
                "permuted_tokens.size(0) must equal m_global * top_k");
    TORCH_CHECK(sorted_indices.numel() == m_global * top_k,
                "sorted_indices.numel() must equal m_global * top_k");
    TORCH_CHECK(hidden > 0 && hidden <= static_cast<int64_t>(kMaxHidden) && (hidden % kVecBF16) == 0,
                "hidden must be a positive multiple of 128 and <= 5120");
    TORCH_CHECK(m_loc >= 0 && m_loc <= m_pad && output.size(1) == hidden,
                "output shape must be (m_loc, hidden) with 0 <= m_loc <= m_pad");

    uint64_t shared_ptr = 0;
    if (shared_out_opt.has_value() && shared_out_opt->defined()) {
        const auto& shared_out = *shared_out_opt;
        TORCH_CHECK(shared_out.dim() == 2 && shared_out.is_contiguous() &&
                    shared_out.scalar_type() == torch::kBFloat16 &&
                    shared_out.size(0) == m_loc && shared_out.size(1) == hidden,
                    "shared_out must be contiguous bfloat16 matching output shape");
        shared_ptr = reinterpret_cast<uint64_t>(shared_out.data_ptr());
    }

    SymmUnpermuteRsAddArgs args{};
    args.permuted_tokens = reinterpret_cast<uint64_t>(permuted_tokens.data_ptr());
    args.sorted_indices = reinterpret_cast<uint64_t>(sorted_indices.data_ptr());
    args.probs = reinterpret_cast<uint64_t>(probs.data_ptr());
    args.shared_out = shared_ptr;
    args.output = reinterpret_cast<uint64_t>(output.data_ptr());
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
    args.max_m_pad = static_cast<uint32_t>(max_m_pad);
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

PYBIND11_MODULE(_symm_unpermute_rs_add_ext, m) {
    m.doc() = "Standalone Ascend 950DT SHMEM fused Unpermute + ReduceScatter + Add extension (Step A)";
    m.def("load_kernel", &load_kernel, py::arg("bin_path"),
          "Load compiled Ascend kernel ELF binary (.o)");
    m.def("get_symm_buffer_bytes", &get_symm_buffer_bytes,
          py::arg("num_ranks"), py::arg("max_m_pad"), py::arg("hidden"),
          "Compute required SymmBuffer byte size for ping-pong 2-slot layout");
    m.def("symm_unpermute_reduce_scatter_add", &symm_unpermute_reduce_scatter_add,
          py::arg("permuted_tokens"),
          py::arg("sorted_indices"),
          py::arg("probs"),
          py::arg("shared_out"),
          py::arg("output"),
          py::arg("peer_ptrs"),
          py::arg("rank_idx"),
          py::arg("num_ranks"),
          py::arg("m_pad"),
          py::arg("max_m_pad"),
          py::arg("num_blocks") = kDefaultNumBlocks,
          "Launch fused Unpermute + UBMEM ReduceScatter + Optional Shared Add kernel");
}
