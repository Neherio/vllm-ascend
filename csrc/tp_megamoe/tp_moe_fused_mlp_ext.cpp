#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

#include <acl/acl.h>
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

namespace py = pybind11;

namespace {

std::mutex g_mu;
aclrtBinHandle g_bin = nullptr;
aclrtFuncHandle g_func_i320 = nullptr;
aclrtFuncHandle g_func_i288 = nullptr;

void ensure_loaded(const std::string& bin_path) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_bin != nullptr) return;
    aclError err = aclrtBinaryLoadFromFile(bin_path.c_str(), nullptr, &g_bin);
    if (err != ACL_SUCCESS) {
        throw std::runtime_error("aclrtBinaryLoadFromFile failed: " + std::to_string(err));
    }
    err = aclrtBinaryGetFunction(g_bin, "tp_moe_fused_mlp_h5120_i320", &g_func_i320);
    if (err != ACL_SUCCESS) {
        throw std::runtime_error("aclrtBinaryGetFunction(i320) failed: " + std::to_string(err));
    }
    err = aclrtBinaryGetFunction(g_bin, "tp_moe_fused_mlp_h5120_i288", &g_func_i288);
    if (err != ACL_SUCCESS) {
        throw std::runtime_error("aclrtBinaryGetFunction(i288) failed: " + std::to_string(err));
    }
}

struct KernelArgs {
    const void* x_data;
    const void* x_sf;
    const void* expert_tokens;
    const void* w13_data;
    const void* w13_sf;
    const void* w2_data;
    const void* w2_sf;
    void* inter_fp8;
    void* inter_sf;
    void* meta_buf;
    void* output;
    uint32_t num_experts;
    float activation_clamp;
};

void launch_impl(
    aclrtFuncHandle func,
    const torch::Tensor& x_data,
    const torch::Tensor& x_sf,
    const torch::Tensor& expert_tokens,
    const torch::Tensor& w13_data,
    const torch::Tensor& w13_sf,
    const torch::Tensor& w2_data,
    const torch::Tensor& w2_sf,
    const torch::Tensor& inter_fp8,
    const torch::Tensor& inter_sf,
    const torch::Tensor& meta_buf,
    const torch::Tensor& output,
    int64_t num_experts,
    double activation_clamp
) {
    KernelArgs args{
        x_data.data_ptr(),
        x_sf.data_ptr(),
        expert_tokens.data_ptr(),
        w13_data.data_ptr(),
        w13_sf.data_ptr(),
        w2_data.data_ptr(),
        w2_sf.data_ptr(),
        inter_fp8.data_ptr(),
        inter_sf.data_ptr(),
        meta_buf.data_ptr(),
        output.data_ptr(),
        static_cast<uint32_t>(num_experts),
        static_cast<float>(activation_clamp),
    };
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    aclError err = aclrtLaunchKernelWithHostArgs(
        func,
        32,  // 32 AIC (+ 64 AIV via __mix__(1, 2))
        stream,
        nullptr,
        &args,
        sizeof(args),
        nullptr,
        0);
    if (err != ACL_SUCCESS) {
        throw std::runtime_error("aclrtLaunchKernelWithHostArgs failed: " + std::to_string(err));
    }
}

void launch_tp_moe_fused_mlp_i320(
    const std::string& bin_path,
    const torch::Tensor& x_data,
    const torch::Tensor& x_sf,
    const torch::Tensor& expert_tokens,
    const torch::Tensor& w13_data,
    const torch::Tensor& w13_sf,
    const torch::Tensor& w2_data,
    const torch::Tensor& w2_sf,
    const torch::Tensor& inter_fp8,
    const torch::Tensor& inter_sf,
    const torch::Tensor& meta_buf,
    const torch::Tensor& output,
    int64_t num_experts,
    double activation_clamp
) {
    ensure_loaded(bin_path);
    launch_impl(g_func_i320, x_data, x_sf, expert_tokens, w13_data, w13_sf, w2_data, w2_sf,
                inter_fp8, inter_sf, meta_buf, output, num_experts, activation_clamp);
}

void launch_tp_moe_fused_mlp_i288(
    const std::string& bin_path,
    const torch::Tensor& x_data,
    const torch::Tensor& x_sf,
    const torch::Tensor& expert_tokens,
    const torch::Tensor& w13_data,
    const torch::Tensor& w13_sf,
    const torch::Tensor& w2_data,
    const torch::Tensor& w2_sf,
    const torch::Tensor& inter_fp8,
    const torch::Tensor& inter_sf,
    const torch::Tensor& meta_buf,
    const torch::Tensor& output,
    int64_t num_experts,
    double activation_clamp
) {
    ensure_loaded(bin_path);
    launch_impl(g_func_i288, x_data, x_sf, expert_tokens, w13_data, w13_sf, w2_data, w2_sf,
                inter_fp8, inter_sf, meta_buf, output, num_experts, activation_clamp);
}

} // namespace

PYBIND11_MODULE(_tp_moe_fused_mlp_ext, m) {
    m.def("launch_i320", &launch_tp_moe_fused_mlp_i320);
    m.def("launch_i288", &launch_tp_moe_fused_mlp_i288);
}

