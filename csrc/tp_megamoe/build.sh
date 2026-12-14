#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/vllm_ascend/ops/fused_moe/tp_megamoe}"
mkdir -p "$OUT_DIR"
cd "$SCRIPT_DIR"

CANN="${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/cann-9.3.0}"
PYTHON="${PYTHON:-/usr/local/python3.12.13/bin/python}"

EXT_SUFFIX="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
PY_INC="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_path("include"))')"
PYBIND_INC="$("$PYTHON" -c 'import pybind11; print(pybind11.get_include())')"
TORCH_DIR="$("$PYTHON" -c 'import os, torch; print(os.path.dirname(torch.__file__))')"
TORCH_NPU_DIR="$("$PYTHON" -c 'import os, torch_npu; print(os.path.dirname(torch_npu.__file__))')"
CXX11_ABI="$("$PYTHON" -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')"

echo "[build] Compiling tp_moe_fused_mlp_kernel.asc (dav-3510, __mix__(1,2))..."
"$CANN/bin/bisheng" \
  -O2 --npu-arch=dav-3510 --cce-aicore-only \
  -mllvm -enable-hiipu-vf-loop-unroll \
  -mllvm -cce-aicore-dcpreload-args=false \
  --cce-disable-vf-stack-reserved-ubuf \
  -std=c++20 \
  -I"$CANN/aarch64-linux/asc/include/adv_api" \
  -I"$REPO_ROOT/vllm_ascend/third_party/deep_gemm/include" \
  tp_moe_fused_mlp_kernel.asc \
  -o "$OUT_DIR/tp_moe_fused_mlp_kernel.rel.o"

"$CANN/bin/ld.lld" \
  -m aicorelinux -Ttext 0 --no-mmap-output-file \
  "$OUT_DIR/tp_moe_fused_mlp_kernel.rel.o" \
  -o "$OUT_DIR/tp_moe_fused_mlp_kernel.o"
rm -f "$OUT_DIR/tp_moe_fused_mlp_kernel.rel.o"

echo "[build] Compiling tp_moe_fused_mlp_ext.cpp -> ${OUT_DIR}/_tp_moe_fused_mlp_ext${EXT_SUFFIX}..."
g++ -O3 -shared -fPIC -std=c++17 \
  -D_GLIBCXX_USE_CXX11_ABI="${CXX11_ABI}" \
  -I"$PY_INC" \
  -I"$PYBIND_INC" \
  -I"$TORCH_DIR/include" \
  -I"$TORCH_DIR/include/torch/csrc/api/include" \
  -I"$TORCH_NPU_DIR/include" \
  -I"$CANN/include" \
  tp_moe_fused_mlp_ext.cpp \
  -L"$TORCH_DIR/lib" \
  -L"$TORCH_NPU_DIR/lib" \
  -L"$CANN/lib64" \
  -Wl,-rpath,"$TORCH_DIR/lib" \
  -Wl,-rpath,"$TORCH_NPU_DIR/lib" \
  -Wl,-rpath,"$CANN/lib64" \
  -ltorch -ltorch_cpu -ltorch_python -lc10 -ltorch_npu -lascendcl \
  -o "$OUT_DIR/_tp_moe_fused_mlp_ext${EXT_SUFFIX}"

ls -lh "$OUT_DIR/tp_moe_fused_mlp_kernel.o" "$OUT_DIR/_tp_moe_fused_mlp_ext${EXT_SUFFIX}"
