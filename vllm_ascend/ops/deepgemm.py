# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Load the bundled DeepGEMM-Ascend extension on demand."""

import importlib
import os
import sys
from contextlib import contextmanager
from functools import cache
from pathlib import Path

from vllm.logger import logger

_BUNDLED = "vllm_ascend.third_party.deep_gemm"


@cache
def load_deepgemm():
    """Load once per worker; the build pins the native API and JIT headers."""
    import torch_npu  # noqa: F401 -- load NPU shared libraries before the extension
    from vllm import envs as vllm_envs

    # Both forks register global pybind11 types. Do not load two extensions
    # into one process, even if the other package also targets NPU.
    if "deep_gemm" in sys.modules:
        raise RuntimeError("An external deep_gemm is already loaded; the bundled Ascend backend is required")
    if not os.environ.get("DG_JIT_CACHE_DIR") and not os.environ.get("DJ_JIT_CACHE_DIR"):
        cache_dir = Path(vllm_envs.VLLM_CACHE_ROOT) / "deep_gemm" / "ascend"
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["DG_JIT_CACHE_DIR"] = str(cache_dir)
    try:
        module = importlib.import_module(_BUNDLED)
    except ModuleNotFoundError as exc:
        if exc.name == "tilelang":
            raise RuntimeError("Install vllm-ascend[deepgemm] to provide DeepGEMM's TileLang dependency.") from exc
        if exc.name is None or not _BUNDLED.startswith(exc.name):
            raise
        raise RuntimeError(
            "Ascend DeepGEMM was not built. Reinstall vLLM Ascend with its Ascend 950 native backend."
        ) from exc
    logger.info("Loaded bundled NPU DeepGEMM %s from %s", module.__version__, module.__file__)
    return module


@contextmanager
def compile_deepgemm_kernels(device):
    """Fill the cross-worker disk cache without real activations or NPU launches."""
    import torch
    from filelock import FileLock

    dg = load_deepgemm()
    cache_root = Path(os.environ.get("DG_JIT_CACHE_DIR") or os.environ["DJ_JIT_CACHE_DIR"])
    with torch.npu.device(device), FileLock(cache_root / "v41-kernel-precompile.lock"):
        previous = dg._C.get_dry_run()
        try:
            dg._C.set_dry_run(True)
            with torch.device("meta"):
                yield dg
        finally:
            dg._C.set_dry_run(previous)
