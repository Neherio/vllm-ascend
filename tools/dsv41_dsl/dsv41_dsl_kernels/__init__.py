# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Load Ascend 950 precompiled Decode kernels for this installation."""

import json
from functools import cache
from pathlib import Path


@cache
def _manifest():
    return json.loads(Path(__file__).with_name("manifest.json").read_text(encoding="utf-8"))


@cache
def load(operator: str, rows: int):
    """Return the provider for this row count. An unsupported SDK or shape uses the caller's fallback."""
    manifest = _manifest()
    filename = manifest["operators"].get(operator, {}).get(str(rows))
    if filename is None:
        return None
    try:
        import cannbotdsl
    except ModuleNotFoundError as exc:
        if exc.name == "cannbotdsl":
            return None
        raise
    if cannbotdsl.__version__ != manifest["cannbotdsl_version"]:
        return None
    from cannbotdsl.ops.info import get_platform_info

    platform = get_platform_info()
    if not platform.available or platform.npu_arch != manifest["target"]:
        return None
    return cannbotdsl.load(str(Path(__file__).parent / filename))
