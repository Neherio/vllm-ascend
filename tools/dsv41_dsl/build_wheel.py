# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Export the two Ascend 950 Decode kernels to a platform wheel. No NPU or model weights are required."""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import sysconfig
import tempfile
from pathlib import Path

from wheel.wheelfile import WheelFile

TOOLS = Path(__file__).resolve().parent
SOURCES = TOOLS.parents[1] / "vllm_ascend" / "attention" / "dsv41_dsl"
PACKAGE = "dsv41_dsl_kernels"
BUCKETS = (96, 128, 192, 256)
EXPORTS = (
    ("prolog_q_rope", "prolog_rope.py", "compile_prolog_rope"),
    ("epilogue_rope_quant", "epilogue.py", "compile_epilogue"),
)


def import_source(filename):
    """Load the two compiler sources without importing vLLM or initializing any worker."""
    name = f"_dsv41_build_{filename.stem}"
    spec = importlib.util.spec_from_file_location(name, filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def build_wheel(output):
    os.environ["CANNBOTDSL_NPU_ARCH"] = "dav-3510"
    import cannbotdsl

    runtime = (TOOLS / PACKAGE / "__init__.py").read_bytes()
    inputs = hashlib.sha256(runtime + cannbotdsl.__version__.encode() + Path(__file__).read_bytes())
    manifest = {"cannbotdsl_version": cannbotdsl.__version__, "target": "dav-3510", "operators": {}}
    platform = sysconfig.get_platform().replace("-", "_").replace(".", "_")
    tag = f"py3-none-{platform}"

    output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as staging:
        root = Path(staging)
        package = root / PACKAGE
        native = package / "native"
        native.mkdir(parents=True)
        (package / "__init__.py").write_bytes(runtime)
        for operator, filename, symbol in EXPORTS:
            source = SOURCES / filename
            inputs.update(source.read_bytes())
            compile_provider = getattr(import_source(source), symbol)
            manifest["operators"][operator] = variants = {}
            for rows in BUCKETS:
                destination = native / f"{operator}_{rows}.so"
                with compile_provider(rows) as compiled:
                    compiled.save(str(destination))
                variants[str(rows)] = destination.relative_to(package).as_posix()
                print(f"Built {operator} M{rows}", flush=True)
        (package / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        version = f"0.1.0+{inputs.hexdigest()[:12]}"
        info = root / f"{PACKAGE}-{version}.dist-info"
        info.mkdir()
        licenses = info / "licenses"
        licenses.mkdir()
        (licenses / "LICENSE.cannbot-dsl").write_bytes((SOURCES / "LICENSE.cannbot-dsl").read_bytes())
        (licenses / "LICENSE").write_bytes((TOOLS.parents[1] / "LICENSE").read_bytes())
        (info / "WHEEL").write_text(
            f"Wheel-Version: 1.0\nGenerator: vllm-ascend\nRoot-Is-Purelib: false\nTag: {tag}\n", encoding="utf-8"
        )
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: dsv41-dsl-kernels\nVersion: {version}\n"
            "Summary: Precompiled DeepSeek V4.1 Decode kernels for Ascend 950\n",
            encoding="utf-8",
        )
        destination = output / f"{PACKAGE}-{version}-{tag}.whl"
        # Write the RECORD and hash entries through the wheel project's implementation.
        with WheelFile(destination, "w") as wheel:
            wheel.write_files(str(root))
    print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build_wheel(parser.parse_args().output)
