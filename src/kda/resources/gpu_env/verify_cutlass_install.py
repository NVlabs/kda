#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify that the locked CUTLASS-DSL CUDA 13 overlay is internally coherent.

The base and cu13 wheels intentionally own many of the same paths.  A normal
package dependency check cannot detect a partially overlaid environment, so we
verify the ABI-critical files against the cu13 wheel RECORD as well as the
Python/native API signatures that failed in previous workspaces.
"""

from __future__ import annotations

import base64
import hashlib
import inspect
import os
import sys
import traceback
from importlib import metadata
from pathlib import Path

EXPECTED_VERSIONS = {
    "torch": "2.12.1+cu130",
    "flashinfer-python": "0.6.13",
    "nvidia-cutlass-dsl": "4.6.0",
    "nvidia-cutlass-dsl-libs-base": "4.6.0",
    "nvidia-cutlass-dsl-libs-cu13": "4.6.0",
    "triton": "3.7.1",
}


def _critical_cu13_files(distribution) -> list:
    """The cu13 wheel's ABI-critical, cu13-specific payload.

    In CuTe-DSL 4.6 the packaging split: the generated ``*_ops_gen.py`` wrappers
    moved to the shared ``-libs-base`` wheel, and the cu13 wheel's ABI-critical file
    is the compiled native MLIR extension ``_cutlass_ir.cu13.*.so`` plus its cu13
    runtime ``libcute_dsl_runtime.so``. Verifying their RECORD hashes still catches a
    partial base→cu13 overlay (the reason cu13 must be reinstalled last).
    """
    files = list(distribution.files or [])

    def is_critical(path) -> bool:
        value = str(path)
        return value.endswith(".so") and (
            "_cutlass_ir.cu13" in value
            or value.endswith("/cu13/lib/libcute_dsl_runtime.so")
        )

    critical = [path for path in files if is_critical(path)]
    if len(critical) != 2:
        raise RuntimeError(
            f"Expected the cu13 _cutlass_ir extension + runtime .so, found: "
            f"{[str(c) for c in critical]}"
        )
    return critical


def _verify_record_hash(distribution, package_path) -> None:
    expected = package_path.hash
    if expected is None:
        raise RuntimeError(f"Missing RECORD hash for {package_path}")

    path = Path(distribution.locate_file(package_path))
    digest = hashlib.new(expected.mode)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = base64.urlsafe_b64encode(digest.digest()).decode().rstrip("=")
    if actual != expected.value:
        raise RuntimeError(
            f"CUDA 13 overlay mismatch for {package_path}; "
            "reinstall the cu13 wheel last"
        )


def verify() -> None:
    for name, expected in EXPECTED_VERSIONS.items():
        actual = metadata.version(name)
        if actual != expected:
            raise RuntimeError(f"{name}: expected {expected}, found {actual}")

    cu13 = metadata.distribution("nvidia-cutlass-dsl-libs-cu13")
    critical = _critical_cu13_files(cu13)
    for path in critical:
        _verify_record_hash(cu13, path)

    # Import every public stack used by the workspace while remaining CPU-only.
    import cuda.bindings.driver  # noqa: F401
    import cutlass
    import cutlass.cute.nvgpu.tcgen05
    import cutlass.utils.blackwell_helpers
    import flashinfer  # noqa: F401
    import torch
    import triton  # noqa: F401
    from cutlass._mlir import ir
    from cutlass._mlir.dialects import llvm

    opview_doc = ir.OpView.__init__.__doc__ or ""
    if "name: str" not in opview_doc:
        raise RuntimeError("OpView is missing the generated-operation constructor")
    if "data" not in inspect.signature(llvm.mlir_global_dtors).parameters:
        raise RuntimeError("mlir_global_dtors is missing its CUDA 13 data parameter")

    print("CUTLASS_ENV_OK")
    print(f"  torch={torch.__version__} cuda_runtime={torch.version.cuda}")
    print(
        f"  cutlass={cutlass.__version__ if hasattr(cutlass, '__version__') else '4.6.0'}"
    )
    print("  verified cu13 files:")
    for path in critical:
        print(f"    {path}")


def main() -> None:
    exit_code = 0
    try:
        verify()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        exit_code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()

    # Some cutlass-dsl builds keep compiler workers alive during interpreter
    # teardown. This checker has no cleanup state, so exit deterministically.
    os._exit(exit_code)


if __name__ == "__main__":
    main()
