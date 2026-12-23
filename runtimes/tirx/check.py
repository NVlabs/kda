# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile a small TIRx-lite kernel for both Blackwell targets without a GPU."""

import argparse
import subprocess
import tempfile
from pathlib import Path

import tirx_kernels
import tirx_kernels.tirx_lite as txl
import tvm_tirx

TARGETS = {(10, 0): "sm_100a", (10, 3): "sm_103a"}


@txl.kernel()
def zero_probe(out: txl.Tensor((32,), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    txl.ptx.st.global_.f32(out.ptr_to([txl.thread_id()]), txl.float32(0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpu", action="store_true", help="also run on the visible GPU"
    )
    args = parser.parse_args()
    root = Path(tirx_kernels.__file__).parent
    exposed = {p.name for p in root.iterdir() if p.name != "__pycache__"}
    if exposed != {"__init__.py", "tirx_lite"}:
        raise RuntimeError(f"Expected only tirx-lite in {root}, got {exposed}")
    if args.gpu:
        import torch

        device = torch.cuda.get_device_capability()
        if device not in TARGETS:
            raise RuntimeError("The GPU check requires a Blackwell SM100 or SM103 GPU")

    for capability, arch in TARGETS.items():
        if args.gpu and device != capability:
            continue
        target = tvm_tirx.target.Target(
            {
                "kind": "cuda",
                "arch": arch,
                "backend_config": {"cuda": {"arch": arch, "compiler": "nvcc"}},
            }
        )
        compiled = zero_probe.compile(target=target)
        if args.gpu:
            out = torch.ones(32, device="cuda", dtype=torch.float32)
            compiled(out)
            torch.testing.assert_close(out, torch.zeros_like(out))
            print(f"TIRx-lite GPU check passed on {arch}")
        else:
            with tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "probe.cu"
                source.write_text(compiled.mod.imports[0].inspect_source("cuda"))
                subprocess.run(
                    ["nvcc", "--cubin", f"-arch={arch}", source, "-o", "probe.cubin"],
                    cwd=tmp,
                    check=True,
                )
            print(f"TIRx-lite compiled a cubin for {arch}")


if __name__ == "__main__":
    main()
