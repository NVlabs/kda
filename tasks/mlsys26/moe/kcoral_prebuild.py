# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build FlashInfer's FP8 routing module for the worker without loading CUDA."""

import os
import re
import sys


def main(target: str) -> None:
    arch = re.fullmatch(r"sm_(\d+)(\d)([af]?)", target)
    if not arch:
        raise ValueError(f"Unsupported worker target {target!r}")
    major, minor, suffix = arch.groups()
    os.environ["FLASHINFER_CUDA_ARCH_LIST"] = f"{major}.{minor}{suffix}"
    from flashinfer.jit.fused_moe import gen_trtllm_gen_fused_moe_sm100_module

    spec = gen_trtllm_gen_fused_moe_sm100_module()
    if not spec.is_aot:
        spec.build(verbose=False)


if __name__ == "__main__":
    main(sys.argv[1])
