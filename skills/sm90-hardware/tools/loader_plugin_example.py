# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Example loader plugin for kcheck.py (build / program_key) and pdlcheck.py (pdl_sources / pdl_required).

Copy it, then replace the module paths and entry points with your project's. All names below are placeholders
for a hypothetical package `mypkg` whose kernels are CUDA source strings compiled at runtime with NVRTC through
cuda-python (`from cuda.bindings import nvrtc, driver`).

  kcheck:   python3 -I kcheck.py --package-dir <repo>/python/mypkg --out k/new --loader-module my_plugin.py
  pdlcheck: python3 -I pdlcheck.py --tree <repo>/python --out pdl/new --loader-module my_plugin.py
"""
import hashlib
import os

# ---------------------------------------------------------------------------------------------------------------
# kcheck.py
# ---------------------------------------------------------------------------------------------------------------


def build(ctx):
    """Trigger every NVRTC compile the loaders do. ctx.load imports <pkg>.<rel> from the tree with torch and
    cuda.bindings stubbed; whatever the loader passes to nvrtcCompileProgram is compiled for real and recorded."""
    # A module object that compiles its programs in __init__ (typical "lazy module" pattern).
    if ctx.want("attn", "layers/attention/my_attn_kernels.py"):
        ctx.load("layers/attention/my_attn_kernels.py")._Module(ctx.device)

    # A loader with several entry points; call each one that builds a program.
    if ctx.want("moe", "kernels/moe/my_moe_loader.py"):
        m = ctx.load("kernels/moe/my_moe_loader.py")
        m._Module()
        for fn in ("_plan_function", "_finalize_function"):
            if hasattr(m, fn):
                getattr(m, fn)(0)

    # Many per-shape programs: compile them in parallel (the NVRTC stub is thread-safe).
    if ctx.want("gemv", "kernels/gemm/my_gemv.py"):
        g = ctx.load("kernels/gemm/my_gemv.py")
        ctx.map(lambda key: g._compile(key, ctx.capability), g._KEYS)


def program_key(name, src):
    """Optional. Several programs share one NVRTC name (here: per-shape GEMV variants that differ only in their
    first #define lines): key them by those lines so base and new runs pair the right variants."""
    if name == "gemv.cu":
        return name + "#" + hashlib.sha1(b"\n".join(src.split(b"\n")[:3])).hexdigest()[:12]
    return name


# ---------------------------------------------------------------------------------------------------------------
# pdlcheck.py
# ---------------------------------------------------------------------------------------------------------------
ARCH = ["--gpu-architecture=sm_90a", "-std=c++17"]
_LOOKUPS = []


def pdl_sources(ctx):
    """Yield (label, program_name, source, options) for every program the engine compiles, built the way the
    loader builds it (same source text, same options)."""
    csrc = os.path.join(ctx.tree, "mypkg/kernels/csrc")

    # 1. A source string constant in a Python module, with local #includes inlined.
    attn = os.path.join(ctx.tree, "mypkg/layers/attention/my_attn_kernels.py")
    yield "attn", "attn.cu", ctx.expand_includes(ctx.const(attn, "_SRC"), csrc), ARCH + ["-default-device"]

    # 2. One program per #define value (labels "attn_v[V=0]", "attn_v[V=1]" compare with a baseline label "attn_v").
    for v in (0, 1):
        yield f"attn_v[V={v}]", f"attn_v{v}.cu", f"#define V {v}\n" + ctx.const(attn, "_SRC"), ARCH

    # 3. Run the loader's own source-building code with stubs, so the check compiles exactly what the engine
    #    compiles and records which kernels the host looks up (checked by pdl_required).
    loader = os.path.join(ctx.tree, "mypkg/kernels/moe/my_moe_loader.py")
    built = []

    class _CU:  # stand-in for the loader's helper module
        read_source = staticmethod(lambda n: ctx.expand_includes(open(os.path.join(csrc, n)).read(), csrc))
        function = staticmethod(lambda mod, name, smem=None: _LOOKUPS.append(f"{mod}:{name}"))

    class _Any:  # torch stand-in for whatever __init__ touches after building the sources
        __getattr__ = __call__ = lambda self, *a, **k: self

    ns = ctx.exec_defs(loader, ("_Module", "_helper_src"),
                       {"cu": _CU, "torch": _Any(), "_compile": lambda name, src: built.append((name, src)) or name})
    ns["_Module"]()
    # Optional host-side sanity checks belong here too, e.g. a config table whose bounds must be ascending:
    # b = [c[0] for c in ns.get("_CONFIGS", [])]; assert b == sorted(set(b)), b
    for name, src in built:
        yield name.replace(".cu", ""), name, src, ARCH


def pdl_required(ctx):
    """Kernels the host code looks up by name (labels must match pdl_sources' labels)."""
    return [x.replace(".cu:", ":") for x in _LOOKUPS]
