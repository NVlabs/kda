# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Measurement only (never ship it): which eager GEMMs run during inference, with which (N, K, layout) and which M -- the
# input for a cuBLAS(Lt) warm-up sweep (every M that can occur; sweep largest first so the caching allocator does not
# grow step by step). Not imported on its own: sitecustomize.py next to it loads it when GEMMLOG_DIR is set, so py/ must
# be first on PYTHONPATH of the engine process. Installed only after the driver touches $GEMMLOG_DIR/go (i.e. after SGLang
# logs "The server is fired up"), and only if torch is already imported in that process at that moment, so startup /
# graph capture / any torch.compile run untouched. Wraps torch.mm / torch.matmul / torch.addmm / torch.nn.functional.linear; skips calls made while a
# CUDA graph is being captured; aggregates per (fn, other-operand shape + strides, dtypes, call site) the M values seen;
# dumps $GEMMLOG_DIR/gemm_<pid>.json every 20 s.
import os
import threading

D = os.environ.get("GEMMLOG_DIR")


def _install():
    import json
    import sys
    import time

    import torch
    import torch.nn.functional as F

    agg, lock = {}, threading.Lock()
    pid = os.getpid()

    def site():
        f = sys._getframe(2)
        out = []
        while f is not None and len(out) < 2:
            fn = f.f_code.co_filename
            if "sitecustomize" not in fn and "/torch/" not in fn:
                out.append(f"{fn.split('/sglang/')[-1]}:{f.f_lineno}")
            f = f.f_back
        return " < ".join(out)

    def mk(mod, name, mpos):
        orig = getattr(mod, name)

        def w(*a, **kw):
            try:
                if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
                    return orig(*a, **kw)
                x, y = a[mpos], a[mpos + 1]
                m = x.numel() // x.shape[-1] if x.dim() > 1 else 1
                k = (name, tuple(x.shape[1:]), tuple(x.stride()[-1:]), tuple(y.shape), tuple(y.stride()), str(x.dtype), str(y.dtype),
                     str(kw.get("out_dtype", "")), "out" if "out" in kw else "", site())
                with lock:
                    e = agg.get(k)
                    if e is None:
                        agg[k] = e = {"n": 0, "ms": set(), "t_first": time.time()}
                    e["n"] += 1
                    if len(e["ms"]) < 5000:
                        e["ms"].add(m)
            except Exception:
                pass
            return orig(*a, **kw)

        setattr(mod, name, w)

    mk(torch, "mm", 0)
    mk(torch, "matmul", 0)
    mk(torch, "addmm", 1)
    mk(F, "linear", 0)

    def dump():
        while True:
            time.sleep(20)
            with lock:
                rows = [{"key": list(map(str, k)), "n": e["n"], "n_m": len(e["ms"]), "m_min": min(e["ms"]), "m_max": max(e["ms"]),
                         "ms": sorted(e["ms"])[:400], "t_first": e["t_first"]} for k, e in agg.items()]
            if rows:
                tmp = f"{D}/gemm_{pid}.json.tmp"
                json.dump(rows, open(tmp, "w"))
                os.replace(tmp, f"{D}/gemm_{pid}.json")

    threading.Thread(target=dump, daemon=True).start()


def _wait():
    import time

    while not os.path.exists(f"{D}/go"):
        time.sleep(1)
    try:
        if "torch" in __import__("sys").modules:
            _install()
    except Exception as ex:
        open(f"{D}/err_{os.getpid()}.txt", "w").write(repr(ex))


if D:
    threading.Thread(target=_wait, daemon=True).start()
