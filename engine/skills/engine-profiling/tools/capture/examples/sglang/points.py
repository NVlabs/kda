# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Key and input functions for SGLang patch points whose arguments are engine objects, not only tensors.

kcap's default key keeps tensor shapes and small scalars and drops other objects. A point that takes a
ForwardBatch, a layer or a KV pool needs its own key (what changes the kernel's work) and, for dumps, its own
inputs (the tensors the task's kernel reads, never a whole KV pool). These are examples to copy and adapt.
"""

import math


def _bucket2(n):
    return 0 if n <= 0 else 1 << math.ceil(math.log2(n))


def batch_key(bound):
    """For a call that takes `forward_batch`: step kind, requests, and (eager calls only) the longest context in
    powers of 2. The tensors' shapes are kept as well (kcap.default_key), so graph-bucket padding shows in the key.
    Under graphs the key holds what is fixed per graph; context lengths per replay come from the recorder."""
    import kcap

    k = kcap.default_key(bound)
    fb = bound.get("forward_batch")
    if fb is not None:
        try:
            k["mode"] = fb.forward_mode.name
            k["bs"] = int(fb.batch_size)
            # seq_lens_cpu is on the host already: no device sync
            # per-replay values are fixed at capture: only an eager call's context belongs in the key
            sl = getattr(fb, "seq_lens_cpu", None)
            if sl is not None and len(sl) and not kcap._stack():
                k["ctx_max_p2"] = _bucket2(int(sl.max()))
        except Exception:
            pass
    return k


def topk_props(bound, out):
    """Data property of a routed-MoE call: experts touched (needs the call's top-k ids; syncs, so eager pass only)."""
    ids = bound.get("topk_ids")
    if ids is None:
        to = bound.get("topk_output")
        ids = getattr(to, "topk_ids", None)
    if ids is None:
        return None
    n = int(ids.unique().numel())
    return {"experts_touched_p2": _bucket2(n)}
