# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-step recorder for SGLang's scheduler (measurement only: no numerical effect, no host sync).

Installed by kcap when `sglang.srt.managers.scheduler` loads (spec: "on_import"), or by hand with
install(module). Writes <dir>/rec_<pid>.jsonl, dir = $SGL_REC_DIR, or $KCAP_DIR/rec when that is unset.

One row per scheduler step (one call of Scheduler.run_batch):
  step, t (wall clock at launch), mode (forward mode name), bs (requests)
  extend steps: prefix, ext (per request), toks (new tokens); other steps: seq (per request sequence length)
  rid (first 24 characters), in_len, out_len (tokens generated before this step)
  temp, top_p, top_k, min_p: per request, a scalar when all equal (temperature 0 shows as 1.0 with top_k 1)
  run, wait: running and waiting requests at launch
  host_ms: host time of run_batch; gpu_ms: GPU span between two events on the forward stream (under the overlap
  scheduler it includes the idle time before the step's first kernel)
  acc: speculative decoding, accepted draft tokens per request of the step, when its result was processed in time
Checked against SGLang's main branch of 2026-12 (Scheduler.run_batch / process_batch_result,
result.num_correct_drafts_per_req_cpu); field names move between versions, and a failing field is reported in
the row's "err" instead of stopping the server.
"""

import atexit
import json
import os
import threading
import time
from collections import deque

HOLD_S = 2.0
FLUSH_S = 1.0


def _uniform(vals):
    return vals[0] if vals and all(v == vals[0] for v in vals) else vals


def _static(r):
    c = getattr(r, "_rec_static", None)
    if c is None:
        sp = r.sampling_params
        c = (str(r.rid)[:24], len(r.origin_input_ids), round(float(sp.temperature), 4), round(float(sp.top_p), 4),
             int(sp.top_k), round(float(sp.min_p), 4))
        try:
            r._rec_static = c
        except Exception:
            pass
    return c


def install(module):
    import torch

    Scheduler = module.Scheduler
    out = os.environ.get("SGL_REC_DIR") or (os.environ.get("KCAP_DIR") and os.path.join(os.environ["KCAP_DIR"], "rec"))
    if not out or getattr(Scheduler, "_rec_installed", False):
        return
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"rec_{os.getpid()}.jsonl")
    lock = threading.RLock()
    pending, rows, acc_by_step = deque(), [], {}
    state = {"n": 0, "last": time.time()}
    orig_run, orig_pbr = Scheduler.run_batch, Scheduler.process_batch_result

    def meta(self, batch, step):
        m = {"step": step}
        try:
            mode = batch.forward_mode
            m["mode"] = mode.name if mode is not None else None
            reqs = batch.reqs or []
            m["bs"] = len(reqs)
            if mode is not None and mode.is_extend():
                m["prefix"] = [int(x) for x in (batch.prefix_lens or [])]
                m["ext"] = [int(x) for x in (batch.extend_lens or [])]
                m["toks"] = int(batch.extend_num_tokens or 0)
            else:
                m["seq"] = [int(r.seqlen) for r in reqs]
            cs = [_static(r) for r in reqs]
            m["rid"], m["in_len"] = [c[0] for c in cs], [c[1] for c in cs]
            for i, k in enumerate(("temp", "top_p", "top_k", "min_p")):
                m[k] = _uniform([c[2 + i] for c in cs])
            m["out_len"] = [len(r.output_ids) for r in reqs]
        except Exception as e:
            m["err"] = repr(e)[:200]
        try:
            m["run"], m["wait"] = len(self.running_batch.reqs), len(self.waiting_queue)
        except Exception:
            pass
        return m

    def drain(force=False):
        ready = []
        with lock:
            while pending and (force or pending[0][2].query()):
                m, e0, e1, t0, th = pending.popleft()
                if force:
                    e1.synchronize()
                m.update(gpu_ms=e0.elapsed_time(e1), t=t0, host_ms=th, _done=time.time())
                rows.append(m)
            now = time.time()
            if rows and (force or len(rows) >= 500 or now - state["last"] > FLUSH_S):
                for r in rows:
                    if "acc" not in r and r["step"] in acc_by_step:
                        r["acc"] = acc_by_step.pop(r["step"])
                n = 0
                for r in rows:  # a decode row waits up to HOLD_S for its accepted counts
                    if not force and r.get("mode") == "DECODE" and "acc" not in r and now - r["_done"] < HOLD_S:
                        break
                    n += 1
                ready, rows[:n] = rows[:n], []
                state["last"] = now
            if len(acc_by_step) > 8192:
                for k in sorted(acc_by_step)[: len(acc_by_step) // 2]:
                    acc_by_step.pop(k, None)
        if ready:
            with open(path, "a") as f:
                f.write("".join(json.dumps({k: v for k, v in r.items() if k != "_done"}) + "\n" for r in ready))

    def run_batch(self, batch, *args, **kwargs):
        step = state["n"]
        state["n"] += 1
        m = meta(self, batch, step)
        try:
            s = self.tp_worker.model_runner.forward_stream
        except Exception:
            s = torch.cuda.current_stream()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(s)
        t0, h0 = time.time(), time.perf_counter()
        result = None
        try:
            result = orig_run(self, batch, *args, **kwargs)
            return result
        finally:
            e1.record(s)
            with lock:
                pending.append((m, e0, e1, t0, (time.perf_counter() - h0) * 1e3))
            try:
                if result is not None:
                    result._rec_step = step
            except Exception:
                pass
            try:
                drain()
            except Exception:
                pass

    def process_batch_result(self, batch, result, *args, **kwargs):
        res = orig_pbr(self, batch, result, *args, **kwargs)
        try:
            step, acc = getattr(result, "_rec_step", None), getattr(result, "num_correct_drafts_per_req_cpu", None)
            if step is not None and acc is not None:
                with lock:
                    acc_by_step[step] = [int(x) for x in acc]
        except Exception:
            pass
        return res

    def flusher():
        while True:
            time.sleep(FLUSH_S)
            try:
                drain()
            except Exception:
                pass

    Scheduler.run_batch, Scheduler.process_batch_result = run_batch, process_batch_result
    Scheduler._rec_installed = True
    threading.Thread(target=flusher, name="sgl-rec", daemon=True).start()
    atexit.register(lambda: drain(force=True))
