# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""kcap: count, and optionally dump, the calls at an engine's patch points, CUDA graphs included.

Measurement only. A hook never changes a call's arguments or result; an error inside kcap is counted and swallowed.

Graphs. A Python function runs while a CUDA graph is captured, not when it is replayed. kcap records, per captured
graph, the calls (point, key) its capture made, and counts each graph's replays: calls per key = eager calls +
sum over graphs of replays x calls in that graph. The engine as served, graphs on, thus gives exact calls per shape.
Dumps and data properties need the Python call, so they come from a second pass with graphs off (KCAP_DUMP=1).

Activation (README.md): put this directory on PYTHONPATH, set KCAP_SPEC (spec file) and KCAP_DIR (output folder);
sitecustomize.py calls install() in every Python process, and each target is patched as soon as its module loads.
The spec's "on_import" entries call a function with a module once it loads (a step recorder, for example).
"""

from __future__ import annotations

import atexit
import functools
import importlib
import importlib.abc
import inspect
import json
import os
import sys
import threading
import time
from collections import defaultdict

VERSION = 1
MAX_KEYS = 20000  # distinct keys per point; beyond it calls go to "__overflow__"

_spec: dict = {}
_dir: str | None = None
_dump_on = False
_lock = threading.RLock()
_tls = threading.local()
_state: dict = {}
_pending: dict[str, list] = defaultdict(list)  # module name -> [(point, attr path, cfg)]
_installed = False


def _reset():
    _state.clear()
    _state.update(
        open=False, opened_at=None, window_s=0.0, windows=[], next_gid=0, seq=0, last_flush=0.0,
        eager=defaultdict(lambda: defaultdict(int)),
        graph_calls=defaultdict(lambda: defaultdict(lambda: defaultdict(int))),
        replays=defaultdict(int),
        props=defaultdict(lambda: defaultdict(lambda: defaultdict(int))),
        kept=defaultdict(int), bytes=defaultdict(int), shared=set(), errors=defaultdict(int), patched=[],
    )


_reset()


# ---------------------------------------------------------------- helpers

def _err(where):
    with _lock:
        _state["errors"][where] += 1


def _load(ref):
    """'module:attr.attr' -> object (None for None)."""
    if not ref:
        return None
    mod, _, attr = ref.partition(":")
    obj = importlib.import_module(mod)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def _stack():
    st = getattr(_tls, "stack", None)
    if st is None:
        st = _tls.stack = []
    return st


def _is_tensor(v):
    t = sys.modules.get("torch")
    return t is not None and isinstance(v, t.Tensor)


def _small(v):
    return v is None or isinstance(v, (bool, int, str)) or (isinstance(v, float))


def default_key(bound: dict) -> dict:
    """Shapes and dtypes of tensor arguments, and small scalar arguments; other objects are left out."""
    k = {}
    for name, v in bound.items():
        if name in ("self", "cls"):
            continue
        if _is_tensor(v):
            k[name] = list(v.shape)
            k[name + ":dtype"] = str(v.dtype).replace("torch.", "")
        elif _small(v):
            k[name] = round(v, 6) if isinstance(v, float) else v
        elif isinstance(v, (tuple, list)) and len(v) <= 16 and all(_small(x) for x in v):
            k[name] = list(v)
    return k


def _p2(n):
    return n if n <= 1 else 1 << (int(n) - 1).bit_length()


def quota_key(key: dict) -> str:
    """The key dumps are counted under: every int in it rounded up to a power of 2. In the eager pass a prefill has
    its true length, so nearly every call is a new key; a quota per exact key would dump them all."""
    def r(v):
        if isinstance(v, bool) or not isinstance(v, (int, list)):
            return v
        return [r(x) for x in v] if isinstance(v, list) else _p2(v)

    return _key_json({k: r(v) for k, v in key.items()})


def _key_json(d) -> str:
    return json.dumps(d, sort_keys=True, separators=(",", ":"), default=str)


def _rank():
    t = sys.modules.get("torch")
    try:
        if t is not None and t.distributed.is_available() and t.distributed.is_initialized():
            return t.distributed.get_rank()
    except Exception:
        pass
    for v in ("RANK", "LOCAL_RANK"):
        if os.environ.get(v, "").isdigit():
            return int(os.environ[v])
    return None


def _torch_capturing():
    t = sys.modules.get("torch")
    try:
        return t is not None and t.cuda.is_available() and t.cuda.is_current_stream_capturing()
    except Exception:
        return False


# ---------------------------------------------------------------- dumps

def _savable(t):
    """CPU copy in a dtype safetensors stores; returns (tensor, original dtype name)."""
    import torch

    name = str(t.dtype).replace("torch.", "")
    c = t.detach().to("cpu", copy=True).contiguous()
    if name in ("float4_e2m1fn_x2", "float8_e8m0fnu"):
        c = c.view(torch.uint8)
    return c, name


def _tensors_of(name, v, depth=0):
    """Tensors in an argument: itself, or the fields of a named tuple, tuple, list or dataclass (two levels)."""
    import dataclasses

    if _is_tensor(v):
        yield name, v
    elif depth < 2 and isinstance(v, tuple) and hasattr(v, "_fields"):
        for f in v._fields:
            yield from _tensors_of(f"{name}.{f}", getattr(v, f), depth + 1)
    elif depth < 2 and isinstance(v, (tuple, list)) and len(v) <= 64:
        for i, x in enumerate(v):
            yield from _tensors_of(f"{name}.{i}", x, depth + 1)
    elif depth < 2 and dataclasses.is_dataclass(v) and not isinstance(v, type):
        for f in dataclasses.fields(v):
            yield from _tensors_of(f"{name}.{f.name}", getattr(v, f.name, None), depth + 1)


def _default_inputs(bound, cfg):
    """Tensor arguments (and the tensor fields of tuple / dataclass arguments) to dump. Shared, written once and
    referenced by later dumps: `self_attrs` named in the spec and nn.Parameters (weights, read only: written once per
    storage), and any other tensor of at least `shared_min_bytes` (copied before the call and written once per
    content, so a buffer the call updates in place is stored as it was when the call began)."""
    import torch

    out, shared = {}, {}
    limit = int(cfg.get("max_bytes", 1 << 28))
    items = [kv for n, v in bound.items() if n not in ("self", "cls") for kv in _tensors_of(n, v)]
    owner = bound.get("self")
    for a in cfg.get("self_attrs", []):
        v = getattr(owner, a, None)
        if _is_tensor(v):
            items.append(("self." + a, v))
    big = int(cfg.get("shared_min_bytes", 1 << 20))
    for name, v in items:
        nbytes = v.numel() * v.element_size()
        if nbytes > limit:
            shared[name] = {"skipped": "over max_bytes", "shape": list(v.shape), "dtype": str(v.dtype)}
        elif isinstance(v, torch.nn.Parameter) or name.startswith("self.") or nbytes >= big:
            shared[name] = v  # written once per content: weights left as plain tensors, rope caches
        else:
            out[name] = v
    return out, shared


def _is_weight(name, t):
    import torch

    return isinstance(t, torch.nn.Parameter) or name.startswith("self.")


def _snapshot_shared(shared):
    """Before the call: weights are kept by reference (read only; written after the call, once per storage); every
    other shared tensor is copied to the host now and named by a digest of its contents, shape and dtype."""
    import hashlib

    snap = {}
    for name, t in shared.items():
        if isinstance(t, dict) or _is_weight(name, t):
            snap[name] = t
            continue
        c, dt = _savable(t)
        h = hashlib.sha1(f"{list(c.shape)}|{dt}|".encode())
        h.update(c.reshape(-1).view(__import__("torch").uint8).numpy().tobytes())
        snap[name] = (c, dt, h.hexdigest()[:24])
    return snap


def _fingerprint(t):
    """A weight's name: storage, shape, dtype and a checksum of the contents (weights are read only, so the storage
    and the checksum identify it; other shared tensors are named by a full digest, `_snapshot_shared`)."""
    import torch

    flat = t.detach().reshape(-1)
    if flat.dtype.itemsize in (1, 2, 4, 8) and flat.is_contiguous():
        ints = flat.view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[flat.dtype.itemsize])
        idx = torch.arange(ints.numel(), device=ints.device, dtype=torch.int64) % 1000003
        csum = int((ints.to(torch.int64) * (idx + 1)).sum().item())
    else:
        csum = int(flat.float().double().sum().item() * 1e6)
    return f"{t.data_ptr():x}_{'x'.join(map(str, t.shape))}_{str(t.dtype)[6:]}_{csum & 0xffffffffffff:x}"


def _default_outputs(bound, out, cfg):
    """The returned tensors ("out", or "out.<i>" / "out.<field>" for tuples) and the `inplace` arguments after the call."""
    res = dict(_tensors_of("out", out))
    for name in cfg.get("inplace", []):
        res.update(_tensors_of(name, bound.get(name)))
    return res


def _write_dump(point, key, cfg, inputs, shared, outputs, props, attrs=None, max_total=float("inf")):
    """Write one dump; False (nothing written) when it would take the point past `max_total_bytes`, counting the
    shared files it adds. A shared file is registered only once it is written, so a failed write is retried."""
    from safetensors.torch import save_file

    with _lock:
        _state["seq"] += 1
        seq = _state["seq"]
    tensors, dtypes, refs, new_shared = {}, {}, {}, {}
    for prefix, group in (("in.", inputs), ("out.", outputs)):
        for name, t in group.items():
            c, dt = _savable(t)
            tensors[prefix + name] = c
            dtypes[prefix + name] = dt
    for name, t in shared.items():
        if isinstance(t, dict):
            refs[name] = t
            continue
        if isinstance(t, tuple):  # (host copy, dtype, digest) from _snapshot_shared
            c, dt, digest = t
            rel = f"shared/{point}/{digest}.safetensors"
        else:  # a weight
            c, dt = None, None
            rel = f"shared/{point}/{_fingerprint(t)}.safetensors"
        refs[name] = rel
        if rel not in _state["shared"] and rel not in new_shared:
            new_shared[rel] = (c, dt) if c is not None else _savable(t)
    need = sum(t.numel() * t.element_size() for t in tensors.values())
    need += sum(c.numel() * c.element_size() for c, _ in new_shared.values())
    with _lock:
        if _state["bytes"][point] + need > max_total:
            return False
        _state["bytes"][point] += need  # reserved; released if a write fails
    try:
        for rel, (c, dt) in new_shared.items():
            os.makedirs(os.path.join(_dir, os.path.dirname(rel)), exist_ok=True)
            save_file({"tensor": c}, os.path.join(_dir, rel), metadata={"dtype": dt})
            with _lock:
                _state["shared"].add(rel)
        rel = f"dumps/{point}/{os.getpid()}_{seq}.safetensors"
        os.makedirs(os.path.join(_dir, os.path.dirname(rel)), exist_ok=True)
        meta = {"point": point, "key": key, "dtypes": dtypes, "shared": refs, "props": props, "rank": _rank(),
                "t": time.time(), "attrs": attrs}
        save_file(tensors, os.path.join(_dir, rel), metadata={"kcap": json.dumps(meta, default=str)})
        with open(os.path.join(_dir, f"dumps/index.{os.getpid()}.jsonl"), "a") as f:
            f.write(json.dumps({"file": rel, **meta}, default=str) + "\n")
    except BaseException:
        with _lock:
            _state["bytes"][point] -= need
        raise
    return True


# ---------------------------------------------------------------- hooks

def _make_hook(point, fn, cfg):
    fns = {}

    def user(name):
        # resolved on first use, not at patch time: the user's module may import the engine module being patched
        if name not in fns:
            fns[name] = _load(cfg.get(name))
        return fns[name]

    quota = int(cfg.get("quota", 4))
    max_total = float(cfg.get("max_total_bytes", 16e9))
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        sig = None

    def bind(args, kwargs):
        if sig is None:
            return {**{f"arg{i}": a for i, a in enumerate(args)}, **kwargs}
        b = sig.bind_partial(*args, **kwargs)
        return dict(b.arguments)

    @functools.wraps(fn)
    def hooked(*args, **kwargs):
        if getattr(_tls, "busy", False):
            return fn(*args, **kwargs)
        st = _stack()
        if not st and not _state["open"]:
            return fn(*args, **kwargs)
        _tls.busy = True
        dump = False
        bound = key = qk = None
        try:
            if not st and _torch_capturing():
                _err("capture_unattributed:" + point)
            else:
                bound = bind(args, kwargs)
                kd = (user("key") or default_key)(bound)
                key = _key_json(kd)
                with _lock:
                    table = _state["graph_calls"][st[-1]][point] if st else _state["eager"][point]
                    if key not in table and len(table) >= MAX_KEYS:
                        key = "__overflow__"
                    table[key] += 1
                    qk = key if cfg.get("quota_by") == "key" else quota_key(kd)
                    if (not st and _dump_on and quota > 0 and _state["kept"][(point, qk)] < quota
                            and _state["bytes"][point] < max_total):
                        _state["kept"][(point, qk)] += 1
                        dump = True
            pre = None
            if dump:
                infn = user("inputs")
                ins, shared = infn(bound) if infn else _default_inputs(bound, cfg)
                pre = ({k: v.detach().clone() for k, v in ins.items()}, _snapshot_shared(shared))
        except Exception:
            _err("hook:" + point)
            if dump:
                with _lock:
                    _state["kept"][(point, qk)] -= 1
            dump = False
        finally:
            _tls.busy = False
        out = fn(*args, **kwargs)
        if key is not None and not st and _dump_on and (dump or cfg.get("props")):
            _tls.busy = True
            try:
                propsfn = user("props")
                props = propsfn(bound, out) if propsfn else None
                if props is not None:
                    with _lock:
                        _state["props"][point][key][_key_json(props)] += 1
                if dump:
                    outfn = user("outputs")
                    outs = outfn(bound, out) if outfn else _default_outputs(bound, out, cfg)
                    owner = bound.get("self")
                    attrs = {a: getattr(owner, a, None) for a in cfg.get("meta_attrs", [])}
                    if not _write_dump(point, key, cfg, pre[0], pre[1], outs, props, attrs, max_total):
                        with _lock:
                            _state["kept"][(point, qk)] -= 1  # over the byte cap: not kept
                        dump = False
            except Exception:
                _err("dump:" + point)
                if dump:
                    with _lock:
                        _state["kept"][(point, qk)] -= 1
            finally:
                _tls.busy = False
        return out

    hooked.__kcap_point__ = point
    return hooked


def _patch(point, module, path, cfg):
    parts = path.split(".")
    owner = module
    for p in parts[:-1]:
        owner = getattr(owner, p)
    name = parts[-1]
    raw = owner.__dict__.get(name, getattr(owner, name)) if isinstance(owner, type) else getattr(owner, name)
    if getattr(raw, "__kcap_point__", None) or getattr(getattr(raw, "__func__", None), "__kcap_point__", None):
        return
    if isinstance(raw, staticmethod):
        new = staticmethod(_make_hook(point, raw.__func__, cfg))
    elif isinstance(raw, classmethod):
        new = classmethod(_make_hook(point, raw.__func__, cfg))
    else:
        new = _make_hook(point, raw, cfg)
    setattr(owner, name, new)
    _state["patched"].append(point)


def _patch_cudagraph(mod):
    C = mod.CUDAGraph
    if getattr(C, "_kcap_patched", False):
        return
    cb, ce, rp = C.capture_begin, C.capture_end, C.replay

    def capture_begin(self, *a, **k):
        with _lock:
            gid = _state["next_gid"]
            _state["next_gid"] += 1
        self._kcap_gid = gid
        st = _stack()
        st.append(gid)
        try:
            return cb(self, *a, **k)
        except BaseException:
            st.pop()
            raise

    def capture_end(self, *a, **k):
        try:
            return ce(self, *a, **k)
        finally:
            st = _stack()
            if st:
                st.pop()

    def replay(self, *a, **k):
        if _state["open"]:
            gid = getattr(self, "_kcap_gid", None)
            if gid is not None:
                with _lock:
                    _state["replays"][gid] += 1
        return rp(self, *a, **k)

    C.capture_begin, C.capture_end, C.replay = capture_begin, capture_end, replay
    C._kcap_patched = True


def _apply(modname):
    mod = sys.modules.get(modname)
    if mod is None:
        return
    for point, path, cfg in _pending.pop(modname, []):
        try:
            if point == "__cudagraph__":
                _patch_cudagraph(mod)
            elif point == "__on_import__":
                _load(path)(mod)
            else:
                _patch(point, mod, path, cfg)
        except Exception as e:
            _err(f"patch:{point}:{type(e).__name__}:{e}")


class _Loader(importlib.abc.Loader):
    def __init__(self, inner, name):
        self.inner, self.name = inner, name

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        _apply(self.name)

    def __getattr__(self, a):
        return getattr(self.inner, a)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in _pending:
            return None
        for f in sys.meta_path:
            if f is self or not hasattr(f, "find_spec"):
                continue
            spec = f.find_spec(name, path, target)
            if spec is not None:
                if spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    spec.loader = _Loader(spec.loader, name)
                return spec
        return None


# ---------------------------------------------------------------- window and output

def _set_open(v):
    closed = False
    with _lock:
        if v and not _state["open"]:
            _state["open"], _state["opened_at"] = True, time.time()
        elif not v and _state["open"]:
            _state["window_s"] += time.time() - _state["opened_at"]
            _state["windows"].append([_state["opened_at"], time.time()])
            _state["open"] = False
            closed = True
    if closed:
        flush()


def _poll(window):
    while True:
        try:
            _set_open(os.path.exists(window))
            if _state["open"] and time.time() - _state["last_flush"] > 5:
                flush()
        except Exception:
            _err("poll")
        time.sleep(0.2)


def counts() -> dict:
    """Snapshot of this process: calls per (point, key), split into graph and eager calls."""
    with _lock:
        tot = defaultdict(lambda: defaultdict(lambda: {"calls": 0, "graph": 0, "eager": 0}))
        for point, keys in _state["eager"].items():
            for key, n in keys.items():
                e = tot[point][key]
                e["calls"] += n
                e["eager"] += n
        graphs = {}
        for gid, pts in _state["graph_calls"].items():
            r = _state["replays"].get(gid, 0)
            graphs[gid] = {"replays": r, "calls": {p: dict(k) for p, k in pts.items()}}
            if not r:
                continue
            for point, keys in pts.items():
                for key, n in keys.items():
                    e = tot[point][key]
                    e["calls"] += r * n
                    e["graph"] += r * n
        win = _state["window_s"] + (time.time() - _state["opened_at"] if _state["open"] else 0.0)
        return {
            "version": VERSION, "pid": os.getpid(), "rank": _rank(), "argv0": (sys.argv or [""])[0],
            "window_s": round(win, 3), "dump": _dump_on, "patched": list(_state["patched"]),
            "windows": _state["windows"] + ([[_state["opened_at"], None]] if _state["open"] else []),
            "points": {p: {k: dict(v) for k, v in keys.items()} for p, keys in tot.items()},
            "props": {p: {k: dict(v) for k, v in keys.items()} for p, keys in _state["props"].items()},
            "graphs": graphs, "errors": dict(_state["errors"]),
        }


def flush():
    if not _dir:
        return
    try:
        data = counts()
        if not data["points"] and not data["graphs"]:
            return  # a process that loaded the targets but never ran them (an HTTP front end)
        path = os.path.join(_dir, f"counts.{os.getpid()}.json")
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, path)
        _state["last_flush"] = time.time()
    except Exception:
        _err("flush")


def _start_thread():
    window = _spec.get("window")
    if window:
        threading.Thread(target=_poll, args=(window,), name="kcap-window", daemon=True).start()
    else:
        _set_open(True)

        def tick():
            while True:
                time.sleep(5)
                flush()

        threading.Thread(target=tick, name="kcap-flush", daemon=True).start()


def _after_fork():
    _reset()
    _start_thread()


def install(spec_path: str | None = None, out_dir: str | None = None):
    """Read the spec and arm every target; safe to call more than once."""
    global _spec, _dir, _dump_on, _installed
    if _installed:
        return
    spec_path = spec_path or os.environ.get("KCAP_SPEC")
    _dir = out_dir or os.environ.get("KCAP_DIR")
    if not spec_path or not _dir:
        return
    with open(spec_path) as f:
        _spec = json.load(f)
    if os.environ.get("KCAP_WINDOW"):
        _spec["window"] = os.environ["KCAP_WINDOW"]
    _dump_on = os.environ.get("KCAP_DUMP", str(_spec.get("dump", 0))) not in ("0", "", "false")
    os.makedirs(_dir, exist_ok=True)
    for point, cfg in _spec.get("points", {}).items():
        mod, _, path = cfg["target"].partition(":")
        _pending[mod].append((point, path, cfg))
    for mod, ref in _spec.get("on_import", {}).items():  # e.g. a step recorder installed when the scheduler loads
        _pending[mod].append(("__on_import__", ref, {}))
    _pending["torch.cuda.graphs"].append(("__cudagraph__", "", {}))
    sys.meta_path.insert(0, _Finder())
    for mod in list(_pending):
        if mod in sys.modules:
            _apply(mod)
    _installed = True
    _start_thread()
    atexit.register(flush)
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=_after_fork)
