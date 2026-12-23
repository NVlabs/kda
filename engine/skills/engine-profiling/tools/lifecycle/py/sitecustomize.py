# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Measurement-only compile / load hooks for a serving process (never ship it). Put this directory first on PYTHONPATH;
# active only when JITPROBE_DIR is set; every hook is fail-safe; chains to any other sitecustomize.py on sys.path.
# Logs JSON lines to $JITPROBE_DIR/py.<pid>.log with time.time_ns() stamps (same clock as the CUPTI probe):
#   triton_compile (JITFunction._do_compile: name, specialization key, duration, call site), triton_load (CompiledKernel
#   module load), triton_autotune, nvrtc (cuda.bindings.nvrtc compile), spawn / spawn_end (every subprocess, e.g. ptxas / nvcc /
#   ninja), graph_capture_begin / _end (torch CUDAGraph), tvm_ffi_load / tvm_ffi_build, cute_compile, flashinfer_jit,
#   tilelang_compile, dynamo_compile; with JITPROBE_GEMM=1 also the first call of every torch.mm / F.linear shape (gemm).
# Hook targets are by module / attribute name (Triton 3.x JITFunction._do_compile, CompiledKernel._init_handles,
# Autotuner.run, ...): check them against your installed versions. A module whose patch raises logs patch_err, but an
# optional method that is simply missing is skipped silently (the module still logs "patched"): check that the events
# you expect actually appear. Subprocesses are seen only when started through subprocess.Popen (use the ps poll too).
# Note: Triton's JITFunction.warmup() compiles but does not load the module (triton_compile without triton_load); the
# first real launch still pays cuModuleLoadData and waits for queued GPU work.
import os
import sys

_DIR = os.environ.get("JITPROBE_DIR")


def _chain_original():
    here = os.path.dirname(os.path.abspath(__file__))
    for p in sys.path:
        try:
            if not p or os.path.abspath(p) == here:
                continue
            f = os.path.join(p, "sitecustomize.py")
            if os.path.isfile(f):
                code = compile(open(f).read(), f, "exec")
                exec(code, {"__name__": "sitecustomize_orig", "__file__": f})
                return
        except Exception:
            return


if _DIR:
    try:
        import importlib.abc
        import json
        import threading
        import time

        _lock = threading.Lock()
        _fh = [None, None]  # (pid, file)

        def _log(kind, **kw):
            try:
                rec = {"t": time.time_ns(), "pid": os.getpid(), "tid": threading.get_native_id(), "k": kind}
                rec.update(kw)
                line = json.dumps(rec, default=str) + "\n"
                with _lock:
                    if _fh[0] != os.getpid():
                        _fh[1] = open(os.path.join(_DIR, f"py.{os.getpid()}.log"), "a", buffering=1)
                        _fh[0] = os.getpid()
                    _fh[1].write(line)
            except Exception:
                pass

        _SKIP = ("/triton/", "/sitecustomize.py", "/subprocess.py", "/importlib/", "/functools.py", "/contextlib.py", "/torch/utils/_contextlib.py")

        def _stack(n=8):
            out = []
            try:
                f = sys._getframe(2)
                while f is not None and len(out) < n:
                    fn = f.f_code.co_filename
                    if not any(s in fn for s in _SKIP):
                        i = fn.find("/sglang/")
                        out.append(f"{fn[i + 8:] if i >= 0 else fn}:{f.f_lineno}:{f.f_code.co_name}")
                    f = f.f_back
            except Exception:
                pass
            return out

        def _p_triton_jit(m):
            JF = m.JITFunction
            orig = JF._do_compile

            def _do_compile(self, key, signature, device, constexprs, options, attrs, warmup):
                t0 = time.time_ns()
                try:
                    return orig(self, key, signature, device, constexprs, options, attrs, warmup)
                finally:
                    _log("triton_compile", t0=t0, dur=time.time_ns() - t0, name=self.fn.__qualname__, mod=self.fn.__module__,
                         key=str(key)[:8000], sig=str(signature)[:2000], cexpr=str(constexprs)[:2000], attrs=str(attrs)[:2000],
                         warm=bool(warmup), stack=_stack())

            JF._do_compile = _do_compile

        def _p_triton_compiler(m):
            CK = m.CompiledKernel
            orig = CK._init_handles

            def _init_handles(self):
                if getattr(self, "module", None) is not None:
                    return orig(self)
                t0 = time.time_ns()
                try:
                    return orig(self)
                finally:
                    _log("triton_load", t0=t0, dur=time.time_ns() - t0, name=getattr(self, "name", "?"), hash=getattr(self, "hash", "?"))

            CK._init_handles = _init_handles

        def _p_autotuner(m):
            A = m.Autotuner
            orig = A.run

            def run(self, *a, **kw):
                n0 = len(getattr(self, "cache", {}) or {})
                t0 = time.time_ns()
                r = orig(self, *a, **kw)
                n1 = len(getattr(self, "cache", {}) or {})
                if n1 != n0:
                    fn = getattr(self, "fn", None)
                    _log("triton_autotune", t0=t0, dur=time.time_ns() - t0, name=getattr(getattr(fn, "fn", fn), "__qualname__", str(fn)),
                         nkeys=n1, stack=_stack())
                return r

            A.run = run

        def _p_nvrtc(m):
            oc, ocp, names = m.nvrtcCompileProgram, m.nvrtcCreateProgram, {}

            def nvrtcCreateProgram(src, name, *a, **kw):
                r = ocp(src, name, *a, **kw)
                try:
                    names[id(r[1])] = name.decode() if isinstance(name, bytes) else str(name)
                except Exception:
                    pass
                return r

            def nvrtcCompileProgram(prog, *a, **kw):
                t0 = time.time_ns()
                try:
                    return oc(prog, *a, **kw)
                finally:
                    _log("nvrtc", t0=t0, dur=time.time_ns() - t0, name=names.get(id(prog), "?"), stack=_stack())

            m.nvrtcCreateProgram, m.nvrtcCompileProgram = nvrtcCreateProgram, nvrtcCompileProgram

        def _p_graphs(m):
            G = m.CUDAGraph
            ob, oe = G.capture_begin, G.capture_end

            def capture_begin(self, *a, **kw):
                self._jp_t0 = time.time_ns()
                _log("graph_capture_begin", stack=_stack(6))
                return ob(self, *a, **kw)

            def capture_end(self, *a, **kw):
                r = oe(self, *a, **kw)
                t0 = getattr(self, "_jp_t0", 0)
                _log("graph_capture_end", t0=t0, dur=time.time_ns() - t0)
                return r

            G.capture_begin, G.capture_end = capture_begin, capture_end

        def _wrap_fn(mod, attr, kind, argf=None):
            orig = getattr(mod, attr, None)
            if orig is None or getattr(orig, "_jp", False):
                return

            def w(*a, **kw):
                t0 = time.time_ns()
                try:
                    return orig(*a, **kw)
                finally:
                    extra = {}
                    try:
                        if argf:
                            extra = argf(a, kw)
                    except Exception:
                        pass
                    _log(kind, t0=t0, dur=time.time_ns() - t0, fn=attr, stack=_stack(), **extra)

            w._jp = True
            setattr(mod, attr, w)

        def _p_tvm_module(m):
            _wrap_fn(m, "load_module", "tvm_ffi_load", lambda a, kw: {"path": str(a[0] if a else kw.get("path"))[-200:]})

        def _p_tvm_ext(m):
            for nm in ("build_inline", "load_inline", "build", "load"):
                _wrap_fn(m, nm, "tvm_ffi_build", lambda a, kw: {"what": str(kw.get("name") or (a[0] if a else ""))[:120]})

        def _p_cute(m):
            orig = getattr(m, "compile", None)
            if orig is None:
                return

            class _C:
                def __call__(self, *a, **kw):
                    t0 = time.time_ns()
                    try:
                        return orig(*a, **kw)
                    finally:
                        what = ""
                        try:
                            f = a[0]
                            what = getattr(f, "__qualname__", None) or type(f).__qualname__
                        except Exception:
                            pass
                        _log("cute_compile", t0=t0, dur=time.time_ns() - t0, what=what, stack=_stack())

                def __getitem__(self, k):
                    return orig[k]

                def __getattr__(self, k):
                    return getattr(orig, k)

            m.compile = _C()

        def _p_fi(m):
            for cls in ("JitSpec", "JitSpecNvcc"):
                C = getattr(m, cls, None)
                if C is None:
                    continue
                for meth in ("build", "load", "build_and_load"):
                    o = C.__dict__.get(meth)
                    if o is None:
                        continue

                    def mk(o=o, meth=meth, cls=cls):
                        def w(self, *a, **kw):
                            t0 = time.time_ns()
                            try:
                                return o(self, *a, **kw)
                            finally:
                                _log("flashinfer_jit", t0=t0, dur=time.time_ns() - t0, fn=f"{cls}.{meth}", name=getattr(self, "name", "?"), stack=_stack(4))
                        return w

                    setattr(C, meth, mk())

        def _p_tilelang(m):
            _wrap_fn(m, "compile", "tilelang_compile")

        def _p_dynamo(m):
            try:
                from torch._dynamo.callback import callback_handler

                st = {}

                def s(*a, **kw):
                    st[threading.get_native_id()] = time.time_ns()

                def e(*a, **kw):
                    t0 = st.pop(threading.get_native_id(), 0)
                    _log("dynamo_compile", t0=t0, dur=time.time_ns() - t0, stack=_stack())

                callback_handler.register_start_callback(s)
                callback_handler.register_end_callback(e)
            except Exception as ex:
                _log("patch_err", mod="torch._dynamo", err=repr(ex))

        def _p_torch(m):
            if os.environ.get("JITPROBE_GEMM") != "1":  # off by default: wrapping torch ops can disturb inductor / dynamo
                return
            import functools
            import torch.nn.functional as F

            try:
                from torch.compiler import is_compiling as isc
            except Exception:
                isc = lambda: False  # noqa: E731
            seen = set()

            def mk(mod, name):
                orig = getattr(mod, name, None)
                if orig is None or getattr(orig, "_jp", False):
                    return

                @functools.wraps(orig)
                def w(*a, **kw):
                    if isc():
                        return orig(*a, **kw)
                    t0 = time.perf_counter_ns()
                    r = orig(*a, **kw)
                    dt = time.perf_counter_ns() - t0
                    try:
                        k = (name, tuple(tuple(x.shape) for x in a[:3] if hasattr(x, "shape")), getattr(a[0], "dtype", None))
                        first = k not in seen
                        if first:
                            seen.add(k)
                        if first or dt > 2000000:
                            _log("gemm", t0=time.time_ns() - dt, dur=dt, fn=name, shapes=k[1], first=first,
                                 cap=bool(m.cuda.is_current_stream_capturing()), stack=_stack(4))
                    except Exception:
                        pass
                    return r

                w._jp = True
                setattr(mod, name, w)

            mk(m, "mm")
            mk(F, "linear")

        _PATCH = {
            "torch": _p_torch,
            "triton.runtime.jit": _p_triton_jit,
            "triton.compiler.compiler": _p_triton_compiler,
            "triton.runtime.autotuner": _p_autotuner,
            "cuda.bindings.nvrtc": _p_nvrtc,
            "torch.cuda.graphs": _p_graphs,
            "tvm_ffi.module": _p_tvm_module,
            "tvm_ffi.cpp.extension": _p_tvm_ext,
            "cutlass.cute": _p_cute,
            "flashinfer.jit.core": _p_fi,
            "tilelang": _p_tilelang,
            "torch._dynamo": _p_dynamo,
        }
        _done = set()

        class _Finder(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path, target=None):
                if name not in _PATCH or name in _done:
                    return None
                spec = None
                for f in sys.meta_path:
                    if f is self or not hasattr(f, "find_spec"):
                        continue
                    try:
                        spec = f.find_spec(name, path, target)
                    except Exception:
                        spec = None
                    if spec is not None:
                        break
                if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
                    return spec
                orig_exec = spec.loader.exec_module

                def exec_module(module, _o=orig_exec, _n=name):
                    _o(module)
                    if _n in _done:
                        return
                    _done.add(_n)
                    try:
                        _PATCH[_n](module)
                        _log("patched", mod=_n)
                    except Exception as ex:
                        _log("patch_err", mod=_n, err=repr(ex))

                spec.loader.exec_module = exec_module
                return spec

        sys.meta_path.insert(0, _Finder())

        import subprocess as _sp

        _P = _sp.Popen
        _oexec, _owait = _P._execute_child, _P.wait

        def _execute_child(self, args, executable, *a, **kw):
            self._jp_t0 = time.time_ns()
            r = _oexec(self, args, executable, *a, **kw)
            try:
                argv = [args] if isinstance(args, (str, bytes)) else list(args)
                _log("spawn", child=self.pid, argv=[str(x)[:300] for x in argv[:8]], stack=_stack(6))
            except Exception:
                pass
            return r

        def _wait(self, *a, **kw):
            r = _owait(self, *a, **kw)
            try:
                if self.returncode is not None and not getattr(self, "_jp_done", False):
                    self._jp_done = True
                    t0 = getattr(self, "_jp_t0", 0)
                    _log("spawn_end", child=self.pid, rc=self.returncode, t0=t0, dur=time.time_ns() - t0)
            except Exception:
                pass
            return r

        _P._execute_child, _P.wait = _execute_child, _wait
        _log("start", argv=sys.argv[:4], exe=sys.executable)
    except Exception as _ex:  # never break the engine
        try:
            sys.stderr.write(f"[jitprobe] sitecustomize disabled: {_ex!r}\n")
        except Exception:
            pass

# post-startup GEMM shape recorder (gemmlog.py next to this file), active only with GEMMLOG_DIR; installs after $GEMMLOG_DIR/go
if os.environ.get("GEMMLOG_DIR"):
    try:
        _g = {"__name__": "gemmlog", "__file__": os.path.join(os.path.dirname(os.path.abspath(__file__)), "gemmlog.py")}
        exec(compile(open(_g["__file__"]).read(), _g["__file__"], "exec"), _g)
    except Exception as _ex:
        try:
            sys.stderr.write(f"[jitprobe] gemmlog disabled: {_ex!r}\n")
        except Exception:
            pass

_chain_original()
