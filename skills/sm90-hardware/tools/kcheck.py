#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""kcheck.py: build every NVRTC kernel program exactly as the project's Python loaders do (CPU only, no GPU) and dump
per-program SASS + resource usage, to check at the SASS level whether a kernel-source edit changed the generated code.

  python3 -I kcheck.py --package-dir <repo>/python/<pkg> --out <dir> --loader-module my_loaders.py [--only a,b]

How it works
  * torch and cuda.bindings (cuda-python) are replaced by stubs: torch reports an available GPU with the given
    --capability / --sm-count; the driver API is a MagicMock (cuModuleLoadData / cuModuleGetFunction /
    cuFuncSetAttribute return success); the nvrtc API forwards every call to the local libnvrtc and records each
    cubin the loader asks for (nvrtcGetCUBIN), keyed by "label|program|name-expressions|options" (minus
    --include-path=, which is an absolute path of the tree). Old-style `from cuda import cuda, nvrtc` resolves to
    the same stubs.
  * <pkg> and every <pkg>.* directory of the tree are imported as empty stub packages (no __init__ runs), so loader
    modules import each other from the tree under their real names without pulling in the whole engine.
  * The loader plugin decides which modules to import and which entry points to call so that every program gets
    compiled (see the plugin interface below).
  * Each cubin goes through `cuobjdump -sass` and `cuobjdump -res-usage`; <out>/<sha1(key)[:16]>.sass holds
    "key\\nres-usage\\nsass", <out>/SUMMARY one "sha256 key" line per program.
Compare two output dirs with fcmp.py (per function, identical or not), opseq.py (how far a changed function moved:
RENAME / OPSEQ / OPMULTI / OPS) and rcmp.py (REG / STACK / spill / FP-opcode multiset).

Prerequisite: the local NVRTC must be the same version as the one your engine runs with (SASS differs across NVRTC
versions); pass --expect-nvrtc MAJOR.MINOR to enforce it. cuobjdump from any CUDA toolkit that knows the arch.
The loader must request a CUBIN (real arch such as sm_90a), not PTX: PTX-JIT paths are not recorded.

Loader plugin interface (--loader-module FILE.py)
  def build(ctx) -> None            required. Import loaders with ctx.load(rel) and call whatever compiles programs.
                                    Wrap each logical module in `if ctx.want("label", rel):` -- it sets the label
                                    (first key field), skips it when --only excludes it or rel is missing.
  def program_key(name, src) -> str optional. Program name to key on; default `name`. Use it when several programs
                                    share one NVRTC name (e.g. per-shape variants): return name + "#" + some hash.
  ctx.root / ctx.package            package dir and name;  ctx.load(rel) -> module ("a/b.py" -> <pkg>.a.b)
  ctx.want(label, rel=None) -> bool ctx.device (index 0, type cuda);  ctx.torch / ctx.driver (the MagicMock stubs)
  ctx.capability, ctx.sm_count      ctx.map(fn, items) -> list (thread pool, --jobs workers)
  ctx.args                          the parsed CLI namespace (ctx.args.extra holds --extra KEY=VALUE pairs)
"""
import argparse
import contextlib
import ctypes
import ctypes.util
import glob
import hashlib
import importlib
import importlib.machinery
import importlib.util
import os
import shutil
import subprocess
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from unittest import mock


def find_nvrtc(arg):
    if arg:
        return arg
    if os.environ.get("NVRTC_LIB"):
        return os.environ["NVRTC_LIB"]
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
    libs = sorted(glob.glob(os.path.join(home, "lib64", "libnvrtc.so*")) + glob.glob(os.path.join(home, "lib", "libnvrtc.so*")))
    return libs[0] if libs else (ctypes.util.find_library("nvrtc") or "libnvrtc.so")


def find_cuobjdump(arg):
    if arg:
        return arg
    if os.environ.get("CUOBJDUMP"):
        return os.environ["CUOBJDUMP"]
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
    p = os.path.join(home, "bin", "cuobjdump")
    return p if os.path.exists(p) else (shutil.which("cuobjdump") or "cuobjdump")


def nvrtc_version(lib):
    a, b = ctypes.c_int(), ctypes.c_int()
    lib.nvrtcVersion(ctypes.byref(a), ctypes.byref(b))
    return f"{a.value}.{b.value}"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package-dir", required=True, help="the package directory of the tree, e.g. <repo>/python/<pkg>")
    ap.add_argument("--package", help="import name of the package (default: basename of --package-dir)")
    ap.add_argument("--out", required=True, help="output dir (cubins, .sass, SUMMARY)")
    ap.add_argument("--loader-module", required=True, help="plugin file defining build(ctx) [and program_key]")
    ap.add_argument("--only", help="comma-separated labels to build (default: all)")
    ap.add_argument("--programs", default=os.environ.get("KPROG"),
                    help="comma-separated NVRTC program names to build; others compile as an empty stub (env KPROG)")
    ap.add_argument("--dump-src", default=os.environ.get("KDUMPSRC"), help="dir to write each program's source to")
    ap.add_argument("--lineinfo", action="store_true", default=bool(os.environ.get("KLINEINFO")),
                    help="add -lineinfo to every compile (changes the cubin; use on both sides)")
    ap.add_argument("--capability", default="9.0", help="device capability the torch stub reports (default 9.0)")
    ap.add_argument("--sm-count", type=int, default=132, help="multi_processor_count the torch stub reports")
    ap.add_argument("--nvrtc", help="libnvrtc path (default: $NVRTC_LIB, $CUDA_HOME/lib64/libnvrtc.so*)")
    ap.add_argument("--cuobjdump", help="cuobjdump path (default: $CUOBJDUMP, $CUDA_HOME/bin/cuobjdump, PATH)")
    ap.add_argument("--expect-nvrtc", help="MAJOR.MINOR of the NVRTC the engine runs with; abort on mismatch")
    ap.add_argument("--mock-module", action="append", default=[],
                    help="extra module to replace by a MagicMock before loading (repeatable), e.g. triton")
    ap.add_argument("--jobs", type=int, default=16, help="threads for ctx.map and cuobjdump")
    ap.add_argument("--extra", action="append", default=[], help="KEY=VALUE passed to the plugin as ctx.args.extra")
    a = ap.parse_args(argv)
    a.extra = dict(x.split("=", 1) for x in a.extra)
    return a


def main(argv=None):
    a = parse_args(argv)
    ROOT, OUT = os.path.abspath(a.package_dir), a.out
    PKG = a.package or os.path.basename(ROOT.rstrip("/"))
    ONLY = set(a.only.split(",")) if a.only else None
    KPROG = set(a.programs.split(",")) if a.programs else None
    os.makedirs(OUT, exist_ok=True)
    NV = ctypes.CDLL(find_nvrtc(a.nvrtc))
    ver = nvrtc_version(NV)
    print("nvrtc", ver, file=sys.stderr)
    if a.expect_nvrtc and ver != a.expect_nvrtc:
        sys.exit(f"NVRTC {ver} != expected {a.expect_nvrtc}: SASS would not match that of the NVRTC your engine runs with")
    CUOBJ = find_cuobjdump(a.cuobjdump)
    LOCK = threading.Lock()
    RECORDS = []  # (key, cubin)
    CUR_MOD = [""]

    spec = importlib.util.spec_from_file_location("kcheck_loader_plugin", a.loader_module)
    plugin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plugin)
    program_key = getattr(plugin, "program_key", None)

    class _Prog:
        def __init__(self, h, name):
            self.h, self.name, self.exprs, self.opts = h, name, [], []

    def _create(src, name, n, headers, incs):
        pname = program_key(name.decode(), src) if program_key else name.decode()  # keyed on the real source
        if KPROG and name.decode() not in KPROG:
            src = b"// skipped (--programs)\n"
        if a.dump_src:
            open(os.path.join(a.dump_src, name.decode() + ".src"), "wb").write(name + b"\n" + src)
        h = ctypes.c_void_p()
        if n:
            H = (ctypes.c_char_p * n)(*headers)
            I = (ctypes.c_char_p * n)(*incs)
            err = NV.nvrtcCreateProgram(ctypes.byref(h), ctypes.c_char_p(src), ctypes.c_char_p(name), n, H, I)
        else:
            err = NV.nvrtcCreateProgram(ctypes.byref(h), ctypes.c_char_p(src), ctypes.c_char_p(name), 0, None, None)
        return (err, _Prog(h, pname))

    def _compile(prog, n, opts):
        if a.lineinfo and b"-lineinfo" not in opts:
            opts = list(opts) + [b"-lineinfo"]
            n += 1
        prog.opts = [o.decode() for o in opts]
        arr = (ctypes.c_char_p * n)(*opts)
        err = NV.nvrtcCompileProgram(prog.h, n, arr)
        if err:
            sz = ctypes.c_size_t()
            NV.nvrtcGetProgramLogSize(prog.h, ctypes.byref(sz))
            buf = ctypes.create_string_buffer(sz.value)
            NV.nvrtcGetProgramLog(prog.h, buf)
            log = buf.value.decode(errors="replace")
            errs = [l for l in log.splitlines() if "error" in l]
            print("COMPILE FAILED", prog.name, "\n".join(errs[:20]), log[-1500:])
        return (err,)

    def _fill(dst, data):  # write into the caller's preallocated bytes buffer, as cuda-python does
        ctypes.memmove(ctypes.cast(ctypes.c_char_p(dst), ctypes.c_void_p).value, data, len(data))

    def _log_size(prog):
        sz = ctypes.c_size_t()
        NV.nvrtcGetProgramLogSize(prog.h, ctypes.byref(sz))
        return (0, sz.value)

    def _log(prog, buf):
        b = ctypes.create_string_buffer(len(buf))
        NV.nvrtcGetProgramLog(prog.h, b)
        _fill(buf, b.raw[: len(buf)])
        return (0,)

    def _cubin_size(prog):
        sz = ctypes.c_size_t()
        NV.nvrtcGetCUBINSize(prog.h, ctypes.byref(sz))
        return (0, sz.value)

    def _cubin(prog, buf):
        b = ctypes.create_string_buffer(len(buf))
        NV.nvrtcGetCUBIN(prog.h, b)
        _fill(buf, b.raw[: len(buf)])
        opts = [o for o in prog.opts if not o.startswith("--include-path=")]  # absolute path of the tree: not keyed
        key = "%s|%s|%s|%s" % (CUR_MOD[0], prog.name, ",".join(prog.exprs), " ".join(opts))
        if KPROG and prog.name.split("#")[0] not in KPROG:
            return (0,)
        with LOCK:
            RECORDS.append((key, bytes(b.raw[: len(buf)])))
        return (0,)

    def _add_name(prog, name):
        prog.exprs.append(name.decode())
        return (NV.nvrtcAddNameExpression(prog.h, ctypes.c_char_p(name)),)

    def _lowered(prog, name):
        p = ctypes.c_char_p()
        err = NV.nvrtcGetLoweredName(prog.h, ctypes.c_char_p(name), ctypes.byref(p))
        return (err, p.value)

    def _version():
        x, y = ver.split(".")
        return (0, int(x), int(y))

    nvrtc = types.SimpleNamespace(
        nvrtcCreateProgram=_create, nvrtcCompileProgram=_compile, nvrtcGetProgramLogSize=_log_size,
        nvrtcGetProgramLog=_log, nvrtcGetCUBINSize=_cubin_size, nvrtcGetCUBIN=_cubin, nvrtcAddNameExpression=_add_name,
        nvrtcGetLoweredName=_lowered, nvrtcDestroyProgram=lambda prog: (0,), nvrtcVersion=_version,
        nvrtcResult=types.SimpleNamespace(NVRTC_SUCCESS=0),
    )
    driver = mock.MagicMock()
    driver.cuModuleLoadData = lambda cubin: (0, "mod")
    driver.cuModuleGetFunction = lambda mod, name: (0, name)
    driver.cuFuncSetAttribute = lambda *x: (0,)
    driver.CUresult.CUDA_SUCCESS = 0
    cuda = types.ModuleType("cuda")
    bindings = types.ModuleType("cuda.bindings")
    bindings.nvrtc, bindings.driver = nvrtc, driver
    cuda.bindings, cuda.nvrtc, cuda.cuda = bindings, nvrtc, driver
    sys.modules.update({"cuda": cuda, "cuda.bindings": bindings, "cuda.bindings.nvrtc": nvrtc,
                        "cuda.bindings.driver": driver, "cuda.nvrtc": nvrtc, "cuda.cuda": driver})

    cap = tuple(int(x) for x in a.capability.split("."))
    torch = mock.MagicMock()
    torch.cuda.is_available = lambda: True
    torch.cuda.get_device_capability = lambda *x: cap
    torch.cuda.get_device_properties = lambda *x: types.SimpleNamespace(multi_processor_count=a.sm_count,
                                                                        major=cap[0], minor=cap[1])
    torch.cuda.current_device = lambda: 0
    torch.cuda.device = lambda *x: contextlib.nullcontext()
    torch.cuda.is_current_stream_capturing = lambda: False
    torch.device = lambda *x, **k: types.SimpleNamespace(index=0, type="cuda")
    torch.no_grad = lambda: (lambda f: f)
    sys.modules["torch"] = torch
    for m in a.mock_module:
        sys.modules[m] = mock.MagicMock()

    class _StubPackages:
        """Meta path finder: the package and every sub-directory of the tree as an empty package (no __init__)."""

        @staticmethod
        def find_spec(name, path=None, target=None):
            if name != PKG and not name.startswith(PKG + "."):
                return None
            d = os.path.join(ROOT, *name.split(".")[1:])
            if not os.path.isdir(d):
                return None  # a module file: found by the default path finder in the stub parent's __path__
            s = importlib.machinery.ModuleSpec(name, None, is_package=True)
            s.submodule_search_locations = [d]
            return s

    sys.meta_path.insert(0, _StubPackages)

    class Ctx:
        root, package, args, device = ROOT, PKG, a, types.SimpleNamespace(index=0, type="cuda")
        capability, sm_count = cap, a.sm_count

        def __init__(self):
            self.torch, self.driver = torch, driver

        @staticmethod
        def load(rel):
            m = importlib.import_module(PKG + "." + rel[: -len(".py")].replace("/", "."))
            assert os.path.realpath(m.__file__) == os.path.realpath(os.path.join(ROOT, rel)), m.__file__
            return m

        @staticmethod
        def want(label, rel=None):
            CUR_MOD[0] = label
            if rel and not os.path.exists(os.path.join(ROOT, rel)):
                return False
            return ONLY is None or label in ONLY

        @staticmethod
        def map(fn, items):
            with ThreadPoolExecutor(a.jobs) as ex:
                return list(ex.map(fn, items))

    plugin.build(Ctx())

    def dump(item):
        key, cub = item
        h = hashlib.sha1(key.encode()).hexdigest()[:16]
        p = os.path.join(OUT, h + ".cubin")
        open(p, "wb").write(cub)
        sass = subprocess.run([CUOBJ, "-sass", p], capture_output=True, text=True).stdout
        res = subprocess.run([CUOBJ, "-res-usage", p], capture_output=True, text=True).stdout
        sass = "\n".join(l for l in sass.splitlines() if "Fatbin" not in l and "code for" not in l and ".cubin" not in l)
        res = "\n".join(l for l in res.splitlines() if ".cubin" not in l)
        open(os.path.join(OUT, h + ".sass"), "w").write(key + "\n" + res + "\n" + sass)
        return key, hashlib.sha256((res + sass).encode()).hexdigest()

    with ThreadPoolExecutor(a.jobs) as ex:
        sums = sorted(ex.map(dump, RECORDS))
    with open(os.path.join(OUT, "SUMMARY"), "w") as f:
        for k, s in sums:
            f.write(f"{s} {k}\n")
    print(len(sums), "programs")


if __name__ == "__main__":
    main()
