#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""pdlcheck.py: PDL (programmatic dependent launch) contract check on SASS, CPU only.

  python3 -I pdlcheck.py --out <dir> --tree <repo>/python --loader-module my_loaders.py [--baseline base.json]
  python3 -I pdlcheck.py --out <dir> --cubins <kcheck out dir>                           [--baseline base.json]

Per kernel (function in each cubin) it records, in program order of the SASS:
  wait        number of ACQBULK (= griddepcontrol.wait / cudaGridDependencySynchronize) instructions
  first_wait  index of the first ACQBULK
  preexit     relative positions of PREEXIT (= griddepcontrol.launch_dependents / cudaTriggerProgrammaticLaunch...)
  prewait_loads / n_prewait  loads / bulk copies / atomics of the listed kinds (LDG, LD, LDGSTS, UTMALDG, UBLKCP,
              UTMAPF, ATOM, ATOMG, RED, REDG, LDGDEPBAR) issued before the first ACQBULK: these can read a
              predecessor's output before it is complete. Stores are not listed. ptxas may legally schedule
              ld.global.nc before the wait (.nc promises the data is read-only for the kernel's whole lifetime), so
              data written by a predecessor must not be read through .nc / __ldg, and the source alone does not
              prove the order.
  prewait_loads_x / n_prewait_x  the same with an exit-aware cut: an ACQBULK whose next instruction is an
              unpredicated EXIT (ACQBULK -> EXIT) only guards an early-exit path, so loads after it can still run
              before the main path's wait.
Writes <out>/pdl_sig.json and prints one line per kernel. With --baseline (an earlier pdl_sig.json) a kernel fails
unless listed in --reviewed when its signature (wait?, pre-wait load kinds, pre-wait count, early trigger?) differs,
or when its exit-aware count differs from the program-order count. first_wait and the PREEXIT positions are
recorded but not compared. A new kernel passes only if it has a wait and no listed load kind before it (or is
listed as reviewed). A label "name[VARIANT]" is compared with the baseline's "name" (one program compiled per
#define value). Exit 1 on any failure.

Prerequisites: libnvrtc of the same version as the engine runs with (--expect-nvrtc) when compiling; cuobjdump.
Opcode names are those of sm_90 SASS.

Source plugin (--loader-module FILE.py; may be the same file as kcheck.py's plugin):
  def pdl_sources(ctx) -> iterable of (label, program_name, source_str, nvrtc_options)
        e.g. ("attn", "attn.cu", ctx.const(path, "_SRC"), ["--gpu-architecture=sm_90a", "-std=c++17"])
  def pdl_required(ctx) -> iterable of "label:kernel"     optional: kernels the host code looks up (must exist)
  ctx.tree                          the --tree dir;  ctx.args: CLI namespace (ctx.args.extra: --extra KEY=VALUE)
  ctx.const(path, NAME)             literal value of a module-level constant (ast.literal_eval, no import)
  ctx.expand_includes(src, *dirs)   inline #include "x.cuh" found in dirs (recursively); others are left alone
  ctx.exec_defs(path, names, ns)    exec a module's top-level constant assignments (best effort) and the named
                                    def/class statements in namespace ns (pre-filled with your stubs); returns ns.
                                    Lets a plugin run the loader's own source-building code with stubbed
                                    compile / read-source functions so the check compiles exactly what the engine does.
Reviewed exceptions (--reviewed FILE.json), load kinds copied verbatim from this tool's output:
  {"changed":   {"label:kernel": [{"base": [wait, preexit, n_prewait], "now": [wait, preexit, n_prewait],
                                   "loads": [...now load kinds; omit = must equal the base's], "reason": "..."}]},
   "new_pdl":   {"label:kernel": {"now": [wait, preexit, n_prewait], "loads": [...], "reason": "..."}},
   "new_nopdl": {"label:kernel": "reason (no griddepcontrol at all, launched without the PDL attribute)"},
   "exit_gap":  {"label:kernel": {"n": n_prewait_x, "loads": [...prewait_loads_x], "reason": "..."}}}
"""
import argparse
import ast
import ctypes
import ctypes.util
import glob
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys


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


class Ctx:
    def __init__(self, tree, args):
        self.tree, self.args = tree, args

    @staticmethod
    def const(path, name):
        for n in ast.parse(open(path).read()).body:
            if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == name for t in n.targets):
                return ast.literal_eval(n.value)
        raise KeyError(f"{name} not in {path}")

    @staticmethod
    def expand_includes(src, *dirs):
        def sub(m):
            for d in dirs:
                p = os.path.join(d, m.group(1))
                if os.path.isfile(p):
                    return Ctx.expand_includes(open(p).read(), *dirs)
            return m.group(0)
        return re.sub(r'#include "([\w./-]+)"\n', sub, src)

    @staticmethod
    def exec_defs(path, names, ns):
        ns.setdefault("__builtins__", __builtins__)
        defs = []
        for n in ast.parse(open(path).read()).body:
            if isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) for t in n.targets):
                try:
                    exec(compile(ast.Module([n], []), path, "exec"), ns)
                except Exception:
                    pass  # needs imports this check does not have; a def using it fails loudly later
            elif isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names:
                defs.append(n)
        exec(compile(ast.Module(defs, []), path, "exec"), ns)
        return ns


def compile_all(a, out):
    spec = importlib.util.spec_from_file_location("pdlcheck_loader_plugin", a.loader_module)
    plugin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plugin)
    L = ctypes.CDLL(find_nvrtc(a.nvrtc))
    x, y = ctypes.c_int(), ctypes.c_int()
    L.nvrtcVersion(ctypes.byref(x), ctypes.byref(y))
    ver = f"{x.value}.{y.value}"
    print("nvrtc", ver)
    if a.expect_nvrtc and ver != a.expect_nvrtc:
        sys.exit(f"NVRTC {ver} != expected {a.expect_nvrtc}: SASS would not match that of the NVRTC your engine runs with")

    def nvrtc(name, src, opts):
        opts = [o if isinstance(o, bytes) else o.encode() for o in opts]
        prog = ctypes.c_void_p()
        assert L.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), name.encode(), 0, None, None) == 0
        rc = L.nvrtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*opts))
        n = ctypes.c_size_t()
        if rc:
            L.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
            log = ctypes.create_string_buffer(n.value)
            L.nvrtcGetProgramLog(prog, log)
            sys.exit(f"NVRTC FAIL {name}: {log.value.decode(errors='replace')[-2000:]}")
        L.nvrtcGetCUBINSize(prog, ctypes.byref(n))
        cub = ctypes.create_string_buffer(n.value)
        L.nvrtcGetCUBIN(prog, cub)
        p = os.path.join(out, re.sub(r"[^\w.\[\]=-]", "_", name).replace(".cu", "") + ".cubin")
        open(p, "wb").write(cub.raw)
        return p

    ctx = Ctx(a.tree, a)
    mods = {}
    for label, name, src, opts in plugin.pdl_sources(ctx):
        assert label not in mods, f"duplicate label {label}"
        mods[label] = nvrtc(name, src, opts)
    required = list(plugin.pdl_required(ctx)) if hasattr(plugin, "pdl_required") else []
    return mods, required


def cubins_from_dir(d):
    mods = {}
    for p in sorted(glob.glob(os.path.join(d, "*.cubin"))):
        stem = os.path.basename(p)[: -len(".cubin")]
        label = stem
        s = os.path.join(d, stem + ".sass")
        if os.path.exists(s):  # kcheck.py output: first line is the key label|program|exprs|opts
            k = open(s).readline().rstrip("\n").split("|")
            label = f"{k[0]}/{k[1]}" if len(k) > 1 else stem
        if label in mods:
            label = f"{label}@{stem}"
        mods[label] = p
    return mods


LOAD = re.compile(r"^(LDG|LDGSTS|UTMALDG|UBLKCP|UTMAPF|LD|ATOMG|ATOM|RED|REDG|LDGDEPBAR)\b")


def kind(t):
    """Load kind: opcode + modifiers with registers, constants and address contents erased."""
    return re.sub(r"\[[^\]]*\]", "[.]", re.sub(r"\b[UR]?R\d+\b|\bUR?Z\b|0x[0-9a-f]+", "", t)).strip()


def analyze(cuobj, mods):
    res = {}
    for mod, cub in mods.items():
        sass = subprocess.run([cuobj, "-sass", cub], capture_output=True, text=True, check=True).stdout
        for blk in re.split(r"\n\s*Function : ", sass)[1:]:
            name = blk.split("\n", 1)[0].strip()
            raw = [re.sub(r"\s+", " ", t).strip() for _, t in re.findall(r"/\*([0-9a-f]{4,})\*/\s+([^;]*);", blk)]
            ins = [re.sub(r"^@!?U?P\w+ ", "", t) for t in raw]
            first = next((i for i, t in enumerate(ins) if t.startswith("ACQBULK")), None)
            pre = [i for i, t in enumerate(ins) if t.startswith("PREEXIT")]
            early = [kind(t) for i, t in enumerate(ins) if (first is None or i < first) and LOAD.match(t)]
            # exit-aware cut: an ACQBULK right before an unpredicated EXIT only guards an early-exit path
            bar = next((i for i, t in enumerate(ins) if t.startswith("ACQBULK") and raw[i + 1:i + 2] != ["EXIT"]), None)
            early_x = [kind(t) for i, t in enumerate(ins) if (bar is None or i < bar) and LOAD.match(t)]
            res[f"{mod}:{name}"] = {"n": len(ins), "wait": sum(t.startswith("ACQBULK") for t in ins), "first_wait": first,
                                    "preexit": [round(i / len(ins), 2) for i in pre], "prewait_loads": sorted(set(early)),
                                    "n_prewait": len(early), "n_prewait_x": len(early_x),
                                    "prewait_loads_x": sorted(set(early_x))}
    return res


def compare(res, base, rv):
    REVIEWED = rv.get("changed", {})
    REVIEWED_NEW_PDL = rv.get("new_pdl", {})
    REVIEWED_X = rv.get("exit_gap", {})
    REVIEWED_NEW = rv.get("new_nopdl", {})
    bad = 0

    def sig(v):
        return v and (v["wait"] > 0, v["prewait_loads"], v["n_prewait"], len(v["preexit"]) > 0)

    def short(v):  # (wait?, preexit?, n_prewait)
        return [v["wait"] > 0, len(v["preexit"]) > 0, v["n_prewait"]]

    gone = {k for k in base if k not in res and not any(
        r.startswith(k.split(":")[0] + "[") and r.endswith(":" + k.split(":", 1)[1]) for r in res)}
    for k in sorted(set(res) | gone):
        x, y = base.get(re.sub(r"\[[^\]]*\]", "", k)), res.get(k)  # label[VAR]:f compares with label:f
        if y is None:
            print(f"PDL info {k}: gone")
            continue
        if x is None:  # new kernel: pass only if it waits before any global access
            if k in REVIEWED_NEW and y["wait"] == 0 and not y["preexit"]:
                print(f"PDL new reviewed {k}: {sig(y)} ({REVIEWED_NEW[k]})")
                continue
            rn = REVIEWED_NEW_PDL.get(k)
            if rn and short(y) == list(rn["now"]) and y["prewait_loads"] == sorted(rn["loads"]) \
                    and y["n_prewait_x"] == y["n_prewait"]:
                print(f"PDL new reviewed (PDL) {k}: {sig(y)} ({rn['reason']})")
                continue
            ok = y["wait"] > 0 and y["n_prewait"] == 0
            bad += not ok
            print(f"PDL {'new ok' if ok else 'NEW FAIL'} {k}: {sig(y)}")
            continue
        if y["n_prewait_x"] != y["n_prewait"]:
            rx = REVIEWED_X.get(k)
            if rx and rx["n"] == y["n_prewait_x"] and sorted(rx["loads"]) == y["prewait_loads_x"]:
                print(f"PDL exit-wait reviewed {k}: {y['n_prewait_x']} ({rx['reason']})")
            else:
                bad += 1
                print(f"PDL GAP FAIL {k}: exit-aware {y['n_prewait_x']} {y['prewait_loads_x']} "
                      f"(program-order {y['n_prewait']}); needs review")
        if sig(x) != sig(y):
            r = next((r for r in REVIEWED.get(k, []) if short(x) == list(r["base"]) and short(y) == list(r["now"])
                      and y["prewait_loads"] == (sorted(r["loads"]) if "loads" in r else x["prewait_loads"])), None)
            if r:
                print(f"PDL reviewed {k}: base {sig(x)} -> now {sig(y)} ({r['reason']})")
                continue
            bad += 1
            print(f"PDL DIFF {k}: base {sig(x)} -> now {sig(y)}")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output dir (cubins in plugin mode, pdl_sig.json)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--loader-module", help="plugin file defining pdl_sources(ctx) [and pdl_required(ctx)]")
    src.add_argument("--cubins", help="analyze existing *.cubin files (e.g. a kcheck.py --out dir) instead")
    ap.add_argument("--tree", default=".", help="source tree handed to the plugin as ctx.tree")
    ap.add_argument("--baseline", help="pdl_sig.json of the reviewed base")
    ap.add_argument("--reviewed", help="JSON of reviewed exceptions (see the format above)")
    ap.add_argument("--nvrtc", help="libnvrtc path (default: $NVRTC_LIB, $CUDA_HOME/lib64/libnvrtc.so*)")
    ap.add_argument("--expect-nvrtc", help="MAJOR.MINOR of the NVRTC the engine runs with; abort on mismatch")
    ap.add_argument("--cuobjdump", help="cuobjdump path (default: $CUOBJDUMP, $CUDA_HOME/bin/cuobjdump, PATH)")
    ap.add_argument("--extra", action="append", default=[], help="KEY=VALUE passed to the plugin as ctx.args.extra")
    a = ap.parse_args()
    a.extra = dict(x.split("=", 1) for x in a.extra)
    os.makedirs(a.out, exist_ok=True)
    if a.loader_module:
        mods, required = compile_all(a, a.out)
    else:
        mods, required = cubins_from_dir(a.cubins), []
    res = analyze(find_cuobjdump(a.cuobjdump), mods)
    missing = [k for k in required if k not in res]
    if missing:
        sys.exit(f"KERNEL MISSING (host looks up, cubin lacks): {missing}")
    if required:
        print(f"host lookups: {len(required)} kernels, all present")
    json.dump(res, open(os.path.join(a.out, "pdl_sig.json"), "w"), indent=1, sort_keys=True)
    for k, v in sorted(res.items()):
        print(f"{k:60s} insts {v['n']:6d} wait {v['wait']:3d} first@{v['first_wait']} preexit@{v['preexit']} "
              f"prewait-loads {v['n_prewait']} {v['prewait_loads']}")
        if v["n_prewait_x"] != v["n_prewait"]:
            print(f"PDL exit-wait gap {k}: program-order {v['n_prewait']} -> exit-aware {v['n_prewait_x']} "
                  f"{v['prewait_loads_x']}")
    if a.baseline:
        rv = json.load(open(a.reviewed)) if a.reviewed else {}
        bad = compare(res, json.load(open(a.baseline)), rv)
        print(f"pdlcheck vs baseline: {'OK' if not bad else f'FAIL ({bad} kernels changed; review)'}")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
