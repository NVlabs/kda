# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only fast-path guard tests: extract functions from the tree under test by AST and run them with stand-ins.

Why: "does the fast path fall back to the baseline path when its preconditions fail?" (other dtypes, eps, KV layouts,
attention backends, CP / DP, SM counts, non-CUDA platforms...) is cheap to answer on CPU if you execute the REAL
predicate code with everything else stubbed. Nothing from the tree is imported as a package; `import sglang...` etc.
resolve to stubs.

Each check returns (result, evidence):
  FIXED    the counterexample no longer holds        PRESENT  it still holds
  N/A      the tree has no such path (e.g. unmodified SGLang)  ERROR  extraction failed OR THE POSITIVE CONTROL FAILED
Positive control (mandatory): before testing "under condition X it must fall back", run the DEFAULT configuration and
assert the fast path IS taken (the kernel stand-in is called, or the predicate returns True). Without it, incomplete
stubs make everything fall back and read as FIXED.

Typical use:

    import sys
    from guardlib import Tree, configure, sandbox, method_fn, build_ns, Rec, P, check, run_checks

    configure(stub_prefixes=("sglang", "sgl_kernel", "triton", "flashinfer"), known_consts={"SOME_INT_CONST": 1_000_000})

    @check("ATTN-FP16", "example", "FP16 default dtype admitted, kernel reads BF16 bits", "verify_max_batch == 0")
    def _(tree):
        src = tree.read("srt/layers/attention/my_backend.py")
        if src is None:
            return "N/A", "file absent"
        with sandbox():
            fn, line = method_fn(src, "MyBackend", "verify_max_batch")
            if fn is None:
                return "ERROR", "method not found"
            import torch
            if fn(P(dtype=torch.bfloat16, eps=1e-5)) == 0:        # positive control: default must be admitted
                return "ERROR", f"positive control failed at :{line}"
            got = fn(P(dtype=torch.float16, eps=1e-5))
            return ("FIXED" if got == 0 else "PRESENT"), f":{line} fp16 -> {got}"

    sys.exit(run_checks(Tree(path=".../python/sglang")))

Exit codes of run_checks: 0 = every check came back FIXED or N/A; 1 = any PRESENT or ERROR, including a check whose
AST extraction failed (build_ns could not execute the real code, so its verdict proves nothing -- see the note above);
2 = the tree itself could not be read (wrong directory or revision), which would otherwise print N/A for every check
and exit 0.

Limits: stand-ins are written against today's code. If a fix moves the guard to another module, the check may still read
PRESENT (a missed fix); the positive control only protects against false FIXED. Look at the evidence line numbers.
Protocol-level bugs (two barriers sharing a counter word, etc.) are better modelled explicitly: parse the protocol
parameters from source and simulate random interleavings of N ranks on CPU.
"""
from __future__ import annotations

import __future__
import ast
import builtins
import contextlib
import importlib.abc
import importlib.machinery
import os
import re
import subprocess
import sys
import traceback
import types

FUTURE_ANN = __future__.annotations.compiler_flag
# `git show` reports a path that is genuinely not in the rev with these two messages (both rc 128). Anything else --
# invalid object name, cannot change to '...' -- means the tree was never read, which is a different verdict.
ABSENT_MARKS = ("does not exist in", "exists on disk, but not in")
# Integer constants of the tree under test that extracted code may import (a Rec stand-in would break arithmetic /
# comparisons).
KNOWN_CONSTS: dict = {}
STUB_PREFIXES: tuple = ("sglang", "sgl_kernel", "cuda", "tilelang", "flashinfer", "triton", "deep_gemm", "pynvml")


def configure(stub_prefixes=None, known_consts=None):
    global STUB_PREFIXES
    if stub_prefixes is not None:
        STUB_PREFIXES = tuple(stub_prefixes)
    if known_consts:
        KNOWN_CONSTS.update(known_consts)


# ----------------------------------------------------------------------------------------------- tree access
class Tree:
    """A python/<pkg> directory, either a worktree path or (repo, rev, subdir) read through `git show` (read only)."""

    def __init__(self, path=None, git=None, label=None):
        self.path, self.git = path, git
        self.label = label or (path if path else f"{git[0]}@{git[1]}")
        self._cache = {}
        self.errors = []
        if path is not None and not os.path.isdir(path):
            self.errors.append(f"tree path is not a directory: {path}")

    def describe(self):
        return self.path if self.path else f"git {self.git[0]} @ {self.git[1]}"

    def read(self, rel):
        if rel in self._cache:
            return self._cache[rel]
        txt = None
        if self.path:
            p = os.path.join(self.path, rel)
            if os.path.isfile(p):
                with open(p, encoding="utf-8") as f:
                    txt = f.read()
        else:
            repo, rev, sub = (*self.git, "python/sglang")[:3]
            spec = f"{rev}:{sub}/{rel}"
            r = subprocess.run(["git", "-C", repo, "show", spec], capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
            txt = r.stdout
            if r.returncode != 0:
                txt = None
                first = re.sub(r"^fatal: ", "", ((r.stderr or "").strip().splitlines() or [""])[0])
                if not any(m in first for m in ABSENT_MARKS):
                    self.errors.append(f"git show {spec}: {first or f'no stderr (rc {r.returncode})'}")
        self._cache[rel] = txt
        return txt


# ----------------------------------------------------------------------------------------------- stand-ins
class Rec:
    """Permissive stand-in: any attribute / call / index gives another Rec; falsy; records calls in Rec.calls."""
    calls = []

    def __init__(self, name="?"):
        object.__setattr__(self, "_n", name)

    def __getattr__(self, a):
        if a.startswith("__"):
            raise AttributeError(a)
        return Rec(f"{self._n}.{a}")

    def __call__(self, *a, **k):
        Rec.calls.append(self._n)
        return Rec(self._n + "()")

    def __bool__(self):
        return False

    def __iter__(self):
        return iter(())

    def __getitem__(self, k):
        return Rec(self._n + "[]")

    def __repr__(self):
        return f"<stub {self._n}>"

    def __mro_entries__(self, bases):
        return (object,)


class P(types.SimpleNamespace):
    """Namespace whose unknown attributes read as None (feature off)."""

    def __getattr__(self, a):
        if a.startswith("__"):
            raise AttributeError(a)
        return None


class StubModule(types.ModuleType):
    def __init__(self, name, **attrs):
        super().__init__(name)
        self.__path__ = []
        self.__dict__.update(attrs)

    def __getattr__(self, a):
        if a.startswith("__"):
            raise AttributeError(a)
        if a in KNOWN_CONSTS:
            return KNOWN_CONSTS[a]
        r = Rec(f"{self.__name__}.{a}")
        setattr(self, a, r)
        return r


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in STUB_PREFIXES:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        return StubModule(spec.name)

    def exec_module(self, module):
        pass


def mk(name, **attrs):
    """Register a stub module with explicit attributes (e.g. a kernel launcher that records its arguments)."""
    m = StubModule(name, **attrs)
    sys.modules[name] = m
    parent, _, child = name.rpartition(".")
    if parent:
        pm = sys.modules.get(parent) or mk(parent)
        setattr(pm, child, m)
    return m


CAP = [(9, 0)]


@contextlib.contextmanager
def sandbox(cap=(9, 0), device_count=8, device_name="GPU (stand-in)"):
    """Stub imports for the configured prefixes, a pretend GPU of compute capability `cap`, and restore torch / env /
    sys.modules afterwards. torch is optional (only patched when importable)."""
    saved_mods = {k: v for k, v in sys.modules.items() if k.split(".")[0] in STUB_PREFIXES}
    for k in saved_mods:
        del sys.modules[k]
    finder = _StubFinder()
    sys.meta_path.insert(0, finder)
    try:
        import torch
    except ImportError:
        torch = None
    saved_cuda, saved_dtype = {}, None
    if torch is not None:
        cuda = torch.cuda
        names = ("is_available", "get_device_capability", "current_device", "is_current_stream_capturing", "device_count",
                 "empty_cache", "synchronize", "get_device_name")
        saved_cuda = {n: getattr(cuda, n, None) for n in names}
        CAP[0] = cap
        cuda.is_available = lambda: True
        cuda.get_device_capability = lambda device=None: CAP[0]
        cuda.current_device = lambda: 0
        cuda.is_current_stream_capturing = lambda: False
        cuda.device_count = lambda: device_count
        cuda.empty_cache = lambda: None
        cuda.synchronize = lambda *a, **k: None
        cuda.get_device_name = lambda *a, **k: device_name
        saved_dtype = torch.get_default_dtype()
    saved_env = dict(os.environ)
    Rec.calls = []
    try:
        yield
    finally:
        sys.meta_path.remove(finder)
        for k in [k for k in sys.modules if k.split(".")[0] in STUB_PREFIXES]:
            del sys.modules[k]
        sys.modules.update(saved_mods)
        if torch is not None:
            for n, f in saved_cuda.items():
                if f is not None:
                    setattr(torch.cuda, n, f)
            torch.set_default_dtype(saved_dtype)
        os.environ.clear()
        os.environ.update(saved_env)


# ----------------------------------------------------------------------------------------------- AST helpers
def top_nodes(mod):
    out = {}
    for n in mod.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[n.name] = n
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                for e in ast.walk(t):
                    if isinstance(e, ast.Name):
                        out.setdefault(e.id, n)
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            out[n.target.id] = n
    return out


def free_names(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def exec_nodes(nodes, ns, filename="<extract>"):
    code = compile(ast.Module(list(nodes), []), filename, "exec", flags=FUTURE_ANN, dont_inherit=True)
    exec(code, ns)


FAILED = []


def build_ns(src, names, base=None, filename="<extract>"):
    """Namespace with `names` (top-level defs / constants of `src`) and, recursively, what they reference.
    Names in `base` win; names that are neither (imports) become Rec stand-ins. Decorators are dropped."""
    mod = ast.parse(src) if isinstance(src, str) else src
    top = top_nodes(mod)
    ns = {"__builtins__": builtins, "__name__": "guard_extract"}
    ns.update(base or {})
    done = set()

    def need(n):
        if n in done or n in ns or hasattr(builtins, n):
            return
        done.add(n)
        node = top.get(n)
        if node is None:
            ns[n] = KNOWN_CONSTS[n] if n in KNOWN_CONSTS else Rec(n)
            return
        for d in sorted(free_names(node)):
            need(d)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.decorator_list:
            node = ast.copy_location(type(node)(**{**{f: getattr(node, f) for f in node._fields}, "decorator_list": []}), node)
        try:
            exec_nodes([node], ns, filename)
        except Exception as e:  # noqa: BLE001
            FAILED.append(f"{filename}:{getattr(node, 'lineno', '?')} {n}: {type(e).__name__}: {e}")
            if n not in ns:
                ns[n] = Rec(n)

    for n in names:
        need(n)
    return ns


def find_method(mod, cls, name):
    for c in ast.walk(mod):
        if isinstance(c, ast.ClassDef) and c.name == cls:
            for f in c.body:
                if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)) and f.name == name:
                    return f
    return None


def find_func(mod, name):
    for n in mod.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name:
            return n
    return None


def method_fn(src, cls, name, base=None, filename="<extract>"):
    """(callable, lineno) for class method `cls.name` executed as a plain function (pass `self` explicitly, e.g. a P),
    or (None, None)."""
    mod = ast.parse(src)
    node = find_method(mod, cls, name)
    if node is None:
        return None, None
    ns = build_ns(mod, sorted(free_names(node)), base, filename)
    node = ast.fix_missing_locations(node)
    node.decorator_list = [d for d in node.decorator_list if not (isinstance(d, ast.Name) and d.id == "staticmethod")]
    exec_nodes([node], ns, filename)
    return ns[node.name], node.lineno


def func_fn(src, name, base=None, filename="<extract>"):
    mod = ast.parse(src)
    node = find_func(mod, name)
    if node is None:
        return None, None
    ns = build_ns(mod, [name], base, filename)
    return ns.get(name), node.lineno


def load_module(tree, rel, modname):
    """Execute a whole tree file as module `modname` (its imports go to stubs)."""
    src = tree.read(rel)
    if src is None:
        return None
    m = types.ModuleType(modname)
    m.__file__ = f"{tree.describe()}/{rel}"
    sys.modules[modname] = m
    parent, _, child = modname.rpartition(".")
    if parent in sys.modules:
        setattr(sys.modules[parent], child, m)
    exec(compile(src, m.__file__, "exec", dont_inherit=True), m.__dict__)
    return m


def seg(src, node, maxlen=160):
    s = " ".join((ast.get_source_segment(src, node) or "").split())
    return s if len(s) <= maxlen else s[: maxlen - 3] + "..."


# ----------------------------------------------------------------------------------------------- registry
CHECKS = []


def check(cid, source, description, expected):
    def deco(fn):
        CHECKS.append(dict(id=cid, source=source, description=description, expected=expected, fn=fn))
        return fn
    return deco


def run_checks(tree, only=None, seed=0):
    """Run registered checks; print one line each; 1 if any PRESENT / ERROR, 2 if the tree could not be read."""
    bad = 0
    seen = len(FAILED)
    for c in CHECKS:
        if only and c["id"] not in only:
            continue
        try:
            try:
                import torch
                torch.manual_seed(seed)
            except ImportError:
                pass
            res, ev = c["fn"](tree)
        except Exception as e:  # noqa: BLE001
            res, ev = "ERROR", f"{type(e).__name__}: {e} | {traceback.format_exc(limit=2).splitlines()[-1]}"
        if len(FAILED) > seen and res not in ("ERROR", "PRESENT"):
            res = "ERROR"
            ev = "extraction failed, the real code never ran: " + " | ".join(FAILED[seen:])
        seen = len(FAILED)
        bad += res in ("PRESENT", "ERROR")
        print(f"[{res:7s}] {c['id']:14s} {c['description']}  (expect: {c['expected']})  -- {ev}")
    if FAILED:
        print("extraction failures:", *FAILED, sep="\n  ")
    errs = getattr(tree, "errors", None)
    if errs:
        print("tree read errors (nothing was read, so N/A is not evidence):", *errs[:8], sep="\n  ")
    return 1 if bad else (2 if errs else 0)
