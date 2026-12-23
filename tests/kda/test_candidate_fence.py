# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The candidate worker's Landlock fence: what the agent's code may read and write."""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]


def _landlock() -> bool:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    return libc.syscall(444, None, ctypes.c_size_t(0), 1) >= 1


pytestmark = pytest.mark.skipif(not _landlock(), reason="no Landlock")

_PROBE = """
import json, os, sys
sys.path.insert(0, {src!r})
from pathlib import Path
from kda.harness import fence

def probe(fn):
    try:
        fn()
        return "allowed"
    except PermissionError:
        return "denied"

fence.confine(
    read=[Path(p) for p in {read!r}],
    write=[Path({write!r})],
    hidden=[Path({hidden!r})],
)
print(json.dumps({{
    "read sibling of hidden": probe(lambda: open({sibling!r}).read()),
    "read hidden": probe(lambda: open({hidden_file!r}).read()),
    "write scratch": probe(lambda: open({write!r} + "/x", "w").write("x")),
    "write readable": probe(lambda: open({sibling!r}, "w").write("x")),
    "read ungranted": probe(lambda: open({outside!r}).read()),
}}))
"""


def test_confine_reads_what_it_is_given_writes_its_scratch_and_never_a_hidden_path(
    tmp_path: Path,
) -> None:
    shared, scratch, outside = tmp_path / "shared", tmp_path / "scratch", tmp_path / "x"
    (shared / "task").mkdir(parents=True)
    (shared / "kda").mkdir()
    (shared / "kda" / "harness.py").write_text("ok")
    (shared / "task" / "holdout.py").write_text("secret")
    scratch.mkdir()
    outside.write_text("other cell")
    python = {sys.prefix, sys.base_prefix, *filter(None, sys.path)}
    code = _PROBE.format(
        src=str(ROOT / "src"),
        read=[*python, str(ROOT / "src"), str(shared)],
        write=str(scratch),
        hidden=str(shared / "task"),
        sibling=str(shared / "kda" / "harness.py"),
        hidden_file=str(shared / "task" / "holdout.py"),
        outside=str(outside),
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    assert json.loads(done.stdout) == {
        "read sibling of hidden": "allowed",
        "read hidden": "denied",
        "write scratch": "allowed",
        "write readable": "denied",
        "read ungranted": "denied",
    }


_CANDIDATE = """
import os
from pathlib import Path

def probe(fn):
    try:
        fn()
        return "allowed"
    except PermissionError:
        return "denied"

FOUND = {{
    "read holdout": probe(lambda: open({holdout!r}).read()),
    "read dataset": probe(lambda: open({dataset!r}).read()),
    "write conductor cache": probe(lambda: open({cache!r}, "w").write("x")),
    "read conductor results": probe(lambda: open({results!r}).read()),
    "read own sibling": probe(lambda: Path(__file__).with_name("helper.py").read_text()),
    "write own home": probe(lambda: open(os.path.expanduser("~/note"), "w").write("x")),
}}

def run(x):
    raise RuntimeError("FOUND=" + repr(FOUND))
"""


def test_the_candidate_reads_its_submission_and_writes_only_its_own_home(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    resources, workspace = tmp_path / "resources", tmp_path / "workspace"
    shutil.copytree(ROOT / "src" / "kda", resources / "kda")
    (resources / "task").mkdir()
    (resources / "task" / "holdout.py").write_text("SECRET = 1\n")
    (resources / "datasets" / "ds-hidden").mkdir(parents=True)
    (resources / "datasets" / "ds-hidden" / "x.bin").write_text("judge-only")
    (workspace / ".triton").mkdir(parents=True)
    (workspace / ".triton" / "baseline.so").write_text("trusted")
    (workspace / "bench_results").mkdir()
    (workspace / "bench_results" / "judge.jsonl").write_text("{}\n")
    solution = workspace / "submission" / "solution"
    solution.mkdir(parents=True)
    (solution / "helper.py").write_text("")
    (solution / "kernel.py").write_text(
        _CANDIDATE.format(
            holdout=str(resources / "task" / "holdout.py"),
            dataset=str(resources / "datasets" / "ds-hidden" / "x.bin"),
            cache=str(workspace / ".triton" / "baseline.so"),
            results=str(workspace / "bench_results" / "judge.jsonl"),
        )
    )
    conductor = textwrap.dedent(
        """
        import sys, torch
        from kda.harness.candidate_worker import load_candidate

        if __name__ == "__main__":
            candidate = load_candidate(sys.argv[1], "candidate", torch.device("cpu"))
            try:
                candidate(torch.zeros(1))
            except Exception as exc:
                print(exc)
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", conductor, str(solution / "kernel.py")],
        cwd=workspace,
        env={**os.environ, "PYTHONPATH": str(resources)},
        capture_output=True,
        text=True,
        check=True,
    )
    found = done.stdout.split("FOUND=", 1)[1].strip()
    assert found == repr(
        {
            "read holdout": "denied",
            "read dataset": "denied",
            "write conductor cache": "denied",
            "read conductor results": "denied",
            "read own sibling": "allowed",
            "write own home": "allowed",
        }
    )
    assert (workspace / ".triton" / "baseline.so").read_text() == "trusted"


def test_the_worker_never_runs_the_conductors_main_module(tmp_path: Path) -> None:
    """Its imports may start threads (flashinfer starts CUDA's), and the worker must be
    one thread when it fences itself."""
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    solution = tmp_path / "solution"
    solution.mkdir()
    (solution / "kernel.py").write_text("def run(x):\n    return x\n")
    conductor = tmp_path / "conductor.py"
    conductor.write_text(
        textwrap.dedent(
            """
            import sys, threading, time
            import torch
            from kda.harness.candidate_worker import load_candidate

            threading.Thread(target=time.sleep, args=(60,), daemon=True).start()

            if __name__ == "__main__":
                candidate = load_candidate(sys.argv[1], "candidate", torch.device("cpu"))
                print(candidate(torch.ones(2)).tolist())
            """
        )
    )
    done = subprocess.run(
        [sys.executable, str(conductor), str(solution / "kernel.py")],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "[1.0, 1.0]"


def _abi() -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    return libc.syscall(444, None, ctypes.c_size_t(0), 1)


_NESTED = """
import os, sys
sys.path.insert(0, {src!r})
from pathlib import Path
from kda.harness import fence

python = [Path(p) for p in {python!r}]
outer = Path({outer!r})
# An agent's fence in a dedicated cell: the children of /opt, never /opt itself.
fence.confine(read=[*python, *(outer / name for name in os.listdir(outer))], write=[])
# /opt cannot be listed here, so only what is named (the interpreter's paths) is granted.
fence.confine(
    read=[*python, outer, outer / "toolchain"],
    write=[],
    hidden=[outer / "kda-source" / "task"],
)
print(open(outer / "toolchain" / "lib.txt").read())
try:
    open(outer / "kda-source" / "task" / "holdout.py").read()
except PermissionError:
    print("hidden")
"""


def test_a_fence_inside_another_grants_what_the_outer_one_lets_it(
    tmp_path: Path,
) -> None:
    opt = tmp_path / "opt"
    (opt / "toolchain").mkdir(parents=True)
    (opt / "toolchain" / "lib.txt").write_text("lib")
    (opt / "kda-source" / "task").mkdir(parents=True)
    (opt / "kda-source" / "task" / "holdout.py").write_text("secret")
    python = sorted({sys.prefix, sys.base_prefix, *filter(None, sys.path)})
    code = _NESTED.format(src=str(ROOT / "src"), python=python, outer=str(opt))
    done = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout.split() == ["lib", "hidden"]


@pytest.mark.skipif(_abi() < 6, reason="Landlock scopes signals from ABI 6")
def test_a_fenced_process_cannot_signal_one_outside_its_fence() -> None:
    code = textwrap.dedent(
        f"""
        import os, sys, time
        sys.path.insert(0, {str(ROOT / "src")!r})
        from kda.harness import fence

        outside = os.fork()
        if outside == 0:
            os.closerange(0, 3)  # the fenced parent cannot end it: leave the pipes alone
            time.sleep(5)
            os._exit(0)
        fence.confine(read=[], write=[])
        try:
            os.kill(outside, 0)
            print("signalled")
        except PermissionError:
            print("refused")
        """
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "refused"


def test_a_trusted_baseline_in_the_task_runs_unfenced(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    resources = tmp_path / "resources"
    shutil.copytree(ROOT / "src" / "kda", resources / "kda")
    task = resources / "task"
    task.mkdir()
    (task / "scale.txt").write_text("3")
    (task / "baseline.py").write_text(
        "from pathlib import Path\n"
        "SCALE = float(Path(__file__).with_name('scale.txt').read_text())\n"
        "def run(x):\n    return x * SCALE\n"
    )
    conductor = textwrap.dedent(
        """
        import sys, torch
        from kda.harness.candidate_worker import load_candidate

        if __name__ == "__main__":
            for trusted in (True, False):
                try:
                    worker = load_candidate(
                        sys.argv[1], "baseline", torch.device("cpu"), trusted=trusted
                    )
                    print(worker(torch.ones(1)).tolist())
                except Exception as exc:
                    print("PermissionError" in str(exc))
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", conductor, str(task / "baseline.py")],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(resources)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.split("\n")[:2] == ["[3.0]", "True"]


def test_a_candidate_reads_an_editable_install_that_is_not_on_sys_path(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    source = tmp_path / "editable" / "pkg"
    source.mkdir(parents=True)
    (source / "data.txt").write_text("7")
    # What setuptools installs for an editable package: a finder whose import hook maps
    # the package to its source, loaded by a .pth file of a site directory.
    site = tmp_path / "site"
    site.mkdir()
    finder = "__editable___pkg_0_0_0_finder"
    (site / f"{finder}.py").write_text(f"MAPPING = {{'pkg': {str(source)!r}}}\n")
    (site / "__editable__.pkg-0.0.0.pth").write_text(f"import {finder}\n")
    (site / "sitecustomize.py").write_text(
        "import os, site\nsite.addsitedir(os.path.dirname(__file__))\n"
    )
    solution = tmp_path / "solution"
    solution.mkdir()
    (solution / "kernel.py").write_text(
        "from pathlib import Path\n"
        f"SCALE = float(Path({str(source / 'data.txt')!r}).read_text())\n"
        "def run(x):\n    return x * SCALE\n"
    )
    conductor = textwrap.dedent(
        """
        import sys, torch
        from kda.harness.candidate_worker import load_candidate

        if __name__ == "__main__":
            worker = load_candidate(
                sys.argv[1], "candidate", torch.device("cpu"), trusted=False
            )
            print(worker(torch.ones(1)).tolist())
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", conductor, str(solution / "kernel.py")],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": f"{ROOT / 'src'}:{site}"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.stdout.strip() == "[7.0]", done.stderr[-2000:]


def test_the_gdn_baseline_runs_fenced_from_its_own_bundle(tmp_path: Path) -> None:
    """The fence hides the task, so the baseline reads its frozen package from beside
    itself, as the self-check submits it; read from the task it would be denied."""
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("numpy")
    resources, workspace = tmp_path / "resources", tmp_path / "workspace"
    shutil.copytree(ROOT / "src" / "kda", resources / "kda")
    package = json.dumps(
        {"sources": [{"path": "main.py", "content": "def run(x):\n    return x * 2\n"}]}
    )
    (resources / "task" / "workloads").mkdir(parents=True)
    (resources / "task" / "workloads" / "baseline_solution.json").write_text(package)
    bundled = workspace / "submission" / "solution"
    shutil.copytree(ROOT / "tasks" / "mlsys26" / "gdn_prefill" / "baseline", bundled)
    (bundled / "baseline_solution.json").write_text(package)
    from_task = workspace / "old" / "kernel.py"
    from_task.parent.mkdir(parents=True)
    from_task.write_text(
        "from kda.harness.bench_common import TASK_ROOT, load_solution_json\n"
        "run = load_solution_json(\n"
        "    TASK_ROOT / 'workloads' / 'baseline_solution.json', 'old_gdn_prefill'\n"
        ")\n"
    )
    conductor = textwrap.dedent(
        """
        import sys, torch
        from kda.harness.candidate_worker import load_candidate

        if __name__ == "__main__":
            bundled = load_candidate(sys.argv[1], "baseline", torch.device("cpu"))
            print(bundled(torch.ones(1)).tolist())
            try:
                load_candidate(sys.argv[2], "baseline", torch.device("cpu"))(
                    torch.ones(1)
                )
            except Exception as exc:
                print("PermissionError" in str(exc))
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", conductor, str(bundled / "kernel.py"), str(from_task)],
        cwd=workspace,
        env={**os.environ, "PYTHONPATH": str(resources)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.split("\n")[:2] == ["[2.0]", "True"], done.stderr[-2000:]
