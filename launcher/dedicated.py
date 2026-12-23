# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Own one GPU and alternate an agent process tree with the in-container judge."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import fcntl
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import MappingProxyType

# The launcher and package are mounted read-only; runtime images need no KDA install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kda.judge.runner import EvaluationError
from kda.judge.server import build_native_server
from kda.tasks import TaskCatalog, load_task_toml, resolve_task

LIBC = ctypes.CDLL(None, use_errno=True)


def children(pid: int) -> list[int]:
    """Include children created by any thread, including separate process groups."""
    found = set()
    for path in Path(f"/proc/{pid}/task").glob("*/children"):
        try:
            found.update(int(child) for child in path.read_text().split())
        except FileNotFoundError:
            pass
    return sorted(found)


def process_state(pid: int) -> tuple[str, str] | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    # Start time distinguishes a process from a later reuse of its PID.
    return fields[0], fields[19]


def kill_children(excluded=()) -> None:
    """Reap worker trees before handing the card back, including adopted children."""
    while pending := [pid for pid in children(os.getpid()) if pid not in excluded]:
        direct = pending.copy()
        descendants = []
        while pending:
            pid = pending.pop()
            descendants.append(pid)
            pending.extend(children(pid))
        for pid in reversed(descendants):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        for pid in direct:
            with contextlib.suppress(ChildProcessError):
                os.waitpid(pid, 0)


@contextlib.contextmanager
def paused_children():
    """Stop parents before discovering children; always resume the stopped tree.

    This controller is container PID 1, so orphaned agent children belong to it
    too. The judge runs synchronously here and starts its workers only after
    this context has finished freezing every existing child.
    """
    stopped = {}
    pending = children(os.getpid())
    deadline = time.monotonic() + 10
    frozen = False
    try:
        while True:
            while pending:
                pid = pending.pop()
                info = process_state(pid)
                if info is None or stopped.get(pid) == info[1]:
                    continue
                stopped[pid] = info[1]
                try:
                    os.kill(pid, signal.SIGSTOP)
                    signalled = set()
                    while True:
                        running = []
                        for path in Path(f"/proc/{pid}/task").glob("*/stat"):
                            with contextlib.suppress(FileNotFoundError):
                                state = path.read_text().rsplit(")", 1)[1].split()[0]
                                if state not in ("T", "t", "Z", "X"):
                                    running.append(int(path.parent.name))
                        if not running:
                            break
                        # A ptraced thread stops alone at its SIGSTOP, and its tracer (the
                        # agent fence's supervisor, stopped before it) cannot spread that
                        # to the other threads: stop each thread itself.
                        for tid in set(running) - signalled:
                            signalled.add(tid)
                            LIBC.tgkill(pid, tid, signal.SIGSTOP)
                        if time.monotonic() >= deadline:
                            raise EvaluationError(
                                "could not pause the agent process tree"
                            )
                        time.sleep(0.01)
                    pending.extend(children(pid))
                except ProcessLookupError:
                    pass
            # Catch children adopted by PID 1 when their agent parent exited.
            pending = [p for p in children(os.getpid()) if p not in stopped]
            if not pending:
                break
        frozen = True
        yield
    finally:
        # Only the judge can spawn children while the agent tree is frozen.
        # Dispose of surviving evaluation workers before the agent resumes.
        if frozen:
            kill_children(excluded=stopped)
        for pid, started in reversed(stopped.items()):
            current = process_state(pid)
            if current is not None and current[1] == started:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGCONT)


def require_idle_gpu(uuid: str) -> None:
    """Fail closed: pausing a CUDA process does not free its GPU resources."""
    import pynvml

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
        if pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
            raise EvaluationError(
                "GPU still has CUDA processes; finish GPU commands before submitting"
            )
    finally:
        pynvml.nvmlShutdown()


@contextlib.contextmanager
def reserved_gpu(path: Path):
    """Hold the host's physical-card lock until this container's work ends."""
    with path.open("r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "this GPU is already reserved by another KDA run"
            ) from exc
        yield


def run(args) -> int:
    if args.task_dir is not None:
        task = load_task_toml(args.task_dir)
    else:
        task = resolve_task(args.task)
    if task.gpu_count != 1:
        raise ValueError("dedicated mode only supports single-GPU tasks")
    catalog = TaskCatalog(
        tasks=MappingProxyType({task.name: task}),
        search_roots=(task.task_dir,),
    )
    require_idle_gpu(args.gpu)
    state = Path("/workspace/.runs/dedicated-status")
    state.write_text("initializing judge\n")

    @contextlib.contextmanager
    def evaluation_context():
        state.write_text("judging (agent paused)\n")
        try:
            with paused_children():
                require_idle_gpu(args.gpu)
                yield
        finally:
            state.write_text("agent running\n")

    # Only toolchain settings reach the benchmark; credentials and agent settings do not.
    env = {
        name: os.environ[name]
        for name in (
            "PATH",
            "LD_LIBRARY_PATH",
            "CUDA_HOME",
            "PYTHONPATH",
            "VIRTUAL_ENV",
            "TVM_LIBRARY_PATH",
            "UV_PROJECT_ENVIRONMENT",
        )
        if name in os.environ
    }
    server = build_native_server(
        submissions_dir=Path("/judge/cell/transport/submissions"),
        results_dir=Path("/judge/cell/transport/results"),
        work_root=Path("/judge/cell/work"),
        ledger=args.ledger,
        per_workload_dir=args.per_workload_dir,
        python=Path(sys.executable),
        env=env,
        lease_gpus=False,
        evaluation_context=evaluation_context,
        task_catalog=catalog,
        mode="dedicated",
        synchronous=True,
    )
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    agent = None
    try:
        agent = subprocess.Popen(command, start_new_session=True)
        state.write_text("agent running\n")
        while agent.poll() is None:
            server.poll_once()
            time.sleep(0.2)
        # A final submission dropped right before agent exit still gets its result.
        server.poll_once()
        return agent.returncode
    finally:
        server.close()
        kill_children()
        if agent is not None:
            agent.wait()
        state.write_text("stopped\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True, help="the assigned GPU UUID")
    parser.add_argument("--task", default=None)
    parser.add_argument(
        "--task-dir",
        type=Path,
        default=None,
        help="mounted self-contained task directory containing task.toml",
    )
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--per-workload-dir", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.task_dir is None and args.task is None:
        parser.error("one of --task or --task-dir is required")
    if not args.command or args.command == ["--"]:
        parser.error("an agent command is required")

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        with reserved_gpu(Path("/run/kda-gpu.lock")):
            return run(args)
    finally:
        Path("/workspace/.runs/dedicated-status").write_text("stopped\n")


if __name__ == "__main__":
    raise SystemExit(main())
