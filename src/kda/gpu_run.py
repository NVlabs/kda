# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-native ``gpu-run`` CLI: workspace job runner & broker client.

When invoked in a cell or directory backed by a running ``gpu.sock`` server
(:class:`~kda.backends.jobs.JobManager`), communicates over that Unix socket
using the same client as the agent container.

When invoked standalone on a Docker-free GPU host (no ``gpu.sock``):
- ``gpu-run <cmd>`` snapshots the workspace, starts a detached worker that runs
  this one job through a ``JobManager`` of its own (which leases the GPUs), and
  follows it as the brokered client does: its id, its output, the line it ends
  with, its exit code; a job with no GPU within 30 s stays queued (exit 75).
  ``--wait`` follows it to its end; ``-d`` returns once it is submitted. The
  worker inherits the environment for the job; none of it is stored.
- Companion subcommands (``status``, ``ps``, ``logs``, ``wait``, ``cancel``)
  inspect, stream, await, or terminate those jobs.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import gpu_clocks
from .backends.jobs import (
    BACKEND_ERROR,
    JobManager,
    JobRefused,
    JobStatus,
    end_orphan,
    is_terminal_state,
)
from .backends.native import NativeExecutor
from .resources import RESOURCE_ROOT

USAGE = (
    "usage:\n"
    "  gpu-run [--gpus COUNT] [--timeout SECONDS] [--lock-clock MHZ] [-d|--detach] [--json] [--] <command> [args...]\n"
    "  gpu-run status [job_id] [--json]\n"
    "  gpu-run ps [--json]\n"
    "  gpu-run logs <job_id> [--tail N] [-f|--follow]\n"
    "  gpu-run wait [job_id] [--timeout SECONDS] [--json]\n"
    "  gpu-run cancel <job_id> [--json]\n"
)
DEFAULT_TIMEOUT_S = 15 * 60
CANCEL_TIMEOUT_S = 60
STILL_RUNNING = 75
SUBCOMMANDS = frozenset({"status", "ps", "logs", "wait", "cancel"})
WORKER = (sys.executable, "-m", "kda.gpu_run", "--worker")


def _parse_full(
    argv: list[str],
) -> tuple[int, int, int | None, str, bool, list[str]] | None:
    if argv and argv[0] == "submit":
        argv = argv[1:]
    options: dict[str, int | None] = {
        "--timeout": DEFAULT_TIMEOUT_S,
        "--gpus": 1,
        "--lock-clock": None,
    }
    mode = "start"
    as_json = False
    while argv and argv[0] != "--":
        tok = argv[0]
        if tok in ("-d", "--detach", "--wait"):
            mode = "end" if tok == "--wait" else "detach"
            argv = argv[1:]
            continue
        if tok == "--json":
            as_json = True
            argv = argv[1:]
            continue
        name, eq, value = tok.partition("=")
        if name not in options:
            break
        if eq:
            argv = argv[1:]
        elif len(argv) < 2:
            return None
        else:
            value, argv = argv[1], argv[2:]
        if not value.isdecimal():
            return None
        options[name] = int(value)
    lock = options["--lock-clock"]
    if lock is not None and gpu_clocks.valid_mhz(lock) is None:
        return None
    gpus = options["--gpus"]
    timeout = options["--timeout"]
    if gpus is None or gpus < 1 or timeout is None or timeout < 1:
        return None
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv:
        return None
    return timeout, gpus, lock, mode, as_json, argv


def _find_socket_and_repo(cwd: Path) -> tuple[Path | None, Path]:
    for candidate_dir in (cwd, *cwd.parents):
        for rel_sock, repo in (
            (candidate_dir / ".runs" / "gpu.sock", candidate_dir),
            (candidate_dir.parent / ".runs" / "gpu.sock", candidate_dir),
        ):
            if rel_sock.is_socket():
                return rel_sock, repo
        if (candidate_dir / ".git").exists() or (
            candidate_dir / ".runs" / ".host"
        ).is_dir():
            return None, candidate_dir
    return None, cwd


def _git_state(repo_root: Path) -> dict[str, object]:
    """The repository's commit and whether a tracked file differs from it."""
    try:
        lines = subprocess.run(
            ["git", "--no-optional-locks", "status", "--porcelain=v2", "--branch"]
            + ["--untracked-files=no", "--", ".", ":!benchmark.csv", ":!bench_results"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=60,
        ).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        return {}
    sha = next(s.split()[-1] for s in lines if s.startswith("# branch.oid "))
    return {"git_sha": sha, "git_dirty": any(not s.startswith("#") for s in lines)}


_CLIENT = None


def _client():
    """Load the standalone broker client bundled in both the wheel and the container."""
    global _CLIENT
    if _CLIENT is None:
        import importlib.machinery
        import importlib.util

        path = RESOURCE_ROOT / "gpu-run"
        loader = importlib.machinery.SourceFileLoader("_kda_sock_gpu_run", str(path))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        assert spec is not None and spec.loader is not None
        _CLIENT = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_CLIENT)
    return _CLIENT


def _print_job(status: JobStatus, as_json: bool) -> None:
    job = status.to_dict()
    text = json.dumps(job) + "\n" if as_json else _client().format_job_summary(job)
    sys.stdout.write(text)


def _follow_local(
    job_dir: Path, *, window: float | None, timeout: float | None, as_json: bool
) -> int:
    """Follow a job as the brokered client does: its output from the start, then the
    line it ends with; its exit code. Still without a GPU after ``window`` seconds,
    or still going after ``timeout``: exit 75. Interrupted: the job goes on."""
    client = _client()
    status = _local_status(job_dir)
    jid, start = status.job_id, time.monotonic()

    def stop(signum, _frame):
        raise KeyboardInterrupt(signum)

    signal.signal(signal.SIGTERM, stop)
    try:
        with (job_dir / "output.log").open(encoding="utf-8", errors="replace") as log:
            while True:
                ended = is_terminal_state(status.state)
                text = log.read()
                if text and not as_json:
                    sys.stdout.write(text)
                    sys.stdout.flush()
                if ended:
                    break
                granted = status.state != "queued" or status.phase in (
                    "configuring",
                    "running",
                )
                waited = time.monotonic() - start
                if (window is not None and not granted and waited >= window) or (
                    timeout is not None and waited >= timeout
                ):
                    goes = "it stays queued" if not granted else "it goes on"
                    client._say(
                        f"{jid} {client.describe(status.to_dict())}; {goes}, "
                        f"wait for it with: gpu-run wait {jid}"
                    )
                    if as_json:
                        sys.stdout.write(json.dumps(status.to_dict()) + "\n")
                    return STILL_RUNNING
                time.sleep(0.05)
                status = _local_status(job_dir)
    except KeyboardInterrupt as exc:
        client._say(f"{jid} keeps running; wait for it with: gpu-run wait {jid}")
        return 128 + (exc.args[0] if exc.args else signal.SIGINT)
    job = status.to_dict()
    out = f"; outputs in {job['out_dir']}" if job.get("artifacts") else ""
    client._say(f"{jid} {client.describe(job)}{out}")
    if as_json:
        sys.stdout.write(json.dumps(job) + "\n")
    return BACKEND_ERROR if status.exit_code is None else status.exit_code


def _submit_local_async(
    repo_root: Path,
    rel_cwd: str,
    command: list[str],
    gpus: int,
    timeout: int,
    lock: int | None,
) -> JobStatus | int:
    """The submitted job's status, or the exit code of a refusal."""
    manager = JobManager(NativeExecutor(Path(sys.executable)), repo_root, local=True)
    try:
        job = manager.new_job(
            argv=command,
            cwd=rel_cwd,
            gpus=gpus,
            timeout=timeout,
            lock_clock_mhz=lock,
            **_git_state(repo_root),
        )
    except JobRefused as exc:
        sys.stderr.write(f"[gpu-run] {exc}\n")
        return exc.exit_code
    worker = subprocess.Popen(
        [*WORKER, str(repo_root), job.status.job_id],
        cwd=repo_root,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    pid_file = job.host_dir / "worker.pid.tmp"
    pid_file.write_text(str(worker.pid))
    pid_file.rename(job.host_dir / "worker.pid")
    return job.status


async def _work(repo_root: Path, job_id: str) -> int:
    """Run one job to its end; SIGTERM cancels it."""
    executor = NativeExecutor(Path(sys.executable))
    manager = JobManager(executor, repo_root, local=True)
    job = manager.staged_job(job_id)
    if is_terminal_state(job.status.state):  # cancelled before this process was up
        return 1
    manager.start(job, os.environ)
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, manager.request_cancel, job)
    await job.done_event.wait()
    await executor.aclose()
    return job.status.exit_code or 0


def _worker_pid(job_dir: Path) -> int | None:
    """The process running this job, while it is alive."""
    try:
        pid = int((job_dir / "worker.pid").read_text())
        command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except (OSError, ValueError):
        return None
    return pid if job_dir.name.encode() in command else None


def _local_status(job_dir: Path) -> JobStatus:
    # In this order: a worker records its job's end before it exits.
    gone = (job_dir / "worker.pid").exists() and _worker_pid(job_dir) is None
    if gone:
        return end_orphan(
            job_dir,
            "failed",
            BACKEND_ERROR,
            "the worker exited before the job completed",
        )
    meta = json.loads((job_dir / "meta.json").read_text(encoding="utf-8"))
    return JobStatus.from_dict(meta["status"])


def _local_jobs(host_jobs: Path) -> list[JobStatus]:
    jobs = []
    for meta_path in host_jobs.glob("*/meta.json"):
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            jobs.append(_local_status(meta_path.parent))
    return sorted(jobs, key=lambda status: status.submitted_at)


def _cancel_local(job_dir: Path) -> JobStatus | None:
    """End a job and its process group; ``None`` if its worker does not stop."""
    if (pid := _worker_pid(job_dir)) is not None:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + CANCEL_TIMEOUT_S
    while _worker_pid(job_dir) is not None:
        if time.monotonic() > deadline:
            return None
        time.sleep(0.05)
    return end_orphan(job_dir, "cancelled", 130, "job cancelled")


def _print_local_log(job_dir: Path, tail: int | None, follow: bool) -> None:
    with (job_dir / "output.log").open(encoding="utf-8", errors="replace") as log:
        if tail is not None:
            lines = log.readlines()
            sys.stdout.write("".join(lines[-tail:] if tail else []))
        while True:
            ended = not follow or is_terminal_state(_local_status(job_dir).state)
            sys.stdout.write(log.read())
            sys.stdout.flush()
            if ended:
                return
            time.sleep(0.05)


def _run_local_subcommand(repo_root: Path, sub: str, rest: list[str]) -> int:
    parser = argparse.ArgumentParser(usage=USAGE.removeprefix("usage:"))
    if sub != "ps":
        required = sub in ("logs", "cancel")
        parser.add_argument("job_id", nargs=None if required else "?")
    if sub == "logs":
        parser.add_argument("--tail", type=int)
        parser.add_argument("-f", "--follow", action="store_true")
    else:
        parser.add_argument("--json", action="store_true")
    if sub == "wait":
        parser.add_argument("--timeout", type=float)
    args = parser.parse_args(rest)

    host_jobs = repo_root / ".runs" / ".host" / "jobs"
    jobs = {status.job_id: status for status in _local_jobs(host_jobs)}
    if sub == "ps":
        if args.json:
            sys.stdout.write(json.dumps([s.to_dict() for s in jobs.values()]) + "\n")
            return 0
        for job_id, status in jobs.items():
            detail = _client().describe(status.to_dict())
            command = " ".join(status.argv)[:80]
            sys.stdout.write(f"{job_id}  {detail}  cmd={command}\n")
        if not jobs:
            sys.stdout.write("no jobs\n")
        return 0

    job_id = args.job_id or next(reversed(jobs), None)
    if job_id not in jobs:
        sys.stderr.write(f"gpu-run: unknown job: {job_id or 'latest'}\n")
        return 1
    job_dir = host_jobs / job_id

    if sub == "logs":
        _print_local_log(job_dir, args.tail, args.follow)
        return 0
    status: JobStatus | None = jobs[job_id]
    if sub == "cancel":
        status = _cancel_local(job_dir)
        if status is None:
            sys.stderr.write(f"gpu-run: job {job_id} has not stopped yet\n")
            return 1
    if sub == "wait":
        return _follow_local(
            job_dir, window=None, timeout=args.timeout, as_json=args.json
        )
    _print_job(status, args.json)
    return 0


def _delegate_socket_client(sock_path: Path, repo_root: Path, argv: list[str]) -> int:
    client = _client()
    client.SOCKET_PATH = str(sock_path)
    client.REPO_ROOT = str(repo_root.resolve())
    return int(client.main(argv))


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        sys.stderr.write(USAGE)
        return 2 if not args else 0

    if args[0] == "--worker":
        return asyncio.run(_work(Path(args[1]), args[2]))

    cwd = Path.cwd().resolve()
    sock_path, repo_root = _find_socket_and_repo(cwd)
    if sock_path is not None:
        return _delegate_socket_client(sock_path, repo_root, args)

    if args[0] in SUBCOMMANDS:
        return _run_local_subcommand(repo_root, args[0], args[1:])

    parsed = _parse_full(args)
    if parsed is None:
        sys.stderr.write(USAGE)
        return 2
    timeout, gpu_count, lock, mode, as_json, command = parsed

    rel_cwd = (
        cwd.relative_to(repo_root).as_posix()
        if cwd.is_relative_to(repo_root) and cwd != repo_root
        else ""
    )
    status = _submit_local_async(repo_root, rel_cwd, command, gpu_count, timeout, lock)
    if isinstance(status, int):
        return status
    if mode == "detach":
        _print_job(status, as_json)
        if not as_json:
            sys.stdout.write(f"wait for it with: gpu-run wait {status.job_id}\n")
        return 0
    _client()._say(f"{status.job_id} submitted")
    window = _client().START_WINDOW_S if mode == "start" else None
    job_dir = repo_root / ".runs" / ".host" / "jobs" / status.job_id
    return _follow_local(job_dir, window=window, timeout=None, as_json=as_json)


if __name__ == "__main__":
    raise SystemExit(main())
