# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Asynchronous GPU job manager, workspace snapshotter, and ``gpu.sock`` server.

Implements KDA's concurrency-safe, Landlock-compatible ``gpu-run`` lifecycle on
top of any :class:`~kda.backends.executor.GpuExecutor` (``docker``, ``kcoral``,
``slurm``, or ``native``):

- The broker's own state lives under ``<cell>/.runs/`` (``gpu.sock``, ``gpu-jobs.jsonl``,
  ``benchmark.csv.lock`` and ``jobs/<id>/{meta.json,output.log,snap/,work/}``), which the
  agent's fence hides. Nothing is ever read back from what the agent can write.
- For the agent, ``<cell>/repo/.runs/jobs/<id>/`` gets a copy of the log (``output.log``)
  and the artifacts (``out/``). The agent controls that tree, so it is only ever touched
  through :mod:`~kda.backends.agent_files`.
- Submit snapshots ``<cell>/repo`` (excluding ``.git``, ``.runs``, caches, secrets and
  links), writes ``.kda_job.json``, dispatches execution in the background, and returns
  :class:`JobStatus` immediately.
- A finished job's ``work/`` is compared with ``snap/``: new and changed files go to
  ``out/`` (never over ``repo/``), and its ``benchmark.csv`` rows are appended under
  ``benchmark.csv.lock``. What could not be collected fails the job.
"""

from __future__ import annotations

import asyncio
import contextlib
import csv
import dataclasses
import errno
import fcntl
import gc
import io
import json
import os
import re
import secrets
import shutil
import socket
import time
import tomllib
from collections.abc import AsyncIterator, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from .. import gpu_clocks
from . import agent_files
from .executor import (
    ARTIFACT_SKIP_DIRS,
    DEFAULT_JOB_TIMEOUT_S,
    MAX_JOB_TIMEOUT_S,
    BackendKind,
    DatasetBinding,
    ExecHooks,
    ExecPhase,
    ExecRequest,
    ExecResult,
    ExecutorCapacityError,
    ExecutorError,
    GpuExecutor,
    LeaseAttempt,
    MountSpec,
    QueueUpdate,
    normalize_rel_cwd,
)

JobState = Literal["queued", "running", "completed", "failed", "timed_out", "cancelled"]

_READ_LIMIT = 8 * 1024 * 1024
_RECORDED_ARGV = 400
_GIT_SHA = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_DATASET_SYMLINK_REL = "dataset/datasets"
_STAGED_ROWS = "bench_results/.kda_benchmark_rows.jsonl"
_JOB_BOOKKEEPING = frozenset({".kda_job.json", "benchmark.csv", _STAGED_ROWS})
# One job's snapshot, and the artifacts it leaves, as their files' apparent sizes: a sparse
# file must not fill the host's disk.
MAX_COPY_BYTES = 4 * 1024**3
MAX_LOG_BYTES = 64 * 1024**2
_TOO_LARGE = f"over the limit of {MAX_COPY_BYTES >> 30} GiB"
# A job that did not run, or whose outputs were lost, through no fault of its command
# (the convention of ``docker run``).
BACKEND_ERROR = 125
# ``gpu-run wait --timeout`` ended before the job did: it goes on.
STILL_RUNNING = 75
# A queued job outlives its waiting client. Attaching replays its output.
PROTOCOL = 2

_SNAPSHOT_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".runs",
        ".judge",
        ".claude",
        ".codex",
        ".agents",
        ".kimi-code",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".cache",
        ".nv",
        ".triton",
        ".tilelang",
        ".cupy",
        "artifacts",
        "bench_results",
    }
)

_SECRET_FILENAMES: frozenset[str] = frozenset(
    {
        ".credentials.json",
        ".claude.json",
        "auth.json",
        ".netrc",
        ".env",
    }
)
_SECRET_SUFFIXES: tuple[str, ...] = (".pem", ".key")
# Outputs of earlier runs, which no GPU job reads, and by far the largest files of a cell.
_OUTPUT_SUFFIXES: tuple[str, ...] = (
    ".ncu-rep",
    ".ncu-repz",
    ".nsys-rep",
    ".pyc",
    ".pyo",
)

_DOCKER_CELL_ENTRIES: tuple[tuple[str, bool], ...] = (
    ("TASK.md", True),
    (".gitconfig", True),
    (".triton", False),
    (".tilelang", False),
    (".nv", False),
    (".cupy", False),
    (".cache/flashinfer", False),
)

BENCHMARK_CSV_FIELDS: tuple[str, ...] = (
    "ts_utc",
    "git_sha",
    "git_dirty",
    "kernel",
    "mode",
    "kernel_file",
    "workloads_total",
    "workloads_passed",
    "mean_speedup",
    "geomean_speedup",
    "min_speedup",
    "max_speedup",
    "kernel_sha",
    "gpu",
    "harness_sha",
    "jsonl",
    "job_id",
    "timing_mode",
)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(3)}.tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(tmp, path)


def normalize_job_timeout(requested: float | str | None) -> float:
    """Clamp requested timeout into ``(0, MAX_JOB_TIMEOUT_S]`` with default fallback."""
    if requested is None or isinstance(requested, bool):
        return DEFAULT_JOB_TIMEOUT_S
    try:
        value = float(requested)
    except (TypeError, ValueError):
        return DEFAULT_JOB_TIMEOUT_S
    if not value > 0:  # NaN, too
        return DEFAULT_JOB_TIMEOUT_S
    return min(value, MAX_JOB_TIMEOUT_S)


def _discover_repo_datasets(repo_dir: Path) -> tuple[str, ...]:
    try:
        text = agent_files.read_file(repo_dir, "dataset/task/task.toml", _READ_LIMIT)
        raw = tomllib.loads(text.decode()).get("datasets") or ()
    except (OSError, ValueError):
        return ()
    if isinstance(raw, list):
        return tuple(str(item) for item in raw if str(item))
    return ()


def _is_input(name: str) -> bool:
    return name not in _SECRET_FILENAMES and not name.endswith(
        _SECRET_SUFFIXES + _OUTPUT_SUFFIXES
    )


def snapshot_workspace(
    repo_dir: Path,
    snap_dir: Path,
    *,
    job_id: str,
    backend: BackendKind,
    dataset_names: tuple[str, ...] = (),
    git_sha: str | None = None,
    git_dirty: bool = False,
) -> DatasetBinding | None:
    """Copy the regular files of ``repo_dir`` a job may read into the new ``snap_dir``.

    Of its links only the dataset one is kept, as a link, for a backend whose jobs run where
    it points. The git state is the submitting client's: git never runs here, on the host,
    where the repository's own configuration could make it execute an agent's commands.
    """
    remote = backend in ("kcoral", "slurm")
    dataset_link = False
    left = MAX_COPY_BYTES
    snap_dir.mkdir(parents=True)
    with agent_files.open_dir(repo_dir) as repo:
        for rel, entry, parent in agent_files.walk(repo, _SNAPSHOT_SKIP_DIRS):
            target = snap_dir / rel
            if entry.is_dir(follow_symlinks=False):
                target.mkdir()
            elif entry.is_symlink():
                if rel == _DATASET_SYMLINK_REL:
                    dataset_link = True
                    if not remote:
                        target.symlink_to(os.readlink(entry.name, dir_fd=parent))
            elif entry.is_file(follow_symlinks=False) and _is_input(entry.name):
                try:
                    source = agent_files.open_file(parent, entry.name)
                except FileNotFoundError:  # removed meanwhile
                    continue
                with os.fdopen(source, "rb") as src, target.open("xb") as dst:
                    left -= os.fstat(src.fileno()).st_size
                    if left < 0:
                        raise OSError(errno.EFBIG, _TOO_LARGE, rel)
                    agent_files.copy_file(src.fileno(), dst.fileno())

    job_meta = {
        "job_id": job_id,
        "git_sha": git_sha if _GIT_SHA.fullmatch(str(git_sha)) else "unknown",
        "git_dirty": bool(git_dirty),
    }
    (snap_dir / ".kda_job.json").write_text(
        json.dumps(job_meta, sort_keys=True) + "\n", encoding="utf-8"
    )
    if dataset_names or (remote and dataset_link):
        return DatasetBinding(
            names=dataset_names,
            target_rel=_DATASET_SYMLINK_REL,
            base="work",
        )
    return None


def materialize_work_dir(snap_dir: Path, work_dir: Path) -> None:
    """Create a fresh mutable ``work_dir`` from the pristine ``snap_dir``."""
    if work_dir.exists():
        # What a job left may resist deletion (directories it made unreadable, mount points
        # the Docker daemon owns): it must not end up in the fresh copy.
        stale = work_dir.with_name(f"stale-{secrets.token_hex(4)}")
        work_dir.rename(stale)
        shutil.rmtree(stale, ignore_errors=True)
    shutil.copytree(snap_dir, work_dir, symlinks=True, copy_function=_copy)


def _copy(src: str, dst: str) -> None:
    with open(src, "rb") as source, open(dst, "xb") as target:
        agent_files.copy_file(source.fileno(), target.fileno())


def _in_snapshot(source: int, snap_dir: Path, rel: str) -> bool:
    """Whether the snapshot's file ``rel`` has the same contents as the open ``source``."""
    path = PurePosixPath(rel)
    try:
        with (
            agent_files.open_dir(snap_dir, str(path.parent)) as parent,
            os.fdopen(agent_files.open_file(parent, path.name), "rb") as before,
        ):
            return os.fstat(source).st_size == os.fstat(
                before.fileno()
            ).st_size and agent_files.same_contents(source, before.fileno())
    except OSError:  # not in the snapshot
        return False


def collect_artifacts(
    work_dir: Path, snap_dir: Path, repo_dir: Path, out_rel: str
) -> tuple[list[str], list[str]]:
    """Copy what the job created or changed to ``repo_dir/out_rel``: ``(artifacts, problems)``."""
    artifacts: list[str] = []
    problems: list[str] = []
    left = MAX_COPY_BYTES
    with agent_files.open_dir(work_dir) as work:
        for rel, entry, parent in agent_files.walk(work, ARTIFACT_SKIP_DIRS):
            if (
                not entry.is_file(follow_symlinks=False)
                or rel in _JOB_BOOKKEEPING
                or rel.endswith((".pyc", ".pyo"))
            ):
                continue
            out_parent = f"{out_rel}/{PurePosixPath(rel).parent}"
            try:
                with os.fdopen(
                    agent_files.open_file(parent, entry.name), "rb"
                ) as source:
                    if _in_snapshot(source.fileno(), snap_dir, rel):
                        continue
                    size = os.fstat(source.fileno()).st_size
                    if size > left:
                        raise OSError(errno.EFBIG, _TOO_LARGE)
                    with (
                        agent_files.open_dir(repo_dir, out_parent, create=True) as out,
                        os.fdopen(
                            agent_files.replace_file(out, entry.name), "wb"
                        ) as target,
                    ):
                        agent_files.copy_file(source.fileno(), target.fileno())
            except OSError as exc:
                problems.append(f"{rel}: {exc.strerror}")
            else:
                left -= size
                artifacts.append(rel)
    return artifacts, problems


def _new_benchmark_rows(
    work_dir: Path, snap_dir: Path
) -> tuple[list[dict[str, Any]], int]:
    """The rows this job recorded, staged by bench_record.py or appended to its CSV.

    And how many staged lines are not rows.
    """
    staged = agent_files.read_file(work_dir, _STAGED_ROWS, _READ_LIMIT)
    if staged.strip():
        rows: list[dict[str, Any]] = []
        lines = [line for line in staged.splitlines() if line.strip()]
        for line in lines:
            with contextlib.suppress(ValueError, RecursionError):
                if isinstance(row := json.loads(line), dict):
                    rows.append(row)
        return rows, len(lines) - len(rows)
    before = agent_files.read_file(snap_dir, "benchmark.csv", _READ_LIMIT)
    after = agent_files.read_file(work_dir, "benchmark.csv", _READ_LIMIT)
    if not after.startswith(before):
        return [], 0
    header = before.splitlines(keepends=True)[:1]
    added = b"".join([*header, after[len(before) :]]).decode()
    return list(csv.DictReader(io.StringIO(added))), 0


def merge_benchmark_rows(
    job_id: str, work_dir: Path, snap_dir: Path, repo_dir: Path, lock_path: Path
) -> None:
    """Append the rows the job recorded to the repository's ``benchmark.csv``."""
    rows, unreadable = _new_benchmark_rows(work_dir, snap_dir)
    for row in rows:
        row["job_id"] = job_id
        jsonl = str(row.get("jsonl") or "").strip()
        if jsonl and not jsonl.startswith(".runs/jobs/"):
            row["jsonl"] = f".runs/jobs/{job_id}/out/{jsonl.lstrip('/')}"
    if rows:
        with lock_path.open("a") as lock, agent_files.open_dir(repo_dir) as repo:
            fcntl.flock(lock, fcntl.LOCK_EX)
            fd = agent_files.open_file(
                repo, "benchmark.csv", os.O_WRONLY | os.O_APPEND | os.O_CREAT
            )
            with os.fdopen(fd, "a", newline="", encoding="utf-8") as csv_fh:
                writer = csv.DictWriter(csv_fh, fieldnames=list(BENCHMARK_CSV_FIELDS))
                if os.fstat(fd).st_size == 0:
                    writer.writeheader()
                writer.writerows(
                    {name: row.get(name, "") for name in BENCHMARK_CSV_FIELDS}
                    for row in rows
                )
    if unreadable:
        raise ValueError(f"{unreadable} unreadable rows")


class _JobLog:
    """A job's output: the broker's own file, and a copy the agent reads in its repository.

    The copy is written through the descriptor it was created with, whatever the agent puts at
    its path later, and never read back.
    """

    def __init__(self, path: Path, repo_dir: Path, published_rel: str) -> None:
        published = PurePosixPath(published_rel)
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT
        with agent_files.open_dir(repo_dir, str(published.parent), create=True) as out:
            copy = agent_files.open_file(out, published.name, flags)
        self._fds = (os.open(path, flags, 0o600), copy)
        self._left = MAX_LOG_BYTES

    def write(self, text: str) -> None:
        if self._left <= 0:
            return
        data = text.encode("utf-8", errors="replace")
        self._left -= len(data)
        if self._left <= 0:
            data += b"\n[gpu-run] the log is full; the rest of the output is dropped\n"
        for fd in self._fds:
            with contextlib.suppress(OSError):  # a full disk must not stop the job
                os.write(fd, data)

    def reset(self, text: str) -> None:
        for fd in self._fds:
            os.ftruncate(fd, 0)
        self._left = MAX_LOG_BYTES
        self.write(text)

    def close(self) -> None:
        for fd in self._fds:
            os.close(fd)
        self._fds = ()


@dataclass
class JobStatus:
    """Agent-visible status snapshot of one ``gpu-run`` job."""

    job_id: str
    state: JobState
    backend: BackendKind
    argv: tuple[str, ...]
    cwd: str
    gpus_requested: int
    timeout_s: float
    lock_clock_mhz: int | None
    submitted_at: float
    # The SM clock the card applied for --lock-clock, read back after the lock (cards snap a request to a supported
    # clock); None until known.
    applied_clock_mhz: int | None = None
    started_at: float | None = None
    finished_at: float | None = None
    exit_code: int | None = None
    # It ended through no fault of its command (exit ``BACKEND_ERROR``).
    backend_error: bool = False
    # What the executor is doing with it: queued (no GPU yet), configuring (GPU granted,
    # starting), running.
    phase: ExecPhase | None = None
    position: int | None = None
    queue_depth: int | None = None
    gpus: tuple[str, ...] = ()
    slurm_job_id: int | None = None
    slurm_state: str | None = None
    slurm_reason: str | None = None
    kcoral_status: str | None = None
    log_path: str = ""
    out_dir: str = ""
    artifacts: tuple[str, ...] = ()
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> JobStatus:
        known = {f.name for f in dataclasses.fields(cls)}
        status = cls(**{key: value for key, value in data.items() if key in known})
        for name in ("argv", "gpus", "artifacts"):
            setattr(status, name, tuple(getattr(status, name)))
        return status


def is_terminal_state(state: str) -> bool:
    return state in ("completed", "failed", "timed_out", "cancelled")


def drop_copies(job_dir: Path) -> None:
    """Delete a finished job's copies of the workspace, as far as it left them deletable."""
    for path in job_dir.iterdir():
        if path.is_dir():
            with contextlib.suppress(Exception):  # e.g. RecursionError
                shutil.rmtree(path, ignore_errors=True)


def end_orphan(job_dir: Path, state: JobState, exit_code: int, note: str) -> JobStatus:
    """The final status of a job whose process is gone: ``state``, unless it recorded its own."""
    meta_path = job_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    status = JobStatus.from_dict(meta["status"])
    if not is_terminal_state(status.state):
        status.state, status.exit_code, status.note = state, exit_code, note
        status.backend_error = exit_code == BACKEND_ERROR
        status.position, status.finished_at = None, time.time()
        _atomic_write_json(meta_path, {**meta, "status": status.to_dict()})
    drop_copies(job_dir)
    return status


class JobRefused(Exception):
    """A request that cannot become a job."""

    def __init__(self, message: str, exit_code: int = 2) -> None:
        super().__init__(message)
        self.exit_code = exit_code


@dataclass
class _ManagedJob:
    status: JobStatus
    host_dir: Path  # the broker's own: meta.json, output.log, snap/, work/
    dataset_binding: DatasetBinding | None = None
    env: dict[str, str] = field(default_factory=dict)
    log: _JobLog | None = None
    clock_answered: bool = False
    cancel_requested: bool = False
    done_event: asyncio.Event = field(default_factory=asyncio.Event)
    subscribers: set[asyncio.Queue[dict[str, Any] | None]] = field(default_factory=set)
    task: asyncio.Task[None] | None = None
    execution: asyncio.Task[ExecResult] | None = None
    started: asyncio.Event = field(default_factory=asyncio.Event)
    attempts: list[LeaseAttempt] = field(default_factory=list)

    @property
    def snap_dir(self) -> Path:
        return self.host_dir / "snap"

    @property
    def work_dir(self) -> Path:
        return self.host_dir / "work"

    def write_log(self, text: str) -> None:
        if self.log is not None:
            self.log.write(text)

    def read_log(self) -> str:
        with contextlib.suppress(FileNotFoundError):
            return (self.host_dir / "output.log").read_text("utf-8", "replace")
        return ""


class CellJobServer:
    """Handle for a listening ``gpu.sock`` server backed by :class:`JobManager`."""

    def __init__(
        self,
        manager: JobManager,
        server: asyncio.AbstractServer,
        sock_path: Path,
        conn_tasks: set[asyncio.Task[None]],
    ) -> None:
        self.manager = manager
        self._server = server
        self._sock_path = sock_path
        self._conn_tasks = conn_tasks

    async def aclose(self) -> None:
        self._server.close()
        await self.manager.aclose()
        for task in list(self._conn_tasks):
            task.cancel()
        if self._conn_tasks:
            await asyncio.gather(*self._conn_tasks, return_exceptions=True)
        await self._server.wait_closed()
        with contextlib.suppress(FileNotFoundError):
            self._sock_path.unlink()


class JobManager:
    """Manage asynchronous GPU jobs for one experiment cell.

    Or, ``local``, for a repository alone (:mod:`kda.gpu_run` without a broker).
    """

    def __init__(
        self,
        executor: GpuExecutor,
        cell_dir: Path,
        *,
        read_only: Iterable[tuple[Path, str | PurePosixPath]] = (),
        dataset_names: Iterable[str] | None = None,
        local: bool = False,
    ) -> None:
        self.executor = executor
        self.cell_dir = Path(cell_dir).resolve()
        self._staged_cell = not local
        if local:
            self.repo_dir = self.cell_dir
            self.host_runs_dir = self.repo_dir / ".runs" / ".host"
        else:
            self.repo_dir = self.cell_dir / "repo"
            self.host_runs_dir = self.cell_dir / ".runs"

        self.jobs_host_dir = self.host_runs_dir / "jobs"
        self.csv_lock_path = self.host_runs_dir / "benchmark.csv.lock"
        self.telemetry_path = self.host_runs_dir / "gpu-jobs.jsonl"
        self._read_only = tuple(
            (Path(src).resolve(), str(target)) for src, target in read_only
        )
        # The task's own list when given, even empty; else the staged task.toml's.
        self._dataset_names = (
            _discover_repo_datasets(self.repo_dir)
            if dataset_names is None
            else tuple(str(name) for name in dataset_names if str(name))
        )
        self._jobs: dict[str, _ManagedJob] = {}
        self._order: list[str] = []
        self._closed = False

        self.jobs_host_dir.mkdir(parents=True, exist_ok=True)

    def _load_existing_jobs(self) -> None:
        for meta_path in self.jobs_host_dir.glob("*/meta.json"):
            if meta_path.parent.name in self._jobs:
                continue
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                status = end_orphan(
                    meta_path.parent,
                    "failed",
                    BACKEND_ERROR,
                    "broker exited before job completed",
                )
                entry = _ManagedJob(status=status, host_dir=meta_path.parent)
                entry.clock_answered = status.applied_clock_mhz is not None
                entry.done_event.set()
                self._jobs[status.job_id] = entry
        self._order = sorted(
            self._jobs, key=lambda job_id: self._jobs[job_id].status.submitted_at
        )

    def _new_job_id(self) -> str:
        while True:
            candidate = f"j-{secrets.token_hex(4)}"
            if (
                candidate not in self._jobs
                and not (self.jobs_host_dir / candidate).exists()
            ):
                return candidate

    def _persist_meta(self, entry: _ManagedJob) -> None:
        payload = {
            "status": entry.status.to_dict(),
            "attempts": [a.to_dict() for a in entry.attempts],
        }
        with contextlib.suppress(OSError):
            _atomic_write_json(entry.host_dir / "meta.json", payload)

    def _record_telemetry(self, entry: _ManagedJob) -> None:
        record = {
            "job_id": entry.status.job_id,
            "backend": entry.status.backend,
            "requested": entry.status.submitted_at,
            "finished": entry.status.finished_at,
            "argv": " ".join(entry.status.argv)[:_RECORDED_ARGV],
            "cwd": entry.status.cwd,
            "gpus_requested": entry.status.gpus_requested,
            "timeout_s": entry.status.timeout_s,
            "lock_mhz": entry.status.lock_clock_mhz,
            "applied_mhz": entry.status.applied_clock_mhz,
            "state": entry.status.state,
            "exit": entry.status.exit_code,
            "attempts": [a.to_dict() for a in entry.attempts],
        }
        with (
            contextlib.suppress(OSError),
            self.telemetry_path.open("a", encoding="utf-8") as fh,
        ):
            fh.write(json.dumps(record) + "\n")

    def _build_mounts(self) -> tuple[MountSpec, ...]:
        mounts: list[MountSpec] = []
        if self.executor.backend == "docker" and self._staged_cell:
            for rel, read_only in _DOCKER_CELL_ENTRIES:
                host_path = self.cell_dir / rel
                if not read_only:
                    host_path.mkdir(parents=True, exist_ok=True)
                if host_path.exists():
                    mounts.append(
                        MountSpec(
                            source=host_path,
                            target=f"/workspace/{rel}",
                            read_only=read_only,
                        )
                    )
        for src, target in self._read_only:
            if src.exists():
                mounts.append(MountSpec(source=src, target=target, read_only=True))
        return tuple(mounts)

    def _broadcast(self, entry: _ManagedJob, event: dict[str, Any] | None) -> None:
        for q in list(entry.subscribers):
            q.put_nowait(event)

    def new_job(
        self,
        *,
        argv: Iterable[str],
        cwd: str = "",
        gpus: int = 1,
        timeout: float | None = None,
        lock_clock_mhz: int | None = None,
        git_sha: str | None = None,
        git_dirty: bool = False,
    ) -> _ManagedJob:
        """Validate a request and snapshot the workspace for it; ``JobRefused`` if it cannot."""
        command = tuple(str(x) for x in argv)
        if not command:
            raise JobRefused("command argv must be non-empty")
        try:
            cwd = normalize_rel_cwd(cwd)
        except ValueError as exc:
            raise JobRefused(str(exc)) from exc
        if isinstance(gpus, bool) or not isinstance(gpus, int) or gpus < 1:
            raise JobRefused("GPU count must be a positive integer")
        capacity = self.executor.capacity
        if capacity is not None and gpus > capacity:
            raise JobRefused(
                f"requested {gpus} GPUs, but backend '{self.executor.backend}' "
                f"capacity is {capacity}"
            )
        if lock_clock_mhz is not None and gpu_clocks.valid_mhz(lock_clock_mhz) is None:
            raise JobRefused(f"--lock-clock takes MHz from 1 to {gpu_clocks.MAX_MHZ}")

        job_id = self._new_job_id()
        out_rel = f".runs/jobs/{job_id}"
        entry = _ManagedJob(
            status=JobStatus(
                job_id=job_id,
                state="queued",
                backend=self.executor.backend,
                argv=command,
                cwd=cwd,
                gpus_requested=gpus,
                timeout_s=normalize_job_timeout(timeout),
                lock_clock_mhz=lock_clock_mhz,
                submitted_at=time.time(),
                log_path=f"{out_rel}/output.log",
                out_dir=f"{out_rel}/out/",
            ),
            host_dir=self.jobs_host_dir / job_id,
        )
        entry.host_dir.mkdir(mode=0o700)
        try:
            entry.dataset_binding = snapshot_workspace(
                self.repo_dir,
                entry.snap_dir,
                job_id=job_id,
                backend=self.executor.backend,
                dataset_names=self._dataset_names,
                git_sha=git_sha,
                git_dirty=git_dirty,
            )
            with agent_files.open_dir(self.repo_dir, entry.status.out_dir, create=True):
                pass
            self._open_log(entry)
        except OSError as exc:
            self._discard(entry)
            raise JobRefused(
                f"cannot snapshot the workspace: {exc.filename}: {exc.strerror}", 1
            ) from exc
        self._persist_meta(entry)
        return entry

    def _open_log(self, entry: _ManagedJob) -> None:
        entry.log = _JobLog(
            entry.host_dir / "output.log", self.repo_dir, entry.status.log_path
        )

    def _discard(self, entry: _ManagedJob) -> None:
        if entry.log is not None:
            entry.log.close()
        shutil.rmtree(entry.host_dir, ignore_errors=True)

    def staged_job(self, job_id: str) -> _ManagedJob:
        """A job :meth:`new_job` staged, perhaps in another process."""
        host_dir = self.jobs_host_dir / job_id
        meta = json.loads((host_dir / "meta.json").read_text(encoding="utf-8"))
        entry = _ManagedJob(JobStatus.from_dict(meta["status"]), host_dir)
        self._open_log(entry)
        return entry

    def start(self, entry: _ManagedJob, env: Mapping[str, str]) -> None:
        job_id = entry.status.job_id
        entry.env = {str(k): str(v) for k, v in env.items()}
        self._jobs[job_id] = entry
        self._order.append(job_id)
        entry.task = asyncio.create_task(self._run_job(entry), name=f"kda-job-{job_id}")

    async def submit(
        self,
        *,
        argv: Iterable[str],
        cwd: str = "",
        env: Mapping[str, str] | None = None,
        gpus: int = 1,
        timeout: float | None = None,
        lock_clock_mhz: int | None = None,
        git_sha: str | None = None,
        git_dirty: bool = False,
    ) -> tuple[JobStatus | None, dict[str, Any] | None]:
        """Snapshot the workspace and launch a background job immediately.

        Returns ``(JobStatus, None)`` on accepted enqueue, or ``(None, error_frame)``
        when the request is refused.
        """
        try:
            entry = await asyncio.to_thread(
                self.new_job,
                argv=argv,
                cwd=cwd,
                gpus=gpus,
                timeout=timeout,
                lock_clock_mhz=lock_clock_mhz,
                git_sha=git_sha,
                git_dirty=git_dirty,
            )
            if self._closed:
                self._discard(entry)
                raise JobRefused("the broker is closing", 1)
        except JobRefused as exc:
            return None, {"ok": False, "error": str(exc), "exit": exc.exit_code}
        self.start(entry, env or {})
        # Let fast prechecks or immediate GPU leases update the status that is returned,
        # but do not wait for a large workspace's copy.
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(entry.started.wait(), 0.1)
            await asyncio.sleep(0.015)
        return dataclasses.replace(entry.status), None

    def _hooks(self, entry: _ManagedJob) -> ExecHooks:
        st = entry.status

        def on_status(update: QueueUpdate) -> None:
            st.phase = update.phase
            st.position = update.position
            st.queue_depth = update.queue_depth
            if update.gpus:
                st.gpus = update.gpus
            if update.slurm_job_id is not None:
                st.slurm_job_id = update.slurm_job_id
            if update.slurm_state is not None:
                st.slurm_state = update.slurm_state
                # The reason Slurm gives goes with the state it gives it for.
                st.slurm_reason = update.slurm_reason
            if update.kcoral_status is not None:
                st.kcoral_status = update.kcoral_status
            if update.note:
                st.note = update.note
            if update.phase == "running" and st.state == "queued":
                st.state = "running"
                st.started_at = time.time()
                st.position = None

            clock_frame = st.lock_clock_mhz is not None and (
                update.locked_clock_mhz is not None
                or bool(update.note and "clock" in update.note.lower())
            )
            if clock_frame:
                entry.clock_answered = True
                if update.locked_clock_mhz is not None:
                    st.applied_clock_mhz = update.locked_clock_mhz
            frame: dict[str, Any] = {"job": st.to_dict()}
            if update.note:
                frame["n"] = update.note
                entry.write_log(f"[gpu-run] {update.note}\n")
            if clock_frame:
                frame["clock"] = update.locked_clock_mhz
            self._persist_meta(entry)
            self._broadcast(entry, frame)

        def on_output(stream: Literal["out", "err"], data: str) -> None:
            entry.write_log(data)
            self._broadcast(entry, {"s": stream, "d": data})

        def on_attempt_reset(next_attempt: int, reason: str, work_dir: Path) -> None:
            materialize_work_dir(entry.snap_dir, work_dir)
            if entry.log is not None:
                entry.log.reset(
                    f"[gpu-run] attempt {next_attempt - 1} aborted ({reason}); "
                    f"log reset for clean retry (attempt {next_attempt}/3)\n"
                )
            st.state = "queued"
            st.phase = "queued"
            st.note = reason
            st.applied_clock_mhz = None  # the next attempt locks (and reads back) again
            entry.clock_answered = False
            self._persist_meta(entry)
            self._broadcast(entry, {"reset": next_attempt, "n": reason})

        def on_attempt(attempt: LeaseAttempt) -> None:
            # What a job cancelled or failing after its lease keeps: it has no result.
            entry.attempts.append(attempt)

        return ExecHooks(
            on_status=on_status,
            on_output=on_output,
            on_attempt_reset=on_attempt_reset,
            on_attempt=on_attempt,
        )

    async def _execute(self, entry: _ManagedJob) -> ExecResult:
        await asyncio.to_thread(materialize_work_dir, entry.snap_dir, entry.work_dir)
        if entry.cancel_requested:
            raise asyncio.CancelledError
        st = entry.status
        request = ExecRequest(
            exec_id=st.job_id,
            work_dir=entry.work_dir,
            cwd=st.cwd,
            mounts=self._build_mounts(),
            dataset_binding=entry.dataset_binding,
            argv=st.argv,
            env=entry.env,
            gpus=st.gpus_requested,
            timeout_s=st.timeout_s,
            lock_clock_mhz=st.lock_clock_mhz,
        )
        entry.execution = asyncio.create_task(
            self.executor.execute(request, self._hooks(entry))
        )
        entry.started.set()
        return await entry.execution

    async def _run_job(self, entry: _ManagedJob) -> None:
        """Bring one job to its terminal state.

        Only ``entry.execution`` is ever cancelled, never this task: whatever happens, the
        outputs are collected, the state is recorded and everyone waiting is told.
        """
        state: JobState = "failed"
        exit_code = 1
        note: str | None = None
        backend_error = False
        try:
            try:
                result = await self._execute(entry)
            except asyncio.CancelledError:
                state, exit_code, note = "cancelled", 130, "job cancelled"
                self._note(entry, note)
            except Exception as exc:  # noqa: BLE001 - keep the resident job server alive
                backend_error = not isinstance(exc, ExecutorCapacityError)
                exit_code = BACKEND_ERROR if backend_error else 2
                if entry.cancel_requested:  # it failed to clean up
                    state, exit_code, backend_error = "cancelled", 130, False
                expected = isinstance(exc, ExecutorError)
                note = str(exc) if expected else f"job manager error: {exc}"
                self._note(entry, note)
            else:
                entry.attempts = list(result.attempts)
                entry.clock_answered = entry.clock_answered or result.clock_answered
                note = result.error_note
                if result.cancelled or entry.cancel_requested:
                    state, exit_code = "cancelled", 130
                elif result.timed_out:
                    state, exit_code = "timed_out", 124
                elif result.exit_code == 0:
                    state, exit_code = "completed", 0
                elif result.lease_timed_out or (
                    result.attempts
                    and result.attempts[-1].outcome in ("foreign", "error")
                ):
                    # The command never ran to its end.
                    exit_code, backend_error = BACKEND_ERROR, True
                else:
                    exit_code = int(result.exit_code)

            problems: list[str] = []
            if entry.execution is not None:
                problems = await asyncio.to_thread(self._publish, entry, state)
            if problems:
                more = f" (and {len(problems) - 3} more)" if len(problems) > 3 else ""
                lost = f"outputs not collected: {'; '.join(problems[:3])}{more}"
                self._note(entry, lost)
                note = f"{note}; {lost}" if note else lost
                if state == "completed":
                    state, exit_code, backend_error = "failed", BACKEND_ERROR, True
            await asyncio.to_thread(drop_copies, entry.host_dir)
        finally:
            st = entry.status
            # Why it ended, if not by its command: never the last progress note.
            st.note = note
            st.position = None
            st.finished_at = time.time()
            st.exit_code = exit_code
            st.backend_error = backend_error
            st.state = state
            # What a failed execution raised refers, through its frames, to all they held,
            # such as the workspace a remote executor sent; often in a cycle.
            entry.execution = None
            gc.collect()
            entry.done_event.set()
            self._persist_meta(entry)
            self._record_telemetry(entry)
            self._broadcast(entry, self._exit_frame(entry))
            self._broadcast(entry, None)
            entry.subscribers.clear()
            if entry.log is not None:
                entry.log.close()

    def _note(self, entry: _ManagedJob, text: str) -> None:
        entry.write_log(f"[gpu-run] {text}\n")
        self._broadcast(entry, {"n": text})

    @staticmethod
    def _clock_answer(entry: _ManagedJob) -> dict[str, int | None]:
        """What a client that asked for ``--lock-clock`` is told, once that is known."""
        st = entry.status
        if st.lock_clock_mhz is None or not entry.clock_answered:
            return {}
        refused = st.started_at is None and st.exit_code in (
            2,
            gpu_clocks.NO_PERMISSION,
        )
        # Only a clock read back from the cards; None when it is unknown or the lock was refused.
        return {"clock": None if refused else st.applied_clock_mhz}

    def _exit_frame(self, entry: _ManagedJob) -> dict[str, Any]:
        st = entry.status
        clock = self._clock_answer(entry)
        if st.lock_clock_mhz is not None and not clock:
            # Ended before its clock was locked (cancelled while queued, failed to start).
            clock = {"clock": None}
        return {
            "exit": st.exit_code if st.exit_code is not None else 1,
            "job": st.to_dict(),
            **clock,
        }

    def _publish(self, entry: _ManagedJob, state: JobState) -> list[str]:
        """Collect a finished job's artifacts and benchmark rows; what could not be, if any."""
        work_dir, snap_dir = entry.work_dir, entry.snap_dir
        st = entry.status
        problems: list[str] = []
        try:
            artifacts, problems = collect_artifacts(
                work_dir, snap_dir, self.repo_dir, st.out_dir
            )
            st.artifacts = tuple(artifacts)
        except Exception as exc:  # noqa: BLE001 - whatever a job left behind
            problems.append(f"artifacts: {exc}")
        if state != "cancelled":
            try:
                merge_benchmark_rows(
                    st.job_id, work_dir, snap_dir, self.repo_dir, self.csv_lock_path
                )
            except Exception as exc:  # noqa: BLE001
                problems.append(f"benchmark.csv: {exc}")
        return problems

    def get_status(self, job_id: str | None = None) -> JobStatus | None:
        if job_id is None:
            if not self._order:
                return None
            job_id = self._order[-1]
        entry = self._jobs.get(job_id)
        return dataclasses.replace(entry.status) if entry is not None else None

    def list_jobs(self) -> list[JobStatus]:
        return [
            dataclasses.replace(self._jobs[jid].status)
            for jid in self._order
            if jid in self._jobs
        ]

    def request_cancel(self, entry: _ManagedJob) -> None:
        # Once: a second one would interrupt the executor's own clean-up. An execution that
        # has finished keeps its result.
        if not entry.cancel_requested and not is_terminal_state(entry.status.state):
            execution = entry.execution
            entry.cancel_requested = execution is None or execution.cancel()

    async def cancel(self, job_id: str) -> JobStatus | None:
        entry = self._jobs.get(job_id)
        if entry is None:
            return None
        self.request_cancel(entry)
        await entry.done_event.wait()
        return dataclasses.replace(entry.status)

    async def aclose(self) -> None:
        self._closed = True
        for entry in self._jobs.values():
            self.request_cancel(entry)
        for entry in list(self._jobs.values()):
            await entry.done_event.wait()

    async def serve(self, sock_path: Path | None = None) -> CellJobServer:
        """Listen on ``<cell>/.runs/gpu.sock`` for async and blocking ``gpu-run`` clients."""
        resolved_sock = (
            Path(sock_path).resolve()
            if sock_path is not None
            else (self.host_runs_dir / "gpu.sock")
        )
        resolved_sock.parent.mkdir(parents=True, exist_ok=True)
        self._load_existing_jobs()
        with contextlib.suppress(FileNotFoundError):
            resolved_sock.unlink()

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            prev_cwd = os.getcwd()
            os.chdir(resolved_sock.parent)
            try:
                sock.bind(resolved_sock.name)
            finally:
                os.chdir(prev_cwd)

            conn_tasks: set[asyncio.Task[None]] = set()

            def _on_connect(
                reader: asyncio.StreamReader, writer: asyncio.StreamWriter
            ) -> None:
                task = asyncio.create_task(self._handle_client(reader, writer))
                conn_tasks.add(task)
                task.add_done_callback(conn_tasks.discard)

            server = await asyncio.start_unix_server(
                _on_connect, sock=sock, limit=_READ_LIMIT
            )
        except BaseException:
            sock.close()
            raise
        return CellJobServer(self, server, resolved_sock, conn_tasks)

    @staticmethod
    async def _send(writer: asyncio.StreamWriter, payload: Mapping[str, Any]) -> None:
        writer.write((json.dumps(payload) + "\n").encode("utf-8"))
        await writer.drain()

    @staticmethod
    async def _events(
        queue: asyncio.Queue[dict[str, Any] | None],
        reader: asyncio.StreamReader,
        timeout: float | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """A job's events until it ends.

        ``ConnectionError`` once the client is gone, ``TimeoutError`` after ``timeout``.
        """

        async def hang_up() -> None:
            while await reader.read(4096):
                pass

        deadline = None if timeout is None else time.monotonic() + timeout
        gone = asyncio.create_task(hang_up())
        try:
            while True:
                event = asyncio.create_task(queue.get())
                left = None if deadline is None else deadline - time.monotonic()
                done, _ = await asyncio.wait(
                    {event, gone}, timeout=left, return_when=asyncio.FIRST_COMPLETED
                )
                if gone in done or not done:
                    event.cancel()
                    raise ConnectionError("client gone") if done else TimeoutError
                if (frame := event.result()) is None:
                    return
                yield frame
        finally:
            gone.cancel()
            await asyncio.gather(gone, return_exceptions=True)

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            line = await reader.readline()
            if not line:
                return
            request = json.loads(line.decode("utf-8"))
            if request.get("v") != PROTOCOL:
                await self._send(
                    writer,
                    {"ok": False, "error": "unsupported gpu-run protocol", "exit": 2},
                )
                return
            op = request.get("op")
            if op == "submit":
                await self._op_submit(
                    request, reader, writer, wait=bool(request.get("wait", False))
                )
            elif op == "status":
                await self._op_status(request, writer)
            elif op == "ps":
                await self._send(
                    writer,
                    {"ok": True, "jobs": [j.to_dict() for j in self.list_jobs()]},
                )
            elif op == "logs":
                await self._op_logs(request, reader, writer)
            elif op == "wait":
                await self._op_wait(request, reader, writer)
            elif op == "cancel":
                await self._op_cancel(request, writer)
            else:
                await self._send(
                    writer, {"ok": False, "error": f"unknown op: {op!r}", "exit": 2}
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - report malformed requests cleanly
            with contextlib.suppress(Exception):
                await self._send(
                    writer, {"ok": False, "error": str(exc), "n": str(exc), "exit": 1}
                )
        finally:
            with contextlib.suppress(Exception):
                writer.close()
                await writer.wait_closed()

    async def _op_submit(
        self,
        request: Mapping[str, Any],
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        wait: bool,
    ) -> None:
        status, err = await self.submit(
            argv=request.get("argv") or (),
            cwd=str(request.get("cwd") or ""),
            env=request.get("env") or {},
            gpus=request.get("gpus", 1),
            timeout=request.get("timeout"),
            lock_clock_mhz=request.get("lock_clock_mhz"),
            git_sha=request.get("git_sha"),
            git_dirty=bool(request.get("git_dirty", False)),
        )
        # A refused job runs at no clock: the client that asked to lock it needs the answer.
        unlocked = {} if request.get("lock_clock_mhz") is None else {"clock": None}
        if err is not None:
            if wait:
                await self._send(writer, {"n": err["error"], **unlocked})
                await self._send(writer, {"exit": err["exit"]})
            else:
                await self._send(writer, {**err, **unlocked})
            return
        assert status is not None
        if not wait:
            # Refused before it ran: a command that ran exits as it likes.
            refused = (
                status.state == "failed"
                and status.started_at is None
                and status.exit_code in (2, gpu_clocks.NO_PERMISSION)
            )
            answer: dict[str, Any] = {"ok": not refused, "job": status.to_dict()}
            if refused:
                error = status.note or "job refused"
                answer |= {"error": error, "exit": status.exit_code, **unlocked}
            await self._send(writer, answer)
            return

        entry = self._jobs[status.job_id]
        try:
            await self._attach(entry, reader, writer)
        except ConnectionError:
            return

    async def _attach(
        self,
        entry: _ManagedJob,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        timeout: float | None = None,
        *,
        replay: bool = True,
    ) -> None:
        """The job's status, what it said so far (unless not ``replay``), then
        everything else as it happens, and its exit frame. ``ConnectionError`` once the
        client is gone; ``TimeoutError`` ``timeout`` seconds after the call."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._subscribed(entry) as queue:
            said = entry.read_log() if replay else ""
            ended = is_terminal_state(entry.status.state)
            await self._send(writer, {"job": entry.status.to_dict(), "v": PROTOCOL})
            for line in said.splitlines(keepends=True):
                if line.startswith("[gpu-run] "):
                    note = line.removeprefix("[gpu-run] ").rstrip("\n")
                    await self._send(writer, {"n": note, **self._clock_answer(entry)})
                else:
                    await self._send(writer, {"s": "out", "d": line})
            if ended:
                await self._send(writer, self._exit_frame(entry))
                return
            left = None if deadline is None else max(deadline - time.monotonic(), 0)
            async with contextlib.aclosing(self._events(queue, reader, left)) as events:
                async for event in events:
                    await self._send(writer, event)

    @contextlib.contextmanager
    def _subscribed(
        self, entry: _ManagedJob
    ) -> Iterator[asyncio.Queue[dict[str, Any] | None]]:
        """A queue of the job's events from now on; ``None`` ends it."""
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        if is_terminal_state(entry.status.state):
            queue.put_nowait(None)
        entry.subscribers.add(queue)
        try:
            yield queue
        finally:
            entry.subscribers.discard(queue)

    async def _op_status(
        self, request: Mapping[str, Any], writer: asyncio.StreamWriter
    ) -> None:
        raw_id = request.get("job_id")
        job_id = str(raw_id) if raw_id else None
        status = self.get_status(job_id)
        if status is None:
            label = job_id or "latest"
            await self._send(
                writer, {"ok": False, "error": f"unknown job: {label}", "exit": 1}
            )
            return
        await self._send(writer, {"ok": True, "job": status.to_dict()})

    async def _op_cancel(
        self, request: Mapping[str, Any], writer: asyncio.StreamWriter
    ) -> None:
        job_id = str(request.get("job_id") or "")
        if not job_id:
            await self._send(
                writer, {"ok": False, "error": "job_id is required", "exit": 2}
            )
            return
        status = await self.cancel(job_id)
        if status is None:
            await self._send(
                writer, {"ok": False, "error": f"unknown job: {job_id}", "exit": 1}
            )
            return
        await self._send(writer, {"ok": True, "job": status.to_dict()})

    async def _op_logs(
        self,
        request: Mapping[str, Any],
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        job_id = str(request.get("job_id") or "")
        entry = self._jobs.get(job_id)
        if entry is None:
            await self._send(
                writer, {"ok": False, "error": f"unknown job: {job_id}", "exit": 1}
            )
            return

        tail = request.get("tail")
        with self._subscribed(entry) as queue:
            text = entry.read_log()
            if isinstance(tail, int) and not isinstance(tail, bool) and tail >= 0:
                lines = text.splitlines(keepends=True)
                text = "".join(lines[-tail:] if tail > 0 else [])
            if text:
                await self._send(writer, {"d": text})
            if request.get("follow", False):
                async with contextlib.aclosing(self._events(queue, reader)) as events:
                    async for event in events:
                        if "reset" in event:
                            reset = {"reset": event["reset"], "n": event.get("n", "")}
                            await self._send(writer, reset)
                        elif "d" in event:
                            await self._send(writer, {"d": event["d"]})
                        elif "n" in event:
                            await self._send(writer, {"d": f"[gpu-run] {event['n']}\n"})
            st = entry.status
            await self._send(
                writer, {"eof": True, "state": st.state, "exit": st.exit_code}
            )

    async def _op_wait(
        self,
        request: Mapping[str, Any],
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        raw_id = request.get("job_id")
        job_id = str(raw_id) if raw_id else (self._order[-1] if self._order else "")
        entry = self._jobs.get(job_id)
        if entry is None:
            await self._send(
                writer,
                {"ok": False, "error": f"unknown job: {job_id or 'latest'}", "exit": 1},
            )
            return

        timeout = request.get("timeout")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, int | float)
            or not timeout > 0
        ):
            timeout = None
        try:
            replay = bool(request.get("replay", True))
            await self._attach(entry, reader, writer, timeout, replay=replay)
        except ConnectionError:
            return
        except TimeoutError:
            job = entry.status.to_dict()
            frame = {"ok": False, "exit": STILL_RUNNING, "job": job}
            await self._send(writer, frame | {"error": "still running"})
