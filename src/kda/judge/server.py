# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resident host-side and in-container authoritative Judge server.

Watches ``submissions/<cell>/<id>/READY``, maintains live per-cell queue and
per-submission status metadata in ``results/<cell>/_queue.json`` and
``results/<cell>/<id>/status.json``, evaluates against KDA's per-task snapshots
over any :class:`~kda.backends.executor.GpuExecutor` (``docker``, ``native``,
``kcoral``, or ``slurm``), and writes ``report.json`` + ``feedback.txt``.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as _dt
import fcntl
import json
import os
import re
import secrets
import stat
import sys
import tempfile
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from kda import docker_daemon
from kda.backends import (
    BackendKind,
    DockerExecutor,
    ExecutorConfigError,
    GpuExecutor,
    KcoralExecutor,
    NativeExecutor,
    QueueUpdate,
    SlurmConfig,
    SlurmExecutor,
)
from kda.tasks.loader import TaskCatalog, discover_tasks, load_task_toml
from kda.tasks.spec import KDA_RUNTIME_IMAGE

from ..gpu_locks import normalize_gpu_indices, parse_gpu_indices
from .evaluator import (
    DEFAULT_MAX_FILE_BYTES,
    DEFAULT_MAX_FILES,
    AuthoritativeEvaluator,
    SubmissionRejected,
    SubmissionSpec,
    extract_archive,
    validate_python_syntax,
)
from .progress import best_metric, read_ledger
from .report import InvalidReport
from .runner import EvaluationError, JudgeRunner
from .service import handle_submission

JudgeMode = Literal["async", "dedicated"]


_SUBMISSION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
_MAX_REQUEST_BYTES = 64 * 1024
_MAX_ARCHIVE_BYTES = DEFAULT_MAX_FILES * DEFAULT_MAX_FILE_BYTES
_INTERRUPTED = (
    "SUBMISSION ERROR — the judge stopped while evaluating this submission; "
    "submit it again"
)
# What a hidden-scored task's agent sees of a failed evaluation: its details can
# describe the hidden rows, so they go to the judge's log only.
_PRIVATE_ERROR = (
    "SUBMISSION ERROR — evaluation did not complete; this task keeps the details "
    "in the judge's log"
)


def _utc_iso(timestamp: float) -> str:
    return _dt.datetime.fromtimestamp(timestamp, _dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc_now_iso() -> str:
    return _utc_iso(time.time())


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(3)}.tmp")
    tmp.write_text(text, encoding="utf-8", errors="replace")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    _atomic_write(path, json.dumps(data, indent=2, sort_keys=True) + "\n")


def _evaluation_began(results: Path) -> bool:
    """Whether a judge got past queueing the submission these results are of."""
    try:
        status = json.loads((results / "status.json").read_text(encoding="utf-8"))
        return status["state"] != "queued"
    except FileNotFoundError:
        return False
    except (ValueError, KeyError, TypeError):
        return True


def _verdict_for(feedback: str) -> tuple[str, str]:
    stripped = feedback.strip()
    if stripped.startswith("SUBMISSION ACCEPTED"):
        return "done", "accepted"
    if stripped.startswith("SUBMISSION REJECTED"):
        return "done", "rejected"
    return "error", "error"


def _build_catalog(
    *,
    tasks_dirs: Sequence[Path | str] = (),
    task_dir: Path | None = None,
    task_catalog: TaskCatalog | None = None,
) -> TaskCatalog:
    if task_catalog is not None:
        return task_catalog
    if task_dir is not None:
        resolved = Path(task_dir).resolve()
        spec = load_task_toml(resolved)
        return TaskCatalog(
            tasks=MappingProxyType({spec.name: spec}),
            search_roots=(resolved,),
        )
    return discover_tasks(tasks_dirs)


def _read_drop(sub_dir: Path, name: str, max_bytes: int) -> bytes:
    """Read a file of a submission, whose directory the agent can rewrite at any time.

    No link is followed, so it names nothing else on this host, and a fifo never blocks.
    """
    try:
        dir_fd = os.open(sub_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fd = os.open(
                name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd
            )
        finally:
            os.close(dir_fd)
    except OSError as exc:
        raise SubmissionRejected(f"cannot read {name}: {exc.strerror}") from exc
    with open(fd, "rb") as fh:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise SubmissionRejected(f"{name} is not a regular file")
        data = fh.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise SubmissionRejected(f"{name} is larger than {max_bytes} bytes")
    return data


class _Submission:
    """A submission on its way through the judge, and its ``status.json``."""

    def __init__(
        self, sub_dir: Path, results: Path, *, backend: str, submitted_at_utc: str
    ) -> None:
        self.sub_dir = sub_dir
        self.results = results
        self.id = sub_dir.name
        self.cell = sub_dir.parent.name
        self.kernel = "unknown"
        # A hidden-scored task's evaluation: no backend note reaches status.json.
        self.private = False
        # Only shown in the queue; _judge rejects whatever request.json holds.
        with contextlib.suppress(Exception):
            self.kernel = str(self.read_request().get("kernel") or "unknown")
        self._lock = threading.Lock()
        self._status: dict[str, Any] = {
            "submission_id": self.id,
            "kernel": self.kernel,
            "state": "queued",
            "verdict": None,
            "backend": backend,
            "phase": None,
            "position": None,
            "queue_depth": None,
            "gpus": [],
            "backend_job_id": None,
            "slurm_job_id": None,
            "slurm_state": None,
            "slurm_reason": None,
            "kcoral_status": None,
            "detail": None,
            "submitted_at_utc": submitted_at_utc,
            "started_at_utc": None,
            "finished_at_utc": None,
            "ledger_row": None,
        }

    @property
    def state(self) -> str:
        return self._status["state"]

    def read_request(self) -> dict[str, Any]:
        return json.loads(_read_drop(self.sub_dir, "request.json", _MAX_REQUEST_BYTES))

    def update(self, **fields: Any) -> None:
        with self._lock:
            self._status.update(fields)
            _atomic_write_json(self.results / "status.json", self._status)

    def on_backend_status(self, update: QueueUpdate) -> None:
        """Show what the executor reports while it runs the evaluation."""
        fields: dict[str, Any] = {
            "phase": update.phase,
            "position": update.position,
            "queue_depth": update.queue_depth,
        }
        if update.gpus or update.phase != "running":
            fields["gpus"] = list(update.gpus)
        if update.slurm_job_id is not None:
            fields["slurm_job_id"] = update.slurm_job_id
            fields["backend_job_id"] = str(update.slurm_job_id)
        for name in ("slurm_state", "kcoral_status"):
            if getattr(update, name) is not None:
                fields[name] = getattr(update, name)
        if update.slurm_state is not None:
            # The reason Slurm gives goes with the state it gives it for.
            fields["slurm_reason"] = update.slurm_reason
        if update.note and not self.private:
            fields["detail"] = update.note
        with contextlib.suppress(OSError):
            self.update(**fields)

    def finish(
        self,
        feedback: str,
        *,
        ledger_row: int | None = None,
        timing_mode: str | None = None,
    ) -> None:
        state, verdict = _verdict_for(feedback)
        self.update(
            state=state,
            verdict=verdict,
            position=None,
            finished_at_utc=_utc_now_iso(),
            ledger_row=ledger_row,
        )
        if ledger_row is not None:
            report = {"ledger_row": ledger_row}
            if timing_mode:
                report["timing_mode"] = timing_mode
            _atomic_write_json(self.results / "report.json", report)
        # Last: the agent's client returns as soon as feedback.txt exists, and a
        # submission that has one is never judged again.
        _atomic_write(self.results / "feedback.txt", feedback + "\n")


class JudgeServer:
    """Watch a submissions directory, maintain live queue status, and score drops.

    The queue is the files themselves, so a restarted judge resumes it: a READY
    submission without ``feedback.txt`` is waiting. Its ``status.json`` says whether
    an evaluation ever began; one that did not finish is reported, not run again,
    so a submission that takes the judge down does so once. The agent can write to
    the submissions but only read the results, and the judge the other way round.
    """

    def __init__(
        self,
        submissions_dir: Path,
        results_dir: Path,
        *,
        evaluator: AuthoritativeEvaluator,
        ledger_path: Path,
        per_workload_dir: Path,
        work_root: Path | None = None,
        task_catalog: TaskCatalog | None = None,
        max_parallel: int = 1,
        evaluation_context=nullcontext,
        backend: str = "docker",
        mode: JudgeMode = "async",
        synchronous: bool = False,
    ) -> None:
        self.submissions_dir = Path(submissions_dir)
        self.results_dir = Path(results_dir)
        self.work_root = Path(work_root) if work_root is not None else None
        self.evaluator = evaluator
        self.task_catalog = task_catalog or discover_tasks()
        self.ledger_path = Path(ledger_path)
        self.per_workload_dir = Path(per_workload_dir)
        self.max_parallel = max(1, int(max_parallel))
        self.evaluation_context = evaluation_context
        self.backend = backend
        self.mode: JudgeMode = mode
        self.synchronous = synchronous

        self._lock = threading.Lock()
        self._tracked: dict[tuple[str, str], _Submission] = {}
        self._futures: list[Future[None]] = []
        self._pool: ThreadPoolExecutor | None = None
        # A second judge here would evaluate every submission twice, and take the
        # ones this judge is running for interrupted.
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self._sole_judge = (self.results_dir / ".judge.lock").open("a")
        try:
            fcntl.flock(self._sole_judge, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._sole_judge.close()
            raise RuntimeError(
                f"another judge already serves {self.results_dir}"
            ) from None
        self.write_initial_queue_files()

    def write_initial_queue_files(self) -> None:
        """Publish initial ``_queue.json`` in every known cell namespace."""
        cells: set[str] = set()
        for base in (self.submissions_dir, self.results_dir):
            if base.is_dir():
                for child in base.iterdir():
                    if child.is_dir() and not child.name.startswith("."):
                        cells.add(child.name)
        for cell in sorted(cells):
            self._write_cell_queue_locked(cell)

    def _write_cell_queue_locked(self, cell: str) -> None:
        queued = [item for item in self._tracked.values() if item.state == "queued"]
        running = [item for item in self._tracked.values() if item.state == "running"]
        total_depth = len(running) + len(queued)
        cell_queue: list[dict[str, Any]] = []
        for position, item in enumerate(queued, start=1):
            if item.cell != cell:
                continue
            cell_queue.append(
                {
                    "submission_id": item.id,
                    "kernel": item.kernel,
                    "position": position,
                    "queue_depth": total_depth,
                }
            )
            with contextlib.suppress(OSError):
                item.update(
                    position=position,
                    queue_depth=total_depth,
                    detail=f"queued ({position}/{total_depth})",
                )
        queue_doc = {
            "updated_at_utc": _utc_now_iso(),
            "backend": self.backend,
            "mode": self.mode,
            "max_parallel": self.max_parallel,
            "running_count": len(running),
            "queued_count": len(queued),
            "active": [
                {"submission_id": item.id, "kernel": item.kernel, "state": "running"}
                for item in running
                if item.cell == cell
            ],
            "queued": cell_queue,
        }
        with contextlib.suppress(OSError):
            _atomic_write_json(self.results_dir / cell / "_queue.json", queue_doc)

    def _refresh_all_queues_locked(self, extra_cell: str) -> None:
        cells = {item.cell for item in self._tracked.values()} | {extra_cell}
        for cell in sorted(cells):
            self._write_cell_queue_locked(cell)

    def _judge(self, item: _Submission) -> None:
        """Evaluate one submission and publish its verdict."""
        ledger_row: int | None = None
        timing_mode = None
        try:
            req = item.read_request()
            if req.get("submission_id") != item.id:
                raise SubmissionRejected("submission id does not match its directory")
            if req.get("token") != item.cell:
                raise SubmissionRejected(
                    "submission token does not match its cell directory"
                )
            try:
                task = self.task_catalog.get(str(req["kernel"]))
            except ValueError as exc:
                raise SubmissionRejected(str(exc)) from exc
            item.private = task.scoring.mode == "hidden" or bool(task.judge_datasets)
            requested_definition = req.get("definition")
            if (
                requested_definition is not None
                and requested_definition != task.definition
            ):
                raise SubmissionRejected("task definition does not match KDA's catalog")
            spec = SubmissionSpec(item.id, task, req["entrypoint"])

            # The ledger is the experiment's: another cell's best is not the agent's to see.
            prior_best_small = best_metric(
                read_ledger(self.ledger_path),
                "small_geomean",
                kernel=spec.kernel,
                cell=item.cell,
            )
            runner = self.evaluator.runner
            listener_cm = (
                runner.status_listener(item.on_backend_status)
                if hasattr(runner, "status_listener")
                else nullcontext()
            )
            # Out of the agent's reach: what is evaluated is what is recorded.
            if self.work_root is not None:
                self.work_root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                prefix=".submission-", dir=self.work_root
            ) as tmp:
                archive = Path(tmp) / "submission.tar.gz"
                archive.write_bytes(
                    _read_drop(item.sub_dir, archive.name, _MAX_ARCHIVE_BYTES)
                )
                extract_dir = Path(tmp) / "extracted"
                relpaths = extract_archive(archive, extract_dir)
                if spec.entrypoint not in relpaths:
                    raise SubmissionRejected(f"entrypoint not found: {spec.entrypoint}")
                # Stage 0 host syntax check before entering evaluation_context()
                # so dedicated mode never freezes the agent for a syntax error.
                validate_python_syntax(extract_dir, relpaths)
                with listener_cm, self.evaluation_context():
                    judged = handle_submission(
                        spec,
                        extract_dir,
                        relpaths,
                        self.evaluator,
                        ledger_path=self.ledger_path,
                        per_workload_dir=self.per_workload_dir,
                        created_at_utc=_utc_now_iso(),
                        cell=item.cell,
                        prior_best_small=prior_best_small,
                        check_syntax=False,
                    )
            feedback = judged.feedback
            ledger_row = judged.ref.row_index
            timing_mode = judged.timing_mode
        except SubmissionRejected as exc:
            feedback = f"SUBMISSION REJECTED — invalid artifact: {exc}"
        except EvaluationError as exc:
            feedback = f"SUBMISSION ERROR — evaluation did not complete: {exc}"
        except InvalidReport as exc:
            feedback = f"SUBMISSION ERROR — result failed validation: {exc}"
        except Exception as exc:  # noqa: BLE001
            # One submission must never end the daemon the other cells score with.
            feedback = (
                f"SUBMISSION ERROR — judge internal error: {type(exc).__name__}: {exc}"
            )
        if item.private and feedback.startswith("SUBMISSION ERROR"):
            print(
                f"[judge] {item.cell}/{item.id}: {feedback}",
                file=sys.stderr,
                flush=True,
            )
            feedback = _PRIVATE_ERROR
        item.finish(feedback, ledger_row=ledger_row, timing_mode=timing_mode)

    def _run(self, item: _Submission) -> None:
        try:
            with self._lock:
                # On disk before anything of the submission runs; a host that cannot
                # write it raises here, and the submission stays queued.
                item.update(
                    state="running",
                    position=None,
                    queue_depth=None,
                    detail=None,
                    started_at_utc=_utc_now_iso(),
                )
                self._refresh_all_queues_locked(item.cell)
            self._judge(item)
        finally:
            with self._lock:
                self._tracked.pop((item.cell, item.id), None)
                self._refresh_all_queues_locked(item.cell)

    def _ensure_pool(self) -> ThreadPoolExecutor:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(
                max_workers=self.max_parallel, thread_name_prefix="judge-eval"
            )
        return self._pool

    def _waiting(self) -> list[_Submission]:
        """READY submissions with no feedback that this judge does not hold, oldest first."""
        found: list[tuple[int, _Submission]] = []
        for cell_dir in sorted(self.submissions_dir.iterdir()):
            if not cell_dir.is_dir():
                continue
            cell_results = self.results_dir / cell_dir.name
            if not (cell_results / "_queue.json").exists():
                with self._lock:
                    self._write_cell_queue_locked(cell_dir.name)
            try:
                drops = sorted(cell_dir.iterdir())
            except OSError:
                continue  # the agent can make its own directory unreadable
            for sub in drops:
                # The id names the judge's own files: a directory in the work root,
                # the results and the per-workload table.
                if not _SUBMISSION_ID.fullmatch(sub.name) or sub.is_symlink():
                    continue
                with self._lock:
                    if (cell_dir.name, sub.name) in self._tracked:
                        continue
                if (cell_results / sub.name / "feedback.txt").exists():
                    continue
                try:
                    ready = os.lstat(sub / "READY")
                except OSError:
                    continue
                item = _Submission(
                    sub,
                    cell_results / sub.name,
                    backend=self.backend,
                    submitted_at_utc=_utc_iso(ready.st_ctime),
                )
                found.append((ready.st_ctime_ns, item))
        found.sort(key=lambda entry: entry[0])
        return [item for _ready, item in found]

    def poll_once(self, *, wait: bool = True) -> list[str]:
        """Claim every waiting submission; dispatch non-blockingly when ``wait=False``."""
        with self._lock:
            done = [fut for fut in self._futures if fut.done()]
            self._futures = [fut for fut in self._futures if not fut.done()]
        for fut in done:
            fut.result()  # a host error in the background reaches serve() too
        if not self.submissions_dir.is_dir():
            return []
        claimed: list[_Submission] = []
        for item in self._waiting():
            if _evaluation_began(item.results):
                item.finish(_INTERRUPTED)
                continue
            with self._lock:
                self._tracked[(item.cell, item.id)] = item
                self._refresh_all_queues_locked(item.cell)
            claimed.append(item)
        if not claimed:
            return []

        if self.synchronous or (wait and self.max_parallel <= 1 and self._pool is None):
            try:
                for item in claimed:
                    self._run(item)
            finally:
                with self._lock:
                    for item in claimed:
                        self._tracked.pop((item.cell, item.id), None)
        else:
            pool = self._ensure_pool()
            futures = [pool.submit(self._run, item) for item in claimed]
            with self._lock:
                self._futures.extend(futures)
            if wait:
                for fut in futures:
                    fut.result()
        return [item.id for item in claimed]

    def wait_idle(self, timeout: float | None = None) -> None:
        """Wait for all currently dispatched background evaluations to complete."""
        deadline = time.monotonic() + timeout if timeout is not None else None
        while True:
            with self._lock:
                pending = [f for f in self._futures if not f.done()]
            if not pending:
                return
            rem = (
                max(0.0, deadline - time.monotonic()) if deadline is not None else None
            )
            pending[0].result(timeout=rem)

    def close(self) -> None:
        """Finish what is running; what is queued waits for the next judge."""
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        runner = getattr(self.evaluator, "runner", None)
        if hasattr(runner, "close"):
            runner.close()
        self._sole_judge.close()

    def serve(self, *, interval: float = 0.5, should_stop=None) -> None:
        startup = True
        try:
            while not (should_stop and should_stop()):
                try:
                    claimed = self.poll_once(wait=False)
                    if (
                        startup
                        and not claimed
                        and self.backend == "slurm"
                        and len(self.task_catalog) == 1
                    ):
                        runner = self.evaluator.runner
                        task = next(iter(self.task_catalog.all().values()))
                        if (
                            task.eval.prewarm
                            and isinstance(runner, JudgeRunner)
                            and isinstance(runner.executor, SlurmExecutor)
                            and runner.executor.config.prewarm_on_idle
                        ):
                            self._futures.append(
                                self._ensure_pool().submit(runner.prewarm_idle, task)
                            )
                    startup = False
                except OSError as exc:
                    # A host error (a full disk, a vanished directory) must not end
                    # the daemon.
                    print(
                        f"[judge] poll failed, retrying: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(max(interval, 30.0))
                time.sleep(interval)
        finally:
            self.close()


def _parse_gpu_indices(value: str) -> tuple[int, ...]:
    try:
        return parse_gpu_indices(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _parse_env_assignment(value: str) -> tuple[str, str]:
    key, sep, val = value.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {value!r}")
    return key, val


def build_server(
    *,
    submissions_dir: Path,
    results_dir: Path,
    work_root: Path,
    ledger: Path,
    per_workload_dir: Path,
    backend: BackendKind = "docker",
    executor: GpuExecutor | None = None,
    max_parallel: int = 1,
    gpu_indices: Iterable[int | str] | None = None,
    image: str = KDA_RUNTIME_IMAGE,
    native_python: Path | None = None,
    native_env: Mapping[str, str] | None = None,
    native_env_roots: Iterable[Path] = (),
    lease_gpus: bool = True,
    kcoral_url: str | None = None,
    remote_datasets_dir: str | None = None,
    slurm_config: Path | None = None,
    tasks_dirs: Sequence[Path | str] = (),
    task_dir: Path | None = None,
    task_catalog: TaskCatalog | None = None,
    evaluation_context=nullcontext,
    mode: JudgeMode = "async",
    synchronous: bool = False,
) -> JudgeServer:
    """Assemble a :class:`JudgeServer` over any :class:`GpuExecutor` backend."""
    allowed_gpu_indices = normalize_gpu_indices(gpu_indices)
    if executor is None:
        if backend == "docker":
            executor = DockerExecutor(image, gpu_indices=allowed_gpu_indices)
        elif backend == "native":
            py = native_python if native_python is not None else Path(sys.executable)
            executor = NativeExecutor(
                py,
                env=native_env,
                env_roots=native_env_roots,
                gpu_indices=allowed_gpu_indices,
                pin_environment=True,
                lease_gpus=lease_gpus,
            )
        elif backend == "kcoral":
            if not kcoral_url:
                raise ExecutorConfigError("--backend kcoral requires --kcoral-url")
            executor = KcoralExecutor(
                kcoral_url,
                remote_datasets_dir=remote_datasets_dir,
                max_concurrent=max(4, int(max_parallel)),
            )
        elif backend == "slurm":
            if slurm_config is None:
                raise ExecutorConfigError("--backend slurm requires --slurm-config")
            cfg = SlurmConfig.from_json(slurm_config)
            if remote_datasets_dir:
                cfg = dataclasses.replace(cfg, remote_datasets_root=remote_datasets_dir)
            img_override = image if image != KDA_RUNTIME_IMAGE else None
            executor = SlurmExecutor(cfg, image_override=img_override)
        else:
            raise ExecutorConfigError(f"unsupported backend: {backend!r}")

    runner = JudgeRunner(
        executor,
        work_root=work_root,
        image=image if backend == "docker" else None,
    )
    catalog = _build_catalog(
        tasks_dirs=tasks_dirs, task_dir=task_dir, task_catalog=task_catalog
    )
    return JudgeServer(
        submissions_dir,
        results_dir,
        evaluator=AuthoritativeEvaluator(runner),
        task_catalog=catalog,
        ledger_path=ledger,
        per_workload_dir=per_workload_dir,
        work_root=work_root,
        max_parallel=max_parallel,
        evaluation_context=evaluation_context,
        backend=executor.backend,
        mode=mode,
        synchronous=synchronous,
    )


def build_native_server(
    *,
    submissions_dir: Path,
    results_dir: Path,
    work_root: Path,
    ledger: Path,
    per_workload_dir: Path,
    python: Path,
    env: Mapping[str, str] | None = None,
    env_roots: Iterable[Path] = (),
    max_parallel: int = 1,
    gpu_indices: Iterable[int | str] | None = None,
    lease_gpus: bool = True,
    evaluation_context=nullcontext,
    tasks_dirs: Sequence[Path | str] = (),
    task_dir: Path | None = None,
    task_catalog: TaskCatalog | None = None,
    mode: JudgeMode = "async",
    synchronous: bool = False,
) -> JudgeServer:
    """Assemble a Docker-free :class:`JudgeServer` backed by :class:`NativeExecutor`."""
    return build_server(
        submissions_dir=submissions_dir,
        results_dir=results_dir,
        work_root=work_root,
        ledger=ledger,
        per_workload_dir=per_workload_dir,
        backend="native",
        native_python=python,
        native_env=env,
        native_env_roots=env_roots,
        lease_gpus=lease_gpus,
        max_parallel=max_parallel,
        gpu_indices=gpu_indices,
        evaluation_context=evaluation_context,
        tasks_dirs=tasks_dirs,
        task_dir=task_dir,
        task_catalog=task_catalog,
        mode=mode,
        synchronous=synchronous,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the resident host-side authoritative judge daemon."""
    parser = argparse.ArgumentParser(description="out-of-docker kernel judge daemon")
    parser.add_argument("--submissions-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--per-workload-dir", type=Path, required=True)
    parser.add_argument(
        "--backend",
        choices=("docker", "native", "kcoral", "slurm"),
        default=None,
        help="execution backend for evaluations (default: docker, or native with --native-python)",
    )
    parser.add_argument(
        "--tasks-dir",
        type=Path,
        action="append",
        default=[],
        help="additional directory to scan for task.toml definitions (repeatable)",
    )
    parser.add_argument(
        "--task-dir",
        type=Path,
        default=None,
        help="single self-contained task directory to serve (for per-cell judges)",
    )
    parser.add_argument(
        "--image",
        default=KDA_RUNTIME_IMAGE,
        metavar="IMAGE",
        help=f"runtime image for evaluation containers (default: {KDA_RUNTIME_IMAGE})",
    )
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument(
        "--gpu-indices",
        type=_parse_gpu_indices,
        metavar="INDEX[,INDEX...]",
        help="physical GPU indices available to the judge (default: all)",
    )
    parser.add_argument(
        "--max-parallel",
        type=int,
        default=1,
        help="submissions evaluated concurrently (default: %(default)s)",
    )
    parser.add_argument(
        "--native-python",
        type=Path,
        metavar="PATH",
        help="evaluate directly under this local Python interpreter",
    )
    parser.add_argument(
        "--native-env",
        type=_parse_env_assignment,
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="environment for --native-python (repeatable)",
    )
    parser.add_argument(
        "--native-env-root",
        type=Path,
        action="append",
        default=[],
        metavar="PATH",
        help="additional host tree content-pinned around every native measurement (repeatable)",
    )
    parser.add_argument("--kcoral-url", default=None, help="remote KCoral server URL")
    parser.add_argument(
        "--slurm-config", type=Path, default=None, help="Slurm JSON config file"
    )
    parser.add_argument(
        "--remote-datasets-dir",
        "--kcoral-datasets-dir",
        dest="remote_datasets_dir",
        default=None,
        help="remote datasets root on KCoral or Slurm workers",
    )

    args = parser.parse_args(argv)
    backend: BackendKind = args.backend or (
        "native" if args.native_python is not None else "docker"
    )

    if (args.native_env or args.native_env_root) and backend != "native":
        parser.error(
            "--native-env and --native-env-root require --backend native or --native-python"
        )
    if (
        backend == "native"
        and args.native_python is None
        and (args.native_env or args.native_env_root)
    ):
        parser.error("--native-env and --native-env-root require --native-python")
    if backend == "native" and args.image != KDA_RUNTIME_IMAGE:
        parser.error("--image names a Docker image and native backend runs none")

    if backend == "docker":
        try:
            docker_daemon.select()
        except RuntimeError as error:
            parser.error(str(error))

    try:
        server = build_server(
            submissions_dir=args.submissions_dir,
            results_dir=args.results_dir,
            work_root=args.work_root,
            ledger=args.ledger,
            per_workload_dir=args.per_workload_dir,
            backend=backend,
            gpu_indices=args.gpu_indices,
            image=args.image,
            native_python=args.native_python,
            native_env=dict(args.native_env),
            native_env_roots=args.native_env_root,
            kcoral_url=args.kcoral_url,
            remote_datasets_dir=args.remote_datasets_dir,
            slurm_config=args.slurm_config,
            max_parallel=args.max_parallel,
            tasks_dirs=args.tasks_dir,
            task_dir=args.task_dir,
        )
    except (ExecutorConfigError, FileNotFoundError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    if backend == "native":
        runner = server.evaluator.runner
        py_shown = args.native_python or Path(sys.executable)
        print(
            f"[judge] watching {args.submissions_dir} "
            f"(native {py_shown}, {len(runner.pinned_environment)} files "
            f"pinned across {len(runner.env_roots)} root(s))",
            flush=True,
        )
    elif backend == "docker":
        print(
            f"[judge] watching {args.submissions_dir} (image {args.image})",
            flush=True,
        )
    else:
        print(
            f"[judge] watching {args.submissions_dir} (backend {backend})",
            flush=True,
        )

    server.serve(interval=args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
