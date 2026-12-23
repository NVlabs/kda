# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unified authoritative Judge runner over :class:`~kda.backends.executor.GpuExecutor`.

Evaluates untrusted candidate archives against KDA's per-task read-only snapshots
(:func:`kda.judge.snapshot.task_snapshot`) on any backend. Every attempt starts from a
new snapshot, a new evaluation directory and a new secret, all under the judge's own
work root:
- The task's datasets must be ready on this host
  (:func:`kda.datasets.require_task_datasets`), or on the remote ``kcoral`` or
  ``slurm`` worker, which gets a :class:`DatasetBinding` with their manifests.
- Task-driven prewarm (``task.eval.prewarm``) populates a trusted identity-bound
  cache and copies ``.nv``/``.triton``/``.tilelang``/``.cache`` into each evaluation's private
  workspace before running offline with ``FLASHINFER_NO_DOWNLOAD=1``.
- Every candidate run receives a fresh 256-bit ``BENCH_INPUT_SECRET``, verifies
  the resulting JSONL via :func:`parse_verified` (HMAC-SHA256, ``benchmarks_sha``,
  unique nonces, complete workload count), and retries up to 3 times on baseline
  A/B/A timing drift.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import hashlib
import hmac
import json
import secrets
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from kda import datasets
from kda.backends.executor import (
    DATASETS_DIR,
    DEFAULT_EXEC_HOOKS,
    DatasetBinding,
    ExecHooks,
    ExecPaths,
    ExecRequest,
    ExecResult,
    ExecutorError,
    GpuExecutor,
    LeaseAttempt,
    QueueUpdate,
)
from kda.tasks.spec import TaskSpec, build_eval_argv

from .evaluator import RawResult, SubmissionSpec
from .snapshot import task_snapshot

_HOME_CACHES = (".nv", ".triton", ".tilelang", ".cache")
_DRIFT_NOTE = "baseline A/B/A drift exceeded"
_DRIFT_ATTEMPTS = 3
_GPU_WAIT_TIMEOUT_S = 20 * 60

SEMANTIC_ERROR = "SEMANTIC ERROR"


class EvaluationError(RuntimeError):
    """The benchmark did not run to completion; no report may be produced."""


def drop_caches(eval_dir: Path) -> None:
    """Remove an ended evaluation's JIT caches, keeping its submission and results."""
    for name in _HOME_CACHES:
        shutil.rmtree(eval_dir / name, ignore_errors=True)


def crash_error(what: str, code: int, stderr: str | None) -> EvaluationError:
    """Build an :class:`EvaluationError` for a crashed benchmark without leaking holdout output."""
    stderr_text = stderr or ""
    if stderr_text:
        print(stderr_text[-1000:], file=sys.stderr, flush=True)
    message = f"{what} exited {code} (its output is in the judge's log)"
    verdicts = [line for line in stderr_text.splitlines() if SEMANTIC_ERROR in line]
    if verdicts:
        message += f": {verdicts[-1].strip()[:1000]}"
    return EvaluationError(message)


def _result_objects(text: str) -> list[dict[str, Any]]:
    objs: list[dict[str, Any]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise EvaluationError("benchmark result is not valid JSONL") from exc
        if not isinstance(obj, dict):
            raise EvaluationError("benchmark result object must be a JSON object")
        objs.append(obj)
    return objs


def parse_bench_jsonl(text: str) -> list[dict[str, Any]]:
    """Flatten harness result JSONL into per-workload rows."""
    return [row for obj in _result_objects(text) for row in obj.get("rows", [])]


def parse_verified(
    text: str, *, auth_key: str, benchmarks_sha: str, accuracy: list | None = None
) -> list[dict[str, Any]]:
    """Authenticate and flatten conductor-produced result objects."""
    if not auth_key:
        raise EvaluationError("benchmark result authentication key is empty")
    objs = _result_objects(text)
    rows: list[dict[str, Any]] = []
    nonces: set[str] = set()
    for obj in objs:
        signature = obj.get("hmac")
        signed = {key: value for key, value in obj.items() if key != "hmac"}
        payload = json.dumps(
            signed, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode()
        expected_signature = hmac.new(
            auth_key.encode(), payload, hashlib.sha256
        ).hexdigest()
        if not isinstance(signature, str) or not hmac.compare_digest(
            signature, expected_signature
        ):
            raise EvaluationError("benchmark result authentication failed")
        if obj.get("benchmarks_sha") != benchmarks_sha:
            raise EvaluationError("benchmark result resource digest mismatch")
        nonce = obj.get("nonce")
        if not isinstance(nonce, str) or not nonce or nonce in nonces:
            raise EvaluationError("benchmark result nonce is missing or reused")
        nonces.add(nonce)
        expected = obj.get("workload_count")
        got = obj.get("rows", [])
        got_count = len(got) if isinstance(got, list) else 0
        if (
            not isinstance(expected, int)
            or isinstance(expected, bool)
            or expected < 0
            or not isinstance(got, list)
            or got_count != expected
        ):
            raise EvaluationError(
                f"incomplete result: {got_count}/{expected} workloads"
            )
        rows.extend(got)
        if accuracy is not None:
            accuracy.extend(obj.get("accuracy", []))
    if not rows:
        raise EvaluationError("benchmark produced no workloads")
    return rows


def _drifted_workloads(rows: list[dict[str, Any]]) -> list[str]:
    return [
        str(row.get("id"))
        for row in rows
        if row.get("status") == "error" and _DRIFT_NOTE in str(row.get("note") or "")
    ]


def _run_seconds(res: ExecResult) -> float | None:
    """How long the attempt that produced ``res`` ran, GPU queueing left out
    (KCoral's clock also counts its upload and remote queue); None if unknown."""
    last = res.attempts[-1] if res.attempts else None
    if last is None or last.started_at is None or last.ended_at is None:
        return None
    seconds = last.ended_at - last.started_at
    # A clock stepped back mid-run measures nothing.
    return seconds if seconds > 0 else None


def require_task_datasets(task: TaskSpec) -> None:
    """Validate dataset readiness before an evaluation."""
    if not task.all_datasets:
        return
    try:
        datasets.require_task_datasets(task)
    except RuntimeError as exc:
        raise EvaluationError(str(exc)) from exc


def _remote_datasets(task: TaskSpec) -> DatasetBinding | None:
    if not task.all_datasets:
        return None
    return DatasetBinding(
        names=task.all_datasets,
        target_rel=DATASETS_DIR,
        base="resources",
        manifests={
            name: json.loads(task.manifest_path(name).read_text(encoding="utf-8"))
            for name in task.all_datasets
        },
    )


class JudgeRunner:
    """Execute authoritative evaluations over any :class:`GpuExecutor`."""

    def __init__(
        self,
        executor: GpuExecutor,
        *,
        work_root: Path,
        image: str | None = None,
        harness_root: Path | None = None,
    ) -> None:
        self.executor = executor
        self.work_root = Path(work_root)
        self.image = image
        self.harness_root = Path(harness_root) if harness_root is not None else None
        self._tls = threading.local()

        self._loop_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None
        self._closed = False

    @property
    def pinned_environment(self) -> dict[str, str]:
        return getattr(self.executor, "pinned_environment", {})

    @property
    def env_roots(self) -> tuple[Path, ...]:
        return getattr(self.executor, "env_roots", ())

    @contextlib.contextmanager
    def status_listener(self, callback: Callable[[QueueUpdate], None]):
        """Report the evaluations this thread runs to ``callback``."""
        self._tls.callback = callback
        try:
            yield
        finally:
            self._tls.callback = None

    @property
    def _emit_status(self) -> Callable[[QueueUpdate], None]:
        """This thread's listener, for the hooks of a request it is about to run.

        Looked up here, not when an update arrives: executors report from the event
        loop's thread, which runs every submission and has no listener of its own.
        """
        return getattr(self._tls, "callback", None) or DEFAULT_EXEC_HOOKS.on_status

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._loop_lock:
            if self._loop is not None and self._loop.is_running():
                return self._loop
            ready = threading.Event()
            loop = asyncio.new_event_loop()

            def _run_loop() -> None:
                asyncio.set_event_loop(loop)
                ready.set()
                loop.run_forever()

            thread = threading.Thread(
                target=_run_loop, name="kda-judge-runner-loop", daemon=True
            )
            thread.start()
            ready.wait()
            self._loop = loop
            self._loop_thread = thread
            return loop

    def _execute(self, request: ExecRequest, hooks: ExecHooks) -> ExecResult:
        loop = self._ensure_loop()
        fut = asyncio.run_coroutine_threadsafe(
            self.executor.execute(request, hooks), loop
        )
        try:
            return fut.result()
        except ExecutorError as exc:
            raise EvaluationError(str(exc)) from exc

    def close(self) -> None:
        with self._loop_lock:
            if self._closed:
                return
            self._closed = True
            loop = self._loop
            thread = self._loop_thread
            self._loop = None
            self._loop_thread = None
        if loop is not None and loop.is_running():
            with contextlib.suppress(Exception):
                asyncio.run_coroutine_threadsafe(self.executor.aclose(), loop).result(
                    timeout=15.0
                )
            loop.call_soon_threadsafe(loop.stop)
            if thread is not None:
                thread.join(timeout=5.0)
            with contextlib.suppress(Exception):
                loop.close()

    def _record_eval_leases(
        self,
        submission_id: str,
        kernel: str,
        requested_at: float,
        attempts: Iterable[LeaseAttempt],
    ) -> None:
        path = self.work_root / "gpu-evals.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in attempts:
            record = {
                "submission": submission_id,
                "kernel": kernel,
                "backend": self.executor.backend,
                "requested": requested_at,
                "leased": attempt.leased_at,
                "released": attempt.ended_at or time.time(),
                "gpus": list(attempt.gpus),
                "outcome": attempt.outcome,
            }
            with contextlib.suppress(OSError), path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")

    def prewarm_idle(self, task: TaskSpec) -> None:
        """Best effort only. A normal submission still checks the pinned cache."""
        try:
            with task_snapshot(
                task.task_dir, self.work_root, harness_root=self.harness_root
            ) as resources:
                self._ensure_prewarm(
                    submission_id="idle",
                    task=task,
                    resources=resources,
                    benchmarks_sha=resources.name,
                    dataset_binding=_remote_datasets(task),
                    idle_only=True,
                )
        except Exception as exc:  # noqa: BLE001 - an optional prewarm must never stop a judge.
            print(
                f"[judge] skipping early prewarm for {task.name}: {exc}",
                file=sys.stderr,
                flush=True,
            )

    def _ensure_prewarm(
        self,
        *,
        submission_id: str,
        task: TaskSpec,
        resources: Path,
        benchmarks_sha: str,
        dataset_binding: DatasetBinding | None,
        idle_only: bool = False,
    ) -> Path:
        """Populate or reuse the trusted prewarm cache of ``task`` on this runtime."""
        runtime = self.executor.runtime_identity()
        if idle_only and runtime is None:
            raise EvaluationError("unverified runtime cannot reuse prewarm results")
        # An unknown runtime matches no cache, so it is warmed afresh.
        key = runtime or secrets.token_hex(32)
        identity = hashlib.sha256(
            f"{task.name}\0{key}\0{benchmarks_sha}".encode()
        ).hexdigest()
        cache_root = self.work_root / ".prewarm-cache" / task.name
        cache_root.mkdir(parents=True, exist_ok=True)
        home = cache_root / identity
        marker = home / ".ready"
        lock_file = cache_root / f".{identity}.lock"

        with lock_file.open("a+b") as lock_fh:
            fcntl.flock(lock_fh, fcntl.LOCK_EX | (fcntl.LOCK_NB if idle_only else 0))
            if marker.is_file():
                return home

            shutil.rmtree(home, ignore_errors=True)
            home.mkdir(parents=True, exist_ok=True)
            stderr_chunks: list[str] = []

            def _build_prewarm_cmd(
                paths: ExecPaths,
            ) -> tuple[list[str], dict[str, str]]:
                assert paths.resources is not None
                argv = build_eval_argv(
                    task,
                    python=paths.python,
                    resources_root=paths.resources,
                    prewarm=True,
                )
                env = {
                    "HOME": paths.workspace,
                    "USER": "agent",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "BENCH_REPO_ROOT": paths.resources,
                }
                return argv, env

            req = ExecRequest(
                exec_id=f"prewarm-{submission_id}-{identity[:8]}",
                work_dir=home,
                resources_dir=resources,
                datasets=bool(task.all_datasets),
                dataset_binding=dataset_binding,
                build_command=_build_prewarm_cmd,
                prepend_pythonpath=True,
                gpus=task.gpu_count,
                timeout_s=float(task.eval.prewarm_timeout_s),
                lease_timeout_s=_GPU_WAIT_TIMEOUT_S,
                allow_network=True,
                collect_artifacts=False,
                idle_only=idle_only,
            )
            hooks = ExecHooks(
                on_status=self._emit_status,
                on_output=lambda s, d: stderr_chunks.append(d) if s == "err" else None,
            )
            res = self._execute(req, hooks)
            if res.lease_timed_out:
                raise EvaluationError(res.error_note)
            if res.timed_out:
                raise EvaluationError("cache prewarm timed out")
            if res.exit_code != 0:
                detail = ("".join(stderr_chunks) or res.error_note or "")[-1000:]
                raise EvaluationError(f"cache prewarm failed: {detail}")
            # An image rebuilt meanwhile under its tag warmed this cache for another runtime.
            if runtime is not None and runtime == self.executor.runtime_identity():
                marker.touch()

        return home

    def _seed_home_caches(self, prewarm_home: Path | None, eval_dir: Path) -> None:
        for name in _HOME_CACHES:
            shutil.rmtree(eval_dir / name, ignore_errors=True)
        if prewarm_home is None:
            return
        for name in _HOME_CACHES:
            src = prewarm_home / name
            if src.is_dir():
                shutil.copytree(
                    src,
                    eval_dir / name,
                    symlinks=True,
                    ignore=shutil.ignore_patterns(".ready"),
                )

    def _fresh_eval_dir(
        self, submission_dir: Path, eval_dir: Path, prewarm_home: Path | None
    ) -> None:
        """Start an attempt: the submission and the trusted caches, nothing else.

        A previous attempt's directory holds whatever its candidate wrote: results
        signed under a secret still in use, files in ``HOME`` and in the cwd of the
        trusted harness. It is renamed away before it is deleted because an aborted
        attempt's container may still be writing to it through its own mount.
        """
        if eval_dir.exists():
            old = self.work_root / f".old-{secrets.token_hex(8)}"
            eval_dir.rename(old)
            shutil.rmtree(old, ignore_errors=True)
        shutil.copytree(submission_dir, eval_dir / "submission")
        self._seed_home_caches(prewarm_home, eval_dir)

    def __call__(self, submission_dir: Path, spec: SubmissionSpec) -> RawResult:
        eval_dir = self.work_root / spec.submission_id
        drifted: list[str] = []
        try:
            for attempt in range(1, _DRIFT_ATTEMPTS + 1):
                with task_snapshot(
                    spec.task.task_dir, self.work_root, harness_root=self.harness_root
                ) as resources:
                    raw = self._attempt(
                        submission_dir, spec, resources, eval_dir, attempt
                    )
                drifted = _drifted_workloads(raw.rows)
                if not drifted:
                    return raw
        finally:
            drop_caches(eval_dir)
        raise EvaluationError(
            f"baseline timing did not stabilise in {_DRIFT_ATTEMPTS} attempts "
            f"(last unstable: {', '.join(drifted)}); the card was perturbed "
            "mid-measurement, so this submission was not scored"
        )

    def _attempt(
        self,
        submission_dir: Path,
        spec: SubmissionSpec,
        resources: Path,
        eval_dir: Path,
        attempt: int,
    ) -> RawResult:
        task = spec.task
        benchmarks_sha = resources.name
        dataset_binding: DatasetBinding | None = None
        if self.executor.backend in ("kcoral", "slurm"):
            dataset_binding = _remote_datasets(task)
        else:
            require_task_datasets(task)

        prewarm_home: Path | None = None
        if task.eval.prewarm:
            prewarm_home = self._ensure_prewarm(
                submission_id=spec.submission_id,
                task=task,
                resources=resources,
                benchmarks_sha=benchmarks_sha,
                dataset_binding=dataset_binding,
            )
        self._fresh_eval_dir(submission_dir, eval_dir, prewarm_home)

        input_secret = secrets.token_hex(32)
        out_rel = f"bench_results/judge_{spec.submission_id}_{attempt}.jsonl"
        stderr_chunks: list[str] = []

        def _build_eval_cmd(paths: ExecPaths) -> tuple[list[str], dict[str, str]]:
            assert paths.resources is not None
            argv = build_eval_argv(
                task,
                python=paths.python,
                resources_root=paths.resources,
                candidate_path=f"{paths.workspace}/submission/{spec.entrypoint}",
                prewarm=False,
            )
            env: dict[str, str] = {
                "HOME": paths.workspace,
                "USER": "agent",
                "PYTHONDONTWRITEBYTECODE": "1",
                "BENCH_REPO_ROOT": paths.resources,
                "BENCH_OUTPUT_JSONL": f"{paths.workspace}/{out_rel}",
                "BENCH_INPUT_SECRET": input_secret,
            }
            if task.eval.prewarm:
                env["FLASHINFER_NO_DOWNLOAD"] = "1"
            return argv, env

        def _reset(_attempt: int, _reason: str, _work_dir: Path) -> None:
            stderr_chunks.clear()
            self._fresh_eval_dir(submission_dir, eval_dir, prewarm_home)

        req = ExecRequest(
            exec_id=f"judge-{spec.submission_id}-{attempt}",
            work_dir=eval_dir,
            resources_dir=resources,
            datasets=bool(task.all_datasets),
            dataset_binding=dataset_binding,
            build_command=_build_eval_cmd,
            prepend_pythonpath=True,
            gpus=task.gpu_count,
            timeout_s=float(task.eval.timeout_s),
            lease_timeout_s=_GPU_WAIT_TIMEOUT_S,
            allow_network=False,
            artifact_glob=("bench_results/*.jsonl",),
        )
        ended: list[LeaseAttempt] = []
        hooks = ExecHooks(
            on_status=self._emit_status,
            on_output=lambda s, d: stderr_chunks.append(d) if s == "err" else None,
            on_attempt_reset=_reset,
            on_attempt=ended.append,
        )
        requested_at = time.time()
        try:
            res = self._execute(req, hooks)
        except BaseException:
            # Cancelled or failed: no result, only what the executor reported.
            self._record_eval_leases(
                spec.submission_id, spec.kernel, requested_at, ended
            )
            raise
        self._record_eval_leases(
            spec.submission_id, spec.kernel, requested_at, res.attempts
        )

        if res.lease_timed_out:
            raise EvaluationError(res.error_note)
        if res.timed_out:
            minutes = max(1, int(task.eval.timeout_s) // 60)
            raise EvaluationError(f"benchmark exceeded {minutes} minute timeout")
        if res.exit_code != 0:
            err_text = "".join(stderr_chunks) or res.error_note or ""
            raise crash_error("benchmark", res.exit_code, err_text)

        # The candidate could write here: never read through a link it left.
        jsonl_path = eval_dir.resolve() / out_rel
        if not jsonl_path.is_file() or jsonl_path.resolve() != jsonl_path:
            raise EvaluationError("benchmark produced no results file")
        accuracy = []
        rows = parse_verified(
            jsonl_path.read_text(encoding="utf-8"),
            auth_key=input_secret,
            benchmarks_sha=benchmarks_sha,
            accuracy=accuracy,
        )
        prov = res.provenance
        return RawResult(
            rows=rows,
            accuracy=tuple(accuracy),
            benchmarks_sha=benchmarks_sha,
            image_digest=(prov.runtime_digest if prov is not None else "")
            or self.image
            or f"{self.executor.backend}:unknown",
            gpu_model=prov.gpu_model if prov is not None else "unknown",
            driver_version=prov.driver_version if prov is not None else "unknown",
            cuda_version=prov.cuda_version if prov is not None else "unknown",
            wall_time_s=_run_seconds(res),
        )


__all__ = [
    "SEMANTIC_ERROR",
    "EvaluationError",
    "JudgeRunner",
    "crash_error",
    "drop_caches",
    "parse_bench_jsonl",
    "parse_verified",
    "require_task_datasets",
]
