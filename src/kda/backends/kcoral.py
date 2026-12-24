# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""KCoral remote execution backend implementing :class:`GpuExecutor`.

Runs both agent ``gpu-run`` jobs and authoritative Judge evaluations on a remote
KCoral server via ``kcoral.client`` (lazy-imported from the optional ``kcoral``
extra so core ``kda`` stays dependency-free when KCoral is not used).

**A KCoral server has no authentication and runs whatever it is sent.** Anyone who can
open its URL runs code on the GPU host as the server's user, so expose it only to
trusted hosts and never to an agent's container. Requests are separated by the server's
bubblewrap sandbox alone: with ``--sandbox none`` (or when bubblewrap cannot start, in
which case the server silently falls back to it) any concurrent job can read and modify
an evaluation, secrets included. The worker reports which mode it ran in; it is part of
the recorded runtime identity and a note warns about unsandboxed evaluations. Datasets
must be in the server's ``--sandbox-readonly-path`` list.

Limits of the API this module has to live with:

- The server clamps a request's timeout to its ``--max-timeout-seconds`` (900 s unless
  raised) and reports neither the maximum nor the clamping. The worker enforces the
  request's own limit and the server is asked for a little more, so a server-side
  timeout always means the server's maximum: it fails the request as such, and later
  requests that cannot fit are refused at once.
- Nothing cancels a request. A cancelled job, or one whose client died, keeps its GPU
  until it ends or reaches its time limit; the request id in the cancellation note
  identifies it in the server's log.
- ``/health`` reports library versions and the server instance, not an image digest.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import os
import secrets
import tarfile
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from . import kcoral_worker
from .executor import (
    DEFAULT_EXEC_HOOKS,
    BackendKind,
    DatasetBinding,
    ExecHooks,
    ExecPaths,
    ExecProvenance,
    ExecRequest,
    ExecResult,
    ExecutorCapacityError,
    ExecutorConfigError,
    ExecutorError,
    LeaseAttempt,
    QueueUpdate,
    resolve_exec_command,
)

_DEFAULT_OUTPUT_LIMIT_BYTES = 16 * 1024**2
_LARGE_CACHE_BYTES = 1024**2
_DEFAULT_HEARTBEAT_S = 30.0
_DATASET_SYMLINK_REL = "dataset/datasets"
_HEALTH_TIMEOUT_S = 30.0
# Asked of the server beyond the request's own limit, which the worker enforces.
_OVERHEAD_S = 120.0
_UNSANDBOXED = (
    "this KCoral server runs requests without its sandbox, where every request can read "
    "and alter every other one's; it is not used"
)
_DEFAULT_SERVER_MAX_S = 900.0


def _import_kcoral_client() -> tuple[Any, Any]:
    """Lazy-import ``kcoral.client.{Client, Program}`` with a clear error if absent."""
    try:
        from kcoral.client import Client, Program
    except (ImportError, ModuleNotFoundError) as exc:
        raise ExecutorConfigError(
            "KCoral backend requires the optional 'kcoral' extra: "
            "run `uv sync --extra kcoral`"
        ) from exc
    return Client, Program


def _connect(url: str, request_id: str | None = None) -> Any:
    client_cls, _ = _import_kcoral_client()
    if request_id is None:
        return client_cls(url)
    return client_cls(url, headers={"X-Request-ID": request_id})


def _new_program() -> Any:
    _, program_cls = _import_kcoral_client()
    return program_cls()


def _health(url: str) -> dict[str, Any]:
    with _connect(url) as client:
        return dict(client.health())


def _execute_program(
    url: str,
    program: Any,
    *,
    request_id: str,
    timeout_s: float,
    gpus: int,
    output_limit_bytes: int,
) -> Any:
    with _connect(url, request_id) as client:
        return client.execute(
            program,
            timeout_seconds=timeout_s,
            gpu_count=gpus if gpus > 1 else None,
            output_limit_bytes=output_limit_bytes,
        )


def _in_thread(fn: Callable[[], Any]) -> asyncio.Future[Any]:
    """Run one blocking call in its own daemon thread.

    A request blocks until the server answers, even one nobody waits for any more, so
    it must not occupy a pool another call needs or keep this process alive.
    """
    loop = asyncio.get_running_loop()
    future: asyncio.Future[Any] = loop.create_future()

    def settle(setter: Callable[[Any], None], value: Any) -> None:
        if not future.done():
            setter(value)

    def call() -> None:
        try:
            outcome = (future.set_result, fn())
        except Exception as exc:  # noqa: BLE001 - delivered to the awaiting coroutine
            outcome = (future.set_exception, exc)
        with contextlib.suppress(RuntimeError):  # the loop has closed meanwhile
            loop.call_soon_threadsafe(settle, *outcome)

    threading.Thread(target=call, name="kda-kcoral", daemon=True).start()
    return future


def _server_identity(health: dict[str, Any]) -> str | None:
    """What ``/health`` says the server is; its instance changes with every restart."""
    instance = health.get("instance_id")
    if not instance:
        return None
    details = {**(health.get("target") or {}), **(health.get("versions") or {})}
    fields = [f"instance={instance}", *(f"{k}={v}" for k, v in sorted(details.items()))]
    return "kcoral:" + ";".join(fields)


def _unpack_caches(artifacts: Any, home: Path) -> None:
    # The server is not trusted with this host: nothing may reach outside ``home``.
    try:
        archive = _read_artifact_bytes(artifacts.files[kcoral_worker.CACHES_FILE])
        with kcoral_worker.CacheArchive.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(home, filter="data")
    except (AttributeError, KeyError, OSError, tarfile.TarError) as exc:
        raise ExecutorError(f"KCoral returned unusable caches: {exc}") from exc


@dataclass(frozen=True)
class _PreparedUpload:
    work_files: dict[str, bytes]
    work_hashes: dict[str, str]
    work_dirs: list[str]
    executable: list[str]
    resource_files: dict[str, bytes]
    resource_dirs: list[str]
    dataset_binding: dict[str, Any] | None
    caches: bytes | None


def _collect_upload(
    request: ExecRequest,
    *,
    remote_datasets_dir: str | None,
) -> _PreparedUpload:
    work_root = request.work_dir.resolve()
    if not work_root.is_dir():
        raise FileNotFoundError(f"work_dir does not exist: {work_root}")

    work_paths: dict[str, Path] = {}
    work_dirs_set: set[str] = set()
    for entry in kcoral_worker.paths(work_root):
        rel = entry.relative_to(work_root).as_posix()
        if entry.is_dir():
            work_dirs_set.add(rel)
        else:
            work_paths[rel] = entry

    work_mount = PurePosixPath(request.work_mount)
    for mount in request.mounts:
        target = PurePosixPath(mount.target)
        if not target.is_relative_to(work_mount):
            continue
        source = Path(mount.source)
        if not source.exists() or source.is_symlink():
            continue
        prefix = target.relative_to(work_mount)
        if source.is_file():
            rel = prefix.as_posix()
            if rel and rel != ".":
                work_paths[rel] = source
            continue
        if prefix.as_posix() not in ("", "."):
            work_dirs_set.add(prefix.as_posix())
        for entry in kcoral_worker.paths(source):
            rel = (prefix / entry.relative_to(source)).as_posix()
            if entry.is_dir():
                work_dirs_set.add(rel)
            else:
                work_paths[rel] = entry

    work_files = {rel: path.read_bytes() for rel, path in sorted(work_paths.items())}
    work_hashes = {
        rel: hashlib.sha256(data).hexdigest() for rel, data in work_files.items()
    }
    executable = [
        rel for rel, path in sorted(work_paths.items()) if path.stat().st_mode & 0o111
    ]

    resource_files: dict[str, bytes] = {}
    resource_dirs_set: set[str] = set()
    caches: bytes | None = None
    if request.resources_dir is not None:
        # The judge put the caches of its prewarm run here; agent jobs bring none.
        if any(
            (work_root / name).is_dir() for name in kcoral_worker._PREWARM_CACHE_SUBDIRS
        ):
            caches = kcoral_worker.pack_caches(work_root)
        res_root = request.resources_dir.resolve()
        if not res_root.is_dir():
            raise FileNotFoundError(f"resources_dir does not exist: {res_root}")
        for entry in kcoral_worker.resources_paths(res_root):
            rel = entry.relative_to(res_root).as_posix()
            if entry.is_dir():
                resource_dirs_set.add(rel)
            else:
                resource_files[rel] = entry.read_bytes()

    binding: DatasetBinding | None = request.dataset_binding
    if binding is None and (work_root / _DATASET_SYMLINK_REL).is_symlink():
        binding = DatasetBinding(
            names=(),
            target_rel=_DATASET_SYMLINK_REL,
            base="work",
        )
    binding_payload: dict[str, Any] | None = None
    if binding is not None:
        binding_payload = {
            "names": list(binding.names),
            "target_rel": binding.target_rel,
            "base": binding.base,
            "manifests": {
                str(name): dict(meta) for name, meta in binding.manifests.items()
            },
            "remote_datasets_dir": remote_datasets_dir,
        }

    return _PreparedUpload(
        work_files=work_files,
        work_hashes=work_hashes,
        work_dirs=sorted(work_dirs_set),
        executable=executable,
        resource_files=dict(sorted(resource_files.items())),
        resource_dirs=sorted(resource_dirs_set),
        dataset_binding=binding_payload,
        caches=caches,
    )


def _build_program(
    request: ExecRequest,
    upload: _PreparedUpload,
    *,
    argv: list[str],
    env: dict[str, str],
    return_caches: bool,
    arch: str | None = None,
) -> Any:
    program = _new_program()
    if upload.caches is not None:
        program.upload_file(blob=upload.caches, path=kcoral_worker.CACHES_FILE)
    for rel, data in upload.work_files.items():
        program.upload_file(blob=data, path=f"work/{rel}")
    for rel, data in upload.resource_files.items():
        program.upload_file(blob=data, path=f"resources/{rel}")

    worker_source = Path(kcoral_worker.__file__).read_text(encoding="utf-8")
    module = program.upload(kind="module", source=worker_source)
    runner = program.get_function(module=module, name="execute_sandbox")
    timeout = float(request.timeout_s)
    if return_caches and arch and "task/kcoral_prebuild.py" in upload.resource_files:
        build = program.get_function(module=module, name="prebuild", cpu_only=True)
        timeout = program.run(fn=build, args=[arch, timeout])
    outcome = program.run(
        fn=runner,
        args=[
            argv,
            request.cwd,
            env,
            request.work_mount,
            upload.work_hashes,
            upload.executable,
            upload.work_dirs,
            request.resources_dir is not None,
            upload.resource_dirs,
            request.prepend_pythonpath,
            upload.dataset_binding,
            timeout,
            request.collect_artifacts,
            list(request.artifact_glob),
            return_caches,
        ],
    )
    program.return_(key="outcome", value=outcome)
    program.return_folder(key="artifacts", path="outputs")
    return program


def _validate_relpath(rel: str) -> PurePosixPath:
    pure = PurePosixPath(rel)
    if not rel or pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"unsafe artifact path: {rel!r}")
    return pure


def _read_artifact_bytes(entry: Any) -> bytes:
    if isinstance(entry, (bytes, bytearray, memoryview)):
        return bytes(entry)
    return entry.read_bytes()


def _atomic_write_bytes(destination: Path, data: bytes, *, executable: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.parent / f".kda-kcoral-{secrets.token_hex(8)}"
    try:
        tmp_path.write_bytes(data)
        tmp_path.chmod(0o755 if executable else 0o644)
        os.replace(tmp_path, destination)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _write_back_artifacts(
    work_dir: Path,
    before_hashes: dict[str, str],
    artifacts: Any,
    executable: set[str],
) -> list[str]:
    """Write new/modified remote files into ``work_dir`` without clobbering untouched inputs."""
    if artifacts is None:
        return []
    files = getattr(artifacts, "files", None)
    if not isinstance(files, dict) and not hasattr(files, "items"):
        return []

    root = work_dir.resolve()
    notes: list[str] = []
    for name, entry in sorted(files.items()):
        try:
            rel = _validate_relpath(str(name))
            target = root.joinpath(*rel.parts)
            for parent in target.relative_to(root).parents:
                if (root / parent).is_symlink():
                    raise ValueError("output parent is a symlink")
            if target.is_symlink():
                raise ValueError("output is a symlink")

            data = _read_artifact_bytes(entry)
            new_sha = hashlib.sha256(data).hexdigest()
            before_sha = before_hashes.get(name)
            if target.exists():
                if not target.is_file():
                    raise ValueError("destination exists and is not a regular file")
                current_sha = hashlib.sha256(target.read_bytes()).hexdigest()
                if current_sha == new_sha:
                    continue
                if before_sha is None or current_sha != before_sha:
                    notes.append(
                        f"kept local {name}: it changed locally while the remote job ran"
                    )
                    continue
            elif before_sha is not None:
                notes.append(
                    f"skipped {name}: it was removed locally while the remote job ran"
                )
                continue

            _atomic_write_bytes(target, data, executable=name in executable)
        except (OSError, ValueError) as exc:
            notes.append(f"did not write {name}: {exc}")
    return notes


class KcoralExecutor:
    """Remote :class:`GpuExecutor` backed by a KCoral HTTP server."""

    def __init__(
        self,
        url: str,
        *,
        remote_datasets_dir: str | None = None,
        max_concurrent: int = 4,
        heartbeat_s: float = _DEFAULT_HEARTBEAT_S,
        output_limit_bytes: int = _DEFAULT_OUTPUT_LIMIT_BYTES,
    ) -> None:
        cleaned = url.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ExecutorConfigError(
                f"KCoral URL must start with http:// or https://, got {url!r}"
            )
        if isinstance(max_concurrent, bool) or max_concurrent < 1:
            raise ExecutorConfigError("max_concurrent must be a positive integer")
        if heartbeat_s <= 0:
            raise ExecutorConfigError("heartbeat_s must be positive")
        self._url = cleaned
        self._remote_datasets_dir = (
            remote_datasets_dir.strip() if remote_datasets_dir else None
        )
        self._heartbeat_s = float(heartbeat_s)
        self._output_limit_bytes = int(output_limit_bytes)
        self._capacity: int | None = None
        self._slots = asyncio.Semaphore(max_concurrent)
        # (server identity, upper bound of its --max-timeout-seconds seen in action)
        self._server_max: tuple[str, float] | None = None
        # A server instance that ran a request without its sandbox: refused from then on.
        self._unsandboxed: str | None = None

    @property
    def backend(self) -> BackendKind:
        return "kcoral"

    @property
    def capacity(self) -> int | None:
        return self._capacity

    @property
    def url(self) -> str:
        return self._url

    @property
    def remote_datasets_dir(self) -> str | None:
        return self._remote_datasets_dir

    async def _ask_health(self) -> dict[str, Any]:
        return await asyncio.wait_for(
            _in_thread(lambda: _health(self._url)), _HEALTH_TIMEOUT_S
        )

    def runtime_identity(self) -> str | None:
        """The running server instance: its GPUs and libraries are fixed while it lives."""
        try:
            return _server_identity(asyncio.run(self._ask_health()))
        except Exception:  # noqa: BLE001 - unreachable, or not a KCoral server
            return None

    async def aclose(self) -> None:
        """Nothing to release: a request in flight belongs to its daemon thread."""

    async def execute(
        self,
        request: ExecRequest,
        hooks: ExecHooks = DEFAULT_EXEC_HOOKS,
    ) -> ExecResult:
        if request.lock_clock_mhz is not None:
            note = "--lock-clock is not available on KCoral; the command was not run"
            self._report(hooks, "REFUSED", note)
            return ExecResult(exit_code=4, clock_answered=True, error_note=note)

        try:
            health = await self._ask_health()
        except ExecutorConfigError:
            raise
        except Exception as exc:
            reason = str(exc) or type(exc).__name__
            note = f"cannot reach KCoral at {self._url}: {reason}"
            self._report(hooks, "UNREACHABLE", note)
            raise ExecutorError(note) from exc

        gpu_count = health.get("gpu_count")
        if isinstance(gpu_count, int) and not isinstance(gpu_count, bool):
            self._capacity = gpu_count
            if request.gpus > gpu_count:
                note = (
                    f"--gpus {request.gpus}: the KCoral server has {gpu_count} GPU(s)"
                )
                self._report(hooks, "REFUSED", note)
                return ExecResult(exit_code=2, error_note=note)

        server = _server_identity(health) or f"kcoral:unverified:{self._url}"
        if server == self._unsandboxed:
            raise ExecutorError(_UNSANDBOXED)
        if self._slots.locked():
            self._report(hooks, "WAITING", "waiting for an earlier KCoral request")
        async with self._slots:
            target = health.get("target") or {}
            return await self._run(request, hooks, server, target.get("arch"))

    @staticmethod
    def _report(
        hooks: ExecHooks, status: str, note: str | None = None, **fields: Any
    ) -> None:
        fields.setdefault("phase", "queued")
        hooks.on_status(
            QueueUpdate(backend="kcoral", kcoral_status=status, note=note, **fields)
        )

    async def _run(
        self, request: ExecRequest, hooks: ExecHooks, server: str, arch: str | None
    ) -> ExecResult:
        if server == self._unsandboxed:  # found out while this request waited
            raise ExecutorError(_UNSANDBOXED)
        limit = f"{int(request.timeout_s)}s"
        seen = self._server_max
        if seen is not None and seen[0] == server and request.timeout_s > seen[1]:
            note = (
                f"time limit {limit} is longer than this KCoral server allows: it "
                f"stopped an earlier job within {int(seen[1])}s; the command was not run"
            )
            self._report(hooks, "REFUSED", note)
            raise ExecutorCapacityError(note)

        judged = request.resources_dir is not None
        argv, env, dropped = resolve_exec_command(
            request,
            ExecPaths(
                workspace=kcoral_worker.WORK_TOKEN,
                resources=kcoral_worker.RESOURCES_TOKEN if judged else None,
                python=kcoral_worker.PYTHON_TOKEN,
            ),
        )
        # As on every other backend: never the server user's name, nor none at all.
        env.setdefault("USER", "agent")
        prewarms = judged and "--prewarm" in argv
        if dropped:
            self._report(
                hooks,
                "PREPARING",
                f"not passed to the job: {', '.join(dropped)}",
            )

        def prepare() -> tuple[_PreparedUpload, Any]:
            upload = _collect_upload(
                request, remote_datasets_dir=self._remote_datasets_dir
            )
            program = _build_program(
                request, upload, argv=argv, env=env, return_caches=prewarms, arch=arch
            )
            return upload, program

        upload, program = await _in_thread(prepare)

        if upload.caches is not None and len(upload.caches) >= _LARGE_CACHE_BYTES:
            size_mb = len(upload.caches) / 1024**2
            self._report(
                hooks,
                "PREPARING",
                f"uploading {size_mb:.1f} MiB prewarm caches",
            )

        request_id = str(uuid.uuid4())
        leased_at = time.time()
        started = time.monotonic()
        note = f"running on KCoral {self._url} ({request.gpus} GPU, time limit {limit})"
        if request.timeout_s + _OVERHEAD_S > _DEFAULT_SERVER_MAX_S and seen is None:
            note += (
                "; the server silently clamps it to its own --max-timeout-seconds "
                f"({int(_DEFAULT_SERVER_MAX_S)}s unless raised)"
            )
        self._report(hooks, "SUBMITTED", note, phase="running")

        def attempt(
            outcome: Any, code: int | None = None, gpus: tuple[str, ...] = ()
        ) -> Any:
            ended = LeaseAttempt(
                leased_at=leased_at,
                gpus=gpus,
                started_at=leased_at,
                ended_at=time.time(),
                outcome=outcome,
                exit_code=code,
            )
            hooks.on_attempt(ended)
            return (ended,)

        job = _in_thread(
            lambda: _execute_program(
                self._url,
                program,
                request_id=request_id,
                timeout_s=request.timeout_s + _OVERHEAD_S,
                gpus=request.gpus,
                output_limit_bytes=self._output_limit_bytes,
            )
        )
        try:
            while True:
                done, _ = await asyncio.wait({job}, timeout=self._heartbeat_s)
                if done:
                    break
                elapsed = int(time.monotonic() - started)
                note = f"still running on KCoral ({elapsed}s)"
                self._report(hooks, "RUNNING", note, phase="running")
        except asyncio.CancelledError:
            job.cancel()
            note = (
                f"cancelled here, but KCoral cannot cancel request {request_id}: it "
                f"keeps its GPU until it ends or reaches its {limit} time limit"
            )
            self._report(hooks, "ABANDONED", note, phase="running")
            return ExecResult(
                exit_code=130,
                cancelled=True,
                attempts=attempt("cancelled", 130),
                error_note=note,
            )

        try:
            result = job.result()
        except Exception as exc:
            if getattr(exc, "kind", None) == "timeout":
                elapsed_s = time.monotonic() - started
                if elapsed_s < request.timeout_s + _OVERHEAD_S:
                    self._server_max = (server, elapsed_s)
                note = (
                    f"KCoral stopped the job at the server's own time limit, after at "
                    f"most {int(elapsed_s)}s; the {limit} asked for need a server "
                    f"started with --max-timeout-seconds "
                    f"{int(request.timeout_s + _OVERHEAD_S)} or more"
                )
                self._report(hooks, "STOPPED_BY_SERVER", note, phase="running")
                attempt("timeout")
                raise ExecutorCapacityError(note) from exc
            note = f"KCoral error (request {request_id}): {exc}"
            self._report(hooks, "ERROR", note, phase="running")
            attempt("error")
            raise ExecutorError(note) from exc

        if result.stdout:
            hooks.on_output("out", result.stdout)
        if result.stderr:
            hooks.on_output("err", result.stderr)
        gpus = tuple(str(gpu) for gpu in getattr(result, "gpu_ids", None) or ())

        def completed(note: str | None = None) -> None:
            self._report(hooks, "COMPLETED", note, phase="running", gpus=gpus)

        if getattr(result, "stdout_truncated", False) or getattr(
            result, "stderr_truncated", False
        ):
            completed(
                f"KCoral kept only the first {self._output_limit_bytes // 1024**2} MiB "
                "of each output stream"
            )

        if result.status != "COMPLETED" or "outcome" not in result.results:
            error = getattr(result, "error", None) or {}
            detail = error.get("message", error) if isinstance(error, dict) else error
            note = f"KCoral {result.status}: {detail}"
            self._report(hooks, str(result.status), note, phase="running", gpus=gpus)
            attempt("error", gpus=gpus)
            raise ExecutorError(note)

        outcome = result.results["outcome"]
        if outcome.get("setup_error"):
            attempt("error", gpus=gpus)
            raise ExecutorError(outcome["setup_error"])
        artifacts = result.results.get("artifacts")
        raw_rc = int(outcome["returncode"])
        timed_out = bool(outcome.get("timed_out", False))
        exit_code = 124 if timed_out else raw_rc if raw_rc >= 0 else 128 - raw_rc
        sandbox = "bubblewrap" if outcome.get("sandboxed") else "none"
        if sandbox == "none":
            self._unsandboxed = server
            attempt("error", gpus=gpus)
            raise ExecutorError(_UNSANDBOXED)

        if prewarms and exit_code == 0:
            await _in_thread(lambda: _unpack_caches(artifacts, request.work_dir))
        elif request.collect_artifacts:
            notes = await _in_thread(
                lambda: _write_back_artifacts(
                    request.work_dir,
                    upload.work_hashes,
                    artifacts,
                    set(outcome.get("executable") or ()),
                )
            )
            for text in notes:
                completed(text)

        completed()
        provenance = outcome.get("provenance") or {}
        return ExecResult(
            exit_code=exit_code,
            timed_out=timed_out,
            provenance=ExecProvenance(
                runtime_digest=f"{server};sandbox={sandbox}",
                gpu_model=str(provenance.get("gpu_model") or "unknown"),
                driver_version=str(provenance.get("driver_version") or "unknown"),
                cuda_version=str(provenance.get("cuda_version") or "unknown"),
            ),
            attempts=attempt("timeout" if timed_out else "exit", exit_code, gpus),
            error_note=outcome.get("error_note"),
        )


__all__ = ["KcoralExecutor"]
