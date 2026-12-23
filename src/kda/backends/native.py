# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-native and dedicated-container :class:`~kda.backends.executor.GpuExecutor`.

Supports two execution regimes behind one contract:
- ``lease_gpus=True`` (default): arbitrates physical GPUs on the host using the
  shared :mod:`kda.gpu_locks` ``flock`` pool + NVML foreign-process screening +
  optional SM clock locking (:mod:`kda.gpu_clocks`).
- ``lease_gpus=False``: runs inside ``launcher/dedicated.py`` where PID-1 already
  holds ``/run/kda-gpu.lock`` and exposes a single GPU via ``CUDA_VISIBLE_DEVICES``.

Each job runs under :mod:`kda.backends.native_supervisor`, which leaves none of its
processes behind. They run as this user, so this is hygiene, not containment.

When ``pin_environment=True`` (authoritative Judge evaluations), snapshots SHA-256
content digests across ``python``'s ``sys.prefix``/``sys.path`` and ``env_roots``
at construction and re-verifies before and immediately after every execution.
"""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Literal

from kda.datasets import datasets_root

from .. import gpu_clocks
from .executor import (
    DATASETS_DIR,
    MAX_JOB_TIMEOUT_S,
    BackendKind,
    ExecHooks,
    ExecPaths,
    ExecPhase,
    ExecProvenance,
    ExecRequest,
    ExecResult,
    ExecutorError,
    LeaseAttempt,
    QueueUpdate,
    parse_cuda_version,
    resolve_exec_command,
    resolve_working_dir,
)
from .local import QUERY_TIMEOUT_S, LocalGpuExecutor, device_ids

_KILL_TIMEOUT_S = 30.0
_SUPERVISOR = Path(__file__).with_name("native_supervisor.py")
_BASE_ENV = {
    "LANG": "C.UTF-8",
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "USER": "agent",
}

_IMPORT_ROOTS_SCRIPT = """\
import os, sys
for entry in (sys.prefix, sys.base_prefix, *sys.path):
    if entry and os.path.isdir(entry):
        print(os.path.realpath(entry))
"""


class EnvironmentDriftError(ExecutorError):
    """Pinned native toolchain files were added, removed, or modified."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _import_roots(python: Path, env: dict[str, str]) -> tuple[Path, ...]:
    out = subprocess.run(
        [str(python), "-c", _IMPORT_ROOTS_SCRIPT],
        check=True,
        capture_output=True,
        text=True,
        timeout=QUERY_TIMEOUT_S,
        env=env,
    ).stdout.strip()
    return tuple(Path(line) for line in out.splitlines() if line)


def _outermost(paths: Iterable[Path]) -> tuple[Path, ...]:
    unique = sorted(dict.fromkeys(Path(p).resolve() for p in paths))
    kept: list[Path] = []
    for path in unique:
        if not any(path == k or k in path.parents for k in kept):
            kept.append(path)
    return tuple(kept)


def _entry_digest(path: Path) -> str:
    if path.is_symlink():
        return "link:" + os.readlink(path)
    try:
        return _sha256_file(path)
    except OSError:
        return "unreadable"


def _manifest(roots: Iterable[Path]) -> dict[str, str]:
    entries: dict[str, str] = {}
    for root in roots:
        if root.is_file():
            entries[str(root)] = _entry_digest(root)
            continue
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames.sort()
            for name in sorted(filenames):
                path = Path(dirpath) / name
                entries[str(path)] = _entry_digest(path)
    return entries


def _describe_drift(before: dict[str, str], after: dict[str, str]) -> str:
    groups = (
        (
            "modified",
            sorted(p for p in before.keys() & after.keys() if before[p] != after[p]),
        ),
        ("added", sorted(after.keys() - before.keys())),
        ("removed", sorted(before.keys() - after.keys())),
    )
    parts: list[str] = []
    for label, paths in groups:
        if not paths:
            continue
        more = f" (+{len(paths) - 3} more)" if len(paths) > 3 else ""
        parts.append(f"{len(paths)} {label}: {', '.join(paths[:3])}{more}")
    return "; ".join(parts)


def _lock_readonly_tree(root: Path) -> None:
    for dirpath, _dirnames, filenames in os.walk(root, topdown=False):
        for name in filenames:
            os.chmod(os.path.join(dirpath, name), 0o444)
        os.chmod(dirpath, 0o555)


def _remove_readonly_tree(root: Path) -> None:
    if not root.is_dir():
        return
    root.chmod(0o700)
    for dirpath, dirnames, _filenames in os.walk(root):
        for name in dirnames:
            path = Path(dirpath, name)
            if not path.is_symlink():
                path.chmod(0o700)
    shutil.rmtree(root, ignore_errors=True)


class NativeExecutor(LocalGpuExecutor):
    """Execute :class:`ExecRequest` workloads directly as supervised process trees."""

    backend: BackendKind = "native"

    def __init__(
        self,
        python: Path | str | None = None,
        *,
        env: Mapping[str, str] | None = None,
        env_roots: Iterable[Path] = (),
        gpus: Iterable[str] | None = None,
        gpu_indices: Iterable[int | str] | None = None,
        lock_dir: Path | None = None,
        pin_environment: bool = False,
        lease_gpus: bool = True,
        recheck_interval: float = 1.0,
    ) -> None:
        self.python = Path(python) if python is not None else Path(sys.executable)
        if not self.python.is_file():
            raise FileNotFoundError(f"no such interpreter: {self.python}")
        self.env = {str(k): str(v) for k, v in (env or {}).items()}
        self.pin_environment = pin_environment
        self.lease_gpus = lease_gpus
        if not lease_gpus:
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            gpus, gpu_indices = [visible.split(",")[0].strip() or "0"], None
        super().__init__(
            gpus=gpus,
            gpu_indices=gpu_indices,
            cuda_python=self.python,
            lock_dir=lock_dir,
            recheck_interval=recheck_interval,
        )
        self._cuda_version: str | None = None

        if pin_environment:
            self.env_roots = _outermost(
                [
                    *_import_roots(self.python, self._toolchain_env()),
                    *(Path(p) for p in env_roots),
                ]
            )
            self.pinned_environment = _manifest(self.env_roots)
            self.environment_digest = self._describe_environment()
        else:
            self.env_roots = tuple(Path(p).resolve() for p in env_roots)
            self.pinned_environment = {}
            digest = hashlib.sha256(str(self.python.resolve()).encode()).hexdigest()[
                :16
            ]
            self.environment_digest = f"native:{digest}"

    def _toolchain_env(self) -> dict[str, str]:
        merged = {**_BASE_ENV, **self.env}
        py_bin = str(self.python.resolve().parent)
        path_parts = [p for p in merged.get("PATH", "").split(":") if p]
        if py_bin not in path_parts:
            merged["PATH"] = ":".join([py_bin, *path_parts])
        return merged

    def _describe_environment(self) -> str:
        parts = [
            str(self.python.resolve()),
            *(f"{key}={self.env[key]}" for key in sorted(self.env)),
            *(
                f"{path}={digest}"
                for path, digest in sorted(self.pinned_environment.items())
            ),
        ]
        return "native:" + hashlib.sha256("\0".join(parts).encode()).hexdigest()

    def _runtime_digest(self) -> str | None:
        # Only a pinned environment is identified by its content.
        return self.environment_digest if self.pin_environment else None

    def _verify_environment(self, when: str) -> None:
        if not self.pin_environment:
            return
        current = _manifest(self.env_roots)
        if current == self.pinned_environment:
            return
        raise EnvironmentDriftError(
            f"verifier environment changed {when} the measurement "
            f"({_describe_drift(self.pinned_environment, current)}); a score from "
            "a mutated toolchain is not comparable, so this submission was not "
            "scored. Restore the environment, then restart the judge to re-pin it."
        )

    async def _acquire(self, count: int, hooks: ExecHooks) -> tuple[str, ...]:
        if self.lease_gpus:
            return await super()._acquire(count, hooks)
        self._active_leases += 1
        return tuple(self._pool)

    def _return_cards(self, gpus: Iterable[str]) -> None:
        if self.lease_gpus:
            super()._return_cards(gpus)

    @staticmethod
    def _prepare_resources_view(request: ExecRequest, view: Path) -> None:
        """A private copy of the shared snapshot: the job shares no inode with it."""
        assert request.resources_dir is not None
        src = request.resources_dir.resolve()
        _remove_readonly_tree(view)
        shutil.copytree(
            src,
            view,
            ignore=lambda path, _names: {DATASETS_DIR} if Path(path) == src else (),
        )
        root = datasets_root().resolve()
        target = view / DATASETS_DIR
        if request.datasets and root.is_dir():
            target.symlink_to(root)
        else:
            target.mkdir()
        _lock_readonly_tree(view)

    def _query_provenance(self, gpu: str) -> ExecProvenance:
        if self._cuda_version is None:
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                nvcc_out = subprocess.run(
                    ["nvcc", "--version"],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=QUERY_TIMEOUT_S,
                    env=self._toolchain_env(),
                ).stdout
                self._cuda_version = parse_cuda_version(nvcc_out)
        model, driver = self._query_gpu_smi(gpu)
        return ExecProvenance(
            runtime_digest=self.environment_digest,
            gpu_model=model,
            driver_version=driver,
            cuda_version=self._cuda_version or "unknown",
        )

    @staticmethod
    async def _stream_pipe(
        reader: asyncio.StreamReader | None,
        stream_name: Literal["out", "err"],
        hooks: ExecHooks,
    ) -> None:
        if reader is None:
            return
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        while True:
            chunk = await reader.read(4096)
            if not chunk:
                break
            text = decoder.decode(chunk)
            if text:
                hooks.on_output(stream_name, text)
        tail = decoder.decode(b"", final=True)
        if tail:
            hooks.on_output(stream_name, tail)

    async def _run_job(
        self,
        argv: list[str],
        env: dict[str, str],
        cwd: str,
        timeout_s: float,
        hooks: ExecHooks,
    ) -> int | None:
        """The job's exit status, or ``None`` when it was still running at its deadline.

        Whatever ends the job, none of its processes is left when this returns.
        """
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-ISB",
            str(_SUPERVISOR),
            cwd=cwd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        assert proc.stdin is not None
        tasks = [
            asyncio.ensure_future(proc.wait()),
            asyncio.ensure_future(self._stream_pipe(proc.stdout, "out", hooks)),
            asyncio.ensure_future(self._stream_pipe(proc.stderr, "err", hooks)),
        ]
        ended = asyncio.gather(*tasks)
        try:
            proc.stdin.write(json.dumps({"argv": argv, "env": env}).encode() + b"\n")
            done, _ = await asyncio.wait({ended}, timeout=timeout_s)
            return ended.result()[0] if done else None
        finally:
            proc.stdin.close()  # the supervisor kills what is left of the job
            _, alive = await asyncio.wait(tasks, timeout=_KILL_TIMEOUT_S)
            if alive:
                sys.stderr.write("kda-native: a job's processes could not be killed\n")
                ended.cancel()

    async def _run(
        self, request: ExecRequest, hooks: ExecHooks, attempts: list[LeaseAttempt]
    ) -> ExecResult:
        mhz = request.lock_clock_mhz
        timeout_s = min(float(request.timeout_s), MAX_JOB_TIMEOUT_S)
        await self._offload(self._verify_environment, "before")
        async with self._leased(request, hooks, attempts) as lease:
            cards = ",".join(lease.gpus)

            def status(phase: ExecPhase, note: str) -> None:
                hooks.on_status(
                    QueueUpdate(
                        backend="native",
                        phase=phase,
                        gpus=lease.gpus,
                        locked_clock_mhz=mhz,
                        note=note,
                    )
                )

            finish = functools.partial(
                self._finish,
                request,
                lease,
                attempts,
                await self._offload(self._query_provenance, lease.gpus[0]),
            )
            refusal, applied = await self._lock_clocks(lease, mhz, hooks)
            if refusal:
                return finish("error", *refusal)

            work = request.work_dir.resolve()
            view = (
                work.parent / f".{request.exec_id}.resources"
                if request.resources_dir is not None
                else None
            )
            try:
                if view is not None:
                    await self._offload(self._prepare_resources_view, request, view)
                argv, req_env, dropped = resolve_exec_command(
                    request,
                    ExecPaths(
                        workspace=str(work),
                        resources=str(view) if view is not None else None,
                        python=str(self.python),
                    ),
                    base_pythonpath=self.env.get("PYTHONPATH"),
                )
                if dropped:
                    status(
                        "configuring", f"not passed to the job: {', '.join(dropped)}"
                    )
                env = {
                    **self._toolchain_env(),
                    "HOME": str(work),
                    **req_env,
                    "PYTHONDONTWRITEBYTECODE": "1",
                }
                if self.lease_gpus:
                    env["CUDA_VISIBLE_DEVICES"] = ",".join(device_ids(lease.gpus))
                elif "CUDA_VISIBLE_DEVICES" in os.environ:
                    env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
                if applied is not None:  # only a clock every card read back after the lock
                    env[gpu_clocks.ENV] = str(applied)
                cwd = resolve_working_dir(work, request.cwd)
                Path(cwd).mkdir(parents=True, exist_ok=True)

                status(
                    "running", f"running on GPU {cards} (time limit {int(timeout_s)}s)"
                )
                lease.started_at = time.time()
                code = await self._run_job(argv, env, cwd, timeout_s, hooks)
                lease.ended_at = time.time()
                await self._offload(self._verify_environment, "during")
            finally:
                if view is not None:
                    _remove_readonly_tree(view)

            if code is None:
                note = f"job exceeded {int(timeout_s)}s time limit; terminating"
                status("running", note)
                return finish("timeout", 124, note)
            return finish("exit", code)
