# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unified GPU execution protocol, data models, and environment/path helpers.

Both :mod:`kda.backends.jobs` (``gpu-run``) and :mod:`kda.judge` execute GPU
workloads exclusively through :class:`GpuExecutor`, keeping callers independent
of Docker, local subprocesses, KCoral, or Slurm.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Literal, Protocol, runtime_checkable

from .. import gpu_clocks

BackendKind = Literal["docker", "kcoral", "slurm", "native"]
ExecPhase = Literal["queued", "configuring", "running"]
AttemptOutcome = Literal["exit", "timeout", "foreign", "cancelled", "error"]

DEFAULT_WORK_MOUNT = "/workspace/repo"
DEFAULT_RESOURCES_MOUNT = "/kda-resources"
DATASETS_DIR = "datasets"
DEFAULT_CONTAINER_PYTHON = "/opt/kda/.venv/bin/python"
DEFAULT_JOB_TIMEOUT_S = 15 * 60.0
MAX_JOB_TIMEOUT_S = 4 * 60 * 60.0

ARTIFACT_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".runs",
        ".judge",
        ".nv",
        ".triton",
        ".tilelang",
        ".cupy",
        ".cache",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    }
)

_BROKER_ENV: frozenset[str] = frozenset(
    {
        "CUDA_VISIBLE_DEVICES",
        gpu_clocks.ENV,
        "HOME",
        "USER",
        "HOSTNAME",
        "TMPDIR",
    }
)
_TOOLKIT_ENV = re.compile(
    r"NVIDIA_(VISIBLE_DEVICES|DRIVER_CAPABILITIES|DISABLE_REQUIRE|REQUIRE_\w+|MIG_\w+"
    r"|IMEX_CHANNELS|NVSWITCH|GDRCOPY|GDS|MOFED)"
)
_SESSION_ENV = re.compile(
    r"(CLAUDE_CODE|HUMANIZE|ANTHROPIC|OPENAI|CODEX)_\w*|\w*_(TOKEN|KEY|SECRET|PASSWORD)"
)
#: What the agent's sandbox (humanize's fence) points into its own scratch for the processes
#: inside it, which is the directory it also sets TMPDIR to: the temporary directory and the
#: build caches. None of it exists where a job runs, and a job given it builds into caches
#: nobody keeps.
_SANDBOX_SCRATCH_ENV: frozenset[str] = frozenset(
    {
        "TMP",
        "TEMP",
        "XDG_CACHE_HOME",
        "UV_CACHE_DIR",
        "PIP_CACHE_DIR",
        "npm_config_cache",
        "GOCACHE",
    }
)
#: Every proxy the sandbox points at a port of its own on the agent's loopback, with nothing
#: exempted (an empty NO_PROXY) and Node told to use it. A job reaching for that port finds
#: nothing there. A proxy anywhere else is somebody's real one, and is left alone.
_SANDBOX_PROXY_ENV: frozenset[str] = frozenset(
    {"HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy"}
)
_LOOPBACK_PROXY = re.compile(r"https?://(127\.\d+\.\d+\.\d+|localhost|\[::1\]):\d+/?")
#: Directories that are everybody's temporary directory rather than a sandbox's own scratch.
_SHARED_TMP = frozenset({"/", "/tmp", "/var/tmp"})
_NVCC_RELEASE_RE = re.compile(r"release\s+([0-9]+\.[0-9]+)")


class ExecutorError(RuntimeError):
    """Base error raised by a :class:`GpuExecutor`."""


class ExecutorConfigError(ExecutorError):
    """Invalid backend configuration or missing optional runtime dependency."""


class ExecutorCapacityError(ExecutorError):
    """Requested GPU count or timeout exceeds backend capacity."""


@dataclass(frozen=True)
class MountSpec:
    """Host file or directory exposed inside an execution environment."""

    source: Path
    target: str
    read_only: bool = True

    def __post_init__(self) -> None:
        if not self.target or not self.target.startswith("/"):
            raise ValueError(
                f"MountSpec.target must be an absolute POSIX path: {self.target!r}"
            )


@dataclass(frozen=True)
class DatasetBinding:
    """Datasets a remote executor exposes from its own hosts, below the resources or work."""

    names: tuple[str, ...]
    target_rel: str
    base: Literal["resources", "work"] = "work"
    manifests: Mapping[str, Mapping[str, object]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalized = normalize_rel_cwd(self.target_rel)
        if not normalized:
            raise ValueError(
                "DatasetBinding.target_rel must be a non-empty relative path"
            )
        object.__setattr__(self, "target_rel", normalized)
        object.__setattr__(self, "names", tuple(self.names))


@dataclass(frozen=True)
class ExecPaths:
    """Concrete paths inside the target execution sandbox."""

    workspace: str
    resources: str | None
    python: str


CommandBuilder = Callable[[ExecPaths], tuple[list[str], dict[str, str]]]


@dataclass(frozen=True)
class ExecRequest:
    """Backend-agnostic specification for one isolated GPU execution."""

    exec_id: str
    work_dir: Path
    work_mount: str = DEFAULT_WORK_MOUNT
    cwd: str = ""
    resources_dir: Path | None = None
    # Expose this host's datasets as DATASETS_DIR of the resources.
    datasets: bool = False
    dataset_binding: DatasetBinding | None = None
    mounts: tuple[MountSpec, ...] = ()
    build_command: CommandBuilder | None = None
    argv: tuple[str, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)
    prepend_pythonpath: bool = False
    gpus: int = 1
    timeout_s: float = DEFAULT_JOB_TIMEOUT_S
    # Longest wait for GPUs, anew for each attempt; None waits as long as it takes. Only the
    # local backends queue for GPUs themselves and honour it.
    lease_timeout_s: float | None = None
    lock_clock_mhz: int | None = None
    allow_network: bool = False
    # What a remote executor brings back from its copy of the work directory.
    collect_artifacts: bool = True
    artifact_glob: tuple[str, ...] = ()
    # A speculative Slurm prewarm can use spare slots but cannot queue or grow the pool.
    idle_only: bool = False

    def __post_init__(self) -> None:
        if not self.exec_id or not self.exec_id.strip():
            raise ValueError("exec_id must be non-empty")
        if (
            isinstance(self.gpus, bool)
            or not isinstance(self.gpus, int)
            or self.gpus < 1
        ):
            raise ValueError("gpus must be a positive integer")
        if (
            isinstance(self.timeout_s, bool)
            or not isinstance(self.timeout_s, int | float)
            or self.timeout_s <= 0
        ):
            raise ValueError("timeout_s must be positive")
        if self.lease_timeout_s is not None and not self.lease_timeout_s > 0:
            raise ValueError("lease_timeout_s must be positive or None")
        has_builder = self.build_command is not None
        has_argv = bool(self.argv)
        if has_builder == has_argv:
            raise ValueError("specify exactly one of build_command or non-empty argv")
        if not self.work_mount or not self.work_mount.startswith("/"):
            raise ValueError(
                f"work_mount must be an absolute POSIX path: {self.work_mount!r}"
            )
        object.__setattr__(self, "work_dir", Path(self.work_dir))
        if self.resources_dir is not None:
            object.__setattr__(self, "resources_dir", Path(self.resources_dir))
        object.__setattr__(self, "work_mount", self.work_mount.rstrip("/") or "/")
        object.__setattr__(self, "cwd", normalize_rel_cwd(self.cwd))
        object.__setattr__(self, "mounts", tuple(self.mounts))
        object.__setattr__(self, "argv", tuple(str(arg) for arg in self.argv))
        object.__setattr__(self, "artifact_glob", tuple(self.artifact_glob))


@dataclass(frozen=True)
class QueueUpdate:
    """Live scheduling and execution telemetry emitted via :class:`ExecHooks`."""

    backend: BackendKind
    phase: ExecPhase
    position: int | None = None
    queue_depth: int | None = None
    gpus: tuple[str, ...] = ()
    locked_clock_mhz: int | None = None
    slurm_job_id: int | None = None
    slurm_state: str | None = None
    slurm_reason: str | None = None
    kcoral_status: str | None = None
    note: str | None = None


def _noop_status(_update: QueueUpdate) -> None:
    return None


def _noop_output(_stream: Literal["out", "err"], _data: str) -> None:
    return None


def _noop_attempt_reset(_attempt: int, _reason: str, _work_dir: Path) -> None:
    return None


def _noop_attempt(_attempt: LeaseAttempt) -> None:
    return None


@dataclass(frozen=True)
class ExecHooks:
    """Real-time callbacks invoked during queueing, retries, and execution."""

    on_status: Callable[[QueueUpdate], None] = _noop_status
    on_output: Callable[[Literal["out", "err"], str], None] = _noop_output
    on_attempt_reset: Callable[[int, str, Path], None] = _noop_attempt_reset
    # Each attempt that was granted GPUs, once it has ended, however it ended: an
    # execution cancelled or failing has no ExecResult to carry it.
    on_attempt: Callable[[LeaseAttempt], None] = _noop_attempt


DEFAULT_EXEC_HOOKS = ExecHooks()


@dataclass(frozen=True)
class ExecProvenance:
    """Hardware and runtime identity captured inside the execution environment."""

    runtime_digest: str
    gpu_model: str
    driver_version: str
    cuda_version: str


@dataclass(frozen=True)
class LeaseAttempt:
    """Per-attempt GPU lease record for ``gpu-jobs.jsonl`` / ``gpu-evals.jsonl``."""

    leased_at: float
    gpus: tuple[str, ...]
    started_at: float | None = None
    ended_at: float | None = None
    outcome: AttemptOutcome = "exit"
    exit_code: int | None = None

    def to_dict(self) -> dict[str, object]:
        record: dict[str, object] = {
            "leased": self.leased_at,
            "gpus": list(self.gpus),
            "outcome": self.outcome,
        }
        if self.started_at is not None:
            record["started"] = self.started_at
        if self.ended_at is not None:
            record["ended"] = self.ended_at
        if self.exit_code is not None:
            record["exit"] = self.exit_code
        return record


@dataclass(frozen=True)
class ExecResult:
    """Final outcome of an :class:`ExecRequest`."""

    exit_code: int
    timed_out: bool = False
    # No GPU came free within ``lease_timeout_s``: the last attempt never started.
    lease_timed_out: bool = False
    cancelled: bool = False
    clock_answered: bool = False
    provenance: ExecProvenance | None = None
    attempts: tuple[LeaseAttempt, ...] = ()
    error_note: str | None = None


@runtime_checkable
class GpuExecutor(Protocol):
    """Unified asynchronous GPU execution interface."""

    @property
    def backend(self) -> BackendKind: ...

    @property
    def capacity(self) -> int | None:
        """Maximum GPUs per single request, or ``None`` when remote/unbounded."""

    def runtime_identity(self) -> str | None:
        """What a cache warmed here stays valid for, if that is known (blocking)."""

    async def execute(
        self,
        request: ExecRequest,
        hooks: ExecHooks = DEFAULT_EXEC_HOOKS,
    ) -> ExecResult: ...

    async def aclose(self) -> None: ...


def sanitize_env(env: Mapping[str, str]) -> tuple[dict[str, str], list[str]]:
    """Strip broker-owned, container-toolkit, agent-session/secret, and sandbox variables.

    Returns ``(cleaned_env, sorted_dropped_keys)``, filtered alike on every backend. What
    the agent's sandbox set (:func:`_sandboxed`) is stripped too but not listed: the agent
    did not set it, and naming it on every job would hide what the agent did set.
    """
    dropped = sorted(
        str(key)
        for key in env
        if str(key) in _BROKER_ENV
        or _TOOLKIT_ENV.fullmatch(str(key))
        or _SESSION_ENV.fullmatch(str(key))
    )
    sandboxed = _sandboxed({str(key): str(val) for key, val in env.items()})
    gone = set(dropped) | sandboxed
    cleaned = {str(key): str(val) for key, val in env.items() if str(key) not in gone}
    return cleaned, [key for key in dropped if key not in sandboxed]


def _sandboxed(env: Mapping[str, str]) -> set[str]:
    """The variables in ``env`` that the agent's sandbox set rather than the agent.

    The sandbox's scratch is its TMPDIR, so the scratch variables are the sandbox's where
    they point at it or under it (a TMPDIR that is everybody's /tmp is no scratch). Its
    proxies are the loopback ones, with the empty NO_PROXY and NODE_USE_ENV_PROXY that go
    with them.
    """
    gone: set[str] = set()
    scratch = env.get("TMPDIR", "").rstrip("/")
    if scratch.startswith("/") and scratch not in _SHARED_TMP:
        gone |= {
            key
            for key in _SANDBOX_SCRATCH_ENV & set(env)
            if env[key] == scratch or env[key].startswith(scratch + "/")
        }
        if {"TMP", "TEMP"} & gone:
            # TMPDIR is the sandbox's too, not one the agent chose for the job.
            gone.add("TMPDIR")
    proxied = {
        key
        for key in _SANDBOX_PROXY_ENV & set(env)
        if _LOOPBACK_PROXY.fullmatch(env[key])
    }
    if proxied:
        gone |= proxied
        gone |= {key for key in ("NO_PROXY", "no_proxy") if env.get(key) == ""}
        gone |= {"NODE_USE_ENV_PROXY"} & set(env)
    return gone


sanitize_job_env = sanitize_env


def prepend_pythonpath(
    entry: str | Path | PurePosixPath | None,
    existing: str | None = None,
) -> str:
    """Prepend ``entry`` to a ``:``-delimited ``PYTHONPATH`` without clobbering existing entries."""
    parts = [part for part in (existing or "").split(":") if part]
    if entry is None:
        return ":".join(parts)
    head = str(entry).strip()
    if not head:
        return ":".join(parts)
    rest = [part for part in parts if part != head]
    return ":".join([head, *rest])


def normalize_rel_cwd(cwd: str) -> str:
    """Normalize a relative POSIX working directory within ``work_dir``.

    ``""`` and ``"."`` normalize to ``""``. Rejects absolute paths, backslashes,
    and ``..`` parent-directory segments.
    """
    if not cwd or cwd == ".":
        return ""
    if "\\" in cwd:
        raise ValueError(f"cwd must use POSIX forward slashes: {cwd!r}")
    if cwd.startswith("/"):
        raise ValueError(f"cwd must be relative to work_dir, got {cwd!r}")
    parts: list[str] = []
    for part in cwd.split("/"):
        if not part or part == ".":
            continue
        if part == "..":
            raise ValueError(f"cwd must not traverse outside work_dir: {cwd!r}")
        parts.append(part)
    return "/".join(parts)


def resolve_working_dir(workspace: str | Path, cwd: str = "") -> str:
    """Join ``workspace`` with normalized relative ``cwd``."""
    base = str(workspace).rstrip("/") or "/"
    rel = normalize_rel_cwd(cwd)
    if not rel:
        return base
    return f"/{rel}" if base == "/" else f"{base}/{rel}"


def _rewrite_path_value(value: str, workspace: str, mount: str) -> str:
    if value == mount:
        return workspace
    prefix = f"{mount}/"
    if value.startswith(prefix):
        base = workspace.rstrip("/") or "/"
        suffix = value[len(prefix) :]
        return f"/{suffix}" if base == "/" else f"{base}/{suffix}"
    return value


def rewrite_workspace_arg(
    arg: str,
    workspace: str,
    work_mount: str = DEFAULT_WORK_MOUNT,
) -> str:
    """Rewrite ``work_mount`` prefixes in a single CLI token to ``workspace``."""
    mount = work_mount.rstrip("/") or "/"
    target = workspace.rstrip("/") or "/"
    if target == mount:
        return arg
    rewritten = _rewrite_path_value(arg, target, mount)
    if rewritten != arg:
        return rewritten
    if "=" in arg:
        flag, sep, val = arg.partition("=")
        rewritten_val = _rewrite_path_value(val, target, mount)
        if rewritten_val != val:
            return f"{flag}{sep}{rewritten_val}"
    return arg


def rewrite_workspace_argv(
    argv: Sequence[str],
    workspace: str,
    work_mount: str = DEFAULT_WORK_MOUNT,
) -> list[str]:
    """Rewrite container ``work_mount`` path prefixes across ``argv`` for non-container backends."""
    return [rewrite_workspace_arg(str(arg), workspace, work_mount) for arg in argv]


def resolve_exec_command(
    request: ExecRequest,
    paths: ExecPaths,
    *,
    base_pythonpath: str | None = None,
) -> tuple[list[str], dict[str, str], list[str]]:
    """Resolve ``(argv, env, dropped_env_keys)`` for ``request`` against ``paths``.

    - For ``build_command`` requests (Judge evaluations/prewarms): invokes
      ``request.build_command(paths)`` on top of sanitized ``request.env``.
    - For static ``argv`` requests (``gpu-run``): sanitizes ``request.env`` and
      rewrites ``request.work_mount`` tokens in ``request.argv`` to ``paths.workspace``.
    - When ``request.prepend_pythonpath`` is true and ``paths.resources`` is set,
      prepends ``paths.resources`` to ``env["PYTHONPATH"]`` (preserving any existing
      or ``base_pythonpath`` entries).
    """
    clean_env, dropped = sanitize_env(request.env)
    if request.build_command is not None:
        built_argv, built_env = request.build_command(paths)
        argv = [str(arg) for arg in built_argv]
        env = {**clean_env, **{str(k): str(v) for k, v in built_env.items()}}
    else:
        argv = rewrite_workspace_argv(request.argv, paths.workspace, request.work_mount)
        env = clean_env

    if request.prepend_pythonpath and paths.resources:
        pythonpath = prepend_pythonpath(env.get("PYTHONPATH"), base_pythonpath)
        env["PYTHONPATH"] = prepend_pythonpath(paths.resources, pythonpath)
    return argv, env, dropped


def parse_cuda_version(nvcc_output: str) -> str:
    """Extract ``MAJOR.MINOR`` CUDA release from ``nvcc --version`` output."""
    match = _NVCC_RELEASE_RE.search(nvcc_output)
    return match.group(1) if match else "unknown"


__all__ = [
    "ARTIFACT_SKIP_DIRS",
    "DATASETS_DIR",
    "DEFAULT_CONTAINER_PYTHON",
    "DEFAULT_EXEC_HOOKS",
    "DEFAULT_JOB_TIMEOUT_S",
    "DEFAULT_RESOURCES_MOUNT",
    "DEFAULT_WORK_MOUNT",
    "MAX_JOB_TIMEOUT_S",
    "AttemptOutcome",
    "BackendKind",
    "CommandBuilder",
    "DatasetBinding",
    "ExecHooks",
    "ExecPaths",
    "ExecPhase",
    "ExecProvenance",
    "ExecRequest",
    "ExecResult",
    "ExecutorCapacityError",
    "ExecutorConfigError",
    "ExecutorError",
    "GpuExecutor",
    "LeaseAttempt",
    "MountSpec",
    "QueueUpdate",
    "normalize_rel_cwd",
    "parse_cuda_version",
    "prepend_pythonpath",
    "resolve_exec_command",
    "resolve_working_dir",
    "rewrite_workspace_arg",
    "rewrite_workspace_argv",
    "sanitize_env",
    "sanitize_job_env",
]
