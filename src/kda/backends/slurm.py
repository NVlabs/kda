# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Slurm + Pyxis/Enroot implementation of :class:`~kda.backends.executor.GpuExecutor`.

Bridges a GPU-less host to an SSH-accessible Slurm cluster through a pool of nodes the
executor holds itself. A pool node is an ``salloc --no-shell`` allocation of a whole
node: it runs no process of ours, and it ends at its time limit or when the pool gives
it back. Every request is one ``srun --jobid --exact`` step on a pool node, with the
GPUs it asks for, in a fresh container that mounts this request's directories and
nothing else:

- ``<remote_root>/exec/<run>/work`` read-write at the request's work mount, a copy of
  the executor's mirror of the work directory, which crosses the network as a delta,
- ``<remote_root>/exec/<run>/resources`` (the judge snapshot) read-only, uploaded for
  this run only and re-hashed inside the container right before use,
- ``<remote_root>/ro/m-<digest>``: the request's extra mounts, read-only and stored by
  content, so each crosses the network once,
- the datasets and the prewarmed caches, read-only.

``remote_root`` itself is never mounted, so a job sees neither other jobs nor any judge
file, and :mod:`~kda.backends.slurm_worker` travels on the command line instead of
living on the cluster. Control never relies on anything a job can print: a step is
found and cancelled by the random name chosen here, the time limit runs here (with
``srun --time`` as the backstop if this host dies), and the hardware provenance is read
before the command starts.

All jobs run as one cluster account, so this isolation is the container's. A pool node
(``salloc --exclusive``) is lent out by GPU slots, ``min_gpus`` of them: an agent job
asking for k GPUs takes k slots of one node, and its step gets only these GPUs
(``srun --gpus=k``, which the device cgroup enforces). Enroot puts every container in
a user namespace of its own, so a job cannot read a neighbour's files, environment or
memory through ``/proc/<pid>``, and the worker gives every job a ``/dev/shm`` of its
own. A judge evaluation takes slots as an agent job does, so it may run beside agent
jobs, which share the node's PID namespace and the account's uid: they can signal the
judge's processes. Every request takes all the slots of its node when
``isolate_network`` is false, since the private ``/dev/shm`` needs a user namespace. A
worker that can see ``remote_root`` (a site whose Enroot configuration mounts it into
every container) refuses to start: every job could read every other's work there.

The pool is named after this host and the allocation settings, so the brokers and judges
of one host share it: Slurm lists its nodes, and lock files on this host give each slot
to one request at a time. A request starts only on a node whose remaining time covers
its own limit, the most occupied one with slots enough, so that whole nodes free up.
The pool asks for another node when none fits, up to ``max_nodes``; a full one drains
its least occupied node for a request for more than one slot instead: no other request starts there until
this one fits. Nodes left idle (no slot in use) go back to Slurm, except the ``min_nodes``
running nodes ending last; a pool holding fewer nodes, running or asked for, asks for
more, for their full time. A slot goes to the
next request only once Slurm no longer lists the previous request's step. Short SSH
connections share one OpenSSH master; ``salloc`` and ``srun`` hold their own.
"""

from __future__ import annotations

import asyncio
import base64
import codecs
import contextlib
import fcntl
import fnmatch
import hashlib
import json
import logging
import math
import os
import re
import shlex
import socket
import stat
import time
import tomllib
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from .. import gpu_locks
from ..tasks.spec import KDA_RUNTIME_IMAGE
from . import slurm_worker
from .executor import (
    ARTIFACT_SKIP_DIRS,
    DEFAULT_CONTAINER_PYTHON,
    DEFAULT_EXEC_HOOKS,
    DEFAULT_RESOURCES_MOUNT,
    AttemptOutcome,
    BackendKind,
    ExecHooks,
    ExecPaths,
    ExecProvenance,
    ExecRequest,
    ExecResult,
    ExecutorConfigError,
    ExecutorError,
    LeaseAttempt,
    QueueUpdate,
    resolve_exec_command,
    resolve_working_dir,
)

CACHES_MOUNT = "/kda-prewarm"
HOME_MOUNT = "/kda-home"
_LOG = logging.getLogger(__name__)
_HELPER_TIMEOUT_S = 60.0
# A transfer fails when it moves nothing for this long, or after the outer limit.
_TRANSFER_IDLE_S = 300
_TRANSFER_LIMIT_S = 4 * 3600
# What a job leaves bigger than this is not downloaded (a sparse 50 TB file costs it nothing).
_ARTIFACT_MAX_SIZE = "4G"
_IMAGE_HASH_TIMEOUT_S = 900.0
# How long srun's stderr is held back while a step starts: a refusal comes at once, and
# what it says after this (such as a step creation it keeps retrying) is shown.
_HOLD_S = 30.0
# What srun --time grants beyond the request's own limit: the container start counts.
_START_ALLOWANCE_S = 900.0
# scancel signals a step (SIGTERM, then SIGKILL after Slurm's KillWait: 30 s by default,
# more on some clusters). A step still listed this long after it is left to end with its
# node, which takes no other request and goes back to Slurm once the others on it end.
_KILL_WAIT_S = 150.0
_SACCT_TRIES, _SACCT_WAIT_S = 10, 3.0
_STDERR_TAIL = 2000
# This user's pool locks (one directory per pool, shared by the brokers and judges of
# this host) and SSH master sockets: the same whatever TMPDIR says, and short enough for
# a socket path.
_RUNTIME_DIR = Path(f"/tmp/kda-{os.getuid()}")
# A request starts on a pool node only if the node has this much left past its limit:
# the container start, the step's end and some clock skew.
_PLACE_MARGIN_S = 300.0
# A step Slurm refuses on a node not ready yet, or ended meanwhile, is placed again this
# often, a poll interval apart.
_PLACE_TRIES = 8
# A node no request has used yet stays this long for the request that asked for it.
_FRESH_NODE_S = 120.0
# How often a pool with ``min_nodes`` checks it still holds them, at most.
_KEEP_MIN_INTERVAL_S = 60.0
# What a pool node's slot lock file holds once used, and once its last step may still
# run on the node: then the node goes back to Slurm before any request uses it.
_USED, _GIVE_BACK = b"1", b"x"
# Nodes on their way: asked for, or granted and still booting.
_COMING = ("PENDING", "CONFIGURING")
_ALLOCATION_RE = re.compile(r"allocation (\d+)")
# What remote_root keeps for later requests (stored trees, mirrors) goes unused this long.
_UNUSED_DAYS = 7
_CONTROL_PERSIST_S = 600
# What closing does on the cluster; a judge waits 15 s for it.
_CLOSE_TIMEOUT_S = 10.0
_SSH_WORD = 1000

_UPLOAD_SECRET_EXCLUDES = (
    "auth.json",
    ".credentials.json",
    ".claude.json",
    ".env",
    ".netrc",
    "*.pem",
    "*.key",
)
# What no upload carries, as rsync --exclude patterns: ``name/`` matches directories only.
_UPLOAD_PATTERNS = (
    *(f"{name}/" for name in sorted(ARTIFACT_SKIP_DIRS)),
    "*.pyc",
    "*.pyo",
    *_UPLOAD_SECRET_EXCLUDES,
)

# Paths that end up in remote shells and in --container-mounts' "src:dst:flags,..." list.
_PLAIN_PATH_RE = re.compile(r"/[A-Za-z0-9._@+/-]*")
_PREWARM_VERSION_RE = re.compile(r"versions/(?!\.{1,2}$)[A-Za-z0-9._-]+")
_IMAGE_DIGEST_RE = re.compile(r"@(sha256:[0-9a-f]{64})$")


@dataclass(frozen=True)
class PoolConfig:
    """How the executor gets and gives back its nodes."""

    max_nodes: int = 1
    min_nodes: int = 0
    time_s: float = 3600.0
    time_min_s: float | None = None
    idle_release_s: float = 1800.0
    extra_args: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        nodes = self.max_nodes
        if isinstance(nodes, bool) or not isinstance(nodes, int) or nodes < 1:
            raise ExecutorConfigError("pool.max_nodes must be a positive integer")
        floor = self.min_nodes
        if isinstance(floor, bool) or not isinstance(floor, int) or floor < 0:
            raise ExecutorConfigError("pool.min_nodes must be a non-negative integer")
        if floor > nodes:
            raise ExecutorConfigError("pool.min_nodes must not exceed pool.max_nodes")
        for name in ("time_s", "time_min_s", "idle_release_s"):
            value = getattr(self, name)
            if name == "time_min_s" and value is None:
                continue
            idle = name == "idle_release_s"
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(value)
                or value < 0
                or (value == 0 and not idle)
            ):
                kind = "a non-negative" if idle else "a positive"
                raise ExecutorConfigError(f"pool.{name} must be {kind} number")
        if self.time_min_s is not None and self.time_min_s > self.time_s:
            raise ExecutorConfigError("pool.time_min_s must not exceed pool.time_s")
        args = self.extra_args
        if isinstance(args, str) or not all(isinstance(a, str) for a in args):
            raise ExecutorConfigError("pool.extra_args must be strings")
        object.__setattr__(self, "extra_args", tuple(args))

    @classmethod
    def from_dict(cls, data: Any) -> PoolConfig:
        if not isinstance(data, Mapping):
            raise ExecutorConfigError("SlurmConfig.pool must be an object")
        unknown = sorted(set(data) - set(cls.__dataclass_fields__))
        if unknown:
            raise ExecutorConfigError(
                f"unknown SlurmConfig.pool keys: {', '.join(unknown)}"
            )
        return cls(**data)


@dataclass(frozen=True)
class SlurmConfig:
    """Declarative Slurm cluster and Enroot container settings loaded from JSON."""

    host: str
    remote_root: str
    image: str
    account: str | None = None
    partition: str | None = None
    qos: str | None = None
    cpus_per_task: int = 8
    mem: str = "32G"
    remote_datasets_root: str | None = None
    ssh_options: tuple[str, ...] = ()
    python: str = DEFAULT_CONTAINER_PYTHON
    # The KDA runtime image `image` was built from; a task needing another is not staged.
    runtime: str = KDA_RUNTIME_IMAGE
    squeue_poll_interval_s: float = 15.0
    isolate_network: bool = True
    min_gpus: int = 1
    pool: PoolConfig = PoolConfig()
    reuse_container: bool = False
    reuse_cuda_cache: bool = False
    reuse_submit_check: bool = False
    prewarm_on_idle: bool = False

    def __post_init__(self) -> None:
        options = self.ssh_options
        if isinstance(options, str) or not all(isinstance(o, str) for o in options):
            raise ExecutorConfigError("SlurmConfig.ssh_options must be strings")
        object.__setattr__(self, "ssh_options", tuple(options))
        if not isinstance(self.pool, PoolConfig):
            object.__setattr__(self, "pool", PoolConfig.from_dict(self.pool))
        for field in ("host", "image", "mem", "python", "runtime"):
            self._strip(field)
        for field in ("account", "partition", "qos"):
            if getattr(self, field) is not None:
                self._strip(field)
        for field in ("remote_root", "remote_datasets_root"):
            if field == "remote_datasets_root" and self.remote_datasets_root is None:
                continue
            path = self._strip(field).rstrip("/")
            if not _PLAIN_PATH_RE.fullmatch(path):
                raise ExecutorConfigError(
                    f"SlurmConfig.{field} must be an absolute path of plain "
                    f"characters: {path!r}"
                )
            object.__setattr__(self, field, path)
        cpus = self.cpus_per_task
        if isinstance(cpus, bool) or not isinstance(cpus, int) or cpus < 1:
            raise ExecutorConfigError("cpus_per_task must be a positive integer")
        poll = self.squeue_poll_interval_s
        if isinstance(poll, bool) or not isinstance(poll, int | float) or poll <= 0:
            raise ExecutorConfigError("squeue_poll_interval_s must be positive")
        for field in (
            "isolate_network",
            "reuse_container",
            "reuse_cuda_cache",
            "reuse_submit_check",
            "prewarm_on_idle",
        ):
            if not isinstance(getattr(self, field), bool):
                raise ExecutorConfigError(f"SlurmConfig.{field} must be a boolean")
        gpus = self.min_gpus
        if isinstance(gpus, bool) or not isinstance(gpus, int) or gpus < 1:
            raise ExecutorConfigError("SlurmConfig.min_gpus must be a positive integer")

    def _strip(self, field: str) -> str:
        value = getattr(self, field)
        if not isinstance(value, str) or not value.strip():
            raise ExecutorConfigError(f"SlurmConfig.{field} must be a non-empty string")
        object.__setattr__(self, field, value.strip())
        return value.strip()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SlurmConfig:
        if not isinstance(data, Mapping):
            raise ExecutorConfigError("Slurm config JSON must be an object")
        unknown = sorted(set(data) - set(cls.__dataclass_fields__))
        if unknown:
            raise ExecutorConfigError(f"unknown SlurmConfig keys: {', '.join(unknown)}")
        missing = [key for key in ("host", "remote_root", "image") if key not in data]
        if missing:
            raise ExecutorConfigError(
                f"SlurmConfig missing required keys: {', '.join(missing)}"
            )
        return cls(**data)

    @classmethod
    def from_json(cls, path: Path | str) -> SlurmConfig:
        config_path = Path(path)
        if not config_path.is_file():
            raise ExecutorConfigError(f"Slurm config file not found: {config_path}")
        try:
            raw = json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ExecutorConfigError(
                f"invalid JSON in Slurm config {config_path}: {exc}"
            ) from exc
        return cls.from_dict(raw)


def _minutes(seconds: float) -> str:
    """``seconds`` as an agent reads them: whole minutes, or hours and minutes."""
    minutes = max(1, round(seconds / 60))
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60} min"


def _format_slurm_time(seconds: float) -> str:
    """Format a duration as ``HH:MM:SS`` (or ``D-HH:MM:SS``), rounded up to minutes."""
    total_minutes = max(1, math.ceil(seconds / 60.0))
    days, rem_min = divmod(total_minutes, 24 * 60)
    hours, minutes = divmod(rem_min, 60)
    prefix = f"{days}-" if days else ""
    return f"{prefix}{hours:02d}:{minutes:02d}:00"


@dataclass(frozen=True)
class _Node:
    """One allocation of the pool, as ``squeue`` lists it."""

    job_id: str
    state: str
    start: float | None
    end: float | None
    reason: str | None


def _parse_pool(out: str) -> list[_Node]:
    """Parse ``squeue -o '%i|%T|%S|%e|%R'`` lines printed with epoch times."""
    nodes = []
    for line in out.splitlines():
        fields = [part.strip() for part in line.split("|", 4)]
        if len(fields) != 5 or not fields[0].isdigit():
            continue
        start, end = (float(v) if v.isdigit() else None for v in fields[2:4])
        reason = fields[4].strip("()")
        nodes.append(
            _Node(
                job_id=fields[0],
                state=fields[1].upper(),
                start=start,
                end=end,
                reason=None if reason.lower() in ("", "none") else reason,
            )
        )
    return nodes


def _pool_name(config: SlurmConfig) -> str:
    """Brokers and judges of this host with the same allocation settings share a pool."""
    time_min = config.pool.time_min_s
    shape = json.dumps(
        [
            socket.gethostname(),
            config.host,
            config.remote_root,
            config.account,
            config.partition,
            config.qos,
            config.min_gpus,
            config.cpus_per_task,
            # A node holds all its memory (--mem=0): config.mem is each step's.
            "mem=0",
            # 3600 and 3600.0 are one setting.
            float(config.pool.time_s),
            None if time_min is None else float(time_min),
            list(config.pool.extra_args),
            # Executors keeping different floors would give back each other's nodes.
            *(["min_nodes", config.pool.min_nodes] if config.pool.min_nodes else []),
        ]
    )
    return f"kda-pool-{hashlib.sha256(shape.encode()).hexdigest()[:12]}"


_FILE_DIGESTS: dict[tuple[str, int, int, int, int, int], bytes] = {}


def _upload_digest(
    source: Path, patterns: Sequence[str], *, skip_root: tuple[str, ...] = ()
) -> tuple[str, str]:
    """SHA-256 of what ``rsync -rp`` uploads from ``source`` with these exclusions, and
    of its files' metadata, which any write to them changes (their ctime).

    rsync skips symlinks and special files without ``-l``/``-D``, a pattern without a
    slash matches a name at any depth, and one ending in ``/`` matches directories only.
    """
    names = [p for p in patterns if not p.endswith("/")]
    dirs = [p.rstrip("/") for p in patterns]
    digest, state = hashlib.sha256(), hashlib.sha256()

    def add(path: Path, rel: str, info: os.stat_result) -> None:
        mode = f"{stat.S_IMODE(info.st_mode):o}"
        if stat.S_ISDIR(info.st_mode):
            entry = f"d\0{rel}\0{mode}\0".encode()
            digest.update(entry)
            state.update(entry)
            return
        key = (
            str(path),
            info.st_dev,
            info.st_ino,
            info.st_size,
            info.st_mtime_ns,
            info.st_ctime_ns,
        )
        state.update(f"{key}\0".encode())
        if key not in _FILE_DIGESTS:
            with path.open("rb") as handle:
                _FILE_DIGESTS[key] = hashlib.file_digest(handle, "sha256").digest()
        digest.update(f"f\0{rel}\0{mode}\0".encode() + _FILE_DIGESTS[key])

    def walk(path: Path, rel: str) -> None:
        children = sorted(os.scandir(path), key=lambda entry: entry.name)
        for entry in children:
            if not rel and entry.name in skip_root:
                continue
            info = entry.stat(follow_symlinks=False)
            is_dir = stat.S_ISDIR(info.st_mode)
            if not (is_dir or stat.S_ISREG(info.st_mode)):
                continue
            if any(
                fnmatch.fnmatchcase(entry.name, p) for p in (dirs if is_dir else names)
            ):
                continue
            child = f"{rel}/{entry.name}" if rel else entry.name
            add(Path(entry.path), child, info)
            if is_dir:
                walk(Path(entry.path), child)

    info = source.stat()
    if stat.S_ISDIR(info.st_mode):
        add(source, "", info)
        walk(source, "")
    else:
        add(source, source.name, info)
    return digest.hexdigest(), state.hexdigest()


def _unsent(source: Path) -> list[str]:
    """What ``rsync -r`` skips under ``source`` (links, special files), as patterns of
    exactly these paths: excluded, they leave the mirror instead of staying stale there.
    """
    dirs = [p.rstrip("/") for p in _UPLOAD_PATTERNS if p.endswith("/")]
    found: list[str] = []

    def walk(path: str, rel: str) -> None:
        for entry in os.scandir(path):
            child = f"{rel}/{entry.name}"
            if entry.is_dir(follow_symlinks=False):
                if not any(fnmatch.fnmatchcase(entry.name, p) for p in dirs):
                    walk(entry.path, child)
            elif not entry.is_file(follow_symlinks=False):
                # rsync reads a pattern with *, ? or [ as a wildcard, where \ escapes.
                wild = re.search(r"[*?\[]", child)
                found.append(re.sub(r"[*?\[\\]", r"\\\g<0>", child) if wild else child)

    walk(str(source), "")
    return found


def _runtime_dir() -> Path:
    """:data:`_RUNTIME_DIR`, created private; refused if anyone else can reach it."""
    path = _RUNTIME_DIR
    try:
        with contextlib.suppress(FileExistsError):
            path.mkdir(mode=0o700)
        info = path.lstat()
    except OSError as exc:
        raise ExecutorError(f"cannot create {path}: {exc}") from exc
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise ExecutorError(
            f"{path} must be a directory of this user that no one else can access"
        )
    return path


@dataclass(frozen=True)
class _Plan:
    """What one request becomes on the cluster."""

    run: str
    remote: str
    job_name: str
    # The judge snapshot, uploaded for this run only.
    snapshot: Path | None
    # (local source, key under <remote_root>/ro, its files' metadata when hashed), each
    # uploaded only if not stored yet.
    uploads: tuple[tuple[Path, str, str], ...]
    # Created before the work copy, then inside stored trees once those exist.
    mountpoints: tuple[str, ...]
    stored_mountpoints: tuple[str, ...]
    mounts: tuple[str, ...]
    payload: dict[str, Any]
    caches: str | None
    prewarms: bool
    dev_image: str | None = None
    cuda_key: str | None = None


class _StepNotStarted(Exception):
    """Slurm refused a step on a node just started or just ended: place it again."""

    def __init__(self, error: ExecutorError) -> None:
        super().__init__(str(error))
        self.error = error


class SlurmExecutor:
    """Execute GPU jobs and authoritative judge evaluations on a Slurm cluster."""

    def __init__(
        self,
        config: SlurmConfig,
        *,
        image_override: str | None = None,
        subprocess_exec: Callable[..., Any] = asyncio.create_subprocess_exec,
    ) -> None:
        self.config = config
        self._image = image_override or config.image
        self._subprocess_exec = subprocess_exec
        self._image_file: tuple[str, str] | None = None  # (signature, digest)
        self._running: set[asyncio.Task[Any]] = set()
        self._closed = False
        self._pool = _pool_name(config)
        # This executor's copy of the work directories it sends, updated as a delta.
        self._mirror = f"{config.remote_root}/mirror/{uuid.uuid4().hex[:16]}"
        # One broker serves one cell. No other executor uses this cache.
        self._cuda_seed: tuple[str, dict[str, str]] | None = None
        self._passed_check: tuple[str, str] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._mirror_lock = asyncio.Lock()
        self._reaper: asyncio.Task[None] | None = None
        self._sallocs: set[asyncio.Task[None]] = set()
        # The last error asking for min_nodes nodes, logged once.
        self._floor_error: str | None = None
        # Held shared while this executor is open: the last one to close empties the pool.
        self._client: int | None = None
        # Requests of this executor waiting for a node, and nodes their step may still run on.
        self._waiting = 0
        self._lost: set[str] = set()
        if not config.isolate_network:
            _LOG.warning(
                "SlurmExecutor initialized with isolate_network=false; "
                "jobs and judged runs with allow_network=False will use host networking"
            )

    @property
    def backend(self) -> BackendKind:
        return "slurm"

    @property
    def capacity(self) -> int | None:
        return None

    def runtime_identity(self) -> str | None:
        """The cluster and the image's content, ``None`` if its name is all that is known.

        Slurm picks the node only when a job starts, so the worker compares the GPU and
        driver of every evaluation with those its caches were warmed on.
        """
        try:
            digest = asyncio.run(self._image_digest())
        except ExecutorError:
            return None
        if digest is None:
            return None
        cfg = self.config
        return f"slurm:{cfg.host}:{cfg.remote_root}:{cfg.python}:{digest}"

    # ------------------------------------------------------------------ transport

    def _ssh_base_args(self, *, shared: bool = True) -> list[str]:
        # ssh keeps the first value of an option: ssh_options can override the master.
        # salloc and srun hold their own connection: they last, and an sshd serves only
        # so many sessions over one (MaxSessions, 10 by default).
        control = ["-o", "ControlPath=none"]
        if shared:
            control = [
                *("-o", "ControlMaster=auto"),
                *("-o", f"ControlPath={_runtime_dir()}/ssh-%C"),
                *("-o", f"ControlPersist={_CONTROL_PERSIST_S}"),
            ]
        return [
            "ssh",
            *("-o", "BatchMode=yes"),
            *("-o", "ConnectTimeout=5"),
            *("-o", "ServerAliveInterval=15"),
            *("-o", "ServerAliveCountMax=3"),
            *self.config.ssh_options,
            *control,
        ]

    def ssh_command(
        self, remote_argv: Sequence[str], *, shared: bool = True
    ) -> list[str]:
        """Wrap ``remote_argv`` in base64 to avoid any login-shell quoting issue.

        The base64 crosses in short words: csh, the login shell of some clusters, refuses
        a word of a few KiB ("Word too long"), and the worker alone is longer.
        """
        encoded = base64.b64encode(
            ("exec " + shlex.join(str(a) for a in remote_argv)).encode()
        ).decode()
        words = [encoded[i : i + _SSH_WORD] for i in range(0, len(encoded), _SSH_WORD)]
        inner = 'exec bash -c "$(printf %s "$@" | base64 --decode)"'
        return [
            *self._ssh_base_args(shared=shared),
            self.config.host,
            shlex.join(["bash", "-c", inner, "kda", *words]),
        ]

    async def _run_helper(
        self, argv: Sequence[str], *, timeout_s: float | None = _HELPER_TIMEOUT_S
    ) -> tuple[int, str, str]:
        proc = await self._subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            async with asyncio.timeout(timeout_s):
                out, err = await proc.communicate()
        except BaseException:
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()
            raise
        return (
            proc.returncode if proc.returncode is not None else 1,
            out.decode("utf-8", errors="replace"),
            err.decode("utf-8", errors="replace"),
        )

    async def _check(
        self,
        what: str,
        argv: Sequence[str],
        *,
        timeout_s: float | None = _HELPER_TIMEOUT_S,
    ) -> str:
        try:
            rc, out, err = await self._run_helper(argv, timeout_s=timeout_s)
        except (OSError, TimeoutError) as exc:
            raise ExecutorError(f"cannot {what}: {str(exc) or 'timed out'}") from exc
        if rc != 0:
            raise ExecutorError(f"cannot {what} (exit {rc}): {err.strip()}")
        return out

    def _script(self, script: str, *args: str) -> list[str]:
        return self.ssh_command(["bash", "-c", script, "kda", *args])

    async def _rsync(self, what: str, flags: Sequence[str], src: str, dst: str) -> None:
        # Never -l or -D: only directories and regular files cross, in either direction.
        rsh = shlex.join(self._ssh_base_args())
        await self._check(
            what,
            [
                "rsync",
                "-rtz",
                f"--timeout={_TRANSFER_IDLE_S}",
                *flags,
                "-e",
                rsh,
                src,
                dst,
            ],
            timeout_s=_TRANSFER_LIMIT_S,
        )

    # ------------------------------------------------------------------ planning

    def _plan(self, request: ExecRequest, runtime_digest: str) -> _Plan:
        slug = re.sub(r"[^A-Za-z0-9._-]", "-", request.exec_id)[:40]
        run = f"{slug}-{uuid.uuid4().hex[:12]}"
        remote = f"{self.config.remote_root}/exec/{run}"
        stored = f"{self.config.remote_root}/ro"
        work = request.work_mount
        uploads: list[tuple[Path, str, str]] = []
        mounts = [(f"{remote}/work", work, False)]
        dir_targets: list[str] = []
        resources: dict[str, str] | None = None
        caches: str | None = None

        paths = ExecPaths(
            workspace=work,
            resources=DEFAULT_RESOURCES_MOUNT if request.resources_dir else None,
            python=self.config.python,
        )
        argv, env, _dropped = resolve_exec_command(request, paths)
        env.setdefault("USER", "agent")
        mountpoints = [f"{remote}/work"]
        if not env.get("HOME"):
            env["HOME"] = HOME_MOUNT
            mountpoints.append(f"{remote}/home")
            mounts.append((f"{remote}/home", HOME_MOUNT, False))
        prewarms = False

        if request.resources_dir is not None:
            root = request.resources_dir.resolve()
            digest = slurm_worker.tree_digest(root)
            resources = {"dir": DEFAULT_RESOURCES_MOUNT, "digest": digest}
            mountpoints.append(f"{remote}/resources")
            mounts.append((f"{remote}/resources", DEFAULT_RESOURCES_MOUNT, True))
            prewarms = "--prewarm" in argv
            if prewarms or _declares_prewarm(root):
                cache_runtime = (
                    runtime_digest.removesuffix(";net=host")
                    if not request.allow_network and not self.config.isolate_network
                    else runtime_digest
                )
                runtime = hashlib.sha256(cache_runtime.encode()).hexdigest()[:12]
                caches = f"{self.config.remote_root}/prewarm/{digest}-{runtime}"
                if not prewarms:
                    mounts.append((caches, CACHES_MOUNT, True))

        for mount in request.mounts:
            if not mount.read_only:
                raise ExecutorError(f"Slurm jobs cannot write to mount {mount.target}")
            local = mount.source.resolve()
            digest, state = _upload_digest(local, _UPLOAD_PATTERNS)
            key = f"m-{digest}"
            uploads.append((local, key, state))
            source = f"{stored}/{key}"
            if local.is_dir():
                dir_targets.append(mount.target)
            else:
                source += f"/{local.name}"
            mounts.append((source, mount.target, True))

        datasets: dict[str, Any] | None = None
        binding = request.dataset_binding
        if binding is not None:
            judged = binding.base == "resources"
            root_dir = self.config.remote_datasets_root
            if root_dir is not None:
                base = DEFAULT_RESOURCES_MOUNT if judged else work
                target = f"{base}/{binding.target_rel}"
                # The request's own datasets only, never the rest of the root.
                for name in binding.names:
                    dir_targets.append(f"{target}/{name}")
                    mounts.append((f"{root_dir}/{name}", f"{target}/{name}", True))
                datasets = {
                    "dir": target,
                    "revisions": {
                        name: str(binding.manifests.get(name, {}).get("revision", ""))
                        for name in binding.names
                        if judged or name in binding.manifests
                    },
                }
            elif judged:
                raise ExecutorConfigError(
                    f"datasets {', '.join(binding.names)} need "
                    "SlurmConfig.remote_datasets_root"
                )

        # A mount inside another one needs its mountpoint there before that is read-only.
        stored_mountpoints: list[str] = []
        for target in dir_targets:
            outer = [mount for mount in mounts if target.startswith(f"{mount[1]}/")]
            if outer:
                source, above, _ = max(outer, key=lambda mount: len(mount[1]))
                inside = source + target.removeprefix(above)
                (
                    stored_mountpoints
                    if inside.startswith(f"{stored}/")
                    else mountpoints
                ).append(inside)

        for source, target, _read_only in mounts:
            for path in (source, target):
                if not _PLAIN_PATH_RE.fullmatch(path):
                    raise ExecutorError(f"cannot mount {path!r} in a Slurm container")

        return _Plan(
            run=run,
            remote=remote,
            job_name=f"kda-{run}",
            snapshot=request.resources_dir.resolve() if request.resources_dir else None,
            uploads=tuple(uploads),
            mountpoints=tuple(mountpoints),
            stored_mountpoints=tuple(stored_mountpoints),
            mounts=tuple(
                f"{source}:{target}{':ro' if read_only else ''}"
                for source, target, read_only in mounts
            ),
            payload={
                "run": run,
                "remote_root": self.config.remote_root,
                "gpus": request.gpus,
                "argv": argv,
                "cwd": resolve_working_dir(work, request.cwd),
                "env": env,
                "resources": resources,
                "datasets": datasets,
                "caches": CACHES_MOUNT if caches and not prewarms else None,
                "prewarms": prewarms,
                "network": request.allow_network or not self.config.isolate_network,
                "userns": self.config.isolate_network,
            },
            caches=caches,
            prewarms=prewarms,
        )

    def _asked(self, need: float) -> float:
        """What a node asked for a request needing ``need`` must hold: Slurm may start it
        a poll interval before the request sees it, and listing it takes a while."""
        return need + self.config.squeue_poll_interval_s + 60.0

    def salloc_command(self, need: float | None) -> list[str]:
        """The SSH-wrapped ``salloc`` that asks Slurm for one more pool node, for a
        request needing ``need`` seconds of it, or for its full time (``None``: a node
        of the ``min_nodes`` floor, which any request may need).

        ``pool.extra_args`` come first: the flags the pool relies on come later and win.
        The node holds all its memory, which its steps share.
        """
        cfg, pool = self.config, self.config.pool
        cmd = ["salloc", *pool.extra_args, "--no-shell", f"--job-name={self._pool}"]
        for flag, value in (
            ("account", cfg.account),
            ("partition", cfg.partition),
            ("qos", cfg.qos),
        ):
            if value is not None:
                cmd.append(f"--{flag}={value}")
        cmd.extend(
            [
                *("--nodes=1", "--ntasks=1", "--exclusive"),
                f"--gpus-per-node={cfg.min_gpus}",
                f"--cpus-per-task={cfg.cpus_per_task}",
                "--mem=0",
                f"--time={_format_slurm_time(pool.time_s)}",
            ]
        )
        if pool.time_min_s is not None and need is not None:
            # Never shorter than the request that asks for it needs.
            time_min = max(pool.time_min_s, self._asked(need))
            cmd.append(f"--time-min={_format_slurm_time(time_min)}")
        return self.ssh_command(cmd, shared=False)

    def srun_command(
        self,
        plan: _Plan,
        *,
        job_id: str,
        gpus: int,
        time_limit: str,
        container: str | None = None,
    ) -> list[str]:
        """The SSH-wrapped ``srun`` step that runs the worker on pool node ``job_id``,
        with ``gpus`` GPUs and only the CPUs and memory it asks for (``--exact``)."""
        cfg = self.config
        worker = Path(slurm_worker.__file__).read_text(encoding="utf-8")
        cmd = ["srun"]
        mounts = plan.mounts
        if container:
            # Pyxis' default mode can join a neighbour's running container.
            cmd.extend(
                [f"--container-name={container}:no_exec", "--container-readonly"]
            )
            mounts = (*mounts, "tmpfs:/tmp")
        cmd.extend(
            [
                f"--jobid={job_id}",
                f"--job-name={plan.job_name}",
                *("--nodes=1", "--ntasks=1", "--exact"),
                f"--gpus={gpus}",
                f"--cpus-per-task={cfg.cpus_per_task}",
                f"--mem={cfg.mem}",
                "--export=TMPDIR=/tmp",
                f"--time={time_limit}",
                f"--container-image={self._image}",
                f"--container-mounts={','.join(mounts)}",
                "--container-workdir=/",
                "--no-container-mount-home",
                "--no-container-remap-root",
                *(cfg.python, "-I", "-u", "-c", worker),
            ]
        )
        return self.ssh_command(cmd, shared=False)

    async def _prepare_container(
        self, node: _Node, plan: _Plan, hooks: ExecHooks
    ) -> str | None:
        """Create one job-scoped, read-only root before concurrent steps use it."""
        key = f"root-{node.job_id}-{node.start}-{plan.dev_image}"
        while (fd := self._lock(key)) is None:
            await asyncio.sleep(0.1)
        try:
            saved = os.read(fd, 64)
            if saved:
                return None if saved == b"-" else saved.decode()
            name = f"kda_{uuid.uuid4().hex}"
            step = [
                "srun",
                f"--jobid={node.job_id}",
                f"--job-name={plan.job_name}",
                "--nodes=1",
                "--ntasks=1",
                "--exact",
                f"--cpus-per-task={self.config.cpus_per_task}",
                "--gpus=1",
                f"--mem={self.config.mem}",
                "--time=00:05:00",
            ]
            try:
                await self._check(
                    "prepare the Pyxis root",
                    self.ssh_command(
                        [
                            *step,
                            "--export=TMPDIR=/tmp",
                            f"--container-image={self._image}",
                            f"--container-name={name}:create",
                            "--container-readonly",
                            "--container-mounts=tmpfs:/tmp",
                            "--no-container-mount-home",
                            "--no-container-remap-root",
                            "--container-workdir=/",
                            self.config.python,
                            "-I",
                            "-c",
                            "import os,sys; sys.exit(not (os.statvfs('/').f_flag & os.ST_RDONLY and os.access('/tmp',os.W_OK)))",
                        ],
                        shared=False,
                    ),
                    timeout_s=310,
                )
                # Only job-scoped names get cleaned up by the Pyxis epilog.
                await self._check(
                    "verify the Pyxis container scope",
                    self.ssh_command(
                        [
                            *step,
                            "--export=HOME,TMPDIR=/tmp",
                            "/bin/bash",
                            "-c",
                            (
                                "names=$(enroot list) || exit 1; "
                                'grep -Fxq "pyxis_${SLURM_JOB_ID}_$1" <<<"$names" && exit 0; '
                                'if grep -Fxq "pyxis_$1" <<<"$names"; then enroot remove -f "pyxis_$1"; fi; '
                                'echo "job-scoped Pyxis names required" >&2; exit 1'
                            ),
                            "kda",
                            name,
                        ],
                        shared=False,
                    ),
                    timeout_s=310,
                )
            except asyncio.CancelledError:
                # Killing the SSH client may leave a setup step on the GPU.
                await self._end_step(node.job_id, plan, hooks)
                raise
            except ExecutorError as exc:
                if "Invalid job id specified" in str(exc):
                    raise _StepNotStarted(exc) from exc
                if not await self._end_step(node.job_id, plan, hooks):
                    raise
                _LOG.warning("Using fresh containers on %s: %s", node.job_id, exc)
                os.write(fd, b"-")
                return None
            os.write(fd, name.encode())
            return name
        finally:
            gpu_locks.unlock_card(fd)

    # ------------------------------------------------------------------ staging

    async def _stage(self, request: ExecRequest, plan: _Plan) -> _Plan:
        root = self.config.remote_root
        stored = f"{root}/ro"
        # Mountpoints are created before the work copy, so no copied path can redirect
        # them; everything is private to the account. The stored trees this request
        # needs are marked used, then stored trees and mirrors left unused for a while
        # go: their ctime is when they were last written or marked (rsync gives a tree
        # the mtime of its source).
        out = await self._check(
            "prepare the remote run directory",
            self._script(
                'set -e; umask 077; root=$1; mkdir -p -- "$root/exec" "$root/ro" '
                '"$root/mirror"; mkdir -- "$2"; '
                'shift 2; n=$1; shift; mkdir -p -- "${@:1:n}"; shift "$n"; '
                'for key; do if [ -e "$root/ro/$key" ]; then touch -- "$root/ro/$key"; '
                "else printf '%s\\n' \"$key\"; fi; done; "
                f'find "$root/ro" "$root/mirror" -mindepth 1 -maxdepth 1 -cmin '
                f"+{_UNUSED_DAYS * 24 * 60} -exec chmod -R u+rwX {{}} + "
                "-exec rm -rf {} + 2>/dev/null || true",
                root,
                plan.remote,
                str(len(plan.mountpoints)),
                *plan.mountpoints,
                *dict.fromkeys(key for _source, key, _state in plan.uploads),
            ),
        )
        missing = set(out.split())
        if plan.caches is not None and not plan.prewarms:
            prewarm_root = f"{self.config.remote_root}/prewarm"
            target = (
                await self._check(
                    f"find the prewarmed caches {plan.caches}; if the cluster purged them, "
                    "delete the judge's .prewarm-cache directory to rebuild them",
                    self._script('test -d "$1" && readlink -- "$1"', plan.caches),
                )
            ).strip()
            if not _PREWARM_VERSION_RE.fullmatch(target):
                raise ExecutorError(f"cannot mount {target!r} in a Slurm container")
            resolved = f"{prewarm_root}/{target}"
            if not _PLAIN_PATH_RE.fullmatch(resolved):
                raise ExecutorError(f"cannot mount {resolved!r} in a Slurm container")
            placeholder = f"{plan.caches}:{CACHES_MOUNT}:ro"
            resolved_mount = f"{resolved}:{CACHES_MOUNT}:ro"
            plan = replace(
                plan,
                mounts=tuple(
                    resolved_mount if mount == placeholder else mount
                    for mount in plan.mounts
                ),
            )
        excludes = [f"--exclude={pattern}" for pattern in _UPLOAD_PATTERNS]
        work = request.work_dir.resolve()
        # What rsync skips (links) is excluded too, so the mirror drops what it replaced.
        unsent = await asyncio.to_thread(_unsent, work)
        work_excludes = [*excludes, *(f"--exclude={path}" for path in unsent)]
        binding = request.dataset_binding
        if binding is not None and binding.base == "work":
            work_excludes.append(f"--exclude=/{binding.target_rel}")
        # Only what changed since the previous request crosses the network. Files are
        # compared by content: a same-size edit within a second keeps size and mtime.
        # Excluded files leave the mirror: what one request excludes, the next may not.
        async with self._mirror_lock:
            await self._rsync(
                "upload the work directory",
                ["-p", "--checksum", "--delete", "--delete-excluded", *work_excludes],
                f"{work}/",
                f"{self.config.host}:{self._mirror}/",
            )
            # The copy keeps the work directory's modes; the mirror is made writable
            # again for the next rsync.
            await self._check(
                "copy the work directory",
                self._script(
                    'set -e; touch -- "$1"; cp -a -- "$1/." "$2/"; '
                    'find "$1" -type d ! -perm -u+w -exec chmod u+w {} +',
                    self._mirror,
                    f"{plan.remote}/work",
                ),
            )
            if (
                plan.cuda_key
                and self._cuda_seed
                and self._cuda_seed[0] == plan.cuda_key
            ):
                # Copy before leasing the GPU. The worker discards a copy for other
                # hardware. Never mount the broker's reusable copy into a job.
                await self._check(
                    "copy the development CUDA cache",
                    self._script(
                        'cp -R -- "$1" "$2" 2>/dev/null || rm -rf -- "$2"',
                        self._mirror + "-cuda",
                        plan.remote + "/home/.cuda-seed",
                    ),
                )
                plan = replace(
                    plan, payload={**plan.payload, "cuda_seed": self._cuda_seed[1]}
                )
        for index, (source, key, state) in enumerate(plan.uploads):
            if key not in missing:
                continue
            missing.discard(key)
            # A tree another request stored meanwhile is kept and this copy dropped.
            tmp = f"{stored}/.tmp-{plan.run}-{index}"
            await self._rsync(
                f"upload {source}",
                ["-p", *excludes],
                f"{source}/" if source.is_dir() else str(source),
                f"{self.config.host}:{tmp}/",
            )
            drop = 'chmod -R u+rwX -- "$1"; rm -rf -- "$1"'
            # Stored by content: what changed since it was hashed is not stored under
            # that hash.
            _, now = await asyncio.to_thread(_upload_digest, source, _UPLOAD_PATTERNS)
            if now != state:
                with contextlib.suppress(ExecutorError):
                    await self._check(f"remove {tmp}", self._script(drop, tmp))
                raise ExecutorError(
                    f"{source} changed while it was uploaded; run the request again"
                )
            await self._check(
                f"store {source}",
                self._script(
                    f'mv -T -- "$1" "$2" 2>/dev/null || {{ {drop}; }}; test -e "$2"',
                    tmp,
                    f"{stored}/{key}",
                ),
            )
        if plan.snapshot is not None:
            # The snapshot is uploaded whole: its digest covers every file.
            await self._rsync(
                f"upload {plan.snapshot}",
                ["-p"],
                f"{plan.snapshot}/",
                f"{self.config.host}:{plan.remote}/resources/",
            )
        if plan.stored_mountpoints:
            # A stored tree keeps its source's modes: a directory left read-only is made
            # writable just long enough to create the mountpoint.
            await self._check(
                "prepare the mountpoints in stored trees",
                self._script(
                    'set -e; for p; do [ -d "$p" ] && continue; d=$(dirname -- "$p"); '
                    'until [ -d "$d" ]; do d=$(dirname -- "$d"); done; '
                    'm=$(stat -c %a -- "$d"); chmod u+w -- "$d"; mkdir -p -- "$p"; '
                    'chmod -- "$m" "$d"; done',
                    *plan.stored_mountpoints,
                ),
            )
        return plan

    async def _download_artifacts(self, request: ExecRequest, plan: _Plan) -> None:
        # By content: a file rewritten with its size and mtime is still downloaded.
        flags = ["-E", "--checksum", f"--max-size={_ARTIFACT_MAX_SIZE}"]
        if request.artifact_glob:
            flags += ["--prune-empty-dirs", "--include=*/"]
            flags += [f"--include={pattern}" for pattern in request.artifact_glob]
            flags.append("--exclude=*")
        else:
            flags += [f"--exclude={name}/" for name in sorted(ARTIFACT_SKIP_DIRS)]
            flags += ["--exclude=*.pyc", "--exclude=*.pyo"]
            binding = request.dataset_binding
            if binding is not None and binding.base == "work":
                flags.append(f"--exclude=/{binding.target_rel}")
        await self._rsync(
            "download the artifacts",
            flags,
            f"{self.config.host}:{plan.remote}/work/",
            f"{request.work_dir.resolve()}/",
        )

    async def _keep_caches(self, plan: _Plan) -> None:
        """Store a finished prewarm in an immutable version dir and swap the symlink."""
        assert plan.caches is not None
        versions_dir = f"{self.config.remote_root}/prewarm/versions"
        version_dir = f"{versions_dir}/{plan.run}"
        await self._check(
            "keep the prewarmed caches",
            self._script(
                'set -e; umask 077; test ! -e "$2" || test -L "$2"; '
                'mkdir -p -- "$3"; mv -T -- "$1" "$4"; '
                'tmp="$2.tmp.$6"; ln -s -- "$5" "$tmp"; mv -Tf -- "$tmp" "$2"',
                f"{plan.remote}/work",
                plan.caches,
                versions_dir,
                version_dir,
                f"versions/{plan.run}",
                plan.run,
            ),
        )

    async def _save_cuda_seed(self, plan: _Plan, hw: ExecProvenance) -> None:
        """Keep just the driver's cache of one successful development job per broker."""
        assert plan.cuda_key
        hardware = {
            "gpu_model": hw.gpu_model,
            "driver_version": hw.driver_version,
            "cuda_version": hw.cuda_version,
        }
        if "unknown" in hardware.values():
            return
        # The job controlled everything below home. Never follow its links or
        # keep special files. Serialize replacement with copies in _stage.
        async with self._mirror_lock:
            try:
                saved = await self._check(
                    "save the development CUDA cache",
                    self._script(
                        'set -eu; cd "$1"; d=.nv/ComputeCache; '
                        '[[ ! -L .nv && ! -L "$d" && -d "$d" ]] || exit 0; '
                        'bad=$(find "$d" ! -type d ! \\( -type f -links 1 \\) -print -quit); '
                        '[[ -z "$bad" && -n $(find "$d" -type f -print -quit) ]] || exit 0; '
                        'size=$(du -sb "$d"); (( ${size%%[[:space:]]*} <= 1073741824 )) || exit 0; '
                        'chmod -R u+rwX "$d"; rm -rf -- "$2"; mv -T -- "$d" "$2"; echo saved',
                        plan.remote + "/home",
                        self._mirror + "-cuda",
                    ),
                )
            except asyncio.CancelledError:
                self._cuda_seed = None
                raise
            except ExecutorError as exc:
                self._cuda_seed = None
                _LOG.warning("Skipping development CUDA cache: %s", exc)
            else:
                if saved.strip() == "saved":
                    self._cuda_seed = (plan.cuda_key, hardware)

    async def _cleanup(self, plan: _Plan, hooks: ExecHooks) -> None:
        """Remove the request's directory; its step has ended or been cancelled."""
        script = 'chmod -R u+rwX -- "$1" 2>/dev/null || true; rm -rf -- "$1"'
        try:
            await self._check("clean up", self._script(script, plan.remote))
        except ExecutorError as exc:
            note = f"{plan.remote} may remain: {exc}"
            hooks.on_status(QueueUpdate(backend="slurm", phase="running", note=note))

    def _check_key(self, request: ExecRequest, plan: _Plan) -> str | None:
        """Fingerprint a direct, read-only harness invocation on a broker snapshot."""
        argv = request.argv
        if (
            not self.config.reuse_submit_check
            or not plan.dev_image
            or request.cwd
            or request.dataset_binding
            or len(argv) != 4
            or argv[:2] != ("bash", "scripts/bench_kernel.sh")
            or argv[3] not in ("--fast", "--submit-check")
            or not argv[2].startswith("solution/")
            or ".." in Path(argv[2]).parts
        ):
            return None
        mounts = {m.target for m in request.mounts}
        if not all(
            f"{request.work_mount}/{d}" in mounts for d in ("scripts", "dataset")
        ):
            return None
        # These broker records change on every invocation. Never use them as
        # evidence of a pass. Hash all candidate files including CUDA headers.
        tree, _ = _upload_digest(
            request.work_dir,
            _UPLOAD_PATTERNS,
            skip_root=(".kda_job.json", "benchmark.csv"),
        )
        parts = (
            plan.dev_image,
            plan.uploads,
            request.mounts,
            tree,
            request.gpus,
            argv[2],
            plan.payload["env"],
            request.allow_network,
        )
        return hashlib.sha256(repr(parts).encode()).hexdigest()

    async def _dev_image(self) -> str | None:
        """Invalidate development state after a file replacement without hashing the image."""
        if self._image.startswith("/"):
            try:
                signature = await self._image_signature()
            except ExecutorError as exc:
                _LOG.warning("Skipping development reuse: %s", exc)
                return None
        elif _IMAGE_DIGEST_RE.search(self._image):
            signature = "pinned"
        else:
            return None
        return hashlib.sha256(f"{self._image}\0{signature}".encode()).hexdigest()[:24]

    async def _image_signature(self) -> str:
        stat = ["stat", "-L", "-c", "%d:%i:%s:%y:%z", self._image]
        return await self._check("identify the container image", self.ssh_command(stat))

    async def _image_digest(self) -> str | None:
        """The image's content digest, from its name or of the file it names."""
        if pinned := _IMAGE_DIGEST_RE.search(self._image):
            return pinned.group(1)
        if not self._image.startswith("/"):
            return None
        what = "identify the container image"
        # Any write changes the ctime, which no one can set back.
        # Never None for a file: a run that could not hash it once would key its caches
        # as of an unverified image, and the next one would not find them.
        signature = await self._image_signature()
        hashed = self._image_file
        if hashed is None or hashed[0] != signature:
            out = await self._check(
                what,
                self.ssh_command(["sha256sum", self._image]),
                timeout_s=_IMAGE_HASH_TIMEOUT_S,
            )
            hashed = self._image_file = (signature, f"sha256:{out.split()[0]}")
        return hashed[1]

    async def _runtime_digest(self, request: ExecRequest) -> str:
        """What ran: a mutable image name is always marked unverified."""
        # Hashing a squashfs takes a while: only evaluations record what they ran on.
        skip = request.resources_dir is None and self._image.startswith("/")
        digest = None if skip else await self._image_digest()
        result = f"slurm:{digest or f'unverified-image:{self._image}'}"
        if not request.allow_network and not self.config.isolate_network:
            result += ";net=host"
        return result

    # ------------------------------------------------------------------ running

    @staticmethod
    async def _pump(
        stream: asyncio.StreamReader,
        name: Literal["out", "err"],
        hooks: ExecHooks,
        tail: list[str] | None = None,
        held: list[str | None] | None = None,
    ) -> None:
        """Pass a stream on; while ``held[0]`` is a string, what arrives is kept there."""
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        while True:
            chunk = await stream.read(65536)
            text = decoder.decode(chunk, final=not chunk)
            if text:
                if held is not None and held[0] is not None:
                    held[0] = (held[0] + text)[-_STDERR_TAIL:]
                else:
                    hooks.on_output(name, text)
                if tail is not None:
                    tail[0] = (tail[0] + text)[-_STDERR_TAIL:]
            if not chunk:
                return

    async def _read_ready(
        self, proc: Any, plan: _Plan, hooks: ExecHooks
    ) -> dict[str, Any] | None:
        """The worker's line, skipping login noise; nothing untrusted precedes it."""
        while line := await proc.stdout.readline():
            with contextlib.suppress(ValueError):
                message = json.loads(line)
                if isinstance(message, dict) and message.get("ready") == plan.run:
                    return message
            hooks.on_output("err", line.decode("utf-8", errors="replace"))
        return None

    async def _confirm_exit_255(self, step: str) -> None:
        """Exit 255 is also ssh's when it loses the connection: Slurm says which it was.

        Raises:
          ExecutorError: Unless Slurm recorded that the step's own command exited 255.
        """
        argv = ["sacct", "-j", step, "-n", "-P", "-o", "State,ExitCode"]
        # Slurm records a step's end in its accounting a moment after the step ends.
        for _ in range(_SACCT_TRIES):
            out = await self._check(
                "ask Slurm how the job ended after its SSH connection closed",
                self.ssh_command(argv),
            )
            lines = out.strip().splitlines()
            state, _, code = lines[-1].partition("|") if lines else ("", "", "")
            if state.split(" ")[0] not in ("", "RUNNING", "COMPLETING", "PENDING"):
                break
            await asyncio.sleep(_SACCT_WAIT_S)
        if state.split(" ")[0] not in ("COMPLETED", "FAILED") or code != "255:0":
            raise ExecutorError(
                f"lost the SSH connection to Slurm job step {step} "
                f"(Slurm says {state or 'nothing'}); its exit status is unknown"
            )

    async def _end_step(self, job_id: str, plan: _Plan, hooks: ExecHooks) -> bool:
        """End the request's step and wait until Slurm no longer lists it.

        srun may outlive the SSH connection that started it, and ``scancel`` only signals
        a step. A step still listed ``_KILL_WAIT_S`` after its cancel, or one Slurm cannot
        be asked about, leaves its node to the requests already on it: no other starts
        there, and the node goes back to Slurm once they are done. Returns whether the
        step is gone.
        """
        name = re.compile(rf"(?:^|\s)Name={re.escape(plan.job_name)}(?:\s|$)")
        show = ["scontrol", "-o", "show", "step", job_id]
        deadline = time.monotonic() + _KILL_WAIT_S
        signalled = False
        try:
            while True:
                out = await self._check("find the job step", self.ssh_command(show))
                steps = [
                    match.group(1)
                    for line in out.splitlines()
                    if name.search(line) and (match := re.match(r"StepId=(\S+)", line))
                ]
                if not steps:
                    return True
                if not signalled:
                    await self._check(
                        "cancel the job step", self.ssh_command(["scancel", *steps])
                    )
                    signalled = True
                elif time.monotonic() > deadline:
                    raise ExecutorError(
                        f"it still runs {_KILL_WAIT_S:.0f} s after its cancel"
                    )
                await asyncio.sleep(min(self.config.squeue_poll_interval_s, 1.0))
        except ExecutorError as exc:
            self._lost.add(job_id)
            note = (
                f"step {plan.job_name} may still run on pool node {job_id} ({exc}); "
                "the node goes back to Slurm once the other jobs on it are done"
            )
            hooks.on_status(QueueUpdate(backend="slurm", phase="running", note=note))
            return False

    async def _run(
        self,
        request: ExecRequest,
        plan: _Plan,
        hooks: ExecHooks,
        digest: str,
        node: _Node,
        attempts: list[LeaseAttempt],
    ) -> ExecResult:
        job_id = node.job_id
        leased_at = time.time()
        container = None
        if plan.dev_image and self.config.reuse_container:
            try:
                container = await self._prepare_container(node, plan, hooks)
            except (asyncio.CancelledError, ExecutorError) as exc:
                attempts.append(
                    LeaseAttempt(
                        leased_at=leased_at,
                        gpus=(),
                        ended_at=time.time(),
                        outcome="cancelled"
                        if isinstance(exc, asyncio.CancelledError)
                        else "error",
                    )
                )
                hooks.on_attempt(attempts[-1])
                raise
            if container:
                plan = replace(plan, payload={**plan.payload, "readonly_root": True})
        assert node.end is not None
        # srun --time backs up this host's limit; it never runs past the node's end.
        left = (node.end - time.time()) // 60 * 60
        if left < request.timeout_s:
            raise _StepNotStarted(
                ExecutorError("pool node too close to its time limit after setup")
            )
        limit = _format_slurm_time(min(request.timeout_s + _START_ALLOWANCE_S, left))
        proc = await self._subprocess_exec(
            *self.srun_command(
                plan,
                job_id=job_id,
                gpus=self._slots(request),
                time_limit=limit,
                container=container,
            ),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        tail = [""]
        # What srun says before the job starts is held: a step tried again on a node not
        # ready yet leaves the job's log nothing, and one that fails says it in its error.
        held: list[str | None] = [""]

        def release() -> None:
            early, held[0] = held[0], None
            if early:
                hooks.on_output("err", early)

        hold = asyncio.get_running_loop().call_later(_HOLD_S, release)
        ended: asyncio.Future[Any] = asyncio.create_task(
            self._pump(proc.stderr, "err", hooks, tail, held)
        )
        # Whether the step has ended: srun returned its status, or Slurm lists it no more.
        gone = False
        # The attempt as it ends: an error unless its command ended or it is cancelled.
        gpus: tuple[str, ...] = ()
        started_at: float | None = None
        outcome: AttemptOutcome = "error"
        exit_code: int | None = None
        try:
            with contextlib.suppress(ConnectionError):
                proc.stdin.write(json.dumps(plan.payload).encode() + b"\n")
                await proc.stdin.drain()
                proc.stdin.close()
            ready = await self._read_ready(proc, plan, hooks)
            hold.cancel()
            if ready is None:
                await ended
                rc = await proc.wait()
                gone = 0 <= rc != 255
                error = ExecutorError(
                    f"Slurm job step did not start (exit {rc}): {tail[0].strip()}"
                )
                if "Invalid job id specified" in tail[0] or not any(
                    node.job_id == job_id and node.state == "RUNNING"
                    for node in await self._pool_state()
                ):
                    raise _StepNotStarted(error)
                raise error
            release()
            gpus = tuple(str(gpu) for gpu in ready["gpus"])
            hooks.on_status(
                QueueUpdate(
                    backend="slurm",
                    phase="running",
                    gpus=gpus,
                    slurm_job_id=int(ready["job_id"] or 0) or None,
                    slurm_state="RUNNING",
                )
            )
            started_at = time.time()
            ended = asyncio.gather(
                self._pump(proc.stdout, "out", hooks), ended, proc.wait()
            )
            done, _ = await asyncio.wait({ended}, timeout=request.timeout_s)
            timed_out = not done
            if timed_out:
                rc = 124
                note = f"job exceeded {int(request.timeout_s)}s time limit; terminating"
                hooks.on_status(
                    QueueUpdate(backend="slurm", phase="running", note=note)
                )
                freed = await self._end_step(job_id, plan, hooks)
                gone = True
                if freed:
                    # srun ends with its step: what the step printed meanwhile arrives.
                    await asyncio.wait({ended}, timeout=_HELPER_TIMEOUT_S)
            else:
                ended.result()
                rc = proc.returncode
                gone = 0 <= rc != 255
                if rc == 255:
                    step = str(ready.get("step_id") or "")
                    await self._confirm_exit_255(
                        f"{ready['job_id']}.{step}" if step else job_id
                    )
                    gone = True
                if rc != 0:
                    # A node that ends (time limit, failure, preemption) ends its step.
                    # A pool listing that fails leaves the job its own exit status.
                    try:
                        nodes = await self._pool_state()
                    except ExecutorError as exc:
                        note = (
                            f"could not check pool node {job_id} after the job: {exc}"
                        )
                        hooks.on_status(
                            QueueUpdate(backend="slurm", phase="running", note=note)
                        )
                        nodes = None
                    state = next(
                        (n.state for n in nodes or () if n.job_id == job_id),
                        "gone" if nodes is not None else "RUNNING",
                    )
                    if state != "RUNNING":
                        raise ExecutorError(
                            f"the Slurm pool node {job_id} ended under the job (now "
                            f"{state}): a failure of the cluster, not the job's exit "
                            f"status {rc}"
                        )
            outcome = "timeout" if timed_out else "exit"
            exit_code = rc if rc >= 0 else 128 - rc
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        finally:
            hold.cancel()
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()
            if not gone:
                # Cancelled here, or its connection lost: the step must end before its
                # node goes to the next request.
                await self._end_step(job_id, plan, hooks)
            ended.cancel()
            await asyncio.wait({ended})
            if not ended.cancelled():
                ended.exception()  # retrieved, whatever it is
            # The step is gone (or left to its node) and the slot not yet freed.
            attempts.append(
                LeaseAttempt(
                    leased_at=leased_at,
                    gpus=gpus,
                    started_at=started_at,
                    ended_at=time.time(),
                    outcome=outcome,
                    exit_code=exit_code,
                )
            )
            hooks.on_attempt(attempts[-1])
        return ExecResult(
            exit_code=exit_code,
            timed_out=timed_out,
            provenance=ExecProvenance(
                runtime_digest=digest,
                gpu_model=str(ready["gpu_model"]),
                driver_version=str(ready["driver_version"]),
                cuda_version=str(ready["cuda_version"]),
            ),
            attempts=tuple(attempts),
            error_note=None,
        )

    async def execute(
        self,
        request: ExecRequest,
        hooks: ExecHooks = DEFAULT_EXEC_HOOKS,
    ) -> ExecResult:
        if self._closed:
            raise ExecutorError("SlurmExecutor is closed")
        if request.lock_clock_mhz is not None:
            note = "clock locking is not supported on the Slurm backend"
            hooks.on_status(QueueUpdate(backend="slurm", phase="queued", note=note))
            return ExecResult(exit_code=4, clock_answered=True, error_note=note)
        pool = self.config.pool
        if self._asked(request.timeout_s + _PLACE_MARGIN_S) > pool.time_s:
            raise ExecutorError(
                f"a {request.timeout_s:.0f} s time limit does not fit in the pool's "
                f"{pool.time_s:.0f} s nodes (SlurmConfig.pool.time_s)"
            )
        if request.gpus > self.config.min_gpus:
            raise ExecutorError(
                f"{request.gpus} GPUs asked for; a pool node holds "
                f"{self.config.min_gpus} (SlurmConfig.min_gpus)"
            )

        task = asyncio.current_task()
        assert task is not None
        self._running.add(task)
        self._bind_loop(reap=not request.idle_only)
        try:
            await self._join()
            digest = await self._runtime_digest(request)
            plan = await asyncio.to_thread(self._plan, request, digest)
            if plan.snapshot is None and (
                self.config.reuse_container
                or self.config.reuse_cuda_cache
                or self.config.reuse_submit_check
            ):
                image = await self._dev_image()
                cuda_key = None
                if (
                    image
                    and self.config.reuse_cuda_cache
                    and plan.remote + "/home" in plan.mountpoints
                ):
                    scope = (
                        image,
                        plan.uploads or request.work_dir.resolve(),
                        request.dataset_binding,
                    )
                    cuda_key = hashlib.sha256(repr(scope).encode()).hexdigest()
                plan = replace(plan, dev_image=image, cuda_key=cuda_key)
            check = (
                await asyncio.to_thread(self._check_key, request, plan)
                if self.config.reuse_submit_check
                else None
            )
            if check:
                previous, self._passed_check = self._passed_check, None
                if (
                    request.argv[-1] == "--submit-check"
                    and previous
                    and previous[0] == check
                ):
                    hooks.on_output(
                        "err",
                        f"[gpu-run] Reusing passing public fast check {previous[1]} for this submission.\n",
                    )
                    return ExecResult(exit_code=0)
            try:
                note = "sending the workspace to the cluster"
                hooks.on_status(QueueUpdate(backend="slurm", phase="queued", note=note))
                plan = await self._stage(request, plan)
                result = await self._run_on_pool(request, plan, hooks, digest)
                if plan.cuda_key and result.exit_code == 0 and result.provenance:
                    await self._save_cuda_seed(plan, result.provenance)
                if plan.prewarms and result.exit_code == 0:
                    await self._keep_caches(plan)
                elif request.collect_artifacts:
                    await self._download_artifacts(request, plan)
                if check and request.argv[-1] == "--fast" and result.exit_code == 0:
                    self._passed_check = (check, request.exec_id)
                return result
            finally:
                await self._cleanup(plan, hooks)
        finally:
            self._running.discard(task)

    # ------------------------------------------------------------------ the pool

    async def _run_on_pool(
        self, request: ExecRequest, plan: _Plan, hooks: ExecHooks, digest: str
    ) -> ExecResult:
        error = ExecutorError("Slurm job step did not start")
        attempts: list[LeaseAttempt] = []
        for attempt in range(_PLACE_TRIES):
            if attempt:
                await asyncio.sleep(self.config.squeue_poll_interval_s)
            if request.idle_only:
                # A speculative prewarm cannot reserve a node or get in line
                # ahead of a real request. Give up if capacity changed in staging.
                nodes = await self._pool_state()
                if any(self._line().iterdir()):
                    raise ExecutorError("other requests are waiting for the pool")
                placed, drain = self._place(
                    nodes,
                    request.timeout_s + _PLACE_MARGIN_S,
                    self._slots(request),
                    None,
                )
                if drain:
                    gpu_locks.unlock_card(drain[1])
                if placed is None:
                    raise ExecutorError("no spare Slurm slots for early prewarm")
                node, slots = placed
            else:
                node, slots = await self._acquire(request, hooks)
            used = False
            try:
                note = f"starting on pool node {node.job_id}"
                hooks.on_status(
                    QueueUpdate(
                        backend="slurm",
                        phase="configuring",
                        slurm_job_id=int(node.job_id),
                        slurm_state="RUNNING",
                        note=note,
                    )
                )
                used = True
                return await self._run(request, plan, hooks, digest, node, attempts)
            except _StepNotStarted as exc:
                # Not ready yet, or ended: the node is no more used than it was.
                error, used = exc.error, False
                if request.idle_only:
                    raise error from exc
            finally:
                self._release(node.job_id, slots, used=used)
                if used and self.config.pool.idle_release_s == 0:
                    with contextlib.suppress(ExecutorError):
                        await self._release_idle()
        raise error

    async def _pool_state(self) -> list[_Node]:
        """The pool's allocations, from Slurm itself, with epoch times."""
        out = await self._check(
            "list the Slurm pool",
            self.ssh_command(
                [
                    "env",
                    "SLURM_TIME_FORMAT=%s",
                    "squeue",
                    "--me",
                    "--noheader",
                    f"--name={self._pool}",
                    "--format=%i|%T|%S|%e|%R",
                ]
            ),
        )
        return _parse_pool(out)

    def _lock(
        self, name: str, mode: int = fcntl.LOCK_EX, *, wait: bool = False
    ) -> int | None:
        """Hold ``<name>.lock`` of the pool, or ``None`` if another holder has it; with
        ``wait``, once it no longer does.

        Lock files stay: one deleted while another process opens it could be held twice.
        """
        pool_dir = _runtime_dir() / self._pool
        pool_dir.mkdir(mode=0o700, exist_ok=True)
        fd = os.open(pool_dir / f"{name}.lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, mode if wait else mode | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return None
        return fd

    @contextlib.contextmanager
    def _placing(self) -> Iterator[None]:
        """Hold the pool's placement lock. Slot and drain locks are probed under it
        only, so that a probe never shows another process a slot in use; it is held for
        a few local calls, never across an ``await``."""
        fd = self._lock("place", wait=True)
        try:
            yield
        finally:
            gpu_locks.unlock_card(fd)

    def _line(self) -> Path:
        line = _runtime_dir() / self._pool / "line"
        line.mkdir(parents=True, mode=0o700, exist_ok=True)
        return line

    def _join_line(self) -> tuple[int, str]:
        """A place in the line of this host's requests waiting for the pool: a file
        named by its arrival, locked while the request waits."""
        line, name = self._line(), f"{time.time_ns():020d}-{uuid.uuid4().hex[:8]}"
        # Locked before it gets its name: the line never shows it unlocked.
        fd = os.open(line / f".{name}", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            os.rename(line / f".{name}", line / name)
        except OSError:
            os.close(fd)
            with contextlib.suppress(OSError):
                os.unlink(line / f".{name}")
            raise
        return fd, name

    def _place_in_line(self, name: str) -> tuple[int, int]:
        """``(position, waiting)`` of request ``name`` in this host's line, by arrival
        (a request that fits a free slot may still start sooner). The unlocked file of a
        request whose process died leaves the line."""
        line = self._line()
        ahead = waiting = 0
        for other in sorted(os.listdir(line)):
            if other.startswith("."):
                continue
            if other != name:
                try:
                    fd = os.open(line / other, os.O_RDONLY)
                except FileNotFoundError:
                    continue
                try:
                    fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except OSError:
                    pass  # held: that request still waits
                else:
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(line / other)
                    continue
                finally:
                    os.close(fd)
            waiting += 1
            ahead += other < name
        return ahead + 1, waiting

    def _leave_line(self, ticket: tuple[int, str]) -> None:
        """Leave the line; never raises (a file left behind is unlocked: stale)."""
        fd, name = ticket
        try:
            with contextlib.suppress(OSError, ExecutorError):
                os.unlink(self._line() / name)
        finally:
            os.close(fd)

    def _free_slots(self, job_id: str) -> list[int]:
        """The GPU slots of node ``job_id`` no request holds, now held."""
        slots = range(self.config.min_gpus)
        return [fd for i in slots if (fd := self._lock(f"{job_id}-{i}")) is not None]

    def _hold_idle(
        self, job_id: str, give_back: Callable[[float | None, bool], bool]
    ) -> list[int] | None:
        """Every slot of node ``job_id``, held, if no request uses one and
        ``give_back(last_used, lost)`` says the node goes back to Slurm: ``last_used`` is
        when its slots were last used (``None``: never), ``lost`` whether a step may
        still run on it."""
        with self._placing():
            # A node a waiting request drains stays for that request.
            drain = self._lock(f"{job_id}-drain")
            if drain is None:
                return None
            fds = self._free_slots(job_id)
            gpu_locks.unlock_card(drain)
            if len(fds) == self.config.min_gpus and give_back(*_slot_state(fds)):
                return fds
            _unlock(fds)
        return None

    def _release(self, job_id: str, slots: list[int], *, used: bool) -> None:
        """Free a request's slots. Their lock files, last written when they were last
        used, say whether they were used and whether their node must go back to Slurm
        first."""
        mark = _GIVE_BACK if job_id in self._lost else _USED if used else b""
        self._lost.discard(job_id)
        for fd in slots:
            if mark:
                with contextlib.suppress(OSError):
                    os.pwrite(fd, mark, 0)
            gpu_locks.unlock_card(fd)
        # Other brokers and judges share the host's pool directory, not a loop.
        if used:
            with contextlib.suppress(OSError):
                (_runtime_dir() / self._pool / "released").touch()

    def _last_release(self) -> int:
        try:
            return (_runtime_dir() / self._pool / "released").stat().st_mtime_ns
        except OSError:
            return 0

    @staticmethod
    def _retrying(exc: ExecutorError) -> QueueUpdate:
        note = f"{exc}; asking again"
        return QueueUpdate(backend="slurm", phase="queued", note=note)

    def _slots(self, request: ExecRequest) -> int:
        """The GPU slots a request takes on its node: one per GPU it asks, and all of
        them for every request when jobs get no user namespace (and so no /dev/shm of
        their own)."""
        if not self.config.isolate_network:
            return self.config.min_gpus
        return request.gpus

    def _place(
        self,
        nodes: list[_Node],
        need: float,
        size: int,
        drain: tuple[str, int] | None,
    ) -> tuple[tuple[_Node, list[int]] | None, tuple[str, int] | None]:
        """``size`` slots of one node with ``need`` seconds left, held, and the node the
        request drains with its drain lock, held while the request waits.

        The most occupied node with slots enough is taken, so that whole nodes free up.
        A node a step may still run on is left to go back to Slurm, and one another
        waiting request drains is left to that request. A request for more than one slot
        that the full pool has no room for drains the least occupied node: no other
        request starts there.
        """
        now = time.time()
        placed: tuple[_Node, list[int]] | None = None
        with self._placing():
            free: dict[str, tuple[_Node, list[int]]] = {}
            drains: dict[str, int] = {}
            for node in nodes:
                if node.state != "RUNNING" or node.end is None or node.end - now < need:
                    continue
                if drain is None or drain[0] != node.job_id:
                    fd = self._lock(f"{node.job_id}-drain")
                    if fd is None:
                        continue  # another waiting request drains it
                    drains[node.job_id] = fd
                fds = self._free_slots(node.job_id)
                if _slot_state(fds)[1]:
                    _unlock(fds)
                    continue
                free[node.job_id] = (node, fds)
            fits = [entry for entry in free.values() if len(entry[1]) >= size]
            if fits:
                node, fds = min(fits, key=lambda entry: (len(entry[1]), entry[0].end))
                del free[node.job_id]
                placed = (node, fds[:size])
                _unlock(fds[size:])
            if drain is not None and (placed or drain[0] not in free):
                gpu_locks.unlock_card(drain[1])
                drain = None
            full = len(nodes) >= self.config.pool.max_nodes
            # A request for one slot takes the first that frees anywhere: draining a node
            # for it would only keep that node from others.
            if not placed and drain is None and free and full and size > 1:
                job_id = max(free, key=lambda job_id: len(free[job_id][1]))
                drain = (job_id, drains.pop(job_id))
            for _node, fds in free.values():
                _unlock(fds)
            _unlock(drains.values())
        return placed, drain

    async def _acquire(
        self, request: ExecRequest, hooks: ExecHooks
    ) -> tuple[_Node, list[int]]:
        """Slots of a pool node with time for the request, held until :meth:`_release`."""
        need = request.timeout_s + _PLACE_MARGIN_S
        size = self._slots(request)
        noted: QueueUpdate | None = None
        drain: tuple[str, int] | None = None
        self._waiting += size
        ticket: tuple[int, str] | None = None
        try:
            with contextlib.suppress(OSError):  # the line only informs
                ticket = self._join_line()
            while True:
                released = self._last_release()
                try:
                    nodes = await self._pool_state()
                except ExecutorError as exc:
                    update: QueueUpdate | None = self._retrying(exc)
                else:
                    for node in nodes:
                        if node.state != "RUNNING":
                            continue
                        held = self._hold_idle(node.job_id, lambda _last, lost: lost)
                        if held is None:
                            continue
                        try:
                            with contextlib.suppress(ExecutorError):
                                await self._scancel(node.job_id)
                        finally:
                            _unlock(held)
                    placed, drain = self._place(nodes, need, size, drain)
                    if placed is not None:
                        return placed
                    update = await self._grow(need, nodes)
                    if update is None:
                        continue  # Slurm granted a node at once
                if ticket is not None:
                    with contextlib.suppress(OSError):
                        position, waiting = self._place_in_line(ticket[1])
                        update = replace(update, position=position, queue_depth=waiting)
                if update != noted:
                    hooks.on_status(update)
                    noted = update
                # The periodic squeue check can stay slow. Wake early on a local release.
                deadline = time.monotonic() + self.config.squeue_poll_interval_s
                while (left := deadline - time.monotonic()) > 0:
                    await asyncio.sleep(min(left, 0.25))
                    if self._last_release() != released:
                        break
        finally:
            self._waiting -= size
            if ticket is not None:
                self._leave_line(ticket)
            if drain is not None:
                gpu_locks.unlock_card(drain[1])

    async def _grow(self, need: float, nodes: list[_Node]) -> QueueUpdate | None:
        """Ask for a node if the pool may grow; ``None`` once Slurm granted one at once.

        Nodes pending or booting are on their way: another is asked for only while they
        hold fewer slots than this executor's waiting requests ask for. ``nodes`` is the pool as last listed; it
        is listed again by the one process about to ask, under the request lock.
        """
        pool = self.config.pool

        def short(node: _Node) -> bool:
            end = node.end
            return (
                node.state == "RUNNING" and end is not None and end - time.time() < need
            )

        def wanted(nodes: list[_Node]) -> bool:
            pending = sum(node.state in _COMING for node in nodes)
            room = len(nodes) < pool.max_nodes or any(map(short, nodes))
            return pending * self.config.min_gpus < self._waiting and room

        if wanted(nodes) and (fd := self._lock("request")) is not None:
            try:
                running = {node.job_id for node in nodes if node.state == "RUNNING"}
                try:
                    nodes = await self._pool_state()
                except ExecutorError as exc:
                    return self._retrying(exc)
                if any(
                    node.state == "RUNNING" and node.job_id not in running
                    for node in nodes
                ):
                    return None  # a node granted since the listing: place again first
                if wanted(nodes) and len(nodes) >= pool.max_nodes:
                    # A full pool gives back a used idle node too short for this request;
                    # one no request has used yet stays a while for the request that
                    # asked for it (a node of the min_nodes floor was asked for by none).
                    for node in filter(short, nodes):

                        def old(
                            last: float | None,
                            _lost: bool,
                            start: float | None = node.start,
                        ) -> bool:
                            age = time.time() - (start or time.time())
                            return last is not None or age >= _FRESH_NODE_S

                        held = self._hold_idle(node.job_id, old)
                        if held is None:
                            continue
                        try:
                            await self._scancel(node.job_id)
                        finally:
                            _unlock(held)
                        nodes.remove(node)
                        break
                if wanted(nodes) and len(nodes) < pool.max_nodes:
                    node = await self._request_node(need)
                    if node.state == "RUNNING":
                        return None
                    nodes.append(node)
            finally:
                gpu_locks.unlock_card(fd)
        pending = [node for node in nodes if node.state in _COMING]
        if pending:
            node = pending[0]
            said = [node.reason] if node.reason else []
            if node.start is not None and node.start > time.time():
                # A pending job's start time is Slurm's estimate.
                said.append(f"Slurm expects it in {_minutes(node.start - time.time())}")
            note = f"waiting for pool node {node.job_id}"
            return QueueUpdate(
                backend="slurm",
                phase="queued",
                slurm_job_id=int(node.job_id),
                slurm_state=node.state,
                slurm_reason=node.reason,
                note=f"{note} ({'; '.join(said)})" if said else note,
            )
        note = (
            f"waiting for one of the {len(nodes)} pool nodes"
            if nodes
            else "waiting while another request asks Slurm for a pool node"
        )
        # The pool's nodes run, each with its slots taken: no reason of Slurm's applies.
        return QueueUpdate(
            backend="slurm", phase="queued", slurm_state="RUNNING", note=note
        )

    async def _request_node(self, need: float | None) -> _Node:
        """Start ``salloc``; return once Slurm has the request, granted or not."""
        proc = await self._subprocess_exec(
            *self.salloc_command(need),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        lines: list[str] = []
        match = None
        try:
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(_HELPER_TIMEOUT_S):
                    while match is None and (line := await proc.stderr.readline()):
                        lines.append(line.decode("utf-8", errors="replace"))
                        match = _ALLOCATION_RE.search(lines[-1])
        finally:
            # Slurm has no request of it, or this one was cancelled: no salloc stays.
            if match is None:
                if proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                await proc.wait()
        if match is None:
            raise ExecutorError(
                f"cannot request a Slurm pool node (exit {proc.returncode}): "
                f"{''.join(lines).strip()}"
            )
        task = asyncio.create_task(self._await_grant(proc))
        self._sallocs.add(task)
        task.add_done_callback(self._sallocs.discard)
        granted = "Granted job allocation" in lines[-1]
        state = "RUNNING" if granted else "PENDING"
        return _Node(
            job_id=match.group(1), state=state, start=None, end=None, reason=None
        )

    @staticmethod
    async def _await_grant(proc: Any) -> None:
        """Reap ``salloc``. A request Slurm gives up on leaves the pool, which asks again."""
        try:
            await proc.communicate()
        finally:
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()

    async def _scancel(self, job_id: str) -> None:
        await self._check(
            f"give back pool node {job_id}", self.ssh_command(["scancel", job_id])
        )

    async def _release_idle(self, *, everything: bool = False) -> None:
        """Give back nodes idle (no slot in use) for ``idle_release_s`` but the
        ``min_nodes`` running nodes ending last, and idle ones a step may still run on
        (all idle ones, pending requests included, when the pool's last executor on
        this host closes)."""
        idle_s = self.config.pool.idle_release_s
        nodes = await self._pool_state()
        now = time.time()
        # The floor is chosen from the nodes' end times, which never change: processes
        # giving back nodes at once keep the same nodes, whatever they hold.
        keep = 0 if everything else self.config.pool.min_nodes
        running = sorted(
            (node for node in nodes if node.state == "RUNNING"),
            key=lambda node: math.inf if node.end is None else node.end,
        )
        floor = (
            {node.job_id for node in running[len(running) - keep :]} if keep else set()
        )
        for node in nodes:
            if everything and node.state in _COMING:
                await self._scancel(node.job_id)
                continue
            if node.state != "RUNNING":
                continue

            def idle(
                last: float | None,
                lost: bool,
                start: float | None = node.start,
                kept: bool = node.job_id in floor,
            ) -> bool:
                if everything or lost:
                    return True
                limit = idle_s if last is not None else max(idle_s, _FRESH_NODE_S)
                since = last if last is not None else (start or now)
                return not kept and now - since >= limit

            held = self._hold_idle(node.job_id, idle)
            if held is None:
                continue
            try:
                await self._scancel(node.job_id)
            finally:
                _unlock(held)

    async def _keep_min_nodes(self) -> None:
        """Ask for nodes, each for its full time, while the pool holds fewer than
        ``min_nodes`` running or asked for. One process asks at a time, under the
        request lock, after listing the pool again."""
        pool = self.config.pool

        def held(nodes: list[_Node]) -> int:
            return sum(
                node.state == "RUNNING" or node.state in _COMING for node in nodes
            )

        if not pool.min_nodes or self._closed:
            return
        if held(await self._pool_state()) >= pool.min_nodes:
            return
        fd = self._lock("request")
        if fd is None:
            return  # another process is asking for a node: the next round looks again
        try:
            nodes = await self._pool_state()
            room = pool.max_nodes - len(nodes)
            for _ in range(min(pool.min_nodes - held(nodes), room)):
                await self._request_node(None)
        finally:
            gpu_locks.unlock_card(fd)

    async def _join(self) -> None:
        """Count this executor among its pool's open ones until :meth:`aclose`."""
        while self._client is None:
            self._client = self._lock("clients", fcntl.LOCK_SH)
            if self._client is None:
                # The pool's last executor is closing: it empties the pool first.
                await asyncio.sleep(self.config.squeue_poll_interval_s)

    def _bind_loop(self, *, reap: bool = True) -> None:
        """Start the idle-node reaper on the loop running this executor's requests."""
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            self._loop = loop
            self._mirror_lock = asyncio.Lock()
            self._reaper = None
            self._sallocs = set()
        if reap and (self._reaper is None or self._reaper.done()):
            self._reaper = loop.create_task(self._reap())

    async def _reap(self) -> None:
        pool = self.config.pool
        interval = pool.idle_release_s / 2
        if pool.min_nodes:
            # A node of the floor that ended is asked for again within a minute.
            interval = min(interval, _KEEP_MIN_INTERVAL_S)
        interval = max(interval, self.config.squeue_poll_interval_s)
        while True:
            try:
                await self._keep_min_nodes()
            except (ExecutorError, OSError) as exc:
                if str(exc) != self._floor_error:
                    _LOG.warning("cannot keep pool.min_nodes nodes: %s", exc)
                self._floor_error = str(exc)
            else:
                self._floor_error = None
            await asyncio.sleep(interval)
            with contextlib.suppress(ExecutorError, OSError):
                await self._release_idle()

    async def aclose(self) -> None:
        self._closed = True
        running = [task for task in self._running if task is not asyncio.current_task()]
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)
        current = asyncio.get_running_loop()
        tasks = [
            task
            for task in (self._reaper, *self._sallocs)
            if task is not None and task.get_loop() is current
        ]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        # Every executor removes its mirror. The pool's last open executor on this host
        # also gives back what no request uses, pending requests included; the others
        # leave the pool to the idle rule.
        gpu_locks.unlock_card(self._client)
        self._client = last = None
        try:
            with contextlib.suppress(ExecutorError, OSError, TimeoutError):
                async with asyncio.timeout(_CLOSE_TIMEOUT_S):
                    if (last := self._lock("clients")) is not None:
                        await self._release_idle(everything=True)
                    await self._check(
                        "remove the mirror",
                        self._script(
                            'chmod -R u+rwX -- "$1" 2>/dev/null || true; rm -rf -- "$1" "$1-cuda"',
                            self._mirror,
                        ),
                    )
        finally:
            gpu_locks.unlock_card(last)


def _slot_state(fds: Sequence[int]) -> tuple[float | None, bool]:
    """When a node's slots were last used (``None``: never), and whether a step may still
    run on the node, from their lock files."""
    used = [info.st_mtime for info in map(os.fstat, fds) if info.st_size > 0]
    lost = any(os.pread(fd, 1, 0) == _GIVE_BACK for fd in fds)
    return max(used, default=None), lost


def _unlock(fds: Iterable[int]) -> None:
    for fd in fds:
        gpu_locks.unlock_card(fd)


def _declares_prewarm(resources: Path) -> bool:
    task_toml = resources / "task" / "task.toml"
    if not task_toml.is_file():
        return False
    config = tomllib.loads(task_toml.read_text(encoding="utf-8"))
    return bool(config.get("eval", {}).get("prewarm", False))


__all__ = ["CACHES_MOUNT", "HOME_MOUNT", "SlurmConfig", "SlurmExecutor"]
