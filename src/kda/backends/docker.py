# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Docker-backed :class:`~kda.backends.executor.GpuExecutor` for agent jobs and Judge runs.

Generalizes KDA's exclusive-GPU broker and container runner behind one async
interface:
- Strict FIFO multi-GPU scheduling with live :class:`QueueUpdate` notifications.
- Cross-process ``flock`` arbitration (:mod:`kda.gpu_locks`) + NVML foreign-PID
  screening before lease and every ``foreign_poll_interval`` during execution.
- Live incremental UTF-8 streaming via ``container.attach`` to ``hooks.on_output``,
  paired with ``hooks.on_attempt_reset`` + clean workspace retry (up to 3 attempts)
  whenever a foreign compute process lands on a leased card.
- Host SM clock locking and quarantined reset (:mod:`kda.gpu_clocks`).
- Rootful ``setpriv --inh-caps=+sys_admin`` for agent ``gpu-run`` profiling vs
  ``--cap-drop ALL --security-opt no-new-privileges`` for authoritative Judge runs.
- A rootless daemon attaches the cards through its ``nvidia`` runtime or, without one,
  through CDI.
"""

from __future__ import annotations

import asyncio
import codecs
import dataclasses
import functools
import os
import re
import subprocess
import threading
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal

# Only this executor needs the Docker SDK: a runtime image without it still imports the rest
# of kda.backends, as the dedicated cell's judge (launcher/dedicated.py) does.
try:
    import docker
    from docker.types import DeviceRequest, Mount
except ImportError as exc:
    docker = None
    _docker_sdk_error: ImportError | None = exc
else:
    _docker_sdk_error = None

from kda.datasets import datasets_root

from .. import docker_daemon, gpu_clocks, gpu_locks
from .executor import (
    DATASETS_DIR,
    DEFAULT_CONTAINER_PYTHON,
    DEFAULT_RESOURCES_MOUNT,
    MAX_JOB_TIMEOUT_S,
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
    parse_cuda_version,
    resolve_exec_command,
    resolve_working_dir,
)
from .local import QUERY_TIMEOUT_S, Lease, LocalGpuExecutor, device_ids, device_uuids

_MAX_ATTEMPTS = 3


def _cdi_names(gpus: Sequence[str], info: dict) -> list[str]:
    """The cards' CDI names, as the daemon lists them: by UUID, else as ``device_ids`` names
    them, by index only where this process numbers the cards as the host does (not in a Slurm
    job or a container). A daemon too old to list its devices gets the latter, which a
    default nvidia-ctk spec has."""
    by_id = [f"nvidia.com/gpu={card}" for card in device_ids(gpus)]
    listed = {device.get("ID") for device in info.get("DiscoveredDevices") or []}
    if not listed:
        return by_id
    for names in ([f"nvidia.com/gpu={uuid}" for uuid in device_uuids(gpus)], by_id):
        if listed.issuperset(names):
            return names
    raise ExecutorConfigError(
        f"the Docker daemon's CDI devices name none of the leased cards {by_id}"
    )


def _dataset_volumes(names: Sequence[str]) -> dict[str, dict[str, str]]:
    """The named host datasets, read-only at their canonical host paths for workspace
    symlinks; the rest of the host's datasets stay out."""
    root = datasets_root().resolve()
    return {
        str(root / name): {"bind": str(root / name), "mode": "ro"}
        for name in names
        if (root / name).is_dir()
    }


@dataclasses.dataclass(frozen=True)
class _Image:
    id: str
    pythonpath: str
    cuda_version: str


class DockerExecutor(LocalGpuExecutor):
    """Execute :class:`ExecRequest` workloads inside isolated GPU containers."""

    backend: BackendKind = "docker"

    def __init__(
        self,
        image: str,
        client: docker.DockerClient | None = None,
        *,
        gpus: Iterable[str] | None = None,
        gpu_indices: Iterable[int | str] | None = None,
        lock_dir: Path | None = None,
        foreign_poll_interval: float = 5.0,
        recheck_interval: float = 1.0,
    ) -> None:
        if docker is None:
            raise ExecutorConfigError(
                f"the Docker backend needs the Docker SDK: {_docker_sdk_error}"
            ) from _docker_sdk_error
        super().__init__(
            gpus=gpus,
            gpu_indices=gpu_indices,
            lock_dir=lock_dir,
            recheck_interval=recheck_interval,
        )
        self.image = image
        self._client: docker.DockerClient | None = client
        self._client_lock = threading.Lock()
        self._rootless_daemon: bool | None = None
        self._foreign_poll_interval = foreign_poll_interval
        self._nvcc_releases: dict[str, str] = {}

    def _get_client(self) -> docker.DockerClient:
        if self._client is not None:
            return self._client
        with self._client_lock:
            if self._client is None:
                docker_daemon.select()
                self._client = docker.from_env()
            return self._client

    def _rootless(self) -> bool:
        if self._rootless_daemon is None:
            options = self._get_client().info().get("SecurityOptions") or []
            self._rootless_daemon = any("name=rootless" in str(opt) for opt in options)
        return self._rootless_daemon

    def _rootless_gpus(
        self, gpus: Sequence[str], env: dict[str, str]
    ) -> dict[str, object]:
        """How a rootless daemon attaches the cards: its nvidia runtime, else CDI. Asked on
        every container, so a daemon reconfigured under a running broker is followed."""
        info = self._get_client().info()
        if "nvidia" in (info.get("Runtimes") or {}):
            return {
                "runtime": "nvidia",
                "environment": {
                    **env,
                    "NVIDIA_VISIBLE_DEVICES": ",".join(device_ids(gpus)),
                },
            }
        if not info.get("CDISpecDirs"):
            raise ExecutorConfigError(
                "the rootless Docker daemon has neither the nvidia runtime nor CDI"
            )
        return {
            # CDI attaches the cards; "void" (as nvidia-ctk's specs set it) keeps any NVIDIA
            # runtime from adding the image's NVIDIA_VISIBLE_DEVICES=all to them.
            "environment": {**env, "NVIDIA_VISIBLE_DEVICES": "void"},
            "device_requests": [
                DeviceRequest(driver="cdi", device_ids=_cdi_names(gpus, info))
            ],
        }

    async def _until_foreign(self, gpus: Iterable[str], container_id: str) -> list[int]:
        while True:
            await asyncio.sleep(self._foreign_poll_interval)
            try:
                pids: list[int] = []
                for gpu in gpus:
                    pids.extend(
                        await self._offload(gpu_locks.foreign_pids, gpu, container_id)
                    )
            except Exception:  # noqa: BLE001, S112 - transient NVML failure must not abort job
                continue
            if pids:
                return pids

    def _inspect_image(self) -> _Image:
        """The image the tag names now: it can be rebuilt while this process runs."""
        try:
            attrs = self._get_client().images.get(self.image).attrs
        except Exception as exc:
            raise ExecutorError(f"cannot inspect image {self.image}: {exc}") from exc
        image_id = str(attrs["Id"])
        env = dict(
            entry.partition("=")[::2]
            for entry in (attrs.get("Config") or {}).get("Env") or ()
        )
        release = re.match(r"\d+\.\d+", env.get("CUDA_VERSION", ""))
        return _Image(
            id=image_id,
            pythonpath=env.get("PYTHONPATH", ""),
            cuda_version=release[0] if release else self._nvcc_release(image_id),
        )

    def _runtime_digest(self) -> str | None:
        try:
            return self._inspect_image().id
        except ExecutorError:
            return None

    def _nvcc_release(self, image_id: str) -> str:
        if image_id not in self._nvcc_releases:
            command = ["docker", "run", "--rm", "--network", "none", image_id]
            try:
                out = subprocess.run(
                    [*command, "nvcc", "--version"],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=QUERY_TIMEOUT_S,
                ).stdout
            except (OSError, subprocess.SubprocessError):
                return "unknown"
            self._nvcc_releases[image_id] = parse_cuda_version(out)
        return self._nvcc_releases[image_id]

    @staticmethod
    def _safe_remove(container) -> bool:
        try:
            container.remove(force=True)
        except docker.errors.NotFound:
            pass
        except Exception:  # noqa: BLE001 - quarantine card on any unknown removal error
            return False
        return True

    def _build_container_kwargs(
        self,
        request: ExecRequest,
        argv: list[str],
        env: dict[str, str],
        gpus: Sequence[str],
    ) -> dict[str, object]:
        rootless = self._rootless()
        judge_mode = request.resources_dir is not None

        mounts = [
            Mount(
                target=m.target,
                source=str(m.source.resolve()),
                type="bind",
                read_only=m.read_only,
            )
            for m in request.mounts
        ]

        if judge_mode:
            assert request.resources_dir is not None
            working_dir = resolve_working_dir("/workspace", request.cwd)
            volumes: dict[str, dict[str, str]] = {
                str(request.work_dir.resolve()): {"bind": "/workspace", "mode": "rw"},
                str(request.resources_dir.resolve()): {
                    "bind": DEFAULT_RESOURCES_MOUNT,
                    "mode": "ro",
                },
            }
            ds_root = datasets_root().resolve()
            if request.datasets and ds_root.is_dir():
                target = f"{DEFAULT_RESOURCES_MOUNT}/{DATASETS_DIR}"
                volumes[str(ds_root)] = {"bind": target, "mode": "ro"}

            base_env = {
                "HOME": "/workspace",
                "USER": "agent",
                "PYTHONDONTWRITEBYTECODE": "1",
                **env,
            }
            if rootless:
                exec_kwargs: dict[str, object] = {
                    "command": list(argv),
                    **self._rootless_gpus(gpus, base_env),
                    "tmpfs": {"/tmp": "rw,exec,mode=1777"},
                }
            else:
                uid, gid = os.getuid(), os.getgid()
                exec_kwargs = {
                    "command": list(argv),
                    "user": f"{uid}:{gid}",
                    "environment": base_env,
                    "device_requests": [
                        DeviceRequest(
                            device_ids=device_ids(gpus), capabilities=[["gpu"]]
                        )
                    ],
                    "tmpfs": {"/tmp": f"rw,exec,uid={uid},gid={gid},mode=1777"},
                }
            kwargs: dict[str, object] = {
                "working_dir": working_dir,
                "volumes": volumes,
                "cap_drop": ["ALL"],
                "security_opt": ["no-new-privileges"],
                **exec_kwargs,
            }
            if not request.allow_network:
                kwargs["network_mode"] = "none"
        else:
            working_dir = resolve_working_dir(request.work_mount, request.cwd)
            volumes = {
                str(request.work_dir.resolve()): {
                    "bind": request.work_mount,
                    "mode": "rw",
                },
                **_dataset_volumes(
                    request.dataset_binding.names if request.dataset_binding else ()
                ),
            }
            base_env = {
                "HOME": "/workspace",
                "USER": "agent",
                # Docker makes /workspace for the mounts under it, owned by root, and a job a
                # rootful daemon runs as the agent's uid cannot write there; uv will not run
                # even `--no-sync` without a cache it can write. The agent's own still wins.
                "UV_CACHE_DIR": "/tmp/uv-cache",
                **env,
            }
            if rootless:
                exec_kwargs = {
                    "command": list(argv),
                    **self._rootless_gpus(gpus, base_env),
                }
            else:
                exec_kwargs = {
                    "command": [
                        "/usr/bin/setpriv",
                        "--reuid",
                        str(os.getuid()),
                        "--regid",
                        str(os.getgid()),
                        "--clear-groups",
                        "--inh-caps=+sys_admin",
                        "--ambient-caps=+sys_admin",
                        "--",
                        *argv,
                    ],
                    "environment": base_env,
                    "user": "0:0",
                    "device_requests": [
                        DeviceRequest(
                            device_ids=device_ids(gpus), capabilities=[["gpu"]]
                        )
                    ],
                    "cap_add": ["SYS_ADMIN"],
                }
            kwargs = {
                "working_dir": working_dir,
                "volumes": volumes,
                **exec_kwargs,
            }
            if not request.allow_network:
                kwargs["network_mode"] = "none"

        if mounts:
            kwargs["mounts"] = mounts
        if len(gpus) > 1:
            kwargs["shm_size"] = "1g"
            if not rootless:
                kwargs["ulimits"] = [
                    docker.types.Ulimit(name="memlock", soft=-1, hard=-1)
                ]
        return kwargs

    async def _pump_live(self, attach, container, hooks: ExecHooks) -> int:
        """Stream demuxed container output live to ``hooks.on_output`` and return exit status."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[Literal["out", "err"], bytes] | None] = (
            asyncio.Queue()
        )
        decoders = {
            "out": codecs.getincrementaldecoder("utf-8")("replace"),
            "err": codecs.getincrementaldecoder("utf-8")("replace"),
        }

        def _read_stream() -> None:
            try:
                for out, err in attach:
                    if out:
                        loop.call_soon_threadsafe(queue.put_nowait, ("out", out))
                    if err:
                        loop.call_soon_threadsafe(queue.put_nowait, ("err", err))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        reader_future = loop.run_in_executor(self._threads, _read_stream)
        reader_future.add_done_callback(
            lambda fut: None if fut.cancelled() else fut.exception()
        )

        while True:
            item = await queue.get()
            if item is None:
                break
            stream, chunk = item
            text = decoders[stream].decode(chunk)
            if text:
                hooks.on_output(stream, text)
        for stream_name in ("out", "err"):
            tail = decoders[stream_name].decode(b"", final=True)
            if tail:
                hooks.on_output(stream_name, tail)

        wait_future = loop.run_in_executor(self._threads, container.wait)
        wait_future.add_done_callback(
            lambda fut: None if fut.cancelled() else fut.exception()
        )
        result = await wait_future
        return int(result.get("StatusCode", 0))

    async def _run(
        self, request: ExecRequest, hooks: ExecHooks, attempts: list[LeaseAttempt]
    ) -> ExecResult:
        image = await self._offload(self._inspect_image)
        judge_mode = request.resources_dir is not None
        paths = ExecPaths(
            workspace="/workspace" if judge_mode else request.work_mount,
            resources=DEFAULT_RESOURCES_MOUNT if judge_mode else None,
            python=DEFAULT_CONTAINER_PYTHON,
        )
        argv, env, dropped = resolve_exec_command(
            request, paths, base_pythonpath=image.pythonpath
        )
        if dropped:
            hooks.on_status(
                QueueUpdate(
                    backend="docker",
                    phase="queued",
                    note=f"not passed to the job: {', '.join(dropped)}",
                )
            )
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            async with self._leased(request, hooks, attempts) as lease:
                model, driver = await self._offload(self._query_gpu_smi, lease.gpus[0])
                provenance = ExecProvenance(
                    runtime_digest=image.id,
                    gpu_model=model,
                    driver_version=driver,
                    cuda_version=image.cuda_version,
                )
                outcome, exit_code, note = await self._run_container(
                    request, hooks, lease, image.id, argv, env
                )
                result = self._finish(
                    request, lease, attempts, provenance, outcome, exit_code, note
                )
            if outcome != "foreign":
                return result
            # The spoiled container is gone: its work dir is safe to reset.
            if lease.problem is not None:
                return dataclasses.replace(
                    result, error_note=f"{note}; {lease.problem}"
                )
            if attempt < _MAX_ATTEMPTS:
                hooks.on_attempt_reset(attempt + 1, note or "", request.work_dir)

        note = (
            f"giving up after {_MAX_ATTEMPTS} attempts aborted by foreign GPU activity"
        )
        hooks.on_status(QueueUpdate(backend="docker", phase="queued", note=note))
        return dataclasses.replace(result, error_note=note)

    async def _run_container(
        self,
        request: ExecRequest,
        hooks: ExecHooks,
        lease: Lease,
        image_id: str,
        argv: list[str],
        env: dict[str, str],
    ) -> tuple[AttemptOutcome, int, str | None]:
        refusal, mhz = await self._lock_clocks(lease, request.lock_clock_mhz, hooks)
        if refusal:
            return "error", *refusal
        if mhz is not None:
            env = {**env, gpu_clocks.ENV: str(mhz)}

        timeout_s = min(float(request.timeout_s), MAX_JOB_TIMEOUT_S)
        cards = ",".join(lease.gpus)

        def status(note: str) -> None:
            hooks.on_status(
                QueueUpdate(
                    backend="docker",
                    phase="running",
                    gpus=lease.gpus,
                    locked_clock_mhz=mhz,
                    note=note,
                )
            )

        status(f"running on GPU {cards} (time limit {int(timeout_s)}s)")
        # A list: a container created while the caller is cancelled is still removed.
        created: list = []
        lease.end_job = lambda: all(map(self._safe_remove, created))

        def create() -> None:
            kwargs = self._build_container_kwargs(request, argv, env, lease.gpus)
            created.append(self._get_client().containers.create(image_id, **kwargs))

        await self._offload(create)
        container = created[0]
        attach = await self._offload(
            functools.partial(
                container.attach,
                stdout=True,
                stderr=True,
                stream=True,
                demux=True,
                logs=True,
            )
        )
        await self._offload(container.start)
        lease.started_at = time.time()

        stream = asyncio.ensure_future(self._pump_live(attach, container, hooks))
        guard = asyncio.ensure_future(self._until_foreign(lease.gpus, container.id))
        try:
            done, _ = await asyncio.wait(
                {stream, guard},
                timeout=timeout_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            stream.cancel()
            guard.cancel()
            await asyncio.gather(stream, guard, return_exceptions=True)
        lease.ended_at = time.time()

        if guard in done:
            note = (
                f"foreign process appeared on GPU {cards}; "
                "discarding this run and retrying on a clean GPU group"
            )
            hooks.on_status(QueueUpdate(backend="docker", phase="queued", note=note))
            return "foreign", 1, note
        if not done:
            note = f"job exceeded {int(timeout_s)}s time limit; terminating"
            status(note)
            return "timeout", 124, note
        if error := stream.exception():
            return "error", 1, f"docker executor error: {error}"
        return "exit", stream.result(), None
