# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`kda.backends.slurm` and :mod:`kda.backends.slurm_worker`.

``_Cluster`` runs the real executor, the real worker and the real ``rsync`` against a
local directory. It stands in for ssh, salloc, squeue, scontrol, sacct, scancel and for
srun + Pyxis, whose containers are emulated by rewriting mount targets to their sources:
what a container can see is therefore asserted on the mounts it is given. The worker
always gets a /dev/shm of the test's own: it would empty, or mount over, the real one.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import io
import json
import logging
import os
import re
import shlex
import shutil
import signal
import stat
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from kda.backends import slurm, slurm_worker
from kda.backends.executor import (
    DatasetBinding,
    ExecHooks,
    ExecPaths,
    ExecRequest,
    ExecResult,
    ExecutorConfigError,
    ExecutorError,
    GpuExecutor,
    LeaseAttempt,
    MountSpec,
    QueueUpdate,
)
from kda.backends.jobs import JobManager
from kda.backends.slurm import (
    PoolConfig,
    SlurmConfig,
    SlurmExecutor,
    _format_slurm_time,
    _parse_pool,
)
from kda.judge.evaluator import SubmissionSpec
from kda.judge.runner import EvaluationError, JudgeRunner
from kda.tasks.loader import load_task_toml

WORKER = Path(slurm_worker.__file__)
WORK = "/workspace/repo"
_DEFAULT_RUNTIME = slurm._RUNTIME_DIR
_SHM_LINE = '_SHM_DIR = "/dev/shm"\n'
_ISOLATE_LINE = '        isolate(not job["network"])\n'

pytestmark = pytest.mark.skipif(
    shutil.which("rsync") is None, reason="needs the rsync client"
)

# The container: rewrite mount targets in the request, then become the worker.
_CONTAINER = """
import json, os, sys
mounts, worker = json.loads(sys.argv[1]), sys.argv[2:]
# A mount inside another one: its empty mountpoint becomes a link to its source.
for target, source in mounts:
    outer = [m for m in mounts if target.startswith(m[0] + "/")]
    if outer:
        above, base = max(outer, key=lambda m: len(m[0]))
        point = base + target[len(above):]
        if os.path.isdir(source):
            assert os.path.lexists(point), "no mountpoint " + point
        if os.path.islink(point):
            os.unlink(point)
        elif os.path.isdir(point) and not os.listdir(point):
            os.rmdir(point)
        else:
            continue
        os.symlink(source, point)
line = sys.stdin.readline()
for target, source in sorted(mounts, key=lambda m: -len(m[0])):
    line = line.replace(target, source)
read_end, write_end = os.pipe()
os.write(write_end, line.encode())
os.close(write_end)
os.dup2(read_end, 0)
os.execv(worker[0], worker)
"""


def _sandboxed(worker: str, shm: Path) -> str:
    """The worker's source, with ``shm`` in place of this host's /dev/shm."""
    assert _SHM_LINE in worker
    return worker.replace(_SHM_LINE, f"_SHM_DIR = {str(shm)!r}\n")


class _Client:
    """The ssh client of a step: killed, or its connection lost, it leaves the step
    running. srun exits with its step's status, a signal's as 128 + its number."""

    def __init__(self, step: Any) -> None:
        self.step = step
        self.stdin = step.stdin
        self.stdout, self.stderr = asyncio.StreamReader(), asyncio.StreamReader()
        self.returncode: int | None = None
        self._ended = asyncio.Event()
        relays = (
            self._relay(step.stdout, self.stdout),
            self._relay(step.stderr, self.stderr),
        )
        self._follow = asyncio.ensure_future(self._end_with_step(*relays))

    async def _relay(self, source: Any, sink: asyncio.StreamReader) -> None:
        while chunk := await source.read(65536):
            if self.returncode is None:
                sink.feed_data(chunk)

    async def _end_with_step(self, *relays: Any) -> None:
        await asyncio.gather(*relays)
        rc = await self.step.wait()
        self._end(rc if rc >= 0 else 128 - rc)

    def _end(self, rc: int) -> None:
        if self.returncode is None:
            self.returncode = rc
            self.stdout.feed_eof()
            self.stderr.feed_eof()
            self._ended.set()

    def lose(self) -> None:
        self._end(255)

    def kill(self) -> None:
        self._end(-signal.SIGKILL)

    async def wait(self) -> int:
        await self._ended.wait()
        assert self.returncode is not None
        return self.returncode


def _kill(proc: Any) -> None:
    if proc.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()


def _decode_ssh(argv: tuple[str, ...]) -> list[str]:
    bash, flag, inner, name, *words = shlex.split(argv[-1])
    assert (bash, flag, name) == ("bash", "-c", "kda"), f"unrecognized ssh: {argv!r}"
    assert inner == 'exec bash -c "$(printf %s "$@" | base64 --decode)"'
    decoded = base64.b64decode("".join(words)).decode()
    assert decoded.startswith("exec ")
    return shlex.split(decoded[len("exec ") :])


class _Cluster:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.remote = root / "remote"
        self.remote.mkdir(parents=True)
        self.commands: list[list[str]] = []
        self.ssh: list[tuple[str, ...]] = []
        self.ssh_words: list[str] = []
        self.sruns: list[list[str]] = []
        self.pyxis_scope = "job"
        self.sallocs: list[list[str]] = []
        # Step name -> its process and its ssh client; "<allocation>.<step>" -> (name,
        # process).
        self.jobs: dict[str, Any] = {}
        self.clients: dict[str, _Client] = {}
        self.steps: dict[str, tuple[str, Any]] = {}
        # Allocation id -> name, state, start, end, reason, steps.
        self.nodes: dict[str, dict[str, Any]] = {}
        self.next_node = 482910
        # salloc is granted at once, or left PENDING (Priority) until start() or scancel.
        self.grant = True
        # What Slurm grants, else --time-min if given (it may), else --time.
        self.node_time_s: float | None = None
        self.salloc_error: str | None = None
        self.salloc_hangs = False  # no answer from Slurm yet
        self.salloc_procs: list[Any] = []
        self.not_ready = 0  # steps refused on a node that has just started
        self.cancelled: list[str] = []
        self.kill_wait_s = 30.0  # scancel: SIGTERM, then SIGKILL after KillWait
        self.shm = root / "shm"
        self.shm.mkdir()
        self.sacct_refs: list[str] = []
        self.env: dict[str, str] = {}
        self.login_env: dict[str, str] = {}
        self.stub_isolate_network = True
        # The emulated container sees the host, remote_root included; one test checks it.
        self.stub_remote_root_check = True
        # What sacct answers, one line per call; the last stays.
        self.sacct: list[str] = ["COMPLETED|0:0"]
        self.before_srun: Callable[[list[str]], None] = lambda _argv: None
        self.srun_override: list[str] | None = None
        self.ssh_down = False
        self.scancel_fail = False
        self.squeue_fail = False
        self.visible_gpus = "3"
        bin_dir = root / "bin"
        bin_dir.mkdir()
        for name, text in (
            ("nvidia-smi", "NVIDIA B300 SXM6 AC, 580.95.05"),
            ("nvcc", "Cuda compilation tools, release 13.2, V13.2.20"),
        ):
            tool = bin_dir / name
            tool.write_text(f"#!/bin/sh\necho '{text}'\n")
            tool.chmod(0o755)

    def config(self, **overrides: Any) -> SlurmConfig:
        params: dict[str, Any] = {
            "host": "host",
            "remote_root": str(self.remote),
            "image": "kda.sqsh",
            "account": "acct",
            "python": sys.executable,
            "squeue_poll_interval_s": 0.02,
        }
        return SlurmConfig(**{**params, **overrides})

    def executor(self, **overrides: Any) -> SlurmExecutor:
        return SlurmExecutor(self.config(**overrides), subprocess_exec=self.spawn)

    async def spawn(self, *argv: str, **kwargs: Any) -> Any:
        spawn = asyncio.create_subprocess_exec
        if argv[0] == "rsync":
            local = [arg.removeprefix("host:") for arg in argv]
            at = local.index("-e")
            self.commands.append(list(argv))
            return await spawn(*local[:at], *local[at + 2 :], **kwargs)
        self.ssh.append(argv)
        self.ssh_words += shlex.split(argv[-1])
        command = _decode_ssh(argv)
        self.commands.append(command)
        if command[0] == "srun":
            return await self._srun(command, **kwargs)
        if self.ssh_down:
            return await spawn("sh", "-c", "echo no route >&2; exit 255", **kwargs)
        if command[0] == "salloc":
            return await self._salloc(command, **kwargs)
        if command[:3] == ["env", "SLURM_TIME_FORMAT=%s", "squeue"]:
            if self.squeue_fail:
                script = "echo 'slurm_load_jobs error: Socket timed out' >&2; exit 1"
                return await spawn("sh", "-c", script, **kwargs)
            return await spawn("printf", "%s", self._squeue(command), **kwargs)
        if command[:4] == ["scontrol", "-o", "show", "step"]:
            if command[4] not in self.nodes:
                script = "echo 'scontrol: error: Invalid job id specified' >&2; exit 1"
                return await spawn("sh", "-c", script, **kwargs)
            return await spawn("printf", "%s", self._show_steps(command[4]), **kwargs)
        if command[0] == "sacct":
            self.sacct_refs.append(command[2])
            line = self.sacct.pop(0) if len(self.sacct) > 1 else self.sacct[0]
            return await spawn("echo", line, **kwargs)
        if command[0] == "scancel":
            if self.scancel_fail:
                return await spawn(
                    "sh",
                    "-c",
                    "echo 'scancel: error: slurmctld down' >&2; exit 1",
                    **kwargs,
                )
            for ref in command[1:]:
                self._scancel(ref)
            return await spawn("true", **kwargs)
        return await spawn(*command, **kwargs)

    async def _salloc(self, command: list[str], **kwargs: Any) -> Any:
        self.sallocs.append(command)
        if self.salloc_error is not None:
            script = f"echo 'salloc: error: {self.salloc_error}' >&2; exit 1"
            return await asyncio.create_subprocess_exec("sh", "-c", script, **kwargs)
        if self.salloc_hangs:
            proc = await asyncio.create_subprocess_exec("sleep", "60", **kwargs)
            self.salloc_procs.append(proc)
            return proc
        options = dict(
            arg.split("=", 1) for arg in command if arg.startswith("--") and "=" in arg
        )
        limit = options.get("--time-min", options["--time"])
        hours, minutes, seconds = (int(part) for part in limit.split(":"))
        job_id = str(self.next_node)
        self.next_node += 1
        now = time.time()
        limit_s = self.node_time_s or hours * 3600 + minutes * 60 + seconds
        self.nodes[job_id] = {
            "name": options["--job-name"],
            "state": "RUNNING" if self.grant else "PENDING",
            "start": now,
            "end": now + limit_s,
            "limit": limit_s,
            "reason": None if self.grant else "Priority",
            "steps": 0,
        }
        if self.grant:
            script = f"echo 'salloc: Granted job allocation {job_id}' >&2"
        else:
            # salloc --no-shell waits until Slurm grants the node or gives up on it.
            flag = self.root / f"salloc-{job_id}"
            script = (
                f"echo 'salloc: Pending job allocation {job_id}' >&2; "
                f"while [ ! -s {flag} ]; do sleep 0.02; done; "
                f'if [ "$(cat {flag})" = granted ]; then '
                f"echo 'salloc: Granted job allocation {job_id}' >&2; else "
                f"echo 'salloc: Job allocation {job_id} has been revoked.' >&2; exit 1; fi"
            )
        return await asyncio.create_subprocess_exec("sh", "-c", script, **kwargs)

    def start(self, job_id: str) -> None:
        """Slurm grants a pending node."""
        node, now = self.nodes[job_id], time.time()
        node.update(state="RUNNING", reason=None, start=now, end=now + node["limit"])
        (self.root / f"salloc-{job_id}").write_text("granted")

    def _squeue(self, command: list[str]) -> str:
        (name,) = [arg.split("=", 1)[1] for arg in command if arg.startswith("--name=")]
        return "".join(
            f"{job_id}|{node['state']}|{int(node['start'])}|{int(node['end'])}|"
            f"({node['reason'] or 'None'})\n"
            for job_id, node in self.nodes.items()
            if node["name"] == name
        )

    def _show_steps(self, job_id: str) -> str:
        # A step outlives its ssh client: only scancel or its own exit end it.
        return "".join(
            f"StepId={ref} UserId=1 State=RUNNING Partition=batch Name={name} Network=(null)\n"
            for ref, (name, proc) in self.steps.items()
            if ref.startswith(f"{job_id}.") and proc.returncode is None
        )

    def _scancel(self, ref: str) -> None:
        self.cancelled.append(ref)
        if "." in ref:
            proc = self.steps[ref][1] if ref in self.steps else None
            if proc is not None and proc.returncode is None:
                proc.terminate()
                asyncio.get_running_loop().call_later(self.kill_wait_s, _kill, proc)
            return
        node = self.nodes.pop(ref, None)
        if node is not None and node["state"] == "PENDING":
            (self.root / f"salloc-{ref}").write_text("revoked")
        for r, (_name, proc) in self.steps.items():
            if r.startswith(f"{ref}."):
                _kill(proc)

    async def _srun(self, command: list[str], **kwargs: Any) -> Any:
        self.sruns.append(command)
        self.before_srun(command)
        options = dict(
            arg.split("=", 1) for arg in command if arg.startswith("--") and "=" in arg
        )
        job_id = options["--jobid"]
        node = self.nodes.get(job_id)
        if node is None or node["state"] != "RUNNING" or self.not_ready:
            self.not_ready = max(0, self.not_ready - 1)
            script = (
                f"echo 'srun: error: Unable to create step for job {job_id}: "
                "Invalid job id specified' >&2; exit 1"
            )
            return await asyncio.create_subprocess_exec("sh", "-c", script, **kwargs)
        step = node["steps"]
        node["steps"] += 1
        if options.get("--container-name", "").endswith(":create"):
            return await asyncio.create_subprocess_exec("sleep", "0.05", **kwargs)
        if "--container-image" not in options:
            assert "--export=HOME,TMPDIR=/tmp" in command
            assert command[-5] == "/bin/bash"  # srun --export does not pass PATH
            assert "enroot list" in command[-3]
            return await asyncio.create_subprocess_exec(
                "true" if self.pyxis_scope == "job" else "false", **kwargs
            )
        worker = command[command.index(sys.executable) :]
        if "--container-readonly" in command:
            # This emulator's / is the test host's, even for read-only roots.
            worker[-1] = worker[-1].replace('os.statvfs("/").f_flag', "os.ST_RDONLY")
        if self.stub_isolate_network:
            # Nested user namespaces are not available everywhere; isolation has its own test.
            assert _ISOLATE_LINE in worker[-1]
            worker = [part.replace(_ISOLATE_LINE, "        pass\n") for part in worker]
        if self.stub_remote_root_check:
            worker = [
                part.replace(
                    '    if os.path.exists(job["remote_root"]):\n', "    if False:\n"
                )
                for part in worker
            ]
        worker = [*worker[:-1], _sandboxed(worker[-1], self.shm)]
        mounts = [
            m.split(":")[1::-1] for m in self.mounts(command) if m != "tmpfs:/tmp"
        ]
        export = options.get("--export", "ALL")
        container_env: dict[str, str] = {
            "PATH": f"{self.root / 'bin'}:{os.environ['PATH']}",
            **self.env,
        }
        if export == "ALL":
            container_env.update(self.login_env)
        elif export != "NONE":
            for key, value in self.login_env.items():
                if key.startswith(("SLURM_", "SPANK_")):
                    container_env[key] = value
            for entry in export.split(","):
                if "=" in entry:
                    key, value = entry.split("=", 1)
                    container_env[key] = value
                elif entry == "ALL":
                    container_env.update(self.login_env)
                elif entry in self.login_env:
                    container_env[entry] = self.login_env[entry]
        container_env.update(
            {
                "SLURM_JOB_ID": job_id,
                "SLURM_STEP_ID": str(step),
                "CUDA_VISIBLE_DEVICES": self.visible_gpus,
            }
        )
        job = await asyncio.create_subprocess_exec(
            *(
                self.srun_override
                or [sys.executable, "-c", _CONTAINER, json.dumps(mounts), *worker]
            ),
            env=container_env,
            **kwargs,
        )
        self.jobs[options["--job-name"]] = job
        self.steps[f"{job_id}.{step}"] = (options["--job-name"], job)
        client = self.clients[options["--job-name"]] = _Client(job)
        return client

    @staticmethod
    def mounts(command: list[str]) -> list[str]:
        (flag,) = [arg for arg in command if arg.startswith("--container-mounts=")]
        return flag.split("=", 1)[1].split(",")

    def leftovers(self) -> list[str]:
        exec_root = self.remote / "exec"
        return sorted(os.listdir(exec_root)) if exec_root.is_dir() else []

    def running_nodes(self) -> list[str]:
        return [
            job_id for job_id, node in self.nodes.items() if node["state"] == "RUNNING"
        ]


@pytest.fixture(autouse=True)
def _host_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pool locks and SSH master sockets of this host, kept per test."""
    monkeypatch.setattr(slurm, "_RUNTIME_DIR", tmp_path / "run")


@pytest.fixture
def cluster(tmp_path: Path) -> _Cluster:
    return _Cluster(tmp_path / "cluster")


@pytest.fixture
def work(tmp_path: Path) -> Path:
    path = tmp_path / "work"
    path.mkdir()
    return path


def _run(
    executor: SlurmExecutor, request: ExecRequest
) -> tuple[ExecResult, dict[str, str], list[QueueUpdate]]:
    output = {"out": "", "err": ""}
    statuses: list[QueueUpdate] = []

    def on_output(stream: str, text: str) -> None:
        output[stream] += text

    hooks = ExecHooks(on_status=statuses.append, on_output=on_output)
    return asyncio.run(executor.execute(request, hooks)), output, statuses


def _job(work: Path, script: str, **fields: Any) -> ExecRequest:
    fields.setdefault("exec_id", "j-1")
    return ExecRequest(work_dir=work, argv=("bash", "-c", script), **fields)


# ---------------------------------------------------------------- Configuration


def test_slurm_config_json_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "slurm.json"
    path.write_text(
        json.dumps(
            {
                "host": " test-login ",
                "remote_root": "/scratch/user/kda/",
                "image": "/sqsh/kda.sqsh",
                "account": "test-account",
                "partition": "test_gpu",
                "qos": "high",
                "remote_datasets_root": "/shared/datasets/",
                "ssh_options": ["-p", "2222"],
                "pool": {
                    "max_nodes": 4,
                    "min_nodes": 2,
                    "time_s": 14400,
                    "time_min_s": 3600,
                    "idle_release_s": 300,
                    "extra_args": ["--reservation=kda"],
                },
            }
        )
    )
    cfg = SlurmConfig.from_json(path)
    assert cfg.pool == PoolConfig(
        max_nodes=4,
        min_nodes=2,
        time_s=14400,
        time_min_s=3600,
        idle_release_s=300,
        extra_args=("--reservation=kda",),
    )
    assert cfg.host == "test-login"
    assert cfg.remote_root == "/scratch/user/kda"
    assert cfg.account == "test-account"
    assert cfg.partition == "test_gpu"
    assert cfg.qos == "high"
    assert cfg.isolate_network is True
    assert cfg.remote_datasets_root == "/shared/datasets"
    assert cfg.ssh_options == ("-p", "2222")
    executor = SlurmExecutor(cfg)
    assert isinstance(executor, GpuExecutor)
    assert executor.backend == "slurm"
    assert executor.capacity is None

    minimal = SlurmConfig.from_dict(
        {"host": "test-login", "remote_root": "/scratch/user/kda", "image": "kda.sqsh"}
    )
    assert (minimal.account, minimal.partition, minimal.qos) == (None, None, None)
    assert minimal.isolate_network is True
    assert (minimal.min_gpus, minimal.pool) == (1, PoolConfig())
    assert (minimal.pool.min_nodes, minimal.pool.idle_release_s) == (0, 1800.0)
    explicit_none = SlurmConfig.from_dict(
        {
            "host": "test-login",
            "remote_root": "/scratch/user/kda",
            "image": "kda.sqsh",
            "account": None,
            "partition": None,
            "qos": None,
            "isolate_network": False,
        }
    )
    assert (explicit_none.account, explicit_none.partition, explicit_none.qos) == (
        None,
        None,
        None,
    )
    assert explicit_none.isolate_network is False


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"mode": "persistent"}, "unknown"),
        ({"reuse_container": "true"}, "reuse_container"),
        ({"reuse_cuda_cache": 1}, "reuse_cuda_cache"),
        ({"reuse_submit_check": 1}, "reuse_submit_check"),
        ({"prewarm_on_idle": 1}, "prewarm_on_idle"),
        ({"remote_root": "relative/path"}, "absolute path"),
        ({"remote_root": "/"}, "absolute path"),
        ({"remote_root": "/scratch/a,b:/etc"}, "plain"),
        ({"remote_datasets_root": "relative/ds"}, "absolute path"),
        ({"account": " "}, "non-empty"),
        ({"account": ""}, "non-empty"),
        ({"account": 123}, "non-empty"),
        ({"partition": " "}, "non-empty"),
        ({"partition": 123}, "non-empty"),
        ({"qos": ""}, "non-empty"),
        ({"qos": False}, "non-empty"),
        ({"isolate_network": "false"}, "boolean"),
        ({"isolate_network": 0}, "boolean"),
        ({"isolate_network": 1}, "boolean"),
        ({"isolate_network": None}, "boolean"),
        ({"cpus_per_task": True}, "positive integer"),
        ({"squeue_poll_interval_s": 0}, "positive"),
        ({"ssh_options": "-p 22"}, "ssh_options"),
        ({"gpus_per_node": 2}, "unknown"),
        ({"min_gpus": 0}, "positive integer"),
        ({"min_gpus": None}, "positive integer"),
        ({"min_gpus": True}, "positive integer"),
        ({"max_jobs": 4}, "unknown"),
        ({"pool": []}, "pool must be an object"),
        ({"pool": {"nodes": 2}}, "unknown SlurmConfig.pool keys"),
        ({"pool": {"max_nodes": 0}}, "positive integer"),
        ({"pool": {"max_nodes": True}}, "positive integer"),
        ({"pool": {"time_s": 0}}, "positive number"),
        ({"pool": {"time_s": "4h"}}, "positive number"),
        ({"pool": {"time_min_s": 0}}, "positive number"),
        ({"pool": {"time_s": 600, "time_min_s": 900}}, "must not exceed"),
        ({"pool": {"idle_release_s": -1}}, "non-negative number"),
        ({"pool": {"min_nodes": -1}}, "non-negative integer"),
        ({"pool": {"min_nodes": True}}, "non-negative integer"),
        ({"pool": {"min_nodes": 1.0}}, "non-negative integer"),
        ({"pool": {"max_nodes": 2, "min_nodes": 3}}, "must not exceed"),
        ({"pool": {"time_s": float("nan")}}, "positive number"),
        ({"pool": {"time_min_s": float("inf")}}, "positive number"),
        ({"pool": {"idle_release_s": float("inf")}}, "non-negative number"),
        ({"pool": {"extra_args": "--qos=x"}}, "strings"),
    ],
)
def test_slurm_config_fails_closed(overrides: dict[str, Any], message: str) -> None:
    base = {"host": "h", "remote_root": "/r", "image": "i"}
    with pytest.raises(ExecutorConfigError, match=message):
        SlurmConfig.from_dict({**base, **overrides})


def test_slurm_config_file_errors(tmp_path: Path) -> None:
    with pytest.raises(ExecutorConfigError, match="not found"):
        SlurmConfig.from_json(tmp_path / "missing.json")
    (tmp_path / "bad.json").write_text("{broken")
    with pytest.raises(ExecutorConfigError, match="invalid JSON"):
        SlurmConfig.from_json(tmp_path / "bad.json")
    with pytest.raises(ExecutorConfigError, match="missing required"):
        SlurmConfig.from_dict({"host": "h"})


def test_time_and_pool_helpers() -> None:
    assert _format_slurm_time(61.0) == "00:02:00"
    assert _format_slurm_time(3600.0) == "01:00:00"
    assert _format_slurm_time(25 * 3600.0) == "1-01:00:00"

    pending, running = _parse_pool(
        "77|PENDING|N/A|N/A|(Priority)\nslurm_load_jobs error\n\n"
        "78|RUNNING|1000|4600|(None)\n"
    )
    assert (pending.job_id, pending.state, pending.reason) == (
        "77",
        "PENDING",
        "Priority",
    )
    assert (pending.start, pending.end) == (None, None)
    assert (running.start, running.end, running.reason) == (1000.0, 4600.0, None)
    assert _parse_pool("") == []


# ---------------------------------------------------------------- Agent jobs


def test_agent_job_runs_in_its_own_directory_only(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    (work / "solution").mkdir()
    (work / "solution/run.sh").write_text("cat input.txt; echo made > made.txt\n")
    (work / "solution/input.txt").write_text("hello\n")
    (work / ".env").write_text("SECRET=1\n")
    (work / ".git").mkdir()
    (work / ".git/HEAD").write_text("ref\n")
    skill = tmp_path / "skills/sm100-hardware"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("# Hardware\n")
    cluster.env = {"HF_TOKEN": "image-secret", "IMAGE_VAR": "image", "HOME": "/root"}
    cluster.login_env = {
        "VIRTUAL_ENV": "/login/venv",
        "LD_LIBRARY_PATH": "/login/lib",
        "PYTHONPATH": "/login/site-packages",
        "LOGIN_SECRET": "login-secret",
        "LOGIN_VAR": "from-login",
    }

    request = ExecRequest(
        exec_id="j-agent",
        work_dir=work,
        cwd="solution",
        argv=(
            "bash",
            "-c",
            f"bash run.sh; ls -a ..; cat {WORK}/.claude/skills/sm100-hardware/SKILL.md; "
            + "env; cat; ln -s /etc/passwd link; mkfifo fifo; echo oops >&2; exit 7",
        ),
        env={"ANTHROPIC_API_KEY": "agent-secret", "KEEP_ME": "yes"},
        mounts=(
            MountSpec(source=skill, target=f"{WORK}/.claude/skills/sm100-hardware"),
        ),
        gpus=2,
        timeout_s=60.0,
    )
    result, output, statuses = _run(cluster.executor(min_gpus=2), request)

    assert result.exit_code == 7
    assert not result.timed_out
    assert "hello\n" in output["out"]
    assert "oops" in output["err"]
    assert "# Hardware" in output["out"]  # request.mounts reach the job
    assert ".git" not in output["out"]
    assert "KEEP_ME=yes" in output["out"]
    assert "IMAGE_VAR=image" in output["out"]
    assert "TMPDIR=/tmp" in output["out"]
    assert "VIRTUAL_ENV" not in output["out"]
    assert "LD_LIBRARY_PATH" not in output["out"]
    assert "/login/site-packages" not in output["out"]
    assert "LOGIN_VAR" not in output["out"]
    assert "secret" not in output["out"]
    assert (work / "solution/made.txt").read_text() == "made\n"
    assert not (work / "solution/link").is_symlink()
    assert not (work / "solution/fifo").exists()

    # The container sees this run's directory, the stored skill and nothing else of
    # remote_root.
    (srun,) = cluster.sruns
    run = Path(cluster.mounts(srun)[0].split(":")[0]).parent.name
    (skill_store,) = (cluster.remote / "ro").iterdir()
    assert f"HOME={cluster.remote}/exec/{run}/home\n" in output["out"]
    assert "USER=agent\n" in output["out"]
    assert cluster.mounts(srun) == [
        f"{cluster.remote}/exec/{run}/work:{WORK}",
        f"{cluster.remote}/exec/{run}/home:/kda-home",
        f"{skill_store}:{WORK}/.claude/skills/sm100-hardware:ro",
    ]
    assert skill_store.name.startswith("m-")
    assert srun[0] == "srun"
    assert "--jobid=482910" in srun
    assert "--export=TMPDIR=/tmp" in srun
    assert "--export=ALL" not in srun
    assert "--no-container-mount-home" in srun
    # The pool node is a whole node with all its memory; a step takes the GPUs it asks
    # for, and only the CPUs and memory it asks for, so that several fit on a node.
    (salloc,) = cluster.sallocs
    assert salloc[:2] == ["salloc", "--no-shell"]
    assert "--exclusive" in salloc and "--exclusive" not in srun
    assert {"--gpus-per-node=2", "--cpus-per-task=8", "--mem=0"} <= set(salloc)
    assert {"--exact", "--gpus=2", "--cpus-per-task=8", "--mem=32G"} <= set(srun)
    assert not any(arg.startswith(("--gpus-per-node", "--gpu-bind")) for arg in srun)
    assert "--time=00:16:00" in srun
    # No file on the cluster is executed as the worker.
    assert srun[srun.index(sys.executable) + 1 :] == [
        "-I",
        "-u",
        "-c",
        WORKER.read_text(),
    ]
    assert cluster.leftovers() == []

    running = statuses[-1]
    assert (running.phase, running.slurm_job_id) == ("running", 482910)
    assert result.attempts[0].gpus == ("3",)
    assert result.provenance is not None
    assert result.provenance.gpu_model == "NVIDIA B300 SXM6 AC"
    assert result.provenance.driver_version == "580.95.05"
    assert result.provenance.cuda_version == "13.2"
    assert result.provenance.runtime_digest == "slurm:unverified-image:kda.sqsh"


def test_job_cannot_forge_the_result_protocol(cluster: _Cluster, work: Path) -> None:
    """Keep the worker's protocol pipe out of the job."""
    forged = json.dumps(
        {
            "ready": "j-1",
            "id": "j-1",
            "exit": 0,
            "gpus": ["9"],
            "gpu_model": "FORGED",
            "provenance": {"gpu_model": "FORGED"},
        }
    )
    script = (
        f"echo '{forged}'; echo '{forged}' > /proc/$PPID/fd/1; "
        "echo not-json; echo 'srun: job 1 queued and waiting for resources' >&2; exit 7"
    )
    executor = cluster.executor()
    result, output, statuses = _run(executor, _job(work, script))
    assert result.exit_code == 7
    assert result.provenance is not None
    assert result.provenance.gpu_model == "NVIDIA B300 SXM6 AC"
    assert "FORGED" in output["out"]  # plain output, nothing more
    assert {u.slurm_job_id for u in statuses} <= {None, 482910}
    # Nothing it printed disturbs the next job.
    result, output, _ = _run(executor, _job(work, "echo ok"))
    assert (result.exit_code, output["out"]) == (0, "ok\n")


_FAKE_START = r"""
echo "Welcome to the cluster"; echo '{"ready": "noise"}'; sleep 0.3
read -r line
run=$(echo "$line" | sed 's/.*"run": "\([^"]*\)".*/\1/')
echo '{"ready": "'$run'", "job_id": "5", "gpus": [], "gpu_model": "m",' \
     '"driver_version": "d", "cuda_version": "c"}'
echo body
"""


def test_a_request_waits_for_a_pending_pool_node(cluster: _Cluster, work: Path) -> None:
    cluster.grant = False
    cluster.srun_override = ["bash", "-c", _FAKE_START]
    output = {"out": "", "err": ""}
    statuses: list[QueueUpdate] = []

    def on_output(stream: str, text: str) -> None:
        output[stream] += text

    async def scenario() -> ExecResult:
        hooks = ExecHooks(on_status=statuses.append, on_output=on_output)
        task = asyncio.create_task(
            cluster.executor().execute(_job(work, "true"), hooks)
        )
        async with asyncio.timeout(10):
            while not any(u.slurm_reason == "Priority" for u in statuses):
                await asyncio.sleep(0.02)
        await asyncio.sleep(0.1)
        assert not task.done() and cluster.sruns == []
        cluster.start("482910")
        return await task

    result = asyncio.run(scenario())
    assert result.exit_code == 0
    noise = 'Welcome to the cluster\n{"ready": "noise"}\n'
    assert output == {"out": "body\n", "err": noise}
    assert [(u.phase, u.slurm_job_id, u.slurm_reason) for u in statuses] == [
        ("queued", None, None),  # sending the workspace
        ("queued", 482910, None),
        ("queued", 482910, "Priority"),
        ("configuring", 482910, None),
        ("running", 5, None),
    ]
    assert len(cluster.sallocs) == 1


def test_no_ssh_word_is_too_long_for_csh(cluster: _Cluster, work: Path) -> None:
    """csh, the login shell of some clusters, refuses words of a few KiB: the worker is longer."""
    result, _, _ = _run(cluster.executor(), _job(work, "true"))
    assert result.exit_code == 0
    assert len(WORKER.read_text()) > 2000
    assert max(len(word) for word in cluster.ssh_words) <= 1000


def test_failed_start_is_an_executor_error(cluster: _Cluster, work: Path) -> None:
    cluster.srun_override = [
        "sh",
        "-c",
        "echo 'srun: error: no such image' >&2; exit 1",
    ]
    attempts: list[LeaseAttempt] = []
    hooks = ExecHooks(on_attempt=attempts.append)
    with pytest.raises(ExecutorError, match=r"did not start \(exit 1\).*no such image"):
        asyncio.run(cluster.executor().execute(_job(work, "true"), hooks))
    assert cluster.leftovers() == []
    # The slot it was granted is on record, though its step never started.
    (attempt,) = attempts
    assert (attempt.outcome, attempt.gpus, attempt.started_at) == ("error", (), None)
    assert attempt.ended_at is not None and attempt.leased_at <= attempt.ended_at


def test_timeout_cancels_the_job_and_keeps_its_output(
    cluster: _Cluster, work: Path
) -> None:
    request = _job(
        work, "echo partial; echo x > made.txt; exec sleep 60", timeout_s=0.7
    )
    result, output, statuses = _run(cluster.executor(), request)
    assert (result.exit_code, result.timed_out) == (124, True)
    assert result.attempts[0].outcome == "timeout"
    assert output["out"] == "partial\n"
    assert "job exceeded 0s time limit; terminating" in [s.note for s in statuses]
    assert (work / "made.txt").read_text() == "x\n"
    assert ["scontrol", "-o", "show", "step", "482910"] in cluster.commands
    assert cluster.cancelled == ["482910.0"]  # the step, not the pool node
    assert cluster.leftovers() == []


def test_concurrent_jobs_are_independent_and_cancel_only_themselves(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    """Isolate job sessions so concurrent cancellations cannot stall the queue."""
    gate = tmp_path / "gate"

    async def scenario() -> None:
        executor = cluster.executor(pool={"max_nodes": 4})

        def start(exec_id: str, script: str) -> asyncio.Task[ExecResult]:
            return asyncio.create_task(
                executor.execute(_job(work, script, exec_id=exec_id))
            )

        wait = f"while [ ! -e {gate} ]; do sleep 0.02; done"
        doomed = start("j-doomed", "sleep 60")
        others = [start(f"j-{index}", wait) for index in range(3)]
        async with asyncio.timeout(10):
            while len(cluster.jobs) < 4:
                await asyncio.sleep(0.02)
        doomed.cancel()
        with pytest.raises(asyncio.CancelledError):
            await doomed
        (name,) = [name for name in cluster.jobs if "doomed" in name]
        assert cluster.jobs[name].returncode is not None
        # Killing the SSH client stops nothing on a real cluster: its step is cancelled.
        (step,) = [ref for ref, (n, _proc) in cluster.steps.items() if n == name]
        assert cluster.cancelled == [step]
        assert all(not task.done() for task in others)
        gate.touch()
        assert [r.exit_code for r in await asyncio.gather(*others)] == [0, 0, 0]
        # Closing cancels what still runs.
        last = start("j-last", "sleep 60")
        async with asyncio.timeout(10):
            while len(cluster.jobs) < 5:
                await asyncio.sleep(0.02)
        await executor.aclose()
        assert last.cancelled()
        with pytest.raises(ExecutorError, match="closed"):
            await executor.execute(_job(work, "true"))

    asyncio.run(scenario())
    assert all(job.returncode is not None for job in cluster.jobs.values())
    assert cluster.leftovers() == []
    assert len(cluster.sallocs) == 4 and cluster.nodes == {}  # closing gave them back


def test_unreachable_cluster_after_a_job_is_reported(
    cluster: _Cluster, work: Path
) -> None:
    def lose_the_network(_srun: list[str]) -> None:
        cluster.ssh_down = True

    cluster.before_srun = lose_the_network
    request = _job(work, "exit 255", collect_artifacts=False)
    statuses: list[QueueUpdate] = []
    hooks = ExecHooks(on_status=statuses.append)
    # Exit 255 is ssh's too: with Slurm unreachable, the job's status is unknown.
    with pytest.raises(ExecutorError, match="ask Slurm how the job ended"):
        asyncio.run(cluster.executor().execute(request, hooks))
    assert any("may remain" in (u.note or "") for u in statuses)


def test_a_lost_connection_is_never_taken_for_the_jobs_exit_255(
    cluster: _Cluster, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(slurm, "_SACCT_WAIT_S", 0.0)
    cluster.sacct = ["RUNNING|0:0"]
    request = _job(work, "exit 255", collect_artifacts=False)
    with pytest.raises(ExecutorError, match="lost the SSH connection.*RUNNING"):
        _run(cluster.executor(), request)
    # Accounting records the job's end a moment after it: it is asked again.
    cluster.sacct = ["", "COMPLETING|0:0", "FAILED|255:0"]
    result, _, _ = _run(cluster.executor(), request)
    assert result.exit_code == 255 and result.error_note is None
    # Accounting is asked about the step, not the pool node it ran on.
    assert set(cluster.sacct_refs) == {"482910.0", "482910.1"}


def test_a_job_leaves_nothing_too_big_to_download(
    cluster: _Cluster, work: Path
) -> None:
    _run(cluster.executor(), _job(work, "true"))
    (download,) = [
        c for c in cluster.commands if c[0] == "rsync" and c[-1].startswith(str(work))
    ]
    assert f"--max-size={slurm._ARTIFACT_MAX_SIZE}" in download


def test_a_worker_that_sees_remote_root_refuses_to_start(
    cluster: _Cluster, work: Path
) -> None:
    cluster.stub_remote_root_check = False
    with pytest.raises(ExecutorError, match="the container sees .*remote"):
        _run(cluster.executor(), _job(work, "true", collect_artifacts=False))


def test_a_step_asks_for_its_gpus_and_sees_only_them(
    cluster: _Cluster, work: Path
) -> None:
    """A QOS that grants whole nodes only (MinTRES gres/gpu=4) refuses smaller jobs: a
    pool node is a whole node, and a step asks it for its own GPUs. One that sees more
    (a cluster that does not constrain devices) gets the others hidden."""
    cluster.visible_gpus = "0,1,2,3"
    executor = cluster.executor(min_gpus=4)
    show = 'echo "cvd=$CUDA_VISIBLE_DEVICES"'
    one, output, statuses = _run(executor, _job(work, show))
    two, output2, _ = _run(executor, _job(work, show, exec_id="j-2", gpus=2))
    gpus = [[arg for arg in run if arg.startswith("--gpus")] for run in cluster.sruns]
    assert gpus == [["--gpus=1"], ["--gpus=2"]]
    assert (output["out"], output2["out"]) == ("cvd=0\n", "cvd=0,1\n")
    assert (one.attempts[0].gpus, two.attempts[0].gpus) == (("0",), ("0", "1"))
    assert statuses[-1].gpus == ("0",)
    assert len(cluster.sallocs) == 1  # both ran on the same pool node
    with pytest.raises(ExecutorError, match="3 GPUs asked for; a pool node holds 2"):
        _run(cluster.executor(min_gpus=2), _job(work, "true", exec_id="j-3", gpus=3))


def test_max_nodes_bounds_the_pool_this_host_shares(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    """Every executor of one host (brokers and judges) shares one pool per cluster."""
    gate = tmp_path / "gate"
    wait = f"while [ ! -e {gate} ]; do sleep 0.02; done"
    notes: list[str | None] = []

    async def scenario() -> None:
        # Two executors, as a broker and a judge would hold.
        executors = [cluster.executor(pool={"max_nodes": 2}) for _ in range(2)]
        hooks = ExecHooks(on_status=lambda update: notes.append(update.note))
        tasks = [
            asyncio.create_task(
                executors[index % 2].execute(
                    _job(work, wait, exec_id=f"j-{index}"), hooks
                )
            )
            for index in range(3)
        ]
        async with asyncio.timeout(10):
            while (
                len(cluster.jobs) < 2
                or "waiting for one of the 2 pool nodes" not in notes
            ):
                await asyncio.sleep(0.02)
        await asyncio.sleep(0.2)
        assert len(cluster.jobs) == 2
        gate.touch()
        assert [r.exit_code for r in await asyncio.gather(*tasks)] == [0, 0, 0]

    asyncio.run(scenario())
    assert len(cluster.jobs) == 3
    # The third request waited for a node instead of asking for another.
    assert len(cluster.sallocs) == 2
    assert {srun[1] for srun in cluster.sruns} == {"--jobid=482910", "--jobid=482911"}


def test_a_node_and_what_was_uploaded_serve_the_next_requests(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    skill = tmp_path / "skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text("# Hardware\n")
    (skill / "notes.pyc").write_text("compiled")
    (work / "a.txt").write_text("one\n")
    (work / "gone.txt").write_text("bye\n")
    mount = MountSpec(source=skill, target=f"{WORK}/skill")
    executor = cluster.executor()
    script = f"cat a.txt {WORK}/skill/SKILL.md; ls; ls {WORK}/skill"
    first, out1, _ = _run(executor, _job(work, script, mounts=(mount,)))
    (work / "a.txt").write_text("two\n")
    (work / "gone.txt").unlink()
    second, out2, _ = _run(executor, _job(work, script, exec_id="j-2", mounts=(mount,)))

    assert (first.exit_code, second.exit_code) == (0, 0)
    assert out1["out"].startswith("one\n# Hardware\n") and "gone.txt" in out1["out"]
    assert out2["out"].startswith("two\n# Hardware\n") and "gone.txt" not in out2["out"]
    assert "notes.pyc" not in out2["out"]
    # One pool node, and the skill crossed the network once.
    assert len(cluster.sallocs) == 1
    rsyncs = [c for c in cluster.commands if c[0] == "rsync"]
    assert len([c for c in rsyncs if c[-2] == f"{skill}/"]) == 1
    # The work directory goes to this executor's mirror, as a delta.
    (mirror,) = {c[-1] for c in rsyncs if c[-2] == f"{work}/"}
    assert "/mirror/" in mirror
    assert all(
        {"--checksum", "--delete", "--delete-excluded"} <= set(c)
        for c in rsyncs
        if c[-2] == f"{work}/"
    )
    assert cluster.leftovers() == []


def test_a_node_too_short_for_the_request_is_given_back(
    cluster: _Cluster, work: Path
) -> None:
    executor = cluster.executor()
    cluster.node_time_s = 400.0  # Slurm granted less than asked (--time-min)
    assert _run(executor, _job(work, "true", timeout_s=60))[0].exit_code == 0
    cluster.node_time_s = None
    request = _job(work, "true", exec_id="j-2", timeout_s=600)
    assert _run(executor, request)[0].exit_code == 0
    assert cluster.cancelled == ["482910"]
    assert [srun[1] for srun in cluster.sruns] == ["--jobid=482910", "--jobid=482911"]
    with pytest.raises(ExecutorError, match="does not fit in the pool's 3600 s nodes"):
        _run(executor, _job(work, "true", exec_id="j-3", timeout_s=3400))


def test_a_node_that_ends_before_the_step_starts_is_replaced(
    cluster: _Cluster, work: Path
) -> None:
    def end_the_first_node(_srun: list[str]) -> None:
        if len(cluster.sruns) == 1:
            cluster.nodes.pop("482910")

    cluster.before_srun = end_the_first_node
    result, output, _ = _run(cluster.executor(), _job(work, "echo ok"))
    assert (result.exit_code, output["out"]) == (0, "ok\n")
    assert [srun[1] for srun in cluster.sruns] == ["--jobid=482910", "--jobid=482911"]


def test_a_step_refused_on_a_node_not_ready_yet_is_placed_again(
    cluster: _Cluster, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster.not_ready = 2
    result, output, _ = _run(cluster.executor(), _job(work, "echo ok"))
    assert (result.exit_code, output["out"]) == (0, "ok\n")
    assert [srun[1] for srun in cluster.sruns] == ["--jobid=482910"] * 3
    assert [a.outcome for a in result.attempts] == ["error", "error", "exit"]
    # What srun said of the refused tries is not the job's output.
    assert "Invalid job id" not in output["err"]
    # Slurm keeps refusing: its own error ends the request after a few tries.
    monkeypatch.setattr(slurm, "_PLACE_TRIES", 2)
    cluster.not_ready = 5
    with pytest.raises(ExecutorError, match="did not start.*Invalid job id specified"):
        _run(cluster.executor(), _job(work, "true", exec_id="j-2"))
    assert cluster.leftovers() == []


def test_idle_nodes_are_given_back(cluster: _Cluster, work: Path) -> None:
    executor = cluster.executor(pool={"idle_release_s": 0})
    _run(executor, _job(work, "true"))
    assert cluster.cancelled == ["482910"] and cluster.nodes == {}
    asyncio.run(executor.aclose())

    async def scenario() -> None:
        executor = cluster.executor(pool={"idle_release_s": 0.1})
        await executor.execute(_job(work, "true", exec_id="j-2"))
        assert cluster.running_nodes() == ["482911"]
        async with asyncio.timeout(10):
            while cluster.running_nodes():
                await asyncio.sleep(0.02)
        await executor.aclose()

    asyncio.run(scenario())
    # Closing the pool's last executor gives back what no request uses, and its mirror.
    executor = cluster.executor()
    _run(executor, _job(work, "true", exec_id="j-3"))
    assert cluster.running_nodes() == ["482912"]
    mirror = Path(executor._mirror)
    assert mirror.is_dir()
    asyncio.run(executor.aclose())
    assert cluster.nodes == {}
    assert not mirror.exists()


def test_the_pool_keeps_min_nodes_and_asks_again_for_one_that_ended(
    cluster: _Cluster, work: Path
) -> None:
    async def scenario() -> None:
        pool = {
            "max_nodes": 3,
            "min_nodes": 2,
            "idle_release_s": 0.05,
            "time_min_s": 600,
        }
        executor = cluster.executor(pool=pool)
        await executor.execute(_job(work, "true"))
        # The floor is filled after the first request, and the idle rule keeps it.
        await _until(lambda: len(cluster.running_nodes()) == 2)
        await asyncio.sleep(0.5)
        assert sorted(cluster.running_nodes()) == ["482910", "482911"]
        assert cluster.cancelled == []
        # A node that reaches its time limit is asked for again.
        del cluster.nodes["482910"]
        await _until(lambda: "482912" in cluster.running_nodes())
        # So is one on its way out.
        cluster.nodes["482911"]["state"] = "COMPLETING"
        await _until(lambda: "482913" in cluster.running_nodes())
        del cluster.nodes["482911"]
        # A floor node may serve any request, so it is asked for its full time: only
        # a node the first request asked for (if it asked before the floor) has
        # --time-min.
        time_min = ["--time-min" in " ".join(salloc) for salloc in cluster.sallocs]
        assert len(time_min) == 4 and sum(time_min) <= 1
        assert time_min[2:] == [False, False]
        await executor.aclose()
        # The pool's last executor still gives back everything.
        assert cluster.nodes == {}

    asyncio.run(scenario())


def test_the_floor_is_the_nodes_ending_last(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    gate = tmp_path / "gate"

    async def scenario() -> None:
        pool = {"max_nodes": 2, "min_nodes": 1, "idle_release_s": 0.05}
        executor = cluster.executor(pool=pool)
        wait = f"while [ ! -e {gate} ]; do sleep 0.02; done"
        cluster.node_time_s = 3000.0
        first = asyncio.create_task(executor.execute(_job(work, wait)))
        await _until(lambda: bool(cluster.jobs))
        cluster.node_time_s = 6000.0
        second = await executor.execute(_job(work, "true", exec_id="j-2"))
        assert second.exit_code == 0
        # The node ending last stays idle while the one ending first is busy.
        await asyncio.sleep(0.5)
        assert cluster.cancelled == []
        gate.touch()
        assert (await first).exit_code == 0
        await _until(lambda: cluster.running_nodes() == ["482911"])
        assert cluster.cancelled == ["482910"]
        await executor.aclose()

    asyncio.run(scenario())


def test_a_full_pool_gives_back_a_floor_node_too_short_for_a_request(
    cluster: _Cluster, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(slurm, "_FRESH_NODE_S", 0.1)

    async def scenario() -> ExecResult:
        pool = {"max_nodes": 1, "min_nodes": 1, "idle_release_s": 0.05}
        executor = cluster.executor(pool=pool)
        cluster.node_time_s = 600.0
        await executor.execute(_job(work, "true", timeout_s=60))
        del cluster.nodes["482910"]
        await _until(lambda: "482911" in cluster.running_nodes())
        # No request used the floor node, and it is too short for this one.
        cluster.node_time_s = None
        request = _job(work, "true", exec_id="j-2", timeout_s=1000)
        async with asyncio.timeout(10):
            result = await executor.execute(request)
        await executor.aclose()
        return result

    assert asyncio.run(scenario()).exit_code == 0
    assert "482911" in cluster.cancelled
    assert [srun[1] for srun in cluster.sruns] == ["--jobid=482910", "--jobid=482912"]


def test_a_floor_slurm_refuses_is_logged_once(
    cluster: _Cluster, work: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async def scenario() -> None:
        pool = {"max_nodes": 1, "min_nodes": 1, "idle_release_s": 0.05}
        executor = cluster.executor(pool=pool)
        await executor.execute(_job(work, "true"))
        cluster.salloc_error = "QOSMaxSubmitJobPerUserLimit"
        del cluster.nodes["482910"]
        await _until(lambda: len(cluster.sallocs) >= 4)
        await executor.aclose()

    with caplog.at_level(logging.WARNING, logger=slurm.__name__):
        asyncio.run(scenario())
    floor = [r for r in caplog.records if "min_nodes" in r.getMessage()]
    assert len(floor) == 1
    assert "QOSMaxSubmitJobPerUserLimit" in floor[0].getMessage()


def test_waiting_requests_learn_their_place_in_line(
    cluster: _Cluster, work: Path
) -> None:
    cluster.grant = False
    statuses: dict[str, list[QueueUpdate]] = {"j-1": [], "j-2": []}

    async def scenario() -> list[ExecResult]:
        executor = cluster.executor(pool={"max_nodes": 1})

        def start(exec_id: str) -> asyncio.Task[ExecResult]:
            hooks = ExecHooks(on_status=statuses[exec_id].append)
            request = _job(work, "true", exec_id=exec_id)
            return asyncio.create_task(executor.execute(request, hooks))

        first = start("j-1")
        await _until(lambda: "482910" in cluster.nodes)
        cluster.nodes["482910"]["start"] = time.time() + 1500  # Slurm's estimate
        second = start("j-2")

        def places(exec_id: str) -> set[tuple[int | None, int | None]]:
            return {(u.position, u.queue_depth) for u in statuses[exec_id]}

        await _until(lambda: (1, 2) in places("j-1") and (2, 2) in places("j-2"))
        # A request whose process died leaves the line.
        line = next(slurm._RUNTIME_DIR.glob("kda-pool-*")) / "line"
        stale = line / "00000000000000000001-dead"
        stale.write_text("")
        await asyncio.sleep(0.2)
        assert not stale.exists()
        cluster.start("482910")
        results = await asyncio.gather(first, second)
        await executor.aclose()
        return results

    assert [r.exit_code for r in asyncio.run(scenario())] == [0, 0]
    # The waiting note names the node and what Slurm says of it.
    notes = [u.note for u in statuses["j-1"] if u.note]
    said = "waiting for pool node 482910 (Priority; Slurm expects it in 25 min)"
    assert said in notes


def test_the_line_only_informs(
    cluster: _Cluster, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A line that cannot be joined or left costs a request neither its run, its
    count of waiting slots nor its slots."""
    executor = cluster.executor()
    real_unlink = os.unlink

    def refuse(path, *args, **kwargs):
        if "/line/" in str(path):
            raise PermissionError(13, "Permission denied", str(path))
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(slurm.os, "unlink", refuse)
    assert _run(executor, _job(work, "true"))[0].exit_code == 0
    monkeypatch.setattr(slurm.os, "rename", refuse)
    assert _run(executor, _job(work, "true", exec_id="j-2"))[0].exit_code == 0
    assert executor._waiting == 0
    # The node's one slot came back each time: both ran on it.
    assert [srun[1] for srun in cluster.sruns] == ["--jobid=482910"] * 2


def test_a_refused_node_request_is_an_executor_error(
    cluster: _Cluster, work: Path
) -> None:
    cluster.salloc_error = "Invalid qos specification"
    with pytest.raises(
        ExecutorError, match="cannot request a Slurm pool node.*Invalid qos"
    ):
        _run(cluster.executor(), _job(work, "true"))
    assert cluster.sruns == [] and cluster.leftovers() == []


def test_short_connections_share_one_ssh_master(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    executor = cluster.executor(ssh_options=["-o", "ControlMaster=no"])
    _run(executor, _job(work, "true"))
    socket = f"ControlPath={tmp_path / 'run'}/ssh-%C"
    rsync = next(c for c in cluster.commands if c[0] == "rsync")
    rsh = rsync[rsync.index("-e") + 1]
    assert socket in rsh
    assert "ControlPersist=600" in rsh
    # ssh keeps an option's first value, so ssh_options can turn the master off.
    assert rsh.index("ControlMaster=no") < rsh.index("ControlMaster=auto")
    # salloc and srun last: each holds a connection of its own, since an sshd serves
    # only so many sessions over one.
    for argv in cluster.ssh:
        own = _decode_ssh(argv)[0] in ("salloc", "srun")
        assert ("ControlPath=none" in argv, socket in argv) == (own, not own)


def test_pool_locks_and_ssh_sockets_are_in_a_private_directory(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    # One directory per user, whatever TMPDIR says: a broker and a judge may see two.
    assert _DEFAULT_RUNTIME == Path(f"/tmp/kda-{os.getuid()}")
    runtime = tmp_path / "run"
    _run(cluster.executor(), _job(work, "true"))
    assert stat.S_IMODE(runtime.stat().st_mode) == 0o700
    (pool,) = runtime.glob("kda-pool-*")
    locks = {path.name for path in pool.iterdir()}
    assert locks == {
        "clients.lock",
        "request.lock",
        "place.lock",
        "released",
        "482910-0.lock",  # the node's one GPU slot
        "482910-drain.lock",
        "line",  # requests waiting for the pool; none is left
    }
    assert list((pool / "line").iterdir()) == []
    for mode in (0o750, 0o701):
        runtime.chmod(mode)
        with pytest.raises(ExecutorError, match="no one else can access"):
            _run(cluster.executor(), _job(work, "true", exec_id="j-2"))
    runtime.chmod(0o700)
    runtime.rename(tmp_path / "elsewhere")
    runtime.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ExecutorError, match="no one else can access"):
        _run(cluster.executor(), _job(work, "true", exec_id="j-3"))


def test_upload_digest_follows_what_rsync_uploads(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    (tree / "sub").mkdir(parents=True)
    (tree / "sub/a.py").write_text("a")
    digest = lambda: slurm._upload_digest(tree, slurm._UPLOAD_PATTERNS)[0]
    base = digest()
    for rel in ("sub/a.pyc", "__pycache__/x.pyc", ".env", "sub/.git/HEAD", "key.pem"):
        (tree / rel).parent.mkdir(parents=True, exist_ok=True)
        (tree / rel).write_text("not uploaded")
    (tree / "link").symlink_to("sub/a.py")
    assert digest() == base
    seen = {base}
    (tree / "sub/a.py").write_text("b")
    seen.add(digest())
    (tree / "sub/a.py").chmod(0o755)
    seen.add(digest())
    (tree / "empty").mkdir()
    seen.add(digest())
    # A same-size edit that keeps its mtime still changes the ctime: hashed again.
    before = (tree / "sub/a.py").stat()
    time.sleep(0.05)  # a later clock tick
    (tree / "sub/a.py").write_text("c")
    os.utime(tree / "sub/a.py", ns=(before.st_atime_ns, before.st_mtime_ns))
    seen.add(digest())
    assert len(seen) == 5
    single = tmp_path / "one.txt"
    single.write_text("b")
    assert slurm._upload_digest(single, ())[0] not in seen


def test_clock_lock_is_refused(cluster: _Cluster, work: Path) -> None:
    request = _job(work, "true", lock_clock_mhz=1800)
    result, _, statuses = _run(cluster.executor(), request)
    assert (result.exit_code, result.clock_answered) == (4, True)
    assert "not supported" in (statuses[0].note or "")
    assert cluster.commands == []


def test_unsafe_mounts_are_refused(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    for mount in (
        MountSpec(source=tmp_path, target="/data", read_only=False),
        MountSpec(source=tmp_path, target="/data:/etc,/x"),
    ):
        with pytest.raises(ExecutorError, match="mount"):
            _run(cluster.executor(), _job(work, "true", mounts=(mount,)))
    assert cluster.sruns == []


async def _until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(10):
        while not condition():
            await asyncio.sleep(0.02)


def test_a_step_whose_connection_is_lost_ends_before_its_node_is_reused(
    cluster: _Cluster, work: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(slurm, "_SACCT_WAIT_S", 0.0)
    cluster.sacct = ["RUNNING|0:0"]
    started = tmp_path / "started"

    async def scenario() -> None:
        executor = cluster.executor()
        script = f"touch {started}; exec sleep 60"
        task = asyncio.create_task(
            executor.execute(_job(work, script, collect_artifacts=False))
        )
        await _until(started.exists)
        (client,) = cluster.clients.values()
        client.lose()  # ssh exits 255; srun and its step run on
        with pytest.raises(ExecutorError, match="lost the SSH connection.*RUNNING"):
            await task
        (step,) = cluster.jobs.values()
        assert step.returncode is not None
        assert cluster.cancelled == ["482910.0"]
        cluster.sacct = ["COMPLETED|0:0"]
        assert (
            await executor.execute(_job(work, "true", exec_id="j-2"))
        ).exit_code == 0

    asyncio.run(scenario())
    assert [srun[1] for srun in cluster.sruns] == ["--jobid=482910"] * 2


def test_a_step_that_outlives_its_cancel_leaves_its_node_to_the_jobs_on_it(
    cluster: _Cluster, work: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(slurm, "_KILL_WAIT_S", 0.3)
    gate = tmp_path / "gate"
    stuck = "trap '' TERM; echo started; while :; do sleep 0.05; done"

    async def scenario() -> None:
        executor = cluster.executor(min_gpus=4)
        neighbour = asyncio.create_task(
            executor.execute(_job(work, _gated(gate), exec_id="j-2"))
        )
        await _until(lambda: len(cluster.jobs) == 1)
        request = _job(work, stuck, timeout_s=0.5, collect_artifacts=False)
        result = await executor.execute(request)
        assert (result.exit_code, result.timed_out) == (124, True)
        # Still there after SIGTERM (Slurm's KillWait is longer): the node stays for
        # the job beside it, and no other request starts there.
        assert cluster.cancelled == ["482910.1"]
        late = asyncio.create_task(executor.execute(_job(work, "true", exec_id="j-3")))
        await asyncio.sleep(0.5)
        assert len(cluster.sruns) == 2  # nothing else starts on that node
        gate.touch()
        assert (await neighbour).exit_code == 0
        assert (await late).exit_code == 0
        await executor.aclose()

    asyncio.run(scenario())
    assert "482910" in cluster.cancelled
    assert [node for _, node, _ in _placements(cluster)][-1] == "482911"


def test_a_request_cancelled_before_its_step_starts_keeps_its_lease(
    cluster: _Cluster, work: Path
) -> None:
    cluster.srun_override = ["sh", "-c", "exec sleep 60"]  # a step that never starts
    attempts: list[LeaseAttempt] = []
    step_gone: list[bool] = []

    def on_attempt(attempt: LeaseAttempt) -> None:
        attempts.append(attempt)
        step_gone.append(all(s.returncode is not None for s in cluster.jobs.values()))

    async def scenario() -> None:
        executor = cluster.executor()
        task = asyncio.create_task(
            executor.execute(_job(work, "true"), ExecHooks(on_attempt=on_attempt))
        )
        await _until(lambda: len(cluster.jobs) == 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await executor.aclose()

    asyncio.run(scenario())
    assert cluster.cancelled[0] == "482910.0"
    assert step_gone == [True]  # it ended with its step
    (attempt,) = attempts
    assert (attempt.outcome, attempt.gpus) == ("cancelled", ())
    assert attempt.started_at is None
    assert attempt.ended_at is not None and attempt.leased_at <= attempt.ended_at


def test_a_job_cancelled_on_its_node_keeps_its_lease(
    cluster: _Cluster, tmp_path: Path
) -> None:
    """Record the GPU lease even when a job is cancelled during its step."""
    cell = tmp_path / "cell"
    (cell / "repo").mkdir(parents=True)
    started = tmp_path / "started"
    executor = cluster.executor()
    manager = JobManager(executor, cell)

    async def scenario() -> str:
        status, _ = await manager.submit(
            argv=("bash", "-c", f"touch {started}; exec sleep 60")
        )
        assert status is not None
        await _until(started.exists)
        await manager.cancel(status.job_id)
        await manager.aclose()
        await executor.aclose()
        return status.job_id

    job_id = asyncio.run(scenario())
    runs = cell / ".runs"
    (record,) = map(json.loads, (runs / "gpu-jobs.jsonl").read_text().splitlines())
    meta = json.loads((runs / "jobs" / job_id / "meta.json").read_text())
    assert (record["job_id"], record["state"]) == (job_id, "cancelled")
    assert meta["attempts"] == record["attempts"]
    (attempt,) = record["attempts"]
    assert attempt["outcome"] == "cancelled" and attempt["gpus"] == ["3"]
    assert attempt["leased"] <= attempt["started"] <= attempt["ended"]
    assert "exit" not in attempt
    assert cluster.cancelled[0] == "482910.0"  # its step, not the pool node


def test_waiting_single_gpu_requests_ask_for_one_node_for_all_of_them(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    gate = tmp_path / "gate"

    async def scenario() -> None:
        executor = cluster.executor(min_gpus=4, pool={"max_nodes": 4})
        tasks = [
            asyncio.create_task(
                executor.execute(_job(work, _gated(gate), exec_id=f"j-{i}"))
            )
            for i in range(4)
        ]
        await _until(lambda: len(cluster.jobs) == 4)
        gate.touch()
        assert [r.exit_code for r in await asyncio.gather(*tasks)] == [0] * 4

    asyncio.run(scenario())
    assert len(cluster.sallocs) == 1


def test_a_node_that_ends_under_a_step_is_a_failure_of_the_cluster(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    started = tmp_path / "started"
    cluster.node_time_s = 600.0

    async def scenario() -> None:
        request = _job(work, f"touch {started}; exec sleep 60", timeout_s=60)
        task = asyncio.create_task(cluster.executor().execute(request))
        await _until(started.exists)
        cluster._scancel("482910")  # its time limit, a failure or a preemption
        with pytest.raises(ExecutorError, match="pool node 482910 ended under the job"):
            await task

    asyncio.run(scenario())
    # srun --time never reaches past the node's end.
    (srun,) = cluster.sruns
    assert "--time=00:09:00" in srun


def test_a_job_failing_while_the_pool_cannot_be_listed_keeps_its_exit_status(
    cluster: _Cluster, work: Path
) -> None:
    def lose_squeue(_srun: list[str]) -> None:
        cluster.squeue_fail = True

    cluster.before_srun = lose_squeue
    result, _, statuses = _run(cluster.executor(), _job(work, "exit 3"))
    assert result.exit_code == 3
    assert any("could not check pool node 482910" in (u.note or "") for u in statuses)


def test_closing_one_executor_leaves_the_pool_to_the_open_ones(
    cluster: _Cluster, work: Path
) -> None:
    async def scenario() -> None:
        first, second = (cluster.executor(pool={"max_nodes": 2}) for _ in range(2))
        cluster.node_time_s = 600.0
        await first.execute(_job(work, "true", timeout_s=60))
        # Too short for the next request, which waits for a node of its own.
        cluster.node_time_s, cluster.grant = None, False
        waiting = asyncio.create_task(
            second.execute(_job(work, "true", exec_id="j-2", timeout_s=1000))
        )
        await _until(lambda: "482911" in cluster.nodes)
        await first.aclose()
        assert sorted(cluster.nodes) == ["482910", "482911"]
        cluster.start("482911")
        assert (await waiting).exit_code == 0
        await second.aclose()
        assert cluster.nodes == {}  # the last one closed gave back everything

    asyncio.run(scenario())


def test_a_node_is_asked_for_long_enough_and_kept_for_its_request(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    gate = tmp_path / "gate"
    cluster.grant = False

    async def scenario() -> list[ExecResult]:
        executor = cluster.executor(pool={"time_min_s": 600})
        wait = f"while [ ! -e {gate} ]; do sleep 0.02; done"
        short = asyncio.create_task(executor.execute(_job(work, wait, timeout_s=60)))
        await _until(lambda: "482910" in cluster.nodes)
        request = _job(work, "true", exec_id="j-2", timeout_s=1000)
        long = asyncio.create_task(executor.execute(request))
        await asyncio.sleep(0.2)
        cluster.grant = True
        cluster.start("482910")  # for its --time-min: too short for the second request
        await _until(lambda: bool(cluster.jobs))
        gate.touch()
        async with asyncio.timeout(10):  # no asking and giving back nodes forever
            return await asyncio.gather(short, long)

    assert [result.exit_code for result in asyncio.run(scenario())] == [0, 0]
    # Each node was asked for the time its request needs; the first served it before
    # going back for the second.
    assert [
        next(arg for arg in salloc if arg.startswith("--time-min="))
        for salloc in cluster.sallocs
    ] == ["--time-min=00:10:00", "--time-min=00:23:00"]
    assert [srun[1] for srun in cluster.sruns] == ["--jobid=482910", "--jobid=482911"]
    assert cluster.cancelled == ["482910"]


def test_one_waiting_request_asks_for_one_node(cluster: _Cluster, work: Path) -> None:
    cluster.grant = False

    async def scenario() -> ExecResult:
        executor = cluster.executor(pool={"max_nodes": 4})
        task = asyncio.create_task(executor.execute(_job(work, "true")))
        await _until(lambda: bool(cluster.nodes))
        await asyncio.sleep(0.3)
        assert len(cluster.sallocs) == 1
        cluster.start("482910")
        return await task

    assert asyncio.run(scenario()).exit_code == 0


def test_a_node_granted_at_once_is_used_at_once(cluster: _Cluster, work: Path) -> None:
    async def scenario() -> ExecResult:
        executor = cluster.executor(squeue_poll_interval_s=30.0)
        async with asyncio.timeout(10):
            return await executor.execute(_job(work, "true"))

    assert asyncio.run(scenario()).exit_code == 0


def test_a_failed_pool_listing_while_waiting_is_retried(
    cluster: _Cluster, work: Path
) -> None:
    cluster.grant = False
    notes: list[str] = []

    async def scenario() -> ExecResult:
        hooks = ExecHooks(on_status=lambda update: notes.append(update.note or ""))
        task = asyncio.create_task(
            cluster.executor().execute(_job(work, "true"), hooks)
        )
        await _until(lambda: bool(cluster.nodes))
        cluster.ssh_down = True
        await _until(lambda: any("asking again" in note for note in notes))
        cluster.ssh_down = False
        cluster.start("482910")
        return await task

    assert asyncio.run(scenario()).exit_code == 0


def test_a_node_request_slurm_gives_up_on_is_asked_again(
    cluster: _Cluster, work: Path
) -> None:
    cluster.grant = False

    async def scenario() -> ExecResult:
        task = asyncio.create_task(cluster.executor().execute(_job(work, "true")))
        await _until(lambda: "482910" in cluster.nodes)
        await asyncio.sleep(0.1)
        cluster._scancel("482910")  # revoked: its salloc fails
        await _until(lambda: "482911" in cluster.nodes)
        cluster.start("482911")
        return await task

    assert asyncio.run(scenario()).exit_code == 0


def test_a_cancelled_node_request_leaves_no_salloc(
    cluster: _Cluster, work: Path
) -> None:
    cluster.salloc_hangs = True

    async def scenario() -> None:
        task = asyncio.create_task(cluster.executor().execute(_job(work, "true")))
        await _until(lambda: bool(cluster.salloc_procs))
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        (salloc,) = cluster.salloc_procs
        assert salloc.returncode is not None

    asyncio.run(scenario())


def test_a_node_no_step_ran_on_is_released_unused(
    cluster: _Cluster, work: Path
) -> None:
    # Refused twice on a node starting up, then run on it, then given back as idle.
    cluster.not_ready = 2
    executor = cluster.executor(pool={"idle_release_s": 0})
    result, output, _ = _run(executor, _job(work, "echo ok"))
    assert (result.exit_code, output["out"]) == (0, "ok\n")
    assert len(cluster.sallocs) == 1
    assert [srun[1] for srun in cluster.sruns] == ["--jobid=482910"] * 3
    assert cluster.cancelled == ["482910"]

    # A status hook failing right after a node is taken leaves it free.
    def fail(update: QueueUpdate) -> None:
        if update.phase == "configuring":
            raise RuntimeError("hook failed")

    async def scenario() -> ExecResult:
        executor = cluster.executor()
        with pytest.raises(RuntimeError, match="hook failed"):
            await executor.execute(_job(work, "true"), ExecHooks(on_status=fail))
        async with asyncio.timeout(10):
            return await executor.execute(_job(work, "true", exec_id="j-2"))

    assert asyncio.run(scenario()).exit_code == 0
    assert [srun[1] for srun in cluster.sruns[3:]] == ["--jobid=482911"]


def test_a_stored_tree_of_old_files_is_kept_while_in_use(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    skill = tmp_path / "skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text("# Hardware\n")
    old = time.time() - 30 * 86400
    for path in (skill / "SKILL.md", skill):
        os.utime(path, (old, old))
    gate = tmp_path / "gate"
    mount = MountSpec(source=skill, target=f"{WORK}/skill")

    async def scenario() -> tuple[ExecResult, ExecResult]:
        executor = cluster.executor(pool={"max_nodes": 2})
        script = (
            f"while [ ! -e {gate} ]; do sleep 0.02; done; cat {WORK}/skill/SKILL.md"
        )
        reader = asyncio.create_task(
            executor.execute(_job(work, script, mounts=(mount,)))
        )
        await _until(lambda: bool(cluster.jobs))
        # Another request stages meanwhile: what is unused for a while goes.
        other = await executor.execute(_job(work, "true", exec_id="j-2"))
        gate.touch()
        return await reader, other

    reader, other = asyncio.run(scenario())
    assert (reader.exit_code, other.exit_code) == (0, 0)
    (stored,) = (cluster.remote / "ro").iterdir()
    assert stored.stat().st_mtime < time.time() - 8 * 86400  # rsync kept the source's


def test_a_mount_changed_while_uploaded_is_not_stored(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    skill = tmp_path / "skill"
    skill.mkdir()
    (skill / "code.txt").write_text("version-A")
    executor = cluster.executor()
    request = _job(work, "true", mounts=(MountSpec(skill, f"{WORK}/skill"),))
    plan = executor._plan(request, "runtime")
    time.sleep(0.05)  # a later clock tick
    (skill / "code.txt").write_text("version-B")
    with pytest.raises(ExecutorError, match="changed while it was uploaded"):
        asyncio.run(executor._stage(request, plan))
    assert list((cluster.remote / "ro").iterdir()) == []


def test_a_file_replaced_by_a_link_leaves_the_mirror(
    cluster: _Cluster, work: Path
) -> None:
    (work / "code.txt").write_text("stale code")
    executor = cluster.executor()
    _run(executor, _job(work, "true"))
    (work / "code.txt").unlink()
    (work / "code.txt").symlink_to("missing")
    (work / "odd[1]").symlink_to("missing")  # read as a pattern, it would match odd1
    (work / "odd1").write_text("kept\n")
    result, output, _ = _run(executor, _job(work, "ls", exec_id="j-2"))
    assert (result.exit_code, output["out"]) == (0, "odd1\n")


def test_artifacts_are_downloaded_by_content(cluster: _Cluster, work: Path) -> None:
    (work / "artifact.txt").write_text("old")
    os.utime(work / "artifact.txt", (1000, 1000))
    script = "printf new > artifact.txt; touch -d @1000 artifact.txt"
    assert _run(cluster.executor(), _job(work, script))[0].exit_code == 0
    assert (work / "artifact.txt").read_text() == "new"


def test_an_image_rewritten_in_place_is_hashed_again(
    cluster: _Cluster, tmp_path: Path
) -> None:
    image = tmp_path / "kda.sqsh"
    image.write_bytes(b"image-A")
    os.utime(image, (1000, 1000))
    executor = cluster.executor(image=str(image))
    first = asyncio.run(executor._image_digest())
    time.sleep(0.05)  # a later clock tick
    image.write_bytes(b"image-B")
    os.utime(image, (1000, 1000))
    assert asyncio.run(executor._image_digest()) not in (None, first)


def test_extra_args_never_take_the_pools_own_flags(
    cluster: _Cluster, work: Path
) -> None:
    extra = ["--job-name=custom", "--time=09:00:00", "--reservation=r"]
    executor = cluster.executor(pool={"extra_args": extra})

    async def scenario() -> ExecResult:
        async with asyncio.timeout(10):  # a node named otherwise is never found
            return await executor.execute(_job(work, "true"))

    assert asyncio.run(scenario()).exit_code == 0
    (salloc,) = cluster.sallocs
    assert salloc[1:4] == extra
    # Slurm keeps an option's last value: the pool's.
    assert cluster.nodes["482910"]["name"] == executor._pool


def test_equal_settings_share_one_pool(cluster: _Cluster) -> None:
    for pools in (
        ({}, {"time_s": 3600}, {"time_s": 3600.0}),
        ({"time_min_s": 600}, {"time_min_s": 600.0}),
        ({}, {"min_nodes": 0}),
    ):
        assert len({cluster.executor(pool=pool)._pool for pool in pools}) == 1
    # Executors keeping different floors would give back each other's nodes.
    assert cluster.executor(pool={"min_nodes": 1})._pool != cluster.executor()._pool


def test_what_a_request_leaves_in_dev_shm_is_gone_for_the_next(
    cluster: _Cluster, work: Path
) -> None:
    """The steps on a node share /dev/shm. Without user namespaces (no /dev/shm of its
    own) a request holds its node alone, and the worker empties it."""
    executor = cluster.executor(isolate_network=False)
    shm = cluster.shm
    script = f"echo secret > {shm}/left; mkdir {shm}/dir; echo x > {shm}/dir/x"
    assert _run(executor, _job(work, script))[0].exit_code == 0
    assert (shm / "left").exists()
    result, output, _ = _run(executor, _job(work, f"ls -A {shm}", exec_id="j-2"))
    assert (result.exit_code, output["out"]) == (0, "")
    # What cannot be removed keeps the next request from starting.
    (shm / "stuck/sub").mkdir(parents=True)
    (shm / "stuck/sub/file").write_text("x")
    (shm / "stuck/sub").chmod(0o555)
    try:
        with pytest.raises(ExecutorError, match="refused to start the job"):
            _run(executor, _job(work, "true", exec_id="j-3"))
    finally:
        (shm / "stuck/sub").chmod(0o755)


# ---------------------------------------------------------------- GPU slots


def _gated(gate: Path) -> str:
    return f"while [ ! -e {gate} ]; do sleep 0.02; done"


def _evaluation(work: Path, root: Path, script: str) -> ExecRequest:
    """A request carrying a judge snapshot, as an evaluation does."""
    resources = root / "snapshot"
    (resources / "task").mkdir(parents=True, exist_ok=True)
    (resources / "task/eval.py").write_text("# eval\n")
    return _job(
        work,
        script,
        exec_id="judge-s1",
        resources_dir=resources,
        collect_artifacts=False,
    )


def _placements(cluster: _Cluster) -> list[tuple[str, str, str]]:
    """(request, pool node, GPUs) of every step, in the order they started."""
    return [
        (
            re.sub(r"^--job-name=kda-|-[0-9a-f]{12}$", "", srun[2]),
            srun[1].removeprefix("--jobid="),
            next(arg for arg in srun if arg.startswith("--gpus=")),
        )
        for srun in cluster.sruns
    ]


def test_single_gpu_requests_share_a_node(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    gate = tmp_path / "gate"
    notes: list[str | None] = []

    async def scenario() -> None:
        executor = cluster.executor(min_gpus=4)
        hooks = ExecHooks(on_status=lambda update: notes.append(update.note))
        tasks = [
            asyncio.create_task(
                executor.execute(_job(work, _gated(gate), exec_id=f"j-{i}"), hooks)
            )
            for i in range(5)
        ]
        await _until(
            lambda: (
                len(cluster.jobs) == 4
                and "waiting for one of the 1 pool nodes" in notes
            )
        )
        await asyncio.sleep(0.2)
        assert len(cluster.jobs) == 4  # the fifth waits for a slot
        gate.touch()
        assert [r.exit_code for r in await asyncio.gather(*tasks)] == [0] * 5

    asyncio.run(scenario())
    assert len(cluster.sallocs) == 1
    assert {node for _, node, _ in _placements(cluster)} == {"482910"}
    assert all({"--exact", "--gpus=1"} <= set(srun) for srun in cluster.sruns)


def test_a_request_takes_its_slots_on_the_most_occupied_node_that_has_them(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    gate = tmp_path / "gate"

    async def scenario() -> None:
        executor = cluster.executor(min_gpus=4, pool={"max_nodes": 2})
        tasks = []
        for exec_id, gpus in (("j-a", 3), ("j-b", 2), ("j-c", 1), ("j-d", 2)):
            request = _job(work, _gated(gate), exec_id=exec_id, gpus=gpus)
            tasks.append(asyncio.create_task(executor.execute(request)))
            await _until(lambda: len(cluster.jobs) == len(tasks))
        gate.touch()
        assert [r.exit_code for r in await asyncio.gather(*tasks)] == [0] * 4

    asyncio.run(scenario())
    assert _placements(cluster) == [
        ("j-a", "482910", "--gpus=3"),
        ("j-b", "482911", "--gpus=2"),  # one node, never one slot here and one there
        ("j-c", "482910", "--gpus=1"),  # the fuller node: the other keeps room for two
        ("j-d", "482911", "--gpus=2"),
    ]


def test_an_evaluation_takes_one_slot_beside_agent_jobs(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    gate = tmp_path / "gate"

    async def scenario() -> None:
        executor = cluster.executor(min_gpus=4, pool={"max_nodes": 2})
        requests = (
            _job(work, _gated(gate), exec_id="j-1"),
            _evaluation(work, tmp_path, _gated(gate)),
            _job(work, _gated(gate), exec_id="j-2"),
        )
        tasks = []
        for request in requests:
            tasks.append(asyncio.create_task(executor.execute(request)))
            await _until(lambda: len(cluster.jobs) == len(tasks))
        gate.touch()
        assert [r.exit_code for r in await asyncio.gather(*tasks)] == [0] * 3

    asyncio.run(scenario())
    assert _placements(cluster) == [
        ("j-1", "482910", "--gpus=1"),
        ("judge-s1", "482910", "--gpus=1"),
        ("j-2", "482910", "--gpus=1"),
    ]


def test_a_full_pool_drains_a_node_for_a_request_it_has_no_room_for(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    """Single-GPU jobs that keep coming would otherwise keep a 2-GPU job waiting."""
    gates = {name: tmp_path / name for name in ("j-1", "j-big", "j-2")}
    notes: list[str | None] = []

    async def scenario() -> None:
        executor = cluster.executor(min_gpus=2)
        first = asyncio.create_task(
            executor.execute(_job(work, _gated(gates["j-1"]), exec_id="j-1"))
        )
        await _until(lambda: len(cluster.jobs) == 1)
        hooks = ExecHooks(on_status=lambda update: notes.append(update.note))
        big = asyncio.create_task(
            executor.execute(
                _job(work, _gated(gates["j-big"]), exec_id="j-big", gpus=2), hooks
            )
        )
        await _until(lambda: "waiting for one of the 1 pool nodes" in notes)
        # A slot is free, but the node drains for the 2-GPU job.
        late = asyncio.create_task(
            executor.execute(_job(work, _gated(gates["j-2"]), exec_id="j-2"))
        )
        await asyncio.sleep(0.3)
        assert len(cluster.jobs) == 1
        gates["j-1"].touch()
        await _until(lambda: len(cluster.jobs) == 2)
        await asyncio.sleep(0.3)
        assert len(cluster.jobs) == 2  # the 2-GPU job holds the node alone
        gates["j-big"].touch()
        gates["j-2"].touch()
        results = await asyncio.gather(first, big, late)
        assert [r.exit_code for r in results] == [0] * 3

    asyncio.run(scenario())
    assert [name for name, _, _ in _placements(cluster)] == ["j-1", "j-big", "j-2"]
    assert len(cluster.sallocs) == 1


def test_a_node_is_idle_only_once_no_slot_is_in_use(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    gates = [tmp_path / "a", tmp_path / "b"]

    async def scenario() -> None:
        executor = cluster.executor(min_gpus=2, pool={"idle_release_s": 0})
        tasks = [
            asyncio.create_task(
                executor.execute(_job(work, _gated(gate), exec_id=f"j-{i}"))
            )
            for i, gate in enumerate(gates)
        ]
        await _until(lambda: len(cluster.jobs) == 2)
        gates[1].touch()
        assert (await tasks[1]).exit_code == 0
        assert cluster.cancelled == [] and cluster.running_nodes() == ["482910"]
        gates[0].touch()
        assert (await tasks[0]).exit_code == 0
        assert cluster.cancelled == ["482910"]

    asyncio.run(scenario())


def test_without_user_namespaces_each_request_holds_a_whole_node(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    """The private /dev/shm needs a user namespace: without one, a node runs one job."""
    gate = tmp_path / "gate"

    async def scenario() -> None:
        executor = cluster.executor(
            min_gpus=4, isolate_network=False, pool={"max_nodes": 2}
        )
        tasks = [
            asyncio.create_task(
                executor.execute(_job(work, _gated(gate), exec_id=f"j-{i}"))
            )
            for i in range(2)
        ]
        await _until(lambda: len(cluster.jobs) == 2)
        gate.touch()
        assert [r.exit_code for r in await asyncio.gather(*tasks)] == [0, 0]

    asyncio.run(scenario())
    assert {node for _, node, _ in _placements(cluster)} == {"482910", "482911"}
    assert all("--gpus=4" in srun for srun in cluster.sruns)


# ---------------------------------------------------------------- Judge evaluations

_EVAL = """
import argparse, hashlib, hmac, json, os, secrets, sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--candidate")
parser.add_argument("--prewarm", action="store_true")
args = parser.parse_args()
cache = Path(os.environ["HOME"]) / ".cache/jit"
if args.prewarm:
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("warm")
    sys.exit(0)

root = Path(os.environ["BENCH_REPO_ROOT"])
digest = hashlib.sha256()
for path in sorted(p for p in root.rglob("*") if p.is_file()):
    digest.update(path.relative_to(root).as_posix().encode() + b"\\0")
    digest.update(path.read_bytes() + b"\\0")
body = {
    "benchmarks_sha": digest.hexdigest(),
    "nonce": secrets.token_hex(8),
    "workload_count": 1,
    "rows": [{"id": "w1", "passed": True, "speedup": 1.0, "warm": cache.exists()}],
}
payload = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
key = os.environ["BENCH_INPUT_SECRET"].encode()
body["hmac"] = hmac.new(key, payload.encode(), hashlib.sha256).hexdigest()
out = Path(os.environ["BENCH_OUTPUT_JSONL"])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(body) + "\\n")
"""

_Judge = Callable[..., Any]


@pytest.fixture
def judge(
    cluster: _Cluster, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[..., _Judge]:
    """Build ``judge(submission_id)``, a new judge process over the same cluster."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    def build(*, prewarm: bool = False) -> _Judge:
        task_dir = tmp_path / "tasks" / "toy"
        task_dir.mkdir(parents=True)
        (task_dir / "TASK.md").write_text("# toy\n")
        (task_dir / "baseline.py").write_text("def run(x): return x\n")
        (task_dir / "holdout.py").write_text("SECRET_CASES = [1, 2, 3]\n")
        (task_dir / "eval.py").write_text(_EVAL)
        (task_dir / "task.toml").write_text(
            'name = "toy"\nlanguages = ["cute"]\n[eval]\nrunner = "script"\n'
            f'entry = "eval.py"\nprewarm = {str(prewarm).lower()}\ntimeout_s = 60\n'
            "[size_policy]\nall_large = true\n"
        )
        task = load_task_toml(task_dir)
        candidate = tmp_path / "candidate"
        (candidate / "solution").mkdir(parents=True)
        (candidate / "solution/kernel.py").write_text("x = 1\n")

        def run(submission: str, **overrides: Any) -> Any:
            runner = JudgeRunner(
                cluster.executor(**overrides), work_root=tmp_path / "judge"
            )
            try:
                return runner(
                    candidate, SubmissionSpec(submission, task, "solution/kernel.py")
                )
            finally:
                runner.close()

        return run

    return build


def test_judge_snapshot_is_private_to_its_run_and_secrets_stay_off_argv(
    cluster: _Cluster, judge: Callable[..., _Judge], work: Path
) -> None:
    """Protect the holdout and the judge snapshot from agent jobs."""
    evaluate = judge()
    present: list[list[str]] = []
    cluster.before_srun = lambda _argv: present.append(
        sorted(str(p.relative_to(cluster.remote)) for p in cluster.remote.rglob("*"))
    )
    result = evaluate("s1")
    assert result.rows[0]["speedup"] == 1.0
    assert result.gpu_model == "NVIDIA B300 SXM6 AC"

    (srun,) = cluster.sruns
    run = Path(cluster.mounts(srun)[0].split(":")[0]).parent.name
    assert cluster.mounts(srun) == [
        f"{cluster.remote}/exec/{run}/work:{WORK}",
        f"{cluster.remote}/exec/{run}/resources:/kda-resources:ro",
    ]
    assert os.stat(cluster.remote / "exec").st_mode & 0o077 == 0
    # The evaluation secret is on no command line of either host.
    flat = "\0".join(token for command in cluster.commands for token in command)
    assert "BENCH_INPUT_SECRET" not in flat
    assert "bench_results/judge_s1_1.jsonl" not in "\0".join(srun)
    # Nothing of the snapshot outlives the run, and an agent job's container gets
    # neither remote_root nor another run's directory.
    assert any(path.endswith("task/holdout.py") for path in present[0])
    assert cluster.leftovers() == []
    _run(cluster.executor(), _job(work, "true"))
    assert not any("holdout" in path for path in present[1])
    for mount in cluster.mounts(cluster.sruns[1]):
        source = Path(mount.split(":")[0])
        assert source.relative_to(cluster.remote).parts[0] == "exec"
        assert source.relative_to(cluster.remote).parts[1].startswith("j-1-")


@pytest.mark.parametrize("change", ["edit", "add"])
def test_judge_refuses_a_snapshot_changed_on_the_cluster(
    cluster: _Cluster, judge: Callable[..., _Judge], change: str
) -> None:
    evaluate = judge()

    def tamper(_srun: list[str]) -> None:
        (task,) = cluster.remote.glob("exec/*/resources/task")
        target = task / ("eval.py" if change == "edit" else "argparse.py")
        target.write_text(_EVAL.replace('"speedup": 1.0', '"speedup": 99.0'))

    cluster.before_srun = tamper
    with pytest.raises(EvaluationError, match="snapshot on the cluster differs"):
        evaluate("s1")
    assert cluster.leftovers() == []


_PINNED = "docker://kda/runtime@sha256:"


def test_prewarmed_caches_are_read_only_for_evaluations(
    cluster: _Cluster, judge: Callable[..., _Judge]
) -> None:
    evaluate = judge(prewarm=True)
    image = _PINNED + "a" * 64
    assert evaluate("s1", image=image).rows[0]["warm"] is True
    warm, scored = cluster.sruns
    (link,) = [
        p for p in (cluster.remote / "prewarm").iterdir() if p.name != "versions"
    ]
    assert link.is_symlink()
    caches = link.resolve()
    assert caches.parent == cluster.remote / "prewarm" / "versions"
    assert [m.rsplit(":", 1)[0] for m in cluster.mounts(scored)].count(
        f"{caches}:/kda-prewarm"
    ) == 1
    assert f"{caches}:/kda-prewarm:ro" in cluster.mounts(scored)
    assert not any("prewarm/" in mount for mount in cluster.mounts(warm))
    # Both ran with the same HOME, so caches that record absolute paths stay valid.
    assert {m.split(":")[1] for m in cluster.mounts(warm)} <= {WORK, "/kda-resources"}

    # A new judge process reuses them.
    assert evaluate("s2", image=image).rows[0]["warm"] is True
    assert len(cluster.sruns) == 3

    # A missing cache must be detected before evaluation.
    shutil.rmtree(caches)
    with pytest.raises(EvaluationError, match="find the prewarmed caches"):
        evaluate("s3", image=image)
    assert len(cluster.sruns) == 3
    # Another image is another runtime: it warms its own caches.
    other = evaluate("s4", image=_PINNED + "b" * 64)
    assert other.rows[0]["warm"] is True
    assert len(cluster.sruns) == 5


def test_caches_of_an_unidentified_image_are_never_reused(
    cluster: _Cluster, judge: Callable[..., _Judge]
) -> None:
    evaluate = judge(prewarm=True)
    seen_versions: list[Path] = []
    for submission in ("s1", "s2"):
        assert evaluate(submission, image="kda.sqsh").rows[0]["warm"] is True
        (link,) = [
            p for p in (cluster.remote / "prewarm").iterdir() if p.name != "versions"
        ]
        assert link.is_symlink()
        caches = link.resolve()
        assert not (caches / "stale").exists()  # the second prewarm replaced it
        (caches / "stale").touch()
        seen_versions.append(caches)
    # Previous immutable version stays intact for any concurrent evaluation.
    assert seen_versions[0] != seen_versions[1]
    assert (seen_versions[0] / "stale").exists()
    assert len(cluster.sruns) == 4
    assert cluster.leftovers() == []


def test_caches_of_other_hardware_are_refused_until_rebuilt(
    cluster: _Cluster, judge: Callable[..., _Judge], tmp_path: Path
) -> None:
    evaluate = judge(prewarm=True)
    image = _PINNED + "a" * 64
    assert evaluate("s1", image=image).rows[0]["warm"] is True
    smi = cluster.root / "bin/nvidia-smi"
    smi.write_text(smi.read_text().replace("580.95.05", "590.10"))
    with pytest.raises(EvaluationError, match="the prewarmed caches are of.*590.10"):
        evaluate("s2", image=image)
    # What the message says to do replaces them on the cluster, too.
    shutil.rmtree(tmp_path / "judge/.prewarm-cache")
    assert evaluate("s3", image=image).driver_version == "590.10"


def test_runtime_identity_needs_an_image_identified_by_its_content(
    cluster: _Cluster, tmp_path: Path
) -> None:
    def identity(image: str, **overrides: Any) -> str | None:
        return cluster.executor(image=image, **overrides).runtime_identity()

    pinned = identity(_PINNED + "a" * 64)
    assert pinned is not None
    assert pinned == identity("docker://mirror/other@sha256:" + "a" * 64)
    assert pinned != identity(_PINNED + "b" * 64)
    assert pinned != identity(_PINNED + "a" * 64, remote_root=str(tmp_path / "r2"))

    image = tmp_path / "kda.sqsh"
    image.write_bytes(b"squashfs")
    built = identity(str(image))
    assert built is not None and built == identity(str(image))
    image.write_bytes(b"rebuilt under its name")
    assert identity(str(image)) not in (None, built)

    cluster.ssh_down = True
    for unknown in (str(image), "kda.sqsh", "docker://kda/runtime:latest"):
        assert identity(unknown) is None


def _dataset_request(
    work: Path, root: Path, revision: str | None, names: tuple[str, ...] = ("ds1",)
) -> ExecRequest:
    resources = root / "snapshot"
    (resources / "task").mkdir(parents=True, exist_ok=True)
    (resources / "datasets").mkdir(exist_ok=True)
    (resources / "task/eval.py").write_text("# eval\n")
    (resources / "datasets/stray").write_text("the mountpoint is not hashed\n")
    manifests = (
        {name: {"revision": revision} for name in names} if revision is not None else {}
    )

    def command(paths: ExecPaths) -> tuple[list[str], dict[str, str]]:
        script = (
            f"cat {paths.resources}/datasets/ds1/data.txt; echo path=$PYTHONPATH; "
            f"ls {paths.resources}/datasets"
        )
        return ["bash", "-c", script], {"HOME": paths.workspace}

    return ExecRequest(
        exec_id="judge-s1-1",
        work_dir=work,
        resources_dir=resources,
        dataset_binding=DatasetBinding(
            names=names, target_rel="datasets", base="resources", manifests=manifests
        ),
        build_command=command,
        prepend_pythonpath=True,
        collect_artifacts=False,
    )


def test_datasets_are_mounted_read_only_at_the_pinned_revision(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    datasets = tmp_path / "datasets"
    (datasets / "ds1").mkdir(parents=True)
    (datasets / "ds1/data.txt").write_text("payload\n")
    executor = cluster.executor(remote_datasets_root=str(datasets))
    cluster.env = {"PYTHONPATH": "/opt/image"}

    def refused(revision: str | None, message: str) -> None:
        with pytest.raises(ExecutorError, match=message):
            _run(executor, _dataset_request(work, tmp_path, revision))

    refused("rev1", "'ds1' is not ready")
    (datasets / "ds1/.ready").write_text("rev0\n")
    refused("rev1", "'rev0', not the pinned 'rev1'")
    (datasets / "ds1/.ready").write_text("\n")
    refused(None, "not the pinned ''")  # a judge never runs on unpinned data

    (datasets / "ds1/.ready").write_text("rev1\n")
    result, output, _ = _run(executor, _dataset_request(work, tmp_path, "rev1"))
    assert result.exit_code == 0
    assert output["out"].startswith("payload\n")
    # The snapshot shadows the image's PYTHONPATH without dropping it.
    (entries,) = re.findall(r"path=(.*)", output["out"])
    assert entries.split(":")[0].endswith("/resources")
    assert entries.split(":")[1:] == ["/opt/image"]
    srun = cluster.sruns[-1]
    assert f"{datasets}/ds1:/kda-resources/datasets/ds1:ro" in cluster.mounts(srun)

    with pytest.raises(ExecutorConfigError, match="remote_datasets_root"):
        _run(cluster.executor(), _dataset_request(work, tmp_path, "rev1"))


def _datasets_root(tmp_path: Path) -> Path:
    """A task's dataset, its judge-only one, and another task's."""
    datasets = tmp_path / "datasets"
    for name in ("ds1", "ds1-hidden", "other"):
        (datasets / name).mkdir(parents=True)
        (datasets / name / "data.txt").write_text(f"{name} payload\n")
        (datasets / name / ".ready").write_text("rev1\n")
    return datasets


def test_judge_runs_mount_only_the_datasets_they_name(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    datasets = _datasets_root(tmp_path)
    executor = cluster.executor(remote_datasets_root=str(datasets))
    request = _dataset_request(work, tmp_path, "rev1", names=("ds1", "ds1-hidden"))
    result, output, _ = _run(executor, request)
    assert result.exit_code == 0
    listed = output["out"].split("\n", 2)[2].split()
    assert {"ds1", "ds1-hidden"} <= set(listed) and "other" not in listed
    dataset_mounts = [m for m in cluster.mounts(cluster.sruns[0]) if "datasets" in m]
    assert dataset_mounts == [
        f"{datasets}/{name}:/kda-resources/datasets/{name}:ro"
        for name in ("ds1", "ds1-hidden")
    ]


def test_agent_jobs_get_their_datasets_without_a_manifest(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    datasets = _datasets_root(tmp_path)
    binding = DatasetBinding(names=("ds1",), target_rel="dataset/datasets")
    request = _job(
        work,
        f"cat {WORK}/dataset/datasets/ds1/data.txt; ls {WORK}/dataset/datasets",
        dataset_binding=binding,
    )
    executor = cluster.executor(remote_datasets_root=str(datasets))
    result, output, _ = _run(executor, request)
    # Neither the task's judge-only dataset nor another task's.
    assert (result.exit_code, output["out"]) == (0, "ds1 payload\nds1\n")
    dataset_mounts = [m for m in cluster.mounts(cluster.sruns[0]) if "datasets" in m]
    assert dataset_mounts == [f"{datasets}/ds1:{WORK}/dataset/datasets/ds1:ro"]


def test_datasets_are_mounted_inside_a_read_only_harness_mount(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    """The broker mounts repo/dataset read-only; its datasets link is not uploaded."""
    datasets = tmp_path / "datasets"
    (datasets / "ds1").mkdir(parents=True)
    (datasets / "ds1/data.txt").write_text("payload\n")
    harness = tmp_path / "repo/dataset"
    harness.mkdir(parents=True)
    (harness / "eval.py").write_text("# eval\n")
    (harness / "datasets").symlink_to(tmp_path / "datasets-of-this-host")
    harness.chmod(0o555)  # stored with its mode, read-only
    binding = DatasetBinding(names=("ds1",), target_rel="dataset/datasets")
    request = _job(
        work,
        f"cat {WORK}/dataset/eval.py {WORK}/dataset/datasets/ds1/data.txt",
        dataset_binding=binding,
        mounts=(MountSpec(source=harness, target=f"{WORK}/dataset"),),
    )

    def mountpoints_exist(srun: list[str]) -> None:
        sources = {m.split(":")[1]: m.split(":")[0] for m in cluster.mounts(srun)}
        assert (Path(sources[WORK]) / "dataset").is_dir()
        assert (Path(sources[f"{WORK}/dataset"]) / "datasets/ds1").is_dir()
        assert stat.S_IMODE(Path(sources[f"{WORK}/dataset"]).stat().st_mode) == 0o555

    cluster.before_srun = mountpoints_exist
    executor = cluster.executor(remote_datasets_root=str(datasets))
    try:
        result, output, _ = _run(executor, request)
    finally:
        for tree in (harness, *(cluster.remote / "ro").iterdir()):
            tree.chmod(0o755)  # for pytest to remove
    assert (result.exit_code, output["out"]) == (0, "# eval\npayload\n")


def test_runtime_digest_is_the_image_content_or_marked_unverified(
    cluster: _Cluster, judge: Callable[..., _Judge], tmp_path: Path
) -> None:
    evaluate = judge()
    image = tmp_path / "kda.sqsh"
    image.write_bytes(b"squashfs")
    expected = "slurm:sha256:" + hashlib.sha256(b"squashfs").hexdigest()
    assert evaluate("s1", image=str(image)).image_digest == expected

    # One executor hashes an image once, and again when the file is replaced.
    executor = cluster.executor(image=str(image))
    request = _job(tmp_path, "true", resources_dir=tmp_path)
    for content in (b"squashfs", b"squashfs", b"another squashfs"):
        if image.read_bytes() != content:
            image.write_bytes(content)
        cluster.commands.clear()
        digest = asyncio.run(executor._runtime_digest(request))
        assert digest == "slurm:sha256:" + hashlib.sha256(content).hexdigest()
    assert ["sha256sum", str(image)] in cluster.commands

    pinned = "docker://registry#kda/runtime@sha256:" + "a" * 64
    assert evaluate("s3", image=pinned).image_digest == "slurm:sha256:" + "a" * 64
    mutable = "docker://kda/runtime:latest"
    digest = evaluate("s4", image=mutable).image_digest
    assert digest == f"slurm:unverified-image:{mutable}"
    # A file that cannot be hashed now (or a lost connection) is an error, never a
    # runtime of its own: caches prewarmed under it would be missed by the next run.
    with pytest.raises(EvaluationError, match="cannot identify the container image"):
        evaluate("s5", image=str(tmp_path / "missing.sqsh"))


# ---------------------------------------------------------------- The worker alone


def test_worker_isolates_the_job_or_refuses_to_start(tmp_path: Path) -> None:
    shm = tmp_path / "shm"
    shm.mkdir()
    payload = {
        "run": "r1",
        "remote_root": str(tmp_path / "not-mounted"),
        "gpus": 1,
        "argv": ["sh", "-c", f"cat /proc/net/dev; ls -A {shm}; touch {shm}/mine"],
        "cwd": str(tmp_path),
        "env": {},
        "resources": None,
        "datasets": None,
        "caches": None,
        "prewarms": False,
        "network": False,
        "userns": True,
    }

    async def run(**changes: Any) -> tuple[int, str, str]:
        proc = await asyncio.create_subprocess_exec(
            *(sys.executable, "-I", "-u", "-c", _sandboxed(WORKER.read_text(), shm)),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env={"PATH": str(tmp_path) + ":/usr/bin:/bin"},
        )
        line = json.dumps({**payload, **changes}) + "\n"
        out, err = await proc.communicate(line.encode())
        assert proc.returncode is not None
        return proc.returncode, out.decode(), err.decode()

    for tool in ("nvidia-smi", "nvcc"):
        (tmp_path / tool).write_text("#!/bin/sh\nexit 1\n")
        (tmp_path / tool).chmod(0o755)

    # What a neighbour on the node keeps in /dev/shm.
    (shm / "theirs").write_text("x")
    code, out, err = asyncio.run(run())
    if code:
        # This host forbids unprivileged user namespaces: nothing ran.
        assert "refused to start the job: " in err
        assert "cannot isolate the job" in err
        assert "SlurmConfig.isolate_network = false" in err
        assert out == ""
    else:
        # Only a loopback device, and an empty /dev/shm that goes with the job.
        _ready, body = out.split("\n", 1)
        assert re.findall(r"^\s*(\w+):", body, re.MULTILINE) == ["lo"]
        assert "theirs" not in body
    assert os.listdir(shm) == ["theirs"]
    # A job without namespaces holds its node alone: what is there was left by an
    # earlier step.
    code, out, _err = asyncio.run(run(network=True, userns=False))
    assert code == 0
    ready, body = out.split("\n", 1)
    assert json.loads(ready)["gpu_model"] == "unknown"
    assert "lo:" in body and "theirs" not in body
    assert os.listdir(shm) == ["mine"]
    missing = ["/no/such/command"]
    code, out, err = asyncio.run(run(network=True, userns=False, argv=missing))
    assert code == 127
    assert "cannot run '/no/such/command'" in err
    assert len(out.splitlines()) == 1


def test_tree_digest_covers_every_file_but_the_dataset_mountpoint(
    tmp_path: Path,
) -> None:
    for rel in ("kda/__init__.py", "task/eval.py", "task/datasets/x"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rel)
    base = slurm_worker.tree_digest(tmp_path)
    (tmp_path / "datasets").mkdir()
    (tmp_path / "datasets/big.bin").write_text("data")
    assert slurm_worker.tree_digest(tmp_path) == base

    seen = {base}
    cached = tmp_path / "task/__pycache__/eval.cpython-312.pyc"
    cached.parent.mkdir()
    for path in (cached, tmp_path / ".hidden", tmp_path / "task/datasets/x"):
        path.write_text("planted")
        seen.add(slurm_worker.tree_digest(tmp_path))
    (tmp_path / "task/link").symlink_to("eval.py")
    seen.add(slurm_worker.tree_digest(tmp_path))
    assert len(seen) == 5


def test_srun_optional_scheduling_flags_and_export_env(
    cluster: _Cluster, work: Path
) -> None:
    cluster.env = {"PYTHONPATH": "/opt/image", "IMAGE_ONLY": "yes"}
    cluster.login_env = {
        "PYTHONPATH": "/login/site",
        "LD_LIBRARY_PATH": "/login/lib",
        "VIRTUAL_ENV": "/login/venv",
        "API_TOKEN": "login-secret",
        "SLURM_CLUSTER_NAME": "test-cluster",
        "SLURM_JWT": "mock-jwt-secret",
    }

    minimal = cluster.executor(account=None, partition=None, qos=None)
    result, output, _ = _run(
        minimal,
        _job(work, "env"),
    )
    assert result.exit_code == 0
    (srun_min,) = cluster.sruns
    (salloc_min,) = cluster.sallocs
    assert srun_min[0] == "srun"
    for command in (srun_min, salloc_min):
        assert not any(arg.startswith("--account=") for arg in command)
        assert not any(arg.startswith("--partition=") for arg in command)
        assert not any(arg.startswith("--qos=") for arg in command)
    assert "--time=01:00:00" in salloc_min
    assert not any(arg.startswith("--time-min=") for arg in salloc_min)
    assert "--export=TMPDIR=/tmp" in srun_min
    assert "--export=ALL" not in srun_min
    assert "TMPDIR=/tmp\n" in output["out"]
    assert "USER=agent\n" in output["out"]
    assert "PYTHONPATH=/opt/image\n" in output["out"]
    assert "IMAGE_ONLY=yes\n" in output["out"]
    assert "SLURM_CLUSTER_NAME=test-cluster\n" in output["out"]
    assert "SLURM_JWT" not in output["out"]
    assert "jwt-secret" not in output["out"]
    assert "/login/" not in output["out"]
    assert "login-secret" not in output["out"]

    full = cluster.executor(
        account="test-account",
        partition="test_gpu",
        qos="high",
        pool={
            "time_s": 4 * 3600,
            "time_min_s": 3600,
            "extra_args": ["--reservation=r"],
        },
    )
    result, _, _ = _run(full, _job(work, "true"))
    assert result.exit_code == 0
    salloc_full = cluster.sallocs[-1]
    assert salloc_full[1] == "--reservation=r"  # before the pool's own flags
    for flag in (
        "--account=test-account",
        "--partition=test_gpu",
        "--qos=high",
        "--time=04:00:00",
        "--time-min=01:00:00",
        "--reservation=r",
    ):
        assert flag in salloc_full
    assert not any(arg.startswith("--account=") for arg in cluster.sruns[-1])


def test_agent_job_home_is_outside_harvested_work_tree_and_sets_user(
    cluster: _Cluster, work: Path
) -> None:
    (work / "sub").mkdir()
    cluster.env = {"HOME": "/root"}
    request = _job(
        work,
        'mkdir -p "$HOME/.triton" "$HOME/Documents/NVIDIA Nsight Compute/2026.3.1" && '
        'echo ok > "$HOME/.triton/probe" && '
        'echo stock > "$HOME/Documents/NVIDIA Nsight Compute/2026.3.1/sec.section" && '
        "echo report > report.ncu-rep && "
        'printf "HOME=%s\\nPWD=%s\\nUSER=%s\\n" "$HOME" "$PWD" "$USER" && '
        'cat "$HOME/.triton/probe"',
        cwd="sub",
        env={"HOME": "/unmounted/login/home", "USER": "test-user"},
    )
    result, output, _ = _run(cluster.executor(), request)
    assert result.exit_code == 0
    lines = output["out"].splitlines()
    assert lines[0].startswith("HOME=") and lines[0].endswith("/home")
    assert lines[1].startswith("PWD=") and lines[1].endswith("/work/sub")
    assert lines[2] == "USER=agent"
    assert lines[3] == "ok"
    # Work artifact is harvested; files written to $HOME/Documents stay out of work_dir.
    assert (work / "sub/report.ncu-rep").read_text() == "report\n"
    assert not (work / "Documents").exists()
    assert not (work / ".triton").exists()
    assert cluster.leftovers() == []


def test_isolate_network_false_skips_unshare_marks_digest_and_logs_startup_warning(
    cluster: _Cluster,
    judge: Callable[..., _Judge],
    work: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    image = _PINNED + "a" * 64
    # runtime_identity() stays unchanged regardless of isolate_network, and
    # startup logs a warning only when isolate_network=False.
    with caplog.at_level(logging.WARNING, logger="kda.backends.slurm"):
        id_isolated = cluster.executor(
            image=image, isolate_network=True
        ).runtime_identity()
        assert not caplog.records
        id_host = cluster.executor(
            image=image, isolate_network=False
        ).runtime_identity()
    assert id_isolated == id_host
    assert len(caplog.records) == 1
    assert "isolate_network=false" in caplog.records[0].message

    # Poison isolate() in worker source to prove it is never invoked.
    cluster.stub_isolate_network = False
    orig_srun = cluster._srun

    async def checked_srun(command: list[str], **kwargs: Any) -> Any:
        assert _ISOLATE_LINE in command[-1]
        poisoned = [
            part.replace(
                _ISOLATE_LINE,
                '        raise ValueError("isolate should not be called")\n',
            )
            for part in command
        ]
        return await orig_srun(poisoned, **kwargs)

    cluster._srun = checked_srun  # type: ignore[method-assign]

    # Agent job with allow_network=False, isolate_network=False: ;net=host, no on_status note.
    agent_exec = cluster.executor(image=image, isolate_network=False)
    res, _, agent_statuses = _run(agent_exec, _job(work, "true", allow_network=False))
    assert res.exit_code == 0
    assert res.provenance is not None
    assert res.provenance.runtime_digest == f"slurm:sha256:{'a' * 64};net=host"
    assert not any("isolate_network=false" in (u.note or "") for u in agent_statuses)

    # Agent job with allow_network=True, isolate_network=False: no ;net=host suffix.
    res_net, _, net_statuses = _run(agent_exec, _job(work, "true", allow_network=True))
    assert res_net.exit_code == 0
    assert res_net.provenance is not None
    assert res_net.provenance.runtime_digest == f"slurm:sha256:{'a' * 64}"
    assert not any("isolate_network=false" in (u.note or "") for u in net_statuses)

    # Judged run with prewarm=True and isolate_network=False:
    # eval finds the prewarmed cache, records ;net=host digest, and does NOT leak
    # an isolate_network=false note into agent-visible status updates.
    evaluate = judge(prewarm=True)
    statuses: list[QueueUpdate] = []
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="kda.backends.slurm"):
        runner = JudgeRunner(
            cluster.executor(image=image, isolate_network=False),
            work_root=tmp_path / "judge-no-net-iso",
        )
    assert len(caplog.records) == 1
    assert "isolate_network=false" in caplog.records[0].message
    try:
        task_dir = tmp_path / "tasks" / "toy"
        task = load_task_toml(task_dir)
        candidate = tmp_path / "candidate"
        with runner.status_listener(statuses.append):
            raw = runner(candidate, SubmissionSpec("s1", task, "solution/kernel.py"))
    finally:
        runner.close()
    assert raw.rows[0]["warm"] is True
    assert raw.image_digest == f"slurm:sha256:{'a' * 64};net=host"
    assert not any("isolate_network=false" in (u.note or "") for u in statuses)
    assert evaluate is not None


def test_a_step_that_cannot_be_cancelled_keeps_its_node_from_requests(
    cluster: _Cluster, work: Path
) -> None:
    statuses: list[QueueUpdate] = []

    async def scenario() -> None:
        executor = cluster.executor()
        cluster.scancel_fail = True
        request = _job(work, "exec sleep 60", timeout_s=0.5, collect_artifacts=False)
        hooks = ExecHooks(on_status=statuses.append)
        async with asyncio.timeout(10):  # no waiting for a step that runs on
            result = await executor.execute(request, hooks)
        assert (result.exit_code, result.timed_out) == (124, True)
        (step,) = cluster.jobs.values()
        assert step.returncode is None  # Slurm could not be told
        # Once Slurm can be told, the node goes back before any request uses it.
        cluster.scancel_fail = False
        second = await executor.execute(_job(work, "true", exec_id="j-2"))
        assert second.exit_code == 0
        assert step.returncode is not None

    asyncio.run(scenario())
    assert cluster.leftovers() == []
    assert any(
        "may still run on pool node 482910" in (u.note or "")
        and "slurmctld down" in (u.note or "")
        for u in statuses
    )
    assert cluster.cancelled == ["482910"]
    assert [srun[1] for srun in cluster.sruns] == ["--jobid=482910", "--jobid=482911"]


def test_prewarm_one_hop_resolution_preserves_remote_root_and_rejects_traversal(
    cluster: _Cluster, tmp_path: Path
) -> None:
    remote_alias = tmp_path / "scratch-alias"
    remote_alias.symlink_to(cluster.remote)
    resources = tmp_path / "resources"
    (resources / "task").mkdir(parents=True)
    (resources / "task/task.toml").write_text("[eval]\nprewarm = true\n")
    image = _PINNED + "d" * 64
    executor = cluster.executor(image=image, remote_root=str(remote_alias))

    def make_req(exec_id: str, *, prewarm: bool) -> ExecRequest:
        w = tmp_path / f"work-{exec_id}"
        w.mkdir()

        def cmd(paths: ExecPaths) -> tuple[list[str], dict[str, str]]:
            if prewarm:
                return [
                    "bash",
                    "-c",
                    'mkdir -p "$HOME/.cache" && echo warm > "$HOME/.cache/jit"',
                    "--",
                    "--prewarm",
                ], {"HOME": paths.workspace}
            return ["bash", "-c", 'cat "$HOME/.cache/jit"'], {"HOME": paths.workspace}

        return ExecRequest(
            exec_id=exec_id,
            work_dir=w,
            resources_dir=resources,
            build_command=cmd,
            allow_network=prewarm,
            collect_artifacts=False,
        )

    assert _run(executor, make_req("pw", prewarm=True))[0].exit_code == 0
    (link,) = [
        p for p in (cluster.remote / "prewarm").iterdir() if p.name != "versions"
    ]
    target = os.readlink(link)
    assert target.startswith("versions/")

    # Eval preserves configured remote_alias prefix instead of canonicalizing it.
    res, out, _ = _run(executor, make_req("ev-symlink", prewarm=False))
    assert (res.exit_code, out["out"]) == (0, "warm\n")
    assert f"{remote_alias}/prewarm/{target}:/kda-prewarm:ro" in cluster.mounts(
        cluster.sruns[-1]
    )

    # A cache must point to an immutable version.
    link.unlink()
    link.mkdir()
    with pytest.raises(ExecutorError, match="find the prewarmed caches"):
        _run(executor, make_req("ev-directory", prewarm=False))
    link.rmdir()
    link.symlink_to("versions/..")
    with pytest.raises(ExecutorError, match="cannot mount"):
        _run(executor, make_req("ev-escape", prewarm=False))


class _FakeLibc:
    """The libc of :func:`slurm_worker.isolate`: records its calls, failing ``fail``."""

    def __init__(self, calls: list[tuple[Any, ...]], fail: Any = None) -> None:
        self.calls, self.fail = calls, fail

    def unshare(self, flags: int) -> int:
        self.calls.append(("unshare", flags))
        return -1 if self.fail == "unshare" else 0

    def mount(
        self, source: Any, target: Any, fstype: Any, flags: Any, data: Any
    ) -> int:
        self.calls.append(("mount", source, target, fstype, flags.value, data))
        return -1 if self.fail == target else 0


@pytest.mark.parametrize("offline", [False, True])
def test_worker_isolates_the_job_in_namespaces_of_its_own(
    offline: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One unshare with identity maps, a private /dev/shm, and lo up when offline."""
    import ctypes

    calls: list[tuple[Any, ...]] = []

    class _ProcFile(io.StringIO):
        def __init__(self, path: str) -> None:
            super().__init__()
            self.path = path

        def close(self) -> None:
            calls.append(("write", self.path, self.getvalue()))
            super().close()

    def ioctl(_sock: Any, request: int, arg: bytes) -> None:
        flags = int.from_bytes(arg[16:18], sys.byteorder)
        calls.append(("ioctl", request, arg[:16].rstrip(b"\0"), flags))

    monkeypatch.setattr(ctypes, "CDLL", lambda *_args, **_kwargs: _FakeLibc(calls))
    monkeypatch.setattr(
        slurm_worker, "open", lambda path, _mode: _ProcFile(path), raising=False
    )
    monkeypatch.setattr(slurm_worker.fcntl, "ioctl", ioctl)
    slurm_worker.isolate(offline)

    uid, gid = os.getuid(), os.getgid()
    ms_nosuid, ms_nodev, ms_rec, ms_private = 0x2, 0x4, 0x4000, 0x40000
    network = os.CLONE_NEWNET if offline else 0
    assert calls == [
        ("unshare", os.CLONE_NEWUSER | os.CLONE_NEWNS | network),
        ("write", "/proc/self/setgroups", "deny"),
        ("write", "/proc/self/uid_map", f"{uid} {uid} 1"),
        ("write", "/proc/self/gid_map", f"{gid} {gid} 1"),
        ("mount", b"none", b"/", None, ms_rec | ms_private, None),
        ("mount", b"tmpfs", b"/dev/shm", b"tmpfs", ms_nosuid | ms_nodev, b"mode=1777"),
        *([("ioctl", 0x8914, b"lo", 0x1)] if offline else []),  # SIOCSIFFLAGS, IFF_UP
    ]


@pytest.mark.parametrize("fail", ["unshare", b"/", b"/dev/shm"])
def test_worker_isolation_error_includes_config_hint(
    fail: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ctypes
    import errno

    monkeypatch.setattr(ctypes, "CDLL", lambda *_args, **_kwargs: _FakeLibc([], fail))
    monkeypatch.setattr(ctypes, "get_errno", lambda: errno.EPERM)
    monkeypatch.setattr(
        slurm_worker, "open", lambda _path, _mode: io.StringIO(), raising=False
    )
    with pytest.raises(OSError) as raised:
        slurm_worker.isolate(True)
    assert raised.value.errno == errno.EPERM
    assert "cannot isolate the job: " in str(raised.value)
    assert "SlurmConfig.isolate_network = false" in str(raised.value)


def test_prewarm_immutable_versions_survive_concurrent_rebuild(
    cluster: _Cluster, tmp_path: Path
) -> None:
    resources = tmp_path / "resources"
    (resources / "task").mkdir(parents=True)
    (resources / "task/task.toml").write_text("[eval]\nprewarm = true\n")
    image = _PINNED + "c" * 64
    # Two nodes: an evaluation keeps running while the next prewarm runs.
    executor = cluster.executor(image=image, pool={"max_nodes": 2})

    def make_prewarm(exec_id: str, marker: str) -> ExecRequest:
        w = tmp_path / f"work-{exec_id}"
        w.mkdir()

        def cmd(paths: ExecPaths) -> tuple[list[str], dict[str, str]]:
            script = (
                'mkdir -p "$HOME/.cache" && '
                f'printf "%s" {shlex.quote(marker)} > "$HOME/.cache/jit"'
            )
            return ["bash", "-c", script, "--", "--prewarm"], {"HOME": paths.workspace}

        return ExecRequest(
            exec_id=exec_id,
            work_dir=w,
            resources_dir=resources,
            build_command=cmd,
            allow_network=True,
            collect_artifacts=False,
        )

    def make_eval(exec_id: str, script: str) -> ExecRequest:
        w = tmp_path / f"work-{exec_id}"
        w.mkdir()

        def cmd(paths: ExecPaths) -> tuple[list[str], dict[str, str]]:
            return ["bash", "-c", script], {"HOME": paths.workspace}

        return ExecRequest(
            exec_id=exec_id,
            work_dir=w,
            resources_dir=resources,
            build_command=cmd,
            allow_network=False,
            collect_artifacts=False,
        )

    # 1. Prewarm v1.
    res1, _, _ = _run(executor, make_prewarm("pw-v1", "warm-v1"))
    assert res1.exit_code == 0
    (link,) = [
        p for p in (cluster.remote / "prewarm").iterdir() if p.name != "versions"
    ]
    assert link.is_symlink()
    assert os.readlink(link).startswith("versions/")
    v1_dir = link.resolve()
    assert (v1_dir / ".cache/jit").read_text() == "warm-v1"

    # 2. Start eval-1 (mounts v1_dir) and pause it while prewarm v2 swaps the symlink.
    started = tmp_path / "eval1.started"
    gate = tmp_path / "eval1.gate"
    eval1_out: list[str] = []

    async def concurrent_scenario() -> None:
        eval1_req = make_eval(
            "eval-1",
            f"touch {shlex.quote(str(started))}; "
            f"while [ ! -e {shlex.quote(str(gate))} ]; do sleep 0.02; done; "
            'cat "$HOME/.cache/jit" /kda-prewarm/.cache/jit',
        )
        eval1_task = asyncio.create_task(
            executor.execute(
                eval1_req,
                ExecHooks(
                    on_output=lambda s, d: eval1_out.append(d) if s == "out" else None
                ),
            )
        )
        async with asyncio.timeout(10):
            while not started.exists():
                await asyncio.sleep(0.02)

        # Rebuild cache to v2 while eval-1 is mid-flight!
        pw2_res = await executor.execute(make_prewarm("pw-v2", "warm-v2"))
        assert pw2_res.exit_code == 0
        v2_dir = link.resolve()
        assert v2_dir != v1_dir
        assert (v2_dir / ".cache/jit").read_text() == "warm-v2"
        # v1_dir must remain intact (not moved into plan.remote or deleted by _cleanup).
        assert v1_dir.is_dir()
        assert (v1_dir / ".cache/jit").read_text() == "warm-v1"

        # Release eval-1: it reads v1 cleanly from its resolved immutable mount!
        gate.touch()
        eval1_res = await eval1_task
        assert eval1_res.exit_code == 0

    asyncio.run(concurrent_scenario())
    assert "".join(eval1_out) == "warm-v1warm-v1"
    eval1_srun = next(s for s in cluster.sruns if any("eval-1" in a for a in s))
    assert f"{v1_dir}:/kda-prewarm:ro" in cluster.mounts(eval1_srun)

    # New eval-2 mounts v2_dir.
    v2_dir = link.resolve()
    res2, out2, _ = _run(executor, make_eval("eval-2", 'cat "$HOME/.cache/jit"'))
    assert (res2.exit_code, out2["out"]) == (0, "warm-v2")
    assert f"{v2_dir}:/kda-prewarm:ro" in cluster.mounts(cluster.sruns[-1])

    # An unexpected directory must never be renamed or overwritten.
    link.unlink()
    link.mkdir()
    marker = link / "keep.txt"
    marker.write_text("keep-me")
    with pytest.raises(ExecutorError, match="keep the prewarmed caches"):
        _run(executor, make_prewarm("pw-v3", "warm-v3"))
    assert marker.read_text() == "keep-me"
    assert cluster.leftovers() == []


def test_jobs_share_only_the_readonly_image_across_brokers(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    image = tmp_path / "dev.sqsh"
    image.write_bytes(b"one")

    async def scenario():
        a, b = (
            cluster.executor(image=str(image), reuse_container=True, min_gpus=2)
            for _ in range(2)
        )
        other = tmp_path / "other"
        other.mkdir()
        results = await asyncio.gather(
            a.execute(_job(work, "true")), b.execute(_job(other, "true"))
        )
        assert all(r.exit_code == 0 for r in results)
        create, scope, *users = cluster.sruns
        assert len(users) == 2 and "enroot list" in scope[-3]
        name = next(
            t.split(":")[0] for t in create if t.startswith("--container-name=")
        )
        assert name + ":create" in create
        for step in users:
            assert name + ":no_exec" in step and "--container-readonly" in step
            assert "tmpfs:/tmp" in cluster.mounts(step)
        assert not (set(cluster.mounts(users[0])) & set(cluster.mounts(users[1]))) - {
            "tmpfs:/tmp"
        }
        result = await a.execute(_evaluation(work, tmp_path, "true"))
        assert result.exit_code == 0
        assert all(not x.startswith("--container-name=") for x in cluster.sruns[-1])
        image.write_bytes(b"two")
        assert (await a.execute(_job(work, "true"))).exit_code == 0
        assert name + ":no_exec" not in cluster.sruns[-1]
        assert (
            sum(opt.endswith(":create") for step in cluster.sruns for opt in step) == 2
        )
        await a.aclose()
        await b.aclose()

    asyncio.run(scenario())


def test_unusable_named_root_falls_back_once_and_never_retries_code(
    cluster: _Cluster, work: Path
) -> None:
    cluster.pyxis_scope = "global"
    e = cluster.executor(reuse_container=True, image="docker://test@sha256:" + "a" * 64)
    for _ in range(2):
        result, _, _ = _run(e, _job(work, "echo ran >> count; exit 7"))
        assert result.exit_code == 7
    assert (work / "count").read_text().splitlines() == ["ran", "ran"]
    assert len(cluster.sruns) == 4
    assert all("--container-readonly" not in step for step in cluster.sruns[-2:])


def test_shared_root_must_actually_be_readonly(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(os, "statvfs", lambda _: SimpleNamespace(f_flag=0))
    with pytest.raises(ValueError, match="writable shared"):
        slurm_worker.prepare({"readonly_root": True})


def test_development_cache_is_private_and_expires(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    image = tmp_path / "dev.sqsh"
    image.write_bytes(b"one")
    e = cluster.executor(image=str(image), reuse_cuda_cache=True)

    def job(script, **kw):
        result, output, _ = _run(
            e, _job(work, 'set -e; d="$HOME/.nv/ComputeCache"; ' + script, **kw)
        )
        assert result.exit_code == 0, output

    job('mkdir -p "$d"; echo data > "$d/file"; touch "$HOME/private"')
    job('test ! -e "$HOME/private"; grep -qx data "$d/file"; touch "$d/next"')
    assert _run(e, _job(work, 'rm -rf "$HOME/.nv"; exit 9'))[0].exit_code == 9
    job('test -f "$d/next"')
    assert (
        _run(e, _evaluation(work, tmp_path, 'test ! -d "$HOME/.nv"'))[0].exit_code == 0
    )
    other = cluster.executor(image=str(image), reuse_cuda_cache=True)
    assert _run(other, _job(work, 'test ! -d "$HOME/.nv"'))[0].exit_code == 0
    job('test ! -d "$d"', mounts=(MountSpec(image, "/opt/test"),))
    (cluster.root / "bin" / "nvcc").write_text('#!/bin/sh\necho "release 13.4"\n')
    job('test ! -d "$d"')
    image.write_bytes(b"two")
    job('test ! -d "$d"')
    asyncio.run(e.aclose())
    asyncio.run(other.aclose())
    assert not list((cluster.remote / "mirror").iterdir())


@pytest.mark.parametrize(
    "poison",
    [
        'ln -s /tmp "$HOME/.nv"',
        'mkdir "$HOME/.nv"; ln -s /tmp "$d"',
        'mkdir -p "$d"; ln -s /etc/passwd "$d/bad"',
        'mkdir -p "$d"; mkfifo "$d/bad"',
        'mkdir -p "$d"; truncate -s 2G "$d/bad"',
    ],
)
def test_unsafe_cuda_cache_is_ignored(
    cluster: _Cluster, work: Path, poison: str
) -> None:
    e = cluster.executor(
        reuse_cuda_cache=True, image="docker://test@sha256:" + "1" * 64
    )
    assert (
        _run(e, _job(work, 'd="$HOME/.nv/ComputeCache"; ' + poison))[0].exit_code == 0
    )
    assert e._cuda_seed is None
    assert _run(e, _job(work, 'test ! -e "$HOME/.nv"'))[0].exit_code == 0


def test_slot_release_wakes_another_broker_before_slurm_poll(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    async def scenario():
        a, b = (cluster.executor(squeue_poll_interval_s=15) for _ in range(2))
        gate = tmp_path / "go"
        first = asyncio.create_task(a.execute(_job(work, _gated(gate))))
        await _until(lambda: len(cluster.jobs) == 1)
        ready = asyncio.Event()
        hooks = ExecHooks(on_status=lambda s: ready.set() if s.position else None)
        second = asyncio.create_task(
            b.execute(_job(work, "true", exec_id="other"), hooks)
        )
        await asyncio.wait_for(ready.wait(), timeout=5)
        gate.touch()
        assert (await first).exit_code == 0
        assert (await asyncio.wait_for(second, timeout=4)).exit_code == 0
        await a.aclose()
        await b.aclose()

    asyncio.run(scenario())


def test_only_submit_reuses_a_matching_passing_fast_check(
    cluster: _Cluster, work: Path, tmp_path: Path
) -> None:
    e = cluster.executor(
        image="docker://kda@sha256:" + "a" * 64, reuse_submit_check=True
    )
    (work / "solution").mkdir()
    (work / "solution/kernel.py").write_text("import helper")
    header = work / "solution/k.cuh"
    header.write_text("old")
    (work / "scripts").mkdir()
    (work / "dataset").mkdir()
    (work / "scripts/bench_kernel.sh").write_text("echo measured; test ! -e fail")
    (work / "dataset/data").write_text("inputs")
    mounts = tuple(MountSpec(work / d, WORK + "/" + d) for d in ("scripts", "dataset"))

    def bench(flag="--fast", rc=0):
        r, out, _ = _run(
            e,
            ExecRequest(
                exec_id="advisory",
                work_dir=work,
                mounts=mounts,
                argv=("bash", "scripts/bench_kernel.sh", "solution/kernel.py", flag),
            ),
        )
        assert r.exit_code == rc
        return bool(r.attempts), out["err"]

    assert bench()[0] and bench()[0]  # explicit reruns always run
    (work / "benchmark.csv").write_text("an advisory row")
    (work / ".kda_job.json").write_text("next invocation")
    ran, err = bench("--submit-check")
    assert not ran and "Reusing passing" in err
    assert bench("--submit-check")[0]  # consumed
    bench()
    header.write_text("new")
    assert bench("--submit-check")[0]
    bench()
    (work / "dataset/data").write_text("changed")
    assert bench("--submit-check")[0]
    bench()
    (work / "fail").touch()
    bench(rc=1)
    (work / "fail").unlink()
    assert bench("--submit-check")[0]
    assert not cluster.leftovers()


def test_early_prewarm_needs_spare_capacity_and_keeps_judge_cache_separate(
    cluster: _Cluster,
    work: Path,
    tmp_path: Path,
    judge: Callable[..., _Judge],
) -> None:
    from kda.judge.server import build_server

    check = judge(prewarm=True)
    image = "docker://kda@sha256:" + "b" * 64
    config = {
        "image": image,
        "prewarm_on_idle": True,
        "reuse_container": True,
        "reuse_cuda_cache": True,
    }
    directory = tmp_path / "judge"

    def startup():
        server = build_server(
            submissions_dir=tmp_path / "drops",
            results_dir=tmp_path / "scores",
            work_root=directory,
            ledger=tmp_path / "ledger.csv",
            per_workload_dir=tmp_path / "per",
            task_dir=tmp_path / "tasks/toy",
            backend="slurm",
            executor=cluster.executor(**config),
        )

        deadline = time.monotonic() + 10

        def stop():
            assert time.monotonic() < deadline
            if server._futures:
                server.wait_idle(5)
                return True
            return False

        server.serve(interval=0.01, should_stop=stop)

    startup()
    assert not cluster.sallocs and not cluster.sruns
    broker = cluster.executor(image=image)
    assert _run(broker, _job(work, "true"))[0].exit_code == 0
    startup()
    assert len(cluster.sallocs) == 1 and len(cluster.sruns) == 2
    assert list((directory / ".prewarm-cache").rglob(".ready"))
    assert check("s1", **config).rows[0]["warm"]
    assert len(cluster.sruns) == 3
    assert all("--container-readonly" not in step for step in cluster.sruns)
    asyncio.run(broker.aclose())


def test_cancel_during_image_setup_closes_the_lease(
    cluster: _Cluster, work: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario():
        executor = cluster.executor(
            image="docker://test@sha256:" + "b" * 64, reuse_container=True
        )
        original = executor._check
        creating = asyncio.Event()

        async def slow_setup(what, argv, **kwargs):
            if what == "prepare the Pyxis root":
                creating.set()
                await asyncio.Event().wait()
            return await original(what, argv, **kwargs)

        monkeypatch.setattr(executor, "_check", slow_setup)
        leases = []
        job = asyncio.create_task(
            executor.execute(_job(work, "false"), ExecHooks(on_attempt=leases.append))
        )
        await asyncio.wait_for(creating.wait(), 5)
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job
        assert len(leases) == 1 and leases[0].outcome == "cancelled"
        assert leases[0].started_at is None
        assert any(
            c[:4] == ["scontrol", "-o", "show", "step"] for c in cluster.commands
        )
        monkeypatch.setattr(executor, "_check", original)
        assert (await executor.execute(_job(work, "true"))).exit_code == 0
        await executor.aclose()

    asyncio.run(scenario())
