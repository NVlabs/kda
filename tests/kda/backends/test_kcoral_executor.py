# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :class:`KcoralExecutor` and :mod:`kda.backends.kcoral_worker`.

Covers:
- Pure unit tests (runnable without ``kcoral`` installed via stub Client/Program):
  config validation, missing-extra error, clock-lock refusal, health capacity,
  server-side time limits, concurrency, heartbeat & cancellation detachment, env
  sanitization, upload filtering (git/secrets/caches/dangling symlinks), and safe
  diff-only write-back.
- Real ``kcoral.runtime.engine`` CPU execution tests (auto-skipped only if
  ``kcoral`` is absent): end-to-end agent jobs, remote datasets linking, Judge
  ``resources_dir`` RO enforcement + ``PYTHONPATH`` prepend, hardware provenance,
  and prewarm caches that travel with each evaluation.
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import os
import pickle
import subprocess
import sys
import tarfile
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import pytest

from kda.backends import kcoral as kcoral_mod
from kda.backends import kcoral_worker
from kda.backends.executor import (
    ExecHooks,
    ExecRequest,
    ExecutorCapacityError,
    ExecutorConfigError,
    ExecutorError,
    GpuExecutor,
    LeaseAttempt,
    MountSpec,
    QueueUpdate,
)
from kda.backends.jobs import snapshot_workspace
from kda.backends.kcoral import KcoralExecutor
from kda.judge.evaluator import SubmissionSpec
from kda.judge.runner import EvaluationError, JudgeRunner
from kda.tasks.loader import load_task_toml

URL = "http://kcoral-test:8000"
HAS_KCORAL = importlib.util.find_spec("kcoral") is not None

# The fields of KCoral's real HealthResponse; there is no maximum timeout among them.
HEALTH: dict[str, Any] = {
    "status": "ok",
    "instance_id": "3a0e",
    "started_at": "2026-11-29T00:20:22.183Z",
    "gpu_count": 2,
    "load": {"request_capacity": 16, "requests_in_progress": 0, "requests_waiting": 0},
    "target": {"arch": "sm_103a"},
    "versions": {"torch": "2.9.1", "cuda": "13.0"},
}
IDENTITY = "kcoral:instance=3a0e;arch=sm_103a;cuda=13.0;torch=2.9.1;sandbox=bubblewrap"


class _ServerError(RuntimeError):
    """Shaped like ``kcoral.KCoralError`` for a 504 answer."""

    kind = "timeout"


# ---------------------------------------------------------------- Stub KCoral


@dataclass
class _StubProgram:
    files: dict[str, bytes] = field(default_factory=dict)
    modules: list[str] = field(default_factory=list)
    run_args: list[Any] = field(default_factory=list)
    returned_keys: list[str] = field(default_factory=list)

    def upload_file(self, *, blob: bytes, path: str) -> str:
        if path in self.files:
            raise ValueError(f"duplicate upload path: {path}")
        self.files[path] = bytes(blob)
        return path

    def upload(self, *, kind: str, source: str) -> str:
        assert kind == "module"
        self.modules.append(source)
        return "mod_0"

    def get_function(self, *, module: str, name: str) -> str:
        return f"{module}.{name}"

    def run(self, *, fn: str, args: list[Any]) -> str:
        self.run_args = list(args)
        return "run_0"

    def return_(self, *, key: str, value: str) -> None:
        self.returned_keys.append(key)

    def return_folder(self, *, key: str, path: str) -> None:
        self.returned_keys.append(f"folder:{key}:{path}")


@dataclass
class _StubFolder:
    files: dict[str, bytes]


@dataclass
class _StubResult:
    status: str = "COMPLETED"
    results: dict[str, Any] = field(default_factory=dict)
    stdout: str = ""
    stderr: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    error: dict[str, Any] | None = None
    gpu_ids: tuple[int, ...] = (0,)


class _StubClient:
    def __init__(
        self,
        *,
        health_body: dict[str, Any] | None = None,
        result: _StubResult | None = None,
        error: Exception | None = None,
        health_error: Exception | None = None,
        on_execute: Any = None,
    ) -> None:
        self.health_body = health_body or HEALTH
        self.result = result
        self.error = error
        self.health_error = health_error
        self.on_execute = on_execute
        self.programs: list[_StubProgram] = []
        self.options: list[dict[str, Any]] = []
        self.request_ids: list[str] = []

    def __call__(self, url: str, request_id: str | None = None) -> _StubClient:
        assert url == URL
        if request_id is not None:
            self.request_ids.append(request_id)
        return self

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def health(self) -> dict[str, Any]:
        if self.health_error is not None:
            raise self.health_error
        return dict(self.health_body)

    def execute(self, program: _StubProgram, **options: Any) -> _StubResult:
        self.programs.append(program)
        self.options.append(options)
        if self.on_execute is not None:
            return _sandboxed(self.on_execute(program, options))
        if self.error is not None:
            raise self.error
        assert self.result is not None
        return _sandboxed(self.result)


def _sandboxed(result: _StubResult) -> _StubResult:
    """A stub result as a server running its sandbox reports it, unless it says otherwise."""
    outcome = result.results.get("outcome")
    if isinstance(outcome, dict):
        outcome.setdefault("sandboxed", True)
    return result


def _patch_stub(monkeypatch: pytest.MonkeyPatch, client: _StubClient) -> None:
    monkeypatch.setattr(kcoral_mod, "_connect", client)
    monkeypatch.setattr(kcoral_mod, "_new_program", _StubProgram)


# ---------------------------------------------------------------- Unit tests


def test_kcoral_executor_protocol_and_config_validation() -> None:
    executor = KcoralExecutor(URL + "/")
    assert isinstance(executor, GpuExecutor)
    assert executor.backend == "kcoral"
    assert executor.url == URL
    assert executor.capacity is None
    asyncio.run(executor.aclose())

    with pytest.raises(ExecutorConfigError, match="http://"):
        KcoralExecutor("ftp://bad-scheme")
    with pytest.raises(ExecutorConfigError, match="max_concurrent"):
        KcoralExecutor(URL, max_concurrent=0)


def test_missing_kcoral_extra_raises_executor_config_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "kcoral", None)
    monkeypatch.setitem(sys.modules, "kcoral.client", None)
    executor = KcoralExecutor(URL)
    req = ExecRequest(exec_id="j1", work_dir=tmp_path, argv=("echo", "hi"))
    try:
        with pytest.raises(ExecutorConfigError, match="uv sync --extra kcoral"):
            asyncio.run(executor.execute(req))
    finally:
        asyncio.run(executor.aclose())


def test_clock_lock_and_capacity_refusals(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _StubClient()
    _patch_stub(monkeypatch, client)
    executor = KcoralExecutor(URL)

    try:
        # 1) --lock-clock refused with exit 4 & clock_answered=True
        res_clock = asyncio.run(
            executor.execute(
                ExecRequest(
                    exec_id="c1",
                    work_dir=tmp_path,
                    argv=("true",),
                    lock_clock_mhz=1800,
                )
            )
        )
        assert res_clock.exit_code == 4
        assert res_clock.clock_answered is True
        assert not client.programs

        # 2) Requested GPUs exceed server capacity -> exit 2
        res_gpu = asyncio.run(
            executor.execute(
                ExecRequest(exec_id="c2", work_dir=tmp_path, argv=("true",), gpus=4)
            )
        )
        assert res_gpu.exit_code == 2
        assert executor.capacity == 2
        assert "2 GPU(s)" in (res_gpu.error_note or "")
    finally:
        asyncio.run(executor.aclose())


def test_upload_skips_private_state_dangling_symlinks_and_writes_diff_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    work = tmp_path / "work"
    (work / "solution").mkdir(parents=True)
    (work / "solution/kernel.py").write_text("def run(): return 1\n", encoding="utf-8")
    (work / "scripts").mkdir()
    script = work / "scripts/run.sh"
    script.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    script.chmod(0o755)
    (work / ".kda_job.json").write_text('{"job_id": "j-1"}\n', encoding="utf-8")

    # Things that MUST NOT be uploaded:
    (work / ".git").mkdir()
    (work / ".git/HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (work / ".runs").mkdir()
    (work / ".runs/state.json").write_text("{}\n", encoding="utf-8")
    (work / ".cache").mkdir()
    (work / ".cache/blob").write_bytes(b"cached")
    (work / "__pycache__").mkdir()
    (work / "__pycache__/kernel.cpython-312.pyc").write_bytes(b"pyc")
    (work / ".claude.json").write_text('{"secret": 1}\n', encoding="utf-8")
    (work / "private.key").write_text("SECRET\n", encoding="utf-8")
    # Dangling symlink (typical on GPU-less hosts where local datasets aren't fetched).
    (work / "dataset").mkdir()
    (work / "dataset/datasets").symlink_to(tmp_path / "nonexistent-datasets")

    # Read-only mounted skill inside work_mount MUST be uploaded.
    skill_dir = tmp_path / "skills/sm100-hardware"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("# Hardware\n", encoding="utf-8")

    def on_execute(program: _StubProgram, options: dict[str, Any]) -> _StubResult:
        # Simulate local concurrent edit to solution/kernel.py while remote ran.
        (work / "solution/kernel.py").write_text(
            "def run(): return 99\n", encoding="utf-8"
        )
        return _StubResult(
            stdout="hello out\n",
            stderr="hello err\n",
            gpu_ids=(1,),
            results={
                "outcome": {
                    "returncode": 0,
                    "timed_out": False,
                    "executable": ["bin/tool"],
                    "provenance": {
                        "gpu_model": "NVIDIA B300",
                        "driver_version": "580.95",
                        "cuda_version": "13.2",
                    },
                },
                "artifacts": _StubFolder(
                    files={
                        "bench_results/out.jsonl": b'{"ok": true}\n',
                        "bin/tool": b"#!/bin/sh\necho tool\n",
                        # Should NOT overwrite locally edited solution/kernel.py!
                        "solution/kernel.py": b"def run(): return 2\n",
                    }
                ),
            },
        )

    client = _StubClient(on_execute=on_execute)
    _patch_stub(monkeypatch, client)

    statuses: list[QueueUpdate] = []
    outputs: list[tuple[str, str]] = []
    hooks = ExecHooks(
        on_status=statuses.append,
        on_output=lambda stream, data: outputs.append((stream, data)),
    )

    executor = KcoralExecutor(URL, remote_datasets_dir="/remote/datasets")
    req = ExecRequest(
        exec_id="j-1",
        work_dir=work,
        mounts=(
            MountSpec(
                source=skill_dir,
                target="/workspace/repo/.claude/skills/sm100-hardware",
                read_only=True,
            ),
        ),
        argv=("bash", "scripts/run.sh"),
        env={"KEEP_ME": "yes", "OPENAI_API_KEY": "secret", "CUDA_VISIBLE_DEVICES": "9"},
    )
    try:
        res = asyncio.run(executor.execute(req, hooks))
    finally:
        asyncio.run(executor.aclose())

    assert res.exit_code == 0
    assert res.provenance is not None
    assert res.provenance.runtime_digest == IDENTITY
    assert res.provenance.gpu_model == "NVIDIA B300"
    assert res.provenance.driver_version == "580.95"
    assert res.provenance.cuda_version == "13.2"
    assert outputs == [("out", "hello out\n"), ("err", "hello err\n")]

    prog = client.programs[0]
    assert set(prog.files) == {
        "work/.claude/skills/sm100-hardware/SKILL.md",
        "work/.kda_job.json",
        "work/scripts/run.sh",
        "work/solution/kernel.py",
    }
    # Sanitized env, the agent's USER, and an auto-detected dangling dataset/datasets binding.
    sent_env = prog.run_args[2]
    assert sent_env == {"KEEP_ME": "yes", "USER": "agent"}
    sent_binding = prog.run_args[10]
    assert sent_binding["target_rel"] == "dataset/datasets"
    assert sent_binding["remote_datasets_dir"] == "/remote/datasets"

    # Diff-only artifact write-back: new files written, executable preserved,
    # locally modified file NOT clobbered.
    assert (work / "bench_results/out.jsonl").read_text() == '{"ok": true}\n'
    assert (work / "bin/tool").stat().st_mode & 0o100
    assert (work / "solution/kernel.py").read_text() == "def run(): return 99\n"
    assert any("kept local solution/kernel.py" in (u.note or "") for u in statuses)


def test_heartbeats_and_cancellation_detaches_without_writing_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gate = threading.Event()
    started = threading.Event()
    work = tmp_path / "work"
    work.mkdir()
    (work / "a.txt").write_text("v1", encoding="utf-8")

    def slow_execute(program: _StubProgram, options: dict[str, Any]) -> _StubResult:
        started.set()
        gate.wait(timeout=5.0)
        return _StubResult(
            results={
                "outcome": {"returncode": 0, "timed_out": False, "executable": []},
                "artifacts": _StubFolder(files={"late.txt": b"should not land"}),
            }
        )

    client = _StubClient(on_execute=slow_execute)
    _patch_stub(monkeypatch, client)

    statuses: list[QueueUpdate] = []
    attempts: list[LeaseAttempt] = []
    executor = KcoralExecutor(URL, heartbeat_s=0.05)

    async def scenario() -> Any:
        task = asyncio.create_task(
            executor.execute(
                ExecRequest(exec_id="hb", work_dir=work, argv=("sleep", "5")),
                ExecHooks(on_status=statuses.append, on_attempt=attempts.append),
            )
        )
        while not started.is_set():
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.14)
        task.cancel()
        res = await task
        gate.set()
        await asyncio.sleep(0.05)
        return res

    try:
        res = asyncio.run(scenario())
    finally:
        asyncio.run(executor.aclose())

    assert res.cancelled is True
    assert res.exit_code == 130
    assert tuple(attempts) == res.attempts and res.attempts[0].outcome == "cancelled"
    assert any("still running on KCoral" in (u.note or "") for u in statuses)
    assert not (work / "late.txt").exists()
    # The API cannot cancel: the note says so and names the request for the operator.
    (request_id,) = client.request_ids
    assert str(uuid.UUID(request_id)) == request_id
    assert f"cannot cancel request {request_id}" in (res.error_note or "")
    assert statuses[-1].kcoral_status == "ABANDONED"


def test_cancelled_jobs_never_starve_later_requests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Health checks and uploads must still run while four requests are blocked."""
    hold = threading.Event()
    held: list[str] = []
    work = tmp_path / "work"
    work.mkdir()

    def execute(program: _StubProgram, options: dict[str, Any]) -> _StubResult:
        if program.run_args[0] == ["hold"]:
            held.append("x")
            hold.wait(timeout=10.0)
        return _StubResult(results={"outcome": {"returncode": 0, "executable": []}})

    client = _StubClient(on_execute=execute)
    _patch_stub(monkeypatch, client)
    executor = KcoralExecutor(URL)

    async def run(argv: str, statuses: list[Any]) -> Any:
        return await executor.execute(
            ExecRequest(exec_id=argv, work_dir=work, argv=(argv,)),
            ExecHooks(on_status=lambda u: statuses.append(u.kcoral_status)),
        )

    async def scenario() -> None:
        stuck = [asyncio.create_task(run("hold", [])) for _ in range(4)]
        async with asyncio.timeout(5):
            while len(held) < 4:
                await asyncio.sleep(0.01)
        # All four slots are taken: a fifth request says that it waits ...
        statuses: list[Any] = []
        fifth = asyncio.create_task(run("true", statuses))
        async with asyncio.timeout(2):
            while "WAITING" not in statuses:
                await asyncio.sleep(0.01)
        assert "SUBMITTED" not in statuses
        # ... and cancelling the others frees their slots although their threads hang.
        for task in stuck:
            task.cancel()
        results = await asyncio.gather(*stuck)
        assert all(result.cancelled for result in results)
        assert (await asyncio.wait_for(fifth, 2)).exit_code == 0

    try:
        asyncio.run(scenario())
    finally:
        hold.set()


def test_server_side_time_limit_is_reported_and_then_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _StubClient(error=_ServerError("execution timed out"))
    _patch_stub(monkeypatch, client)
    executor = KcoralExecutor(URL)
    statuses: list[QueueUpdate] = []

    def run(timeout_s: float) -> Any:
        request = ExecRequest(
            exec_id="long", work_dir=tmp_path, argv=("x",), timeout_s=timeout_s
        )
        return asyncio.run(
            executor.execute(request, ExecHooks(on_status=statuses.append))
        )

    # The worker enforces the request's own limit, so the server is asked for more and
    # its 504 can only mean a lower --max-timeout-seconds: never "the job timed out".
    with pytest.raises(ExecutorCapacityError, match="--max-timeout-seconds 1920"):
        run(1800.0)
    assert client.options[0]["timeout_seconds"] == 1800.0 + kcoral_mod._OVERHEAD_S
    assert client.programs[0].run_args[11] == 1800.0
    notes = [u.note or "" for u in statuses]
    assert any("silently clamps" in note for note in notes)
    assert any("server's own time limit" in note for note in notes)

    # Once seen, the same server instance refuses what cannot fit before running it.
    with pytest.raises(ExecutorCapacityError, match="was not run"):
        run(1800.0)
    assert len(client.programs) == 1

    # A restarted server may have a higher maximum.
    client.health_body = {**HEALTH, "instance_id": "restarted"}
    with pytest.raises(ExecutorCapacityError, match="server's own time limit"):
        run(1800.0)
    assert len(client.programs) == 2


@pytest.mark.skipif(not HAS_KCORAL, reason="optional 'kcoral' extra not installed")
def test_real_kcoral_client_reports_the_server_side_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The real client against a faked transport answering as the real server does."""
    import httpx
    from kcoral.client import http as kcoral_http
    from kcoral.protocol import parse_multipart

    request_ids: list[str] = []
    options: list[dict[str, Any]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json=HEALTH)
        request_ids.append(request.headers["X-Request-ID"])
        for part in parse_multipart(request.headers["content-type"], request.read()):
            if part.name == "program":
                options.append(json.loads(part.data)["options"])
        error = {"kind": "timeout", "message": "execution timed out"}
        return httpx.Response(504, json={"status": "ERROR", "error": error})

    real_client = httpx.Client
    monkeypatch.setattr(
        kcoral_http.httpx,
        "Client",
        lambda **kw: real_client(transport=httpx.MockTransport(answer), **kw),
    )
    request = ExecRequest(
        exec_id="j", work_dir=tmp_path, argv=("true",), timeout_s=1800.0
    )
    with pytest.raises(ExecutorCapacityError, match="server's own time limit"):
        asyncio.run(KcoralExecutor(URL).execute(request))
    assert [str(uuid.UUID(request_id)) for request_id in request_ids] == request_ids
    assert options[0]["timeout_seconds"] == 1800.0 + kcoral_mod._OVERHEAD_S


def test_unidentified_server_is_marked_unverified(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _StubClient(
        health_body={"status": "ok", "gpu_count": 1},
        result=_StubResult(results={"outcome": {"returncode": 0, "executable": []}}),
    )
    _patch_stub(monkeypatch, client)
    res = asyncio.run(
        KcoralExecutor(URL).execute(
            ExecRequest(exec_id="j", work_dir=tmp_path, argv=("true",))
        )
    )
    assert res.provenance is not None
    assert (
        res.provenance.runtime_digest == f"kcoral:unverified:{URL};sandbox=bubblewrap"
    )


# ------------------------------------------------ Real KCoral CPU engine tests


_KCORAL_SUBPROCESS_ENGINE = """
import pickle, sys
from pathlib import Path
from kcoral.protocol import parse_program
from kcoral.runtime.engine import execute
from kcoral.runtime.lease import NoopLease
from kcoral.runtime.python import CPURuntime

instructions, blobs = pickle.load(sys.stdin.buffer)
program = parse_program({"instructions": instructions})
program.blob_bytes = blobs
outcome = execute(program, CPURuntime(), NoopLease(), workspace_dir=".")
Path("outcome.pickle").write_bytes(pickle.dumps(outcome))
"""


class _RealEngineClient:
    """Runs KCoral's real Program validator and CPURuntime engine in a child process."""

    def __init__(self, root: Path, worker_env: dict[str, str] | None = None) -> None:
        self.root = root
        self.worker_env = dict(worker_env or {})
        self.calls: list[dict[str, Any]] = []
        self.max_timeout_seconds = 900.0
        # The engine runs here, not in bubblewrap; the server it stands for does.
        self.sandboxed = True

    def __call__(self, url: str, request_id: str | None = None) -> _RealEngineClient:
        assert url == URL
        return self

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def health(self) -> dict[str, Any]:
        return HEALTH

    def execute(self, program: Any, **options: Any) -> Any:
        from kcoral.client.result import _parse_program_result

        self.calls.append(options)
        sandbox = Path(tempfile.mkdtemp(dir=self.root))
        try:
            subprocess.run(
                [sys.executable, "-c", _KCORAL_SUBPROCESS_ENGINE],
                input=pickle.dumps((program.instructions, program._blobs)),
                cwd=sandbox,
                capture_output=True,
                check=True,
                env={**os.environ, **self.worker_env},
                timeout=min(options["timeout_seconds"], self.max_timeout_seconds),
            )
        except subprocess.TimeoutExpired as exc:
            raise _ServerError("execution timed out") from exc
        outcome = pickle.loads((sandbox / "outcome.pickle").read_bytes())
        if "outcome" in outcome.results:
            # Results travel encoded: an object's fields are {"type", "value"} each.
            fields = outcome.results["outcome"]["value"]
            fields["sandboxed"] = {"type": "boolean", "value": self.sandboxed}
        body: dict[str, Any] = {
            "status": outcome.status,
            "results": outcome.results,
            "stdout": outcome.stdout,
            "stderr": outcome.stderr,
            "request_id": sandbox.name,
            "queue_ms": 0,
            "elapsed_ms": 0,
            "lease_wait_ms": 0,
            "lease_held_ms": 0,
            "gpu_ids": [0],
            "gpu_count": 1,
        }
        if outcome.error is not None:
            body["error"] = outcome.error
        return _parse_program_result(body, outcome.binary_parts)


@pytest.mark.skipif(not HAS_KCORAL, reason="optional 'kcoral' extra not installed")
def test_real_kcoral_engine_agent_job_and_remote_datasets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    worker_root = tmp_path / "worker"
    worker_root.mkdir()
    remote_datasets = tmp_path / "remote_datasets"
    (remote_datasets / "demo-ds").mkdir(parents=True)
    (remote_datasets / "demo-ds/data.txt").write_text(
        "remote-payload\n", encoding="utf-8"
    )

    fake_client = _RealEngineClient(worker_root)
    monkeypatch.setattr(kcoral_mod, "_connect", fake_client)

    work = tmp_path / "work"
    (work / "solution").mkdir(parents=True)
    (work / "solution/run.py").write_text(
        """
import os, pathlib, sys
root = pathlib.Path(sys.argv[1])
ds_text = (root / "dataset/datasets/demo-ds/data.txt").read_text().strip()
print(f"ds={ds_text} cwd={pathlib.Path.cwd().name}")
out = root / "bench_results/out.jsonl"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(f'{{"ds": "{ds_text}"}}\\n')
""",
        encoding="utf-8",
    )
    (work / "dataset").mkdir()
    (work / "dataset/datasets").symlink_to(tmp_path / "dangling-local-datasets")

    outputs: list[tuple[str, str]] = []
    executor = KcoralExecutor(URL, remote_datasets_dir=str(remote_datasets))
    req = ExecRequest(
        exec_id="real-agent",
        work_dir=work,
        cwd="solution",
        argv=(sys.executable, "run.py", "/workspace/repo"),
    )
    try:
        res = asyncio.run(
            executor.execute(
                req,
                ExecHooks(on_output=lambda s, d: outputs.append((s, d))),
            )
        )
    finally:
        asyncio.run(executor.aclose())

    assert res.exit_code == 0, outputs
    assert any("ds=remote-payload cwd=solution" in d for s, d in outputs if s == "out")
    assert (
        work / "bench_results/out.jsonl"
    ).read_text() == '{"ds": "remote-payload"}\n'
    assert res.provenance is not None
    assert res.provenance.runtime_digest == IDENTITY
    assert res.attempts[0].gpus == ("0",)


_EVAL_PRELUDE = """
import argparse, hashlib, hmac, json, os, pathlib, secrets, sys, time
p = argparse.ArgumentParser()
p.add_argument("--candidate")
p.add_argument("--prewarm", action="store_true")
args = p.parse_args()
"""


def _judge(
    tmp_path: Path, executor: KcoralExecutor, eval_source: str, *, timeout_s: int = 60
) -> Any:
    """``judge(submission_id, kernel_source)`` over ``executor``, as a judge runs it."""
    task_dir = tmp_path / "tasks/demo"
    task_dir.mkdir(parents=True)
    (task_dir / "TASK.md").write_text("# demo\n")
    (task_dir / "baseline.py").write_text("def run(x): return x\n")
    (task_dir / "eval.py").write_text(_EVAL_PRELUDE + eval_source)
    (task_dir / "task.toml").write_text(
        'name = "demo"\nlanguages = ["cute"]\ndatasets = ["demo-ds"]\n'
        '[eval]\nrunner = "script"\nentry = "eval.py"\nprewarm = true\n'
        f"timeout_s = {timeout_s}\n[size_policy]\nall_large = true\n"
    )
    manifest = {
        "name": "demo-ds",
        "repo_id": "org/demo-ds",
        "revision": "rev123",
        "folder": "demo-ds",
        "files": {"shard.bin": {"sha256": "0" * 64, "size": 3}},
    }
    (task_dir / "manifest.json").write_text(json.dumps(manifest))
    harness = tmp_path / "harness"
    harness.mkdir()
    (harness / "__init__.py").write_text("")
    (harness / "sentinel.py").write_text("TRUSTED_TAG = 'snapshot-harness'\n")
    task = load_task_toml(task_dir)
    runner = JudgeRunner(executor, work_root=tmp_path / "judge", harness_root=harness)

    def judge(submission_id: str, source: str) -> Any:
        candidate = tmp_path / submission_id
        (candidate / "solution").mkdir(parents=True)
        (candidate / "solution/kernel.py").write_text(source)
        statuses: list[QueueUpdate] = []
        with runner.status_listener(statuses.append):
            result = runner(
                candidate, SubmissionSpec(submission_id, task, "solution/kernel.py")
            )
        return result, statuses

    return judge


@pytest.mark.skipif(not HAS_KCORAL, reason="optional 'kcoral' extra not installed")
def test_real_kcoral_engine_judge_resources_ro_pythonpath_and_prewarm_reuse(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    worker_root = tmp_path / "worker"
    worker_root.mkdir()
    worker_tmp = tmp_path / "worker_tmp"
    worker_tmp.mkdir()
    prewarm_counter = tmp_path / "prewarm_count.txt"
    remote_datasets = tmp_path / "remote_datasets"
    (remote_datasets / "demo-ds").mkdir(parents=True)
    (remote_datasets / "demo-ds/.ready").write_text("rev123\n", encoding="utf-8")
    (remote_datasets / "demo-ds/shard.bin").write_bytes(b"abc")

    extra_site = tmp_path / "worker_extra_site"
    extra_site.mkdir()
    (extra_site / "worker_pkg.py").write_text(
        "MARKER = 'from-worker'\n", encoding="utf-8"
    )

    fake_client = _RealEngineClient(
        worker_root,
        worker_env={"PYTHONPATH": str(extra_site), "TMPDIR": str(worker_tmp)},
    )
    monkeypatch.setattr(kcoral_mod, "_connect", fake_client)

    eval_source = f"""
import worker_pkg
from kda.harness.sentinel import TRUSTED_TAG

if args.prewarm:
    assert "BENCH_INPUT_SECRET" not in os.environ
    assert (pathlib.Path.home() / ".cache/arch").read_text() == "sm_103a"
    time.sleep(2.5)  # longer than the whole evaluation may take
    cnt_path = pathlib.Path({str(prewarm_counter)!r})
    n = int(cnt_path.read_text()) if cnt_path.exists() else 0
    cnt_path.write_text(str(n + 1))
    cache_dir = pathlib.Path(os.environ["HOME"]) / ".cache/flashinfer"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "cubin.txt").write_text("prewarmed-cubin")
    os.utime(cache_dir / "cubin.txt", ns=(10**18, 1_797_912_469_029_168_327))
    raise SystemExit(0)

repo_root = pathlib.Path(os.environ["BENCH_REPO_ROOT"])
# Verify resources dir is read-only (writing into it must raise PermissionError).
ro_blocked = False
try:
    (repo_root / "task/tamper.txt").write_text("bad")
except PermissionError:
    ro_blocked = True

ds_bytes = (repo_root / "datasets/demo-ds/shard.bin").read_bytes().decode()
cubin_path = pathlib.Path(os.environ["HOME"]) / ".cache/flashinfer/cubin.txt"
assert cubin_path.stat().st_mtime_ns == 1_797_912_469_029_168_327  # Ninja checks ns
cubin = cubin_path.read_text()
# Candidate mutating its private HOME copy must not taint worker prewarm cache.
cubin_path.write_text("mutated")

digest = hashlib.sha256()
for path in sorted(p for p in repo_root.rglob("*") if p.is_file()):
    digest.update(path.relative_to(repo_root).as_posix().encode() + b"\\0")
    digest.update(path.read_bytes() + b"\\0")
body = {{
    "benchmarks_sha": digest.hexdigest(),
    "nonce": secrets.token_hex(8),
    "workload_count": 1,
    "rows": [{{
        "trusted": TRUSTED_TAG,
        "worker_pkg": worker_pkg.MARKER,
        "ro_blocked": ro_blocked,
        "ds": ds_bytes,
        "cubin": cubin,
        "candidate": pathlib.Path(args.candidate).read_text().strip(),
        "offline": os.environ["FLASHINFER_NO_DOWNLOAD"],
    }}],
}}
payload = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
key = os.environ["BENCH_INPUT_SECRET"].encode()
body["hmac"] = hmac.new(key, payload.encode(), hashlib.sha256).hexdigest()
out = pathlib.Path(os.environ["BENCH_OUTPUT_JSONL"])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(body) + "\\n")
"""
    executor = KcoralExecutor(URL, remote_datasets_dir=str(remote_datasets))
    judge = _judge(tmp_path, executor, eval_source, timeout_s=2)
    (tmp_path / "tasks/demo/kcoral_prebuild.py").write_text(
        """
import os
import sys
from pathlib import Path

assert "BENCH_INPUT_SECRET" not in os.environ
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert not os.access(__file__, os.W_OK)
target = Path.home() / ".cache/arch"
target.parent.mkdir(exist_ok=True)
target.write_text(sys.argv[1])
"""
    )
    for submission in ("s1", "s2"):
        result, _ = judge(submission, f"CANDIDATE_{submission}\n")
        assert result.rows == [
            {
                "trusted": "snapshot-harness",
                "worker_pkg": "from-worker",
                "ro_blocked": True,
                "ds": "abc",
                "cubin": "prewarmed-cubin",
                "candidate": f"CANDIDATE_{submission}",
                "offline": "1",
            }
        ]
        assert result.image_digest == IDENTITY
        # Caches (.cache) must never be copied back to eval_dir.
        assert not (tmp_path / "judge" / submission / ".cache").exists()

    # Prewarm ran once across both Judge evaluations, as a request of its own with its
    # own time limit, and its caches stayed here: there is nothing on the server for
    # another job to poison.
    assert prewarm_counter.read_text() == "1"
    assert [call["timeout_seconds"] for call in fake_client.calls] == [
        1800.0 + kcoral_mod._OVERHEAD_S,
        2.0 + kcoral_mod._OVERHEAD_S,
        2.0 + kcoral_mod._OVERHEAD_S,
    ]
    assert list(worker_tmp.iterdir()) == []

    # A restarted server may have other libraries or GPUs.
    monkeypatch.setattr(
        fake_client, "health", lambda: {**HEALTH, "instance_id": "restarted"}
    )
    judge("s3", "CANDIDATE_s3\n")
    assert prewarm_counter.read_text() == "2"


def test_runtime_identity_is_the_running_server_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _StubClient()
    _patch_stub(monkeypatch, client)
    executor = KcoralExecutor(URL)
    assert executor.runtime_identity() == IDENTITY.removesuffix(";sandbox=bubblewrap")
    for changed in ({"instance_id": "restarted"}, {"versions": {"torch": "2.10"}}):
        client.health_body = {**HEALTH, **changed}
        assert executor.runtime_identity() not in (
            None,
            IDENTITY.removesuffix(";sandbox=bubblewrap"),
        )
    client.health_body = {key: HEALTH[key] for key in ("status", "versions")}
    assert executor.runtime_identity() is None
    client.health_error = OSError("connection refused")
    assert executor.runtime_identity() is None


@pytest.mark.parametrize("member", ["../escaped", "/escaped", None])
def test_prewarm_caches_never_reach_outside_the_judges_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, member: str | None
) -> None:
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        if member is not None:
            link = tarfile.TarInfo(".cache")
            link.type, link.linkname = tarfile.SYMTYPE, str(tmp_path)
            tar.addfile(link)
            tar.addfile(tarfile.TarInfo(member), io.BytesIO())
    files = {} if member is None else {kcoral_worker.CACHES_FILE: archive.getvalue()}
    result = _StubResult(
        results={
            "outcome": {"returncode": 0, "executable": []},
            "artifacts": _StubFolder(files=files),
        }
    )
    _patch_stub(monkeypatch, _StubClient(result=result))
    home, resources = tmp_path / "judge/home", tmp_path / "snapshot"
    home.mkdir(parents=True)
    resources.mkdir()
    request = ExecRequest(
        exec_id="prewarm",
        work_dir=home,
        resources_dir=resources,
        build_command=lambda paths: ([paths.python, "eval.py", "--prewarm"], {}),
        collect_artifacts=False,
    )
    with pytest.raises(ExecutorError, match="unusable caches"):
        asyncio.run(KcoralExecutor(URL).execute(request))
    assert list(home.iterdir()) == []
    assert not (home.parent / "escaped").exists()


def test_kcoral_worker_rejects_mismatched_dataset_revision(tmp_path: Path) -> None:
    remote_datasets = tmp_path / "datasets"
    (remote_datasets / "ds1").mkdir(parents=True)
    (remote_datasets / "ds1/.ready").write_text("old-rev\n", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    err = kcoral_worker._bind_datasets(
        {
            "names": ["ds1"],
            "target_rel": "datasets",
            "base": "work",
            "manifests": {"ds1": {"revision": "new-rev"}},
            "remote_datasets_dir": str(remote_datasets),
        },
        work=work,
        resources=None,
        base_env={},
    )
    assert err is not None
    assert "pinned revision new-rev" in err


def test_jobs_without_dataset_names_still_get_the_datasets(tmp_path: Path) -> None:
    repo, datasets, work = (tmp_path / name for name in ("repo", "datasets", "work"))
    (repo / "dataset").mkdir(parents=True)
    (repo / "dataset/datasets").symlink_to(tmp_path / "not-on-this-host")
    (datasets / "ds1").mkdir(parents=True)
    work.mkdir()
    binding = snapshot_workspace(
        repo, tmp_path / "snap", job_id="j-1", backend="kcoral"
    )
    assert binding is not None
    payload = kcoral_mod._collect_upload(
        ExecRequest(
            exec_id="j-1", work_dir=work, argv=("true",), dataset_binding=binding
        ),
        remote_datasets_dir=str(datasets),
    ).dataset_binding
    assert payload is not None
    error = kcoral_worker._bind_datasets(
        payload, work=work, resources=None, base_env={}
    )
    assert error is None
    assert (work / "dataset/datasets/ds1").is_dir()


def test_kcoral_failed_program_result_mapping(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _StubClient(
        result=_StubResult(
            status="FAILED", error={"kind": "runtime", "message": "worker exited"}
        )
    )
    _patch_stub(monkeypatch, client)
    # KCoral's failure, not the command's: never reported as its exit status.
    with pytest.raises(ExecutorError, match="KCoral FAILED: worker exited"):
        asyncio.run(
            KcoralExecutor(URL).execute(
                ExecRequest(exec_id="t2", work_dir=tmp_path, argv=("sleep", "10"))
            )
        )


def test_an_unreachable_server_is_the_backends_failure_not_the_commands(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _patch_stub(monkeypatch, _StubClient(health_error=OSError("connection refused")))
    with pytest.raises(ExecutorError, match="cannot reach KCoral"):
        asyncio.run(
            KcoralExecutor(URL).execute(
                ExecRequest(exec_id="t", work_dir=tmp_path, argv=("true",))
            )
        )


def test_a_dataset_the_server_lacks_is_the_backends_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    missing = "dataset kda-forward is not at revision abc"
    outcome = {"returncode": 2, "executable": [], "setup_error": missing}
    _patch_stub(
        monkeypatch, _StubClient(result=_StubResult(results={"outcome": outcome}))
    )
    attempts: list[LeaseAttempt] = []
    with pytest.raises(ExecutorError, match=missing):
        asyncio.run(
            KcoralExecutor(URL).execute(
                ExecRequest(exec_id="t", work_dir=tmp_path, argv=("true",)),
                ExecHooks(on_attempt=attempts.append),
            )
        )
    # The server took it, and a GPU for it.
    (attempt,) = attempts
    assert (attempt.outcome, attempt.gpus, attempt.exit_code) == ("error", ("0",), None)


def test_a_server_without_its_sandbox_is_never_used_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    outcome = {"returncode": 0, "executable": [], "sandboxed": False}
    client = _StubClient(result=_StubResult(results={"outcome": outcome}))
    _patch_stub(monkeypatch, client)
    executor = KcoralExecutor(URL)
    request = ExecRequest(exec_id="t", work_dir=tmp_path, argv=("true",))
    for _ in range(2):
        with pytest.raises(ExecutorError, match="without its sandbox"):
            asyncio.run(executor.execute(request))
    assert len(client.programs) == 1


@pytest.mark.skipif(not HAS_KCORAL, reason="optional 'kcoral' extra not installed")
def test_real_kcoral_engine_worker_timeout_keeps_output_and_prewarm_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    worker_root = tmp_path / "worker"
    worker_root.mkdir()
    monkeypatch.setattr(kcoral_mod, "_connect", _RealEngineClient(worker_root))

    work = tmp_path / "work"
    work.mkdir()
    executor = KcoralExecutor(URL)
    output: list[str] = []
    res = asyncio.run(
        executor.execute(
            ExecRequest(
                exec_id="to-1",
                work_dir=work,
                argv=("bash", "-c", "echo partial; echo x > made.txt; sleep 10"),
                timeout_s=0.5,
            ),
            ExecHooks(on_output=lambda _stream, text: output.append(text)),
        )
    )
    assert res.exit_code == 124
    assert res.timed_out is True
    assert "partial" in "".join(output)
    assert (work / "made.txt").read_text() == "x\n"

    # An exhausted build budget must not launch the second (GPU) step.
    task = tmp_path / "resources/task"
    task.mkdir(parents=True)
    (task / "kcoral_prebuild.py").write_text("import time; time.sleep(10)")
    marker = tmp_path / "gpu-step"
    result = asyncio.run(
        executor.execute(
            ExecRequest(
                exec_id="build-timeout",
                work_dir=work,
                resources_dir=task.parent,
                argv=(
                    "python",
                    "-c",
                    f"open({str(marker)!r}, 'w').close()",
                    "--prewarm",
                ),
                timeout_s=0.5,
            )
        )
    )
    assert result.timed_out and result.exit_code == 124
    assert not marker.exists()

    # An evaluation whose prewarm fails never runs.
    (tmp_path / "datasets/demo-ds").mkdir(parents=True)
    (tmp_path / "datasets/demo-ds/.ready").write_text("rev123\n")
    executor = KcoralExecutor(URL, remote_datasets_dir=str(tmp_path / "datasets"))
    ran = tmp_path / "ran"
    judge = _judge(
        tmp_path,
        executor,
        "if args.prewarm:\n"
        "    raise SystemExit('no such kernel')\n"
        f"pathlib.Path({str(ran)!r}).touch()\n",
    )
    with pytest.raises(EvaluationError, match="prewarm failed: .*no such kernel"):
        judge("s1", "x = 1\n")
    assert not ran.exists()


def test_kcoral_worker_overrides_inherited_home_for_agent_and_keeps_judge_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    host_home = tmp_path / "host_home"
    host_home.mkdir()
    monkeypatch.setenv("HOME", str(host_home))

    # 1) Agent gpu-run job: HOME stripped from overrides -> worker must override
    #    inherited server HOME with sandbox_root, never touching host_home.
    agent_sandbox = tmp_path / "agent_sandbox"
    agent_sandbox.mkdir()
    monkeypatch.chdir(agent_sandbox)
    agent_outcome = kcoral_worker.execute_sandbox(
        argv=[
            sys.executable,
            "-c",
            (
                "import os, pathlib; "
                "home = pathlib.Path(os.environ['HOME']); "
                "pathlib.Path('seen_home.txt').write_text(str(home)); "
                "(home / '.triton').mkdir(exist_ok=True); "
                "(home / '.triton/probe.txt').write_text('ok')"
            ),
        ],
        cwd="",
        overrides={},
        work_mount="/workspace/repo",
        before={},
        executable=[],
        work_dirs=[],
    )
    assert agent_outcome["returncode"] == 0
    assert (agent_sandbox / "work/seen_home.txt").read_text() == str(
        agent_sandbox.resolve()
    )
    assert (agent_sandbox / ".triton/probe.txt").read_text() == "ok"
    assert not (host_home / ".triton").exists()

    # 2) Judge prewarm & eval runs: HOME passed via WORK_TOKEN -> kept as work,
    #    and cache packing/seeding both use Path(env["HOME"]).
    prewarm_sandbox = tmp_path / "prewarm_sandbox"
    prewarm_sandbox.mkdir()
    monkeypatch.chdir(prewarm_sandbox)
    prewarm_outcome = kcoral_worker.execute_sandbox(
        argv=[
            sys.executable,
            "-c",
            (
                "import os, pathlib; "
                "home = pathlib.Path(os.environ['HOME']); "
                "pathlib.Path('seen_home.txt').write_text(str(home)); "
                "d = home / '.cache/flashinfer'; "
                "d.mkdir(parents=True, exist_ok=True); "
                "(d / 'cubin.txt').write_text('warm')"
            ),
        ],
        cwd="",
        overrides={"HOME": kcoral_worker.WORK_TOKEN},
        work_mount="/workspace/repo",
        before={},
        executable=[],
        work_dirs=[],
        has_resources=True,
        collect_artifacts=False,
        return_caches=True,
    )
    assert prewarm_outcome["returncode"] == 0
    assert (prewarm_sandbox / "work/seen_home.txt").read_text() == str(
        (prewarm_sandbox / "work").resolve()
    )
    packed = prewarm_sandbox / "outputs" / kcoral_worker.CACHES_FILE
    assert packed.is_file()

    eval_sandbox = tmp_path / "eval_sandbox"
    eval_sandbox.mkdir()
    (eval_sandbox / kcoral_worker.CACHES_FILE).write_bytes(packed.read_bytes())
    monkeypatch.chdir(eval_sandbox)
    eval_outcome = kcoral_worker.execute_sandbox(
        argv=[
            sys.executable,
            "-c",
            (
                "import os, pathlib; "
                "home = pathlib.Path(os.environ['HOME']); "
                "val = (home / '.cache/flashinfer/cubin.txt').read_text(); "
                "pathlib.Path('result.txt').write_text(f'{home}|{val}')"
            ),
        ],
        cwd="",
        overrides={"HOME": kcoral_worker.WORK_TOKEN},
        work_mount="/workspace/repo",
        before={},
        executable=[],
        work_dirs=[],
        has_resources=True,
    )
    assert eval_outcome["returncode"] == 0
    assert (
        eval_sandbox / "work/result.txt"
    ).read_text() == f"{(eval_sandbox / 'work').resolve()}|warm"


def test_kcoral_worker_scrubs_server_secrets_and_preserves_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    leaked_secrets = {
        "HF_TOKEN": "hf-secret",
        "KCORAL_NODE_TOKEN": "node-secret",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
        "SLURM_JWT": "jwt-secret",
        "DB_PASSWORD": "db-password",
        "GOOGLE_APPLICATION_CREDENTIALS": "/etc/gcp.json",
    }
    for key, value in leaked_secrets.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("KDA_TEST_BENIGN_VAR", "keep-me")

    dump_env = (
        "import json, os, pathlib; "
        "pathlib.Path('env.json').write_text(json.dumps(dict(os.environ)))"
    )

    # 1) Agent run: all server secrets scrubbed; benign server env kept.
    agent_sandbox = tmp_path / "agent_sandbox"
    agent_sandbox.mkdir()
    monkeypatch.chdir(agent_sandbox)
    agent_outcome = kcoral_worker.execute_sandbox(
        argv=[sys.executable, "-c", dump_env],
        cwd="",
        overrides={},
        work_mount="/workspace/repo",
        before={},
        executable=[],
        work_dirs=[],
    )
    assert agent_outcome["returncode"] == 0
    agent_env = json.loads((agent_sandbox / "work/env.json").read_text())
    for key in leaked_secrets:
        assert key not in agent_env
    assert agent_env["KDA_TEST_BENIGN_VAR"] == "keep-me"

    # 2) Judge run: server secrets scrubbed, but explicit BENCH_INPUT_SECRET preserved.
    judge_sandbox = tmp_path / "judge_sandbox"
    judge_sandbox.mkdir()
    monkeypatch.chdir(judge_sandbox)
    judge_outcome = kcoral_worker.execute_sandbox(
        argv=[sys.executable, "-c", dump_env],
        cwd="",
        overrides={
            "HOME": kcoral_worker.WORK_TOKEN,
            "BENCH_INPUT_SECRET": "eval-hmac-secret",
        },
        work_mount="/workspace/repo",
        before={},
        executable=[],
        work_dirs=[],
        has_resources=True,
    )
    assert judge_outcome["returncode"] == 0
    judge_env = json.loads((judge_sandbox / "work/env.json").read_text())
    for key in leaked_secrets:
        assert key not in judge_env
    assert judge_env["BENCH_INPUT_SECRET"] == "eval-hmac-secret"
    assert judge_env["KDA_TEST_BENIGN_VAR"] == "keep-me"


def test_kcoral_worker_redirects_judge_cache_env_into_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Simulate KCoral bubblewrap setting cache env vars outside HOME.
    monkeypatch.setenv("CUDA_CACHE_PATH", "/work/.kcoral/cuda_cache")
    monkeypatch.setenv("TRITON_CACHE_DIR", "/work/.kcoral/triton")
    monkeypatch.setenv("XDG_CACHE_HOME", "/work/.kcoral/xdg_cache")

    # 1) Agent run (has_resources=False): leaves inherited cache env untouched.
    agent_sandbox = tmp_path / "agent_sandbox"
    agent_sandbox.mkdir()
    monkeypatch.chdir(agent_sandbox)
    agent_outcome = kcoral_worker.execute_sandbox(
        argv=[
            sys.executable,
            "-c",
            (
                "import json, os, pathlib; "
                "pathlib.Path('caches.json').write_text(json.dumps({"
                "'CUDA_CACHE_PATH': os.environ['CUDA_CACHE_PATH'], "
                "'TRITON_CACHE_DIR': os.environ['TRITON_CACHE_DIR'], "
                "'XDG_CACHE_HOME': os.environ['XDG_CACHE_HOME']"
                "}))"
            ),
        ],
        cwd="",
        overrides={},
        work_mount="/workspace/repo",
        before={},
        executable=[],
        work_dirs=[],
        has_resources=False,
    )
    assert agent_outcome["returncode"] == 0
    assert json.loads((agent_sandbox / "work/caches.json").read_text()) == {
        "CUDA_CACHE_PATH": "/work/.kcoral/cuda_cache",
        "TRITON_CACHE_DIR": "/work/.kcoral/triton",
        "XDG_CACHE_HOME": "/work/.kcoral/xdg_cache",
    }

    # 2) Judge prewarm (has_resources=True): redirects all three into HOME so
    #    pack_caches() captures them even when os.environ had /work/.kcoral/...
    prewarm_sandbox = tmp_path / "prewarm_sandbox"
    prewarm_sandbox.mkdir()
    monkeypatch.chdir(prewarm_sandbox)
    prewarm_script = (
        "import json, os, pathlib\n"
        "seen = {\n"
        "    'CUDA_CACHE_PATH': os.environ['CUDA_CACHE_PATH'],\n"
        "    'TRITON_CACHE_DIR': os.environ['TRITON_CACHE_DIR'],\n"
        "    'XDG_CACHE_HOME': os.environ['XDG_CACHE_HOME'],\n"
        "}\n"
        "pathlib.Path('seen.json').write_text(json.dumps(seen))\n"
        "for key, name in (\n"
        "    ('CUDA_CACHE_PATH', 'ptx.bin'),\n"
        "    ('TRITON_CACHE_DIR', 'kernel.cubin'),\n"
        "    ('XDG_CACHE_HOME', 'flashinfer.so'),\n"
        "):\n"
        "    d = pathlib.Path(seen[key])\n"
        "    d.mkdir(parents=True, exist_ok=True)\n"
        "    (d / name).write_text(f'warm-{key}')\n"
    )
    prewarm_outcome = kcoral_worker.execute_sandbox(
        argv=[sys.executable, "-c", prewarm_script],
        cwd="",
        overrides={"HOME": kcoral_worker.WORK_TOKEN},
        work_mount="/workspace/repo",
        before={},
        executable=[],
        work_dirs=[],
        has_resources=True,
        collect_artifacts=False,
        return_caches=True,
    )
    assert prewarm_outcome["returncode"] == 0
    prewarm_home = (prewarm_sandbox / "work").resolve()
    assert json.loads((prewarm_sandbox / "work/seen.json").read_text()) == {
        "CUDA_CACHE_PATH": str(prewarm_home / ".nv/ComputeCache"),
        "TRITON_CACHE_DIR": str(prewarm_home / ".triton"),
        "XDG_CACHE_HOME": str(prewarm_home / ".cache"),
    }
    packed = prewarm_sandbox / "outputs" / kcoral_worker.CACHES_FILE
    assert packed.is_file()

    # 3) Judge eval (has_resources=True): seeded caches are found via the redirected vars.
    eval_sandbox = tmp_path / "eval_sandbox"
    eval_sandbox.mkdir()
    (eval_sandbox / kcoral_worker.CACHES_FILE).write_bytes(packed.read_bytes())
    monkeypatch.chdir(eval_sandbox)
    eval_outcome = kcoral_worker.execute_sandbox(
        argv=[
            sys.executable,
            "-c",
            (
                "import json, os, pathlib; "
                "vals = {"
                "key: (pathlib.Path(os.environ[key]) / name).read_text() "
                "for key, name in ("
                "('CUDA_CACHE_PATH', 'ptx.bin'), "
                "('TRITON_CACHE_DIR', 'kernel.cubin'), "
                "('XDG_CACHE_HOME', 'flashinfer.so')"
                ")}; "
                "pathlib.Path('loaded.json').write_text(json.dumps(vals))"
            ),
        ],
        cwd="",
        overrides={"HOME": kcoral_worker.WORK_TOKEN},
        work_mount="/workspace/repo",
        before={},
        executable=[],
        work_dirs=[],
        has_resources=True,
    )
    assert eval_outcome["returncode"] == 0
    assert json.loads((eval_sandbox / "work/loaded.json").read_text()) == {
        "CUDA_CACHE_PATH": "warm-CUDA_CACHE_PATH",
        "TRITON_CACHE_DIR": "warm-TRITON_CACHE_DIR",
        "XDG_CACHE_HOME": "warm-XDG_CACHE_HOME",
    }

    # 4) Explicit override on a cache var is respected while others redirect to HOME.
    custom_sandbox = tmp_path / "custom_sandbox"
    custom_sandbox.mkdir()
    custom_triton = str(tmp_path / "custom_triton")
    monkeypatch.chdir(custom_sandbox)
    custom_outcome = kcoral_worker.execute_sandbox(
        argv=[
            sys.executable,
            "-c",
            (
                "import json, os, pathlib; "
                "pathlib.Path('seen.json').write_text(json.dumps({"
                "'CUDA_CACHE_PATH': os.environ['CUDA_CACHE_PATH'], "
                "'TRITON_CACHE_DIR': os.environ['TRITON_CACHE_DIR'], "
                "'XDG_CACHE_HOME': os.environ['XDG_CACHE_HOME']"
                "}))"
            ),
        ],
        cwd="",
        overrides={
            "HOME": kcoral_worker.WORK_TOKEN,
            "TRITON_CACHE_DIR": custom_triton,
        },
        work_mount="/workspace/repo",
        before={},
        executable=[],
        work_dirs=[],
        has_resources=True,
    )
    assert custom_outcome["returncode"] == 0
    custom_home = (custom_sandbox / "work").resolve()
    assert json.loads((custom_sandbox / "work/seen.json").read_text()) == {
        "CUDA_CACHE_PATH": str(custom_home / ".nv/ComputeCache"),
        "TRITON_CACHE_DIR": custom_triton,
        "XDG_CACHE_HOME": str(custom_home / ".cache"),
    }


def test_kcoral_worker_bind_datasets_work_vs_resources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    resources = tmp_path / "resources"
    resources.mkdir()

    # 1) Agent gpu-run (base="work") with no remote_datasets_dir and no fallback dir:
    #    logs diagnostic to stderr and skips symlinking cleanly instead of failing with exit 2.
    err = kcoral_worker._bind_datasets(
        {
            "names": ["ds1"],
            "target_rel": "dataset/datasets",
            "base": "work",
            "manifests": {},
            "remote_datasets_dir": None,
        },
        work=work,
        resources=None,
        base_env={"UV_PROJECT_ENVIRONMENT": str(tmp_path / "no-datasets/.venv")},
    )
    assert err is None
    assert not (work / "dataset/datasets").exists()
    assert not (work / "dataset/datasets").is_symlink()
    assert (
        "[kda-kcoral] skipping dataset bind: no remote datasets directory configured"
        in capsys.readouterr().err
    )

    # End-to-end execute_sandbox for an agent job logs the skip note and succeeds with exit 0.
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    monkeypatch.chdir(sandbox)
    outcome = kcoral_worker.execute_sandbox(
        argv=[sys.executable, "-c", "print('ok')"],
        cwd="",
        overrides={},
        work_mount="/workspace/repo",
        before={},
        executable=[],
        work_dirs=[],
        dataset_binding={
            "names": ["ds1"],
            "target_rel": "dataset/datasets",
            "base": "work",
            "manifests": {},
            "remote_datasets_dir": "",
        },
    )
    assert outcome["returncode"] == 0
    assert (
        "[kda-kcoral] skipping dataset bind: no remote datasets directory configured"
        in capsys.readouterr().err
    )

    # 2) Agent gpu-run with explicitly configured missing dir still fails.
    err_explicit = kcoral_worker._bind_datasets(
        {
            "names": ["ds1"],
            "target_rel": "dataset/datasets",
            "base": "work",
            "manifests": {},
            "remote_datasets_dir": str(tmp_path / "does-not-exist"),
        },
        work=work,
        resources=None,
        base_env={},
    )
    assert err_explicit is not None
    assert "unavailable" in err_explicit

    # 3) Agent gpu-run with fallback $UV_PROJECT_ENVIRONMENT/../datasets links & validates.
    fallback_root = tmp_path / "env_root"
    fallback_ds = fallback_root / "datasets"
    (fallback_ds / "ds1").mkdir(parents=True)
    err_fb = kcoral_worker._bind_datasets(
        {
            "names": ["ds1"],
            "target_rel": "dataset/datasets",
            "base": "work",
            "manifests": {},
            "remote_datasets_dir": None,
        },
        work=work,
        resources=None,
        base_env={"UV_PROJECT_ENVIRONMENT": str(fallback_root / ".venv")},
    )
    assert err_fb is None
    assert (work / "dataset/datasets/ds1").is_dir()

    err_fb_missing = kcoral_worker._bind_datasets(
        {
            "names": ["missing-ds"],
            "target_rel": "dataset/datasets",
            "base": "work",
            "manifests": {},
            "remote_datasets_dir": None,
        },
        work=work,
        resources=None,
        base_env={"UV_PROJECT_ENVIRONMENT": str(fallback_root / ".venv")},
    )
    assert err_fb_missing is not None
    assert "missing-ds" in err_fb_missing

    # 4) Judge (base="resources") stays strictly fail-closed when dir is unset.
    err_judge = kcoral_worker._bind_datasets(
        {
            "names": ["ds1"],
            "target_rel": "datasets",
            "base": "resources",
            "manifests": {"ds1": {"revision": "rev1"}},
            "remote_datasets_dir": None,
        },
        work=work,
        resources=resources,
        base_env={},
    )
    assert err_judge is not None
    assert "unavailable" in err_judge


def test_prewarm_cache_upload_skipped_when_absent_and_logged_when_large(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    resources = tmp_path / "resources"
    resources.mkdir()
    (resources / "eval.py").write_text("# eval\n", encoding="utf-8")

    # 1) prewarm=False eval (no cache dirs under work_dir): no kda-caches.tar.gz uploaded.
    eval_no_cache = tmp_path / "eval_no_cache"
    eval_no_cache.mkdir()
    (eval_no_cache / "submission.py").write_text("x = 1\n", encoding="utf-8")
    client = _StubClient(
        result=_StubResult(results={"outcome": {"returncode": 0, "executable": []}})
    )
    _patch_stub(monkeypatch, client)
    statuses: list[QueueUpdate] = []
    req_no_cache = ExecRequest(
        exec_id="judge-no-cache",
        work_dir=eval_no_cache,
        resources_dir=resources,
        build_command=lambda p: ([p.python, "eval.py"], {"HOME": p.workspace}),
    )
    res = asyncio.run(
        KcoralExecutor(URL).execute(req_no_cache, ExecHooks(on_status=statuses.append))
    )
    assert res.exit_code == 0
    assert kcoral_worker.CACHES_FILE not in client.programs[0].files
    assert not any("prewarm caches" in (u.note or "") for u in statuses)

    # 2) --prewarm run: skips empty cache upload, keeps return_caches=True and unpacks returned caches.
    prewarm_home = tmp_path / "prewarm_home"
    prewarm_home.mkdir()
    src_cache = tmp_path / "src_cache"
    (src_cache / ".cache/flashinfer").mkdir(parents=True)
    (src_cache / ".cache/flashinfer/cubin.bin").write_bytes(b"warm-bytes")
    returned_archive = kcoral_worker.pack_caches(src_cache)
    prewarm_client = _StubClient(
        result=_StubResult(
            results={
                "outcome": {"returncode": 0, "executable": []},
                "artifacts": _StubFolder(
                    files={kcoral_worker.CACHES_FILE: returned_archive}
                ),
            }
        )
    )
    _patch_stub(monkeypatch, prewarm_client)
    req_prewarm = ExecRequest(
        exec_id="judge-prewarm",
        work_dir=prewarm_home,
        resources_dir=resources,
        build_command=lambda p: (
            [p.python, "eval.py", "--prewarm"],
            {"HOME": p.workspace},
        ),
        collect_artifacts=False,
    )
    res_prewarm = asyncio.run(KcoralExecutor(URL).execute(req_prewarm))
    assert res_prewarm.exit_code == 0
    assert kcoral_worker.CACHES_FILE not in prewarm_client.programs[0].files
    assert prewarm_client.programs[0].run_args[14] is True
    assert (prewarm_home / ".cache/flashinfer/cubin.bin").read_bytes() == b"warm-bytes"

    # 3) Small cache (< 1 MiB): uploaded, no large-upload status note.
    eval_small = tmp_path / "eval_small"
    (eval_small / ".cache").mkdir(parents=True)
    (eval_small / ".cache/small.bin").write_bytes(b"small")
    small_client = _StubClient(
        result=_StubResult(results={"outcome": {"returncode": 0, "executable": []}})
    )
    _patch_stub(monkeypatch, small_client)
    small_statuses: list[QueueUpdate] = []
    req_small = ExecRequest(
        exec_id="judge-small-cache",
        work_dir=eval_small,
        resources_dir=resources,
        build_command=lambda p: ([p.python, "eval.py"], {"HOME": p.workspace}),
    )
    assert (
        asyncio.run(
            KcoralExecutor(URL).execute(
                req_small, ExecHooks(on_status=small_statuses.append)
            )
        ).exit_code
        == 0
    )
    assert kcoral_worker.CACHES_FILE in small_client.programs[0].files
    assert not any("prewarm caches" in (u.note or "") for u in small_statuses)

    # 4) Large cache (>= 1 MiB): uploaded AND emits PREPARING status note with MiB size.
    eval_large = tmp_path / "eval_large"
    (eval_large / ".nv").mkdir(parents=True)
    (eval_large / ".nv/blob.bin").write_bytes(os.urandom(1_200_000))
    large_client = _StubClient(
        result=_StubResult(results={"outcome": {"returncode": 0, "executable": []}})
    )
    _patch_stub(monkeypatch, large_client)
    large_statuses: list[QueueUpdate] = []
    req_large = ExecRequest(
        exec_id="judge-large-cache",
        work_dir=eval_large,
        resources_dir=resources,
        build_command=lambda p: ([p.python, "eval.py"], {"HOME": p.workspace}),
    )
    assert (
        asyncio.run(
            KcoralExecutor(URL).execute(
                req_large, ExecHooks(on_status=large_statuses.append)
            )
        ).exit_code
        == 0
    )
    assert kcoral_worker.CACHES_FILE in large_client.programs[0].files
    cache_notes = [
        u
        for u in large_statuses
        if u.kcoral_status == "PREPARING"
        and u.phase == "queued"
        and "MiB prewarm caches" in (u.note or "")
    ]
    assert len(cache_notes) == 1
    assert "uploading " in (cache_notes[0].note or "")


def test_kcoral_modules_introduce_zero_nonstandard_env_vars() -> None:
    forbidden = ("KDA_DATASETS", "KDA_GIT_SHA", "KDA_GIT_DIRTY", "KCORAL_DIR")
    for mod in (kcoral_mod, kcoral_worker):
        source = Path(mod.__file__).read_text(encoding="utf-8")
        for var in forbidden:
            assert var not in source, f"{mod.__name__} must not reference {var}"


def test_requests_queued_behind_an_unsandboxed_run_are_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    outcome = {"returncode": 0, "executable": [], "sandboxed": False}
    client = _StubClient(result=_StubResult(results={"outcome": outcome}))
    _patch_stub(monkeypatch, client)
    executor = KcoralExecutor(URL, max_concurrent=1)

    async def three() -> list[object]:
        requests = [
            ExecRequest(exec_id=f"t{i}", work_dir=tmp_path, argv=("true",))
            for i in range(3)
        ]
        return await asyncio.gather(
            *(executor.execute(r) for r in requests), return_exceptions=True
        )

    results = asyncio.run(three())
    assert all(isinstance(r, ExecutorError) for r in results)
    assert len(client.programs) == 1
