# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for :class:`kda.backends.docker.DockerExecutor`."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from kda import gpu_clocks, gpu_locks
from kda.backends import docker as docker_backend
from kda.backends.docker import DockerExecutor
from kda.backends.executor import (
    DatasetBinding,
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


@pytest.fixture(autouse=True)
def _no_real_clock_readback(monkeypatch):
    """The lock path reads the applied clock back with nvidia-smi: never from the test host's GPU."""
    monkeypatch.setattr(gpu_clocks, "applied_sm_clock", lambda _gpu: None)


class _FakeContainer:
    def __init__(
        self,
        cid: str,
        image: str,
        kwargs: dict,
        *,
        chunks: list[tuple[bytes | None, bytes | None]] | None = None,
        exit_code: int = 0,
        block_until_removed: bool = False,
        delay_s: float = 0.0,
    ) -> None:
        self.id = cid
        self.image = image
        self.kwargs = kwargs
        self._chunks = (
            chunks
            if chunks is not None
            else [(b"hello ", None), (b"world\n", b"warn\n")]
        )
        self._exit_code = exit_code
        self._block = block_until_removed
        self._delay_s = delay_s
        self._removed = threading.Event()
        self.started = False
        self.removed = False

    def attach(self, **_kwargs):
        def _iter():
            yield from self._chunks
            if self._delay_s:
                self._removed.wait(self._delay_s)
            if self._block:
                self._removed.wait(5.0)

        return _iter()

    def start(self) -> None:
        self.started = True

    def wait(self) -> dict[str, int]:
        if self._block:
            self._removed.wait(5.0)
        return {"StatusCode": self._exit_code}

    def remove(self, force: bool = False) -> None:
        assert force is True
        self.removed = True
        self._removed.set()


class _FakeClient:
    def __init__(
        self,
        *,
        rootless: bool = True,
        nvidia_runtime: bool = True,
        cdi: list[str] | None = None,
        image_env: list[str] | None = None,
        factory=None,
    ) -> None:
        self._rootless = rootless
        self.nvidia_runtime = nvidia_runtime
        self.cdi = cdi  # the CDI devices the daemon lists; None: no CDI
        self._image_env = image_env or [
            "CUDA_VERSION=13.2.0",
            "PYTHONPATH=/opt/site:/opt/extra",
        ]
        self._factory = factory
        self.created: list[_FakeContainer] = []
        self._seq = 0
        self.containers = SimpleNamespace(create=self._create)
        self.images = SimpleNamespace(get=self._get_image)

    def info(self) -> dict:
        info = {
            "SecurityOptions": ["name=rootless"] if self._rootless else [],
            "Runtimes": {"runc": {}, **({"nvidia": {}} if self.nvidia_runtime else {})},
        }
        if self.cdi is not None:
            info["CDISpecDirs"] = ["/etc/cdi", "/var/run/cdi"]
            info["DiscoveredDevices"] = [{"Source": "cdi", "ID": i} for i in self.cdi]
        return info

    def _get_image(self, _name: str):
        return SimpleNamespace(
            attrs={
                "Id": "sha256:deadbeef1234",
                "Config": {"Env": list(self._image_env)},
            }
        )

    def _create(self, image: str, **kwargs) -> _FakeContainer:
        self._seq += 1
        cid = f"cid-{self._seq}"
        container = (
            self._factory(cid, image, kwargs, self._seq)
            if self._factory is not None
            else _FakeContainer(cid, image, kwargs)
        )
        self.created.append(container)
        return container


def _patch_no_foreign(monkeypatch):
    for name in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "SLURM_JOB_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(gpu_locks, "foreign_pids", lambda *_a, **_k: [])
    monkeypatch.setattr(
        DockerExecutor,
        "_query_gpu_smi",
        staticmethod(lambda _g: ("Test B200", "580.10")),
    )


def test_agent_and_judge_modes_build_distinct_isolation_and_pythonpath(
    tmp_path: Path, monkeypatch
):
    _patch_no_foreign(monkeypatch)
    rootful_client = _FakeClient(rootless=False)
    executor = DockerExecutor(
        "kda",
        rootful_client,
        gpu_indices=(2, 3),
        lock_dir=tmp_path / "locks",
    )
    assert isinstance(executor, GpuExecutor)
    assert executor.backend == "docker"
    assert executor.capacity == 2

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    task_md = tmp_path / "TASK.md"
    task_md.write_text("# task\n")
    outputs: list[tuple[str, str]] = []
    statuses: list[QueueUpdate] = []
    hooks = ExecHooks(
        on_status=statuses.append,
        on_output=lambda s, d: outputs.append((s, d)),
    )

    async def _run_both():
        try:
            job_req = ExecRequest(
                exec_id="j-1",
                work_dir=work_dir,
                cwd="solution",
                argv=("python3", "/workspace/repo/solution/kernel.py"),
                env={"ANTHROPIC_API_KEY": "secret", "CUSTOM_VAR": "ok"},
                mounts=(MountSpec(source=task_md, target="/workspace/TASK.md"),),
                gpus=2,
            )
            res_job = await executor.execute(job_req, hooks)

            snap = tmp_path / "snap"
            snap.mkdir()
            judge_req = ExecRequest(
                exec_id="eval-1",
                work_dir=work_dir,
                resources_dir=snap,
                prepend_pythonpath=True,
                datasets=True,
                build_command=lambda p: (
                    [p.python, f"{p.resources}/task/eval.py"],
                    {"BENCH_REPO_ROOT": p.resources or ""},
                ),
            )
            res_judge = await executor.execute(judge_req, hooks)
            return res_job, res_judge
        finally:
            await executor.aclose()

    res_job, res_judge = asyncio.run(_run_both())
    assert res_job.exit_code == 0
    assert res_judge.exit_code == 0
    assert res_job.provenance is not None
    assert res_job.provenance.runtime_digest == "sha256:deadbeef1234"
    assert res_job.provenance.gpu_model == "Test B200"
    assert res_job.provenance.cuda_version == "13.2"
    assert ("out", "hello ") in outputs and ("err", "warn\n") in outputs

    job_c, judge_c = rootful_client.created
    assert job_c.removed and judge_c.removed
    assert job_c.kwargs["working_dir"] == "/workspace/repo/solution"
    assert job_c.kwargs["cap_add"] == ["SYS_ADMIN"]
    assert job_c.kwargs["command"][:2] == ["/usr/bin/setpriv", "--reuid"]
    assert job_c.kwargs["command"][-2:] == [
        "python3",
        "/workspace/repo/solution/kernel.py",
    ]
    assert "ANTHROPIC_API_KEY" not in job_c.kwargs["environment"]
    assert job_c.kwargs["environment"]["CUSTOM_VAR"] == "ok"
    assert job_c.kwargs["shm_size"] == "1g"
    assert job_c.kwargs["network_mode"] == "none"

    assert judge_c.kwargs["working_dir"] == "/workspace"
    assert judge_c.kwargs["cap_drop"] == ["ALL"]
    assert judge_c.kwargs["security_opt"] == ["no-new-privileges"]
    assert "PYTHONPATH" not in job_c.kwargs["environment"]
    assert (
        judge_c.kwargs["environment"]["PYTHONPATH"]
        == "/kda-resources:/opt/site:/opt/extra"
    )


def test_agent_jobs_bind_only_their_own_datasets(tmp_path: Path, monkeypatch):
    _patch_no_foreign(monkeypatch)
    root = tmp_path / "datasets"
    for name in ("ds1", "ds1-hidden", "other"):
        (root / name).mkdir(parents=True)
    monkeypatch.setattr(docker_backend, "datasets_root", lambda: root)
    client = _FakeClient(rootless=False)
    executor = DockerExecutor(
        "kda", client, gpu_indices=(0,), lock_dir=tmp_path / "locks"
    )
    (tmp_path / "work").mkdir()
    request = ExecRequest(
        exec_id="j-1",
        work_dir=tmp_path / "work",
        argv=("true",),
        dataset_binding=DatasetBinding(names=("ds1",), target_rel="dataset/datasets"),
    )

    async def run():
        try:
            return await executor.execute(request, ExecHooks())
        finally:
            await executor.aclose()

    assert asyncio.run(run()).exit_code == 0
    (container,) = client.created
    binds = {
        k: v for k, v in container.kwargs["volumes"].items() if k.startswith(str(root))
    }
    assert binds == {str(root / "ds1"): {"bind": str(root / "ds1"), "mode": "ro"}}


def test_foreign_pid_interference_triggers_reset_hook_and_retries(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(
        DockerExecutor, "_query_gpu_smi", staticmethod(lambda _g: ("Test GPU", "580.0"))
    )

    def _factory(cid: str, image: str, kwargs: dict, seq: int) -> _FakeContainer:
        if seq == 1:
            return _FakeContainer(
                cid,
                image,
                kwargs,
                chunks=[(b"contaminated\n", None)],
                block_until_removed=True,
            )
        return _FakeContainer(
            cid, image, kwargs, chunks=[(b"clean-run\n", None)], exit_code=0
        )

    client = _FakeClient(factory=_factory)
    calls = {"probe": 0}

    def _foreign(gpu: str, container_id: str | None = None) -> list[int]:
        if container_id == "cid-1":
            calls["probe"] += 1
            return [99999]
        return []

    monkeypatch.setattr(gpu_locks, "foreign_pids", _foreign)
    executor = DockerExecutor(
        "kda",
        client,
        gpus=["0"],
        lock_dir=tmp_path / "locks",
        foreign_poll_interval=0.02,
        recheck_interval=0.02,
    )
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    resets: list[tuple[int, str, Path]] = []
    out_log: list[str] = []

    def _on_reset(attempt: int, reason: str, path: Path) -> None:
        resets.append((attempt, reason, path))
        out_log.clear()

    hooks = ExecHooks(
        on_output=lambda _s, d: out_log.append(d),
        on_attempt_reset=_on_reset,
    )

    async def _run():
        try:
            req = ExecRequest(exec_id="j-retry", work_dir=work_dir, argv=("echo", "ok"))
            return await executor.execute(req, hooks)
        finally:
            await executor.aclose()

    result = asyncio.run(_run())
    assert result.exit_code == 0
    assert len(resets) == 1
    assert resets[0][0] == 2
    assert resets[0][2] == work_dir
    assert out_log == ["clean-run\n"]
    assert [a.outcome for a in result.attempts] == ["foreign", "exit"]


def test_fifo_queue_positions_clock_lock_and_timeout_cancel(
    tmp_path: Path, monkeypatch
):
    _patch_no_foreign(monkeypatch)
    locked_cards: list[tuple[str, int]] = []
    reset_cards: list[str] = []
    monkeypatch.setattr(
        gpu_clocks, "lock_sm_clock", lambda g, m: locked_cards.append((str(g), m))
    )
    monkeypatch.setattr(
        gpu_clocks, "reset_sm_clock", lambda g: reset_cards.append(str(g)) or True
    )

    def _factory(cid: str, image: str, kwargs: dict, seq: int) -> _FakeContainer:
        if seq == 1:
            return _FakeContainer(cid, image, kwargs, delay_s=0.12)
        if seq == 2:
            return _FakeContainer(cid, image, kwargs, exit_code=0)
        return _FakeContainer(cid, image, kwargs, block_until_removed=True)

    client = _FakeClient(factory=_factory)
    executor = DockerExecutor(
        "kda",
        client,
        gpus=["0"],
        lock_dir=tmp_path / "locks",
        recheck_interval=0.02,
    )
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    second_statuses: list[QueueUpdate] = []

    async def _run():
        try:
            with pytest.raises(ExecutorCapacityError):
                await executor.execute(
                    ExecRequest(
                        exec_id="too-big", work_dir=work_dir, argv=("true",), gpus=2
                    )
                )

            t1 = asyncio.create_task(
                executor.execute(
                    ExecRequest(
                        exec_id="j-1",
                        work_dir=work_dir,
                        argv=("true",),
                        lock_clock_mhz=1500,
                    )
                )
            )
            await asyncio.sleep(0.02)
            t2 = asyncio.create_task(
                executor.execute(
                    ExecRequest(exec_id="j-2", work_dir=work_dir, argv=("true",)),
                    ExecHooks(on_status=second_statuses.append),
                )
            )
            r1, r2 = await asyncio.gather(t1, t2)
            assert r1.exit_code == 0 and r1.clock_answered is True
            assert r2.exit_code == 0

            # Timeout case (seq=3 blocks until removed)
            r_timeout = await executor.execute(
                ExecRequest(
                    exec_id="j-timeout",
                    work_dir=work_dir,
                    argv=("sleep", "10"),
                    timeout_s=0.05,
                )
            )
            assert r_timeout.exit_code == 124 and r_timeout.timed_out is True

            # Cancel event case (seq=4 blocks until removed)
            cancel_ev = asyncio.Event()

            async def _trigger():
                await asyncio.sleep(0.03)
                cancel_ev.set()

            trigger_task = asyncio.create_task(_trigger())
            r_cancel = await executor.execute(
                ExecRequest(
                    exec_id="j-cancel",
                    work_dir=work_dir,
                    argv=("sleep", "10"),
                    timeout_s=10.0,
                ),
                cancel_event=cancel_ev,
            )
            await trigger_task
            assert r_cancel.exit_code == 130 and r_cancel.cancelled is True
        finally:
            await executor.aclose()

    asyncio.run(_run())
    assert locked_cards == [("0", 1500)]
    assert reset_cards == ["0"]
    queued_updates = [u for u in second_statuses if u.phase == "queued" and u.position]
    assert any(u.position == 1 and u.queue_depth == 2 for u in queued_updates)
    assert all(c.removed for c in client.created)


def test_clock_lock_denied_returns_exit_4_without_running_container(
    tmp_path: Path, monkeypatch
):
    _patch_no_foreign(monkeypatch)

    def _deny(_gpu, _mhz):
        raise gpu_clocks.ClockLockDenied("password required")

    monkeypatch.setattr(gpu_clocks, "lock_sm_clock", _deny)
    client = _FakeClient()
    executor = DockerExecutor("kda", client, gpus=["0"], lock_dir=tmp_path / "locks")
    work = tmp_path / "work"
    work.mkdir()

    async def _run():
        try:
            bad = await executor.execute(
                ExecRequest(
                    exec_id="bad-mhz",
                    work_dir=work,
                    argv=("true",),
                    lock_clock_mhz=999999,
                )
            )
            denied = await executor.execute(
                ExecRequest(
                    exec_id="denied",
                    work_dir=work,
                    argv=("true",),
                    lock_clock_mhz=1500,
                )
            )
            return bad, denied
        finally:
            await executor.aclose()

    bad, denied = asyncio.run(_run())
    assert bad.exit_code == 2 and bad.clock_answered is True
    assert (
        denied.exit_code == gpu_clocks.NO_PERMISSION and denied.clock_answered is True
    )
    assert client.created == []
    assert time.time() > 0


@pytest.mark.parametrize("window", ["provenance", "create"])
def test_cancel_before_the_container_runs_returns_the_gpu(
    tmp_path: Path, monkeypatch, window: str
):
    _patch_no_foreign(monkeypatch)
    entered, proceed = threading.Event(), threading.Event()

    def _block() -> None:
        entered.set()
        proceed.wait(5.0)

    def _factory(cid: str, image: str, kwargs: dict, seq: int) -> _FakeContainer:
        if window == "create" and seq == 1:
            _block()
        return _FakeContainer(cid, image, kwargs)

    def _smi(_gpu):
        if window == "provenance" and not entered.is_set():
            _block()
        return "Test B200", "580.10"

    monkeypatch.setattr(DockerExecutor, "_query_gpu_smi", staticmethod(_smi))
    client = _FakeClient(factory=_factory)
    executor = DockerExecutor("kda", client, gpus=["0"], lock_dir=tmp_path / "locks")

    def _request(exec_id: str) -> ExecRequest:
        return ExecRequest(exec_id=exec_id, work_dir=tmp_path, argv=("true",))

    attempts: list[LeaseAttempt] = []

    async def _run():
        try:
            job = asyncio.create_task(
                executor.execute(
                    _request("cancelled"), ExecHooks(on_attempt=attempts.append)
                )
            )
            assert await asyncio.to_thread(entered.wait, 5.0)
            job.cancel()
            await asyncio.sleep(0.05)
            proceed.set()
            with pytest.raises(asyncio.CancelledError):
                await job
            assert all(c.removed and not c.started for c in client.created)
            return await asyncio.wait_for(executor.execute(_request("next")), 5.0)
        finally:
            await executor.aclose()

    assert asyncio.run(_run()).exit_code == 0
    assert all(c.removed for c in client.created)
    # Cancelled before its container ran, it still held the GPU for a while.
    (attempt,) = attempts
    assert (attempt.outcome, attempt.gpus) == ("cancelled", ("0",))
    assert attempt.started_at is None
    assert attempt.ended_at is not None and attempt.leased_at <= attempt.ended_at


@pytest.mark.parametrize("removable", [True, False])
def test_work_dir_is_reset_only_once_the_spoiled_container_is_gone(
    tmp_path: Path, monkeypatch, removable: bool
):
    _patch_no_foreign(monkeypatch)
    monkeypatch.setattr(
        gpu_locks, "foreign_pids", lambda _gpu, cid=None: [99] if cid == "cid-1" else []
    )

    def _factory(cid: str, image: str, kwargs: dict, seq: int) -> _FakeContainer:
        container = _FakeContainer(cid, image, kwargs, block_until_removed=seq == 1)
        if seq == 1 and not removable:

            def _fail(force: bool = False) -> None:
                container._removed.set()
                raise RuntimeError("daemon is gone")

            container.remove = _fail
        return container

    client = _FakeClient(factory=_factory)
    executor = DockerExecutor(
        "kda",
        client,
        gpus=["0", "1"],
        lock_dir=tmp_path / "locks",
        foreign_poll_interval=0.02,
    )
    removed_at_reset: list[bool] = []
    hooks = ExecHooks(
        on_attempt_reset=lambda *_a: removed_at_reset.append(client.created[0].removed)
    )

    async def _run():
        try:
            return await executor.execute(
                ExecRequest(exec_id="j", work_dir=tmp_path, argv=("true",)), hooks
            )
        finally:
            await executor.aclose()

    result = asyncio.run(_run())
    if removable:
        assert removed_at_reset == [True]
        assert result.exit_code == 0
    else:
        assert removed_at_reset == []
        assert result.exit_code == 1
        assert "could not be removed" in (result.error_note or "")


@pytest.mark.parametrize("ending", ["exit", "timeout", "cancel"])
def test_container_is_gone_when_execute_returns(
    tmp_path: Path, monkeypatch, ending: str
):
    _patch_no_foreign(monkeypatch)

    def _factory(cid: str, image: str, kwargs: dict, seq: int) -> _FakeContainer:
        container = _FakeContainer(
            cid, image, kwargs, block_until_removed=ending != "exit"
        )
        remove = container.remove

        def _slow_remove(force: bool = False) -> None:
            time.sleep(0.2)
            remove(force)

        container.remove = _slow_remove
        return container

    client = _FakeClient(factory=_factory)
    executor = DockerExecutor("kda", client, gpus=["0"], lock_dir=tmp_path / "locks")

    async def _run():
        try:
            job = asyncio.create_task(
                executor.execute(
                    ExecRequest(
                        exec_id="j",
                        work_dir=tmp_path,
                        argv=("true",),
                        timeout_s=0.05 if ending == "timeout" else 60.0,
                    )
                )
            )
            if ending == "cancel":
                while not (client.created and client.created[0].started):
                    await asyncio.sleep(0.01)
                job.cancel()
            await asyncio.wait({job})
            return client.created[0].removed
        finally:
            await executor.aclose()

    assert asyncio.run(_run())


def test_image_is_inspected_for_every_run_and_run_by_its_digest(
    tmp_path: Path, monkeypatch
):
    _patch_no_foreign(monkeypatch)
    client = _FakeClient()
    digests = iter([RuntimeError("daemon is busy"), "sha256:old", "sha256:rebuilt"])

    def _get(_name: str):
        digest = next(digests)
        if isinstance(digest, Exception):
            raise digest
        env = ["CUDA_VERSION=13.2.0", "PYTHONPATH=/opt/site"]
        return SimpleNamespace(attrs={"Id": digest, "Config": {"Env": env}})

    client.images = SimpleNamespace(get=_get)
    executor = DockerExecutor(
        "example:custom", client, gpus=["0"], lock_dir=tmp_path / "locks"
    )
    request = ExecRequest(
        exec_id="j",
        work_dir=tmp_path,
        resources_dir=tmp_path,
        prepend_pythonpath=True,
        argv=("true",),
    )

    async def _run():
        try:
            with pytest.raises(ExecutorError, match="example:custom.*daemon is busy"):
                await executor.execute(request)
            return [await executor.execute(request) for _ in range(2)]
        finally:
            await executor.aclose()

    results = asyncio.run(_run())
    assert [r.provenance and r.provenance.runtime_digest for r in results] == [
        "sha256:old",
        "sha256:rebuilt",
    ]
    assert [c.image for c in client.created] == ["sha256:old", "sha256:rebuilt"]
    for container in client.created:
        pythonpath = container.kwargs["environment"]["PYTHONPATH"]
        assert pythonpath == "/kda-resources:/opt/site"


def test_default_pool_is_what_this_process_may_use(tmp_path: Path, monkeypatch):
    _patch_no_foreign(monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert DockerExecutor("img", _FakeClient()).capacity == 0
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,3")
    client = _FakeClient(rootless=True)
    executor = DockerExecutor("img", client, lock_dir=tmp_path / "locks")
    assert executor.capacity == 2

    async def _run():
        try:
            return await executor.execute(
                ExecRequest(exec_id="j", work_dir=tmp_path, argv=("true",), gpus=2)
            )
        finally:
            await executor.aclose()

    assert asyncio.run(_run()).attempts[0].gpus == ("5", "3")
    assert client.created[0].kwargs["environment"]["NVIDIA_VISIBLE_DEVICES"] == "5,3"


def test_request_gives_up_on_its_gpu_after_lease_timeout(tmp_path: Path, monkeypatch):
    _patch_no_foreign(monkeypatch)
    client = _FakeClient()
    locks = tmp_path / "locks"
    executor = DockerExecutor("img", client, gpus=["0"], lock_dir=locks)
    request = ExecRequest(
        exec_id="j", work_dir=tmp_path, argv=("true",), lease_timeout_s=0.1
    )

    async def _run():
        held = gpu_locks.try_lock_card("0", locks)
        try:
            return await asyncio.wait_for(executor.execute(request), 5.0)
        finally:
            gpu_locks.unlock_card(held)
            await executor.aclose()

    result = asyncio.run(_run())
    assert result.lease_timed_out and not result.timed_out
    assert "did not come free within 0.1s" in (result.error_note or "")
    assert client.created == []


def test_runtime_identity_names_the_image_digest_and_the_gpu_model(monkeypatch):
    client = _FakeClient()
    executor = DockerExecutor("kda", client, gpus=["0", "1"])
    digest: list[str] = ["sha256:old"]
    cards = {"0": ("B300", "615"), "1": ("B300", "615")}
    client.images = SimpleNamespace(
        get=lambda _tag: SimpleNamespace(
            attrs={"Id": digest[0], "Config": {"Env": ["CUDA_VERSION=13.2.0"]}}
        )
    )
    monkeypatch.setattr(
        DockerExecutor, "_query_gpu_smi", staticmethod(lambda gpu: cards[gpu])
    )
    old = executor.runtime_identity()
    assert old is not None and old == executor.runtime_identity()

    digest[0] = "sha256:rebuilt"
    rebuilt = executor.runtime_identity()
    assert rebuilt not in (None, old)
    cards.update({"0": ("B200", "615"), "1": ("B200", "615")})
    assert executor.runtime_identity() not in (None, old, rebuilt)

    cards["1"] = ("B300", "615")  # a warm cache fits only some of these cards
    assert executor.runtime_identity() is None
    cards.update({"0": ("unknown", "unknown"), "1": ("unknown", "unknown")})
    assert executor.runtime_identity() is None
    cards.update({"0": ("B300", "615"), "1": ("B300", "615")})
    digest.clear()  # the image cannot be inspected
    assert executor.runtime_identity() is None


_BY_UUID = ["nvidia.com/gpu=GPU-uuid-2", "nvidia.com/gpu=GPU-uuid-6"]
_BY_INDEX = ["nvidia.com/gpu=2", "nvidia.com/gpu=6"]


@pytest.mark.parametrize(
    ("nvidia_runtime", "cdi", "name"),
    [
        (True, None, None),
        (False, _BY_INDEX + _BY_UUID, "nvidia.com/gpu=GPU-uuid-{}"),
        (False, _BY_INDEX, "nvidia.com/gpu={}"),  # a spec that names cards by index
        (False, [], "nvidia.com/gpu={}"),  # a daemon too old to list its devices
    ],
)
def test_rootless_daemon_attaches_cards_by_its_nvidia_runtime_or_else_cdi(
    tmp_path: Path, monkeypatch, nvidia_runtime: bool, cdi, name
):
    _patch_no_foreign(monkeypatch)
    monkeypatch.setattr(
        docker_backend, "device_uuids", lambda gpus: [f"GPU-uuid-{g}" for g in gpus]
    )
    client = _FakeClient(nvidia_runtime=nvidia_runtime, cdi=cdi)
    executor = DockerExecutor("img", client, gpus=["6", "2"], lock_dir=tmp_path)
    snap = tmp_path / "snap"
    snap.mkdir()

    async def _run():
        try:
            job = ExecRequest(exec_id="j", work_dir=tmp_path, argv=("true",), gpus=2)
            judge = ExecRequest(
                exec_id="e",
                work_dir=tmp_path,
                resources_dir=snap,
                build_command=lambda p: ([p.python, "-c", "pass"], {}),
            )
            return [await executor.execute(r) for r in (job, judge)]
        finally:
            await executor.aclose()

    assert [r.exit_code for r in asyncio.run(_run())] == [0, 0]
    for container, cards in zip(client.created, (["6", "2"], ["6"]), strict=True):
        kwargs = container.kwargs
        if nvidia_runtime:
            assert kwargs["runtime"] == "nvidia"
            assert kwargs["environment"]["NVIDIA_VISIBLE_DEVICES"] == ",".join(cards)
            assert "device_requests" not in kwargs
        else:
            assert "runtime" not in kwargs
            # The image's NVIDIA_VISIBLE_DEVICES=all reaches no NVIDIA runtime.
            assert kwargs["environment"]["NVIDIA_VISIBLE_DEVICES"] == "void"
            (request,) = kwargs["device_requests"]
            assert request.driver == "cdi"
            assert request.device_ids == [name.format(g) for g in cards]


def test_a_rootless_daemon_is_asked_how_it_attaches_cards_on_every_container(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(
        docker_backend, "device_uuids", lambda gpus: [f"GPU-uuid-{g}" for g in gpus]
    )
    client = _FakeClient()
    executor = DockerExecutor("img", client, gpus=["2"], lock_dir=tmp_path)
    assert executor._rootless_gpus(["2"], {})["runtime"] == "nvidia"
    # Reconfigured to CDI and restarted under a running broker.
    client.nvidia_runtime, client.cdi = False, _BY_UUID
    (request,) = executor._rootless_gpus(["2"], {})["device_requests"]
    assert request.device_ids == ["nvidia.com/gpu=GPU-uuid-2"]
    client.cdi = None
    with pytest.raises(ExecutorConfigError, match="neither the nvidia runtime nor CDI"):
        executor._rootless_gpus(["2"], {})


def test_cdi_names_a_card_by_index_only_where_this_process_numbers_cards_as_the_host(
    monkeypatch,
):
    def by_uuid(gpus):
        return [f"GPU-uuid-{g}" for g in gpus]

    def no_nvml(gpus):
        raise AssertionError("NVML is not needed")

    def listing(names):
        return {"DiscoveredDevices": [{"Source": "cdi", "ID": i} for i in names]}

    # On the host device_ids gives indices; a daemon that lists nothing gets them unasked.
    monkeypatch.setattr(docker_backend, "device_ids", list)
    monkeypatch.setattr(docker_backend, "device_uuids", no_nvml)
    assert docker_backend._cdi_names(["2"], {}) == ["nvidia.com/gpu=2"]
    monkeypatch.setattr(docker_backend, "device_uuids", by_uuid)
    with pytest.raises(ExecutorConfigError, match="name none of the leased cards"):
        docker_backend._cdi_names(["2"], listing(["nvidia.com/gpu=6"]))
    # In a Slurm job or a container this process's index 2 need not be the host's.
    monkeypatch.setattr(docker_backend, "device_ids", by_uuid)
    assert docker_backend._cdi_names(["2"], {}) == ["nvidia.com/gpu=GPU-uuid-2"]
    with pytest.raises(ExecutorConfigError, match="name none of the leased cards"):
        docker_backend._cdi_names(["2"], listing(_BY_INDEX))


def test_the_docker_backend_names_why_the_docker_sdk_did_not_import(monkeypatch):
    error = ImportError("cannot import name 'DeviceRequest' from 'docker.types'")
    monkeypatch.setattr(docker_backend, "docker", None)
    monkeypatch.setattr(docker_backend, "_docker_sdk_error", error)
    with pytest.raises(ExecutorConfigError, match="DeviceRequest") as raised:
        DockerExecutor("img")
    assert raised.value.__cause__ is error


def test_lock_reports_and_exports_the_applied_clock(tmp_path: Path, monkeypatch):
    """A card snaps a lock request to a clock it supports: the job sees, and the note names, the applied one."""
    _patch_no_foreign(monkeypatch)
    monkeypatch.setattr(gpu_clocks, "lock_sm_clock", lambda g, m: None)
    monkeypatch.setattr(gpu_clocks, "applied_sm_clock", lambda g: 1830)
    monkeypatch.setattr(gpu_clocks, "reset_sm_clock", lambda g: True)
    client = _FakeClient(
        factory=lambda cid, image, kwargs, seq: _FakeContainer(
            cid, image, kwargs, exit_code=0
        )
    )
    executor = DockerExecutor(
        "kda", client, gpus=["0"], lock_dir=tmp_path / "locks", recheck_interval=0.02
    )
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    statuses: list[QueueUpdate] = []

    async def _run():
        try:
            result = await executor.execute(
                ExecRequest(
                    exec_id="j-snap",
                    work_dir=work_dir,
                    argv=("true",),
                    lock_clock_mhz=1845,
                ),
                ExecHooks(on_status=statuses.append),
            )
            assert result.exit_code == 0
        finally:
            await executor.aclose()

    asyncio.run(_run())
    assert client.created[0].kwargs["environment"][gpu_clocks.ENV] == "1830"
    assert any("locked at 1830 MHz (requested 1845" in (u.note or "") for u in statuses)
    assert any(u.locked_clock_mhz == 1830 for u in statuses)


def test_lock_exports_no_clock_the_cards_did_not_agree_on(tmp_path: Path, monkeypatch):
    """Cards that read back different or unknown clocks: the job keeps the request and the note lists each card."""
    _patch_no_foreign(monkeypatch)
    readings = {"0": 1830, "1": None}
    monkeypatch.setattr(gpu_clocks, "lock_sm_clock", lambda g, m: None)
    monkeypatch.setattr(gpu_clocks, "applied_sm_clock", lambda g: readings[str(g)])
    monkeypatch.setattr(gpu_clocks, "reset_sm_clock", lambda g: True)
    client = _FakeClient(
        factory=lambda cid, image, kwargs, seq: _FakeContainer(
            cid, image, kwargs, exit_code=0
        )
    )
    executor = DockerExecutor(
        "kda",
        client,
        gpus=["0", "1"],
        lock_dir=tmp_path / "locks",
        recheck_interval=0.02,
    )
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    statuses: list[QueueUpdate] = []

    async def _run():
        try:
            result = await executor.execute(
                ExecRequest(
                    exec_id="j-two",
                    work_dir=work_dir,
                    argv=("true",),
                    gpus=2,
                    lock_clock_mhz=1845,
                ),
                ExecHooks(on_status=statuses.append),
            )
            assert result.exit_code == 0
        finally:
            await executor.aclose()

    asyncio.run(_run())
    assert gpu_clocks.ENV not in client.created[0].kwargs["environment"]
    assert any("GPU 0: 1830, GPU 1: unknown" in (u.note or "") for u in statuses)
    assert all(u.locked_clock_mhz is None for u in statuses)
