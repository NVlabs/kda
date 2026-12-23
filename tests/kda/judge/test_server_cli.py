# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The resident judge daemon CLI evaluates submissions across local and remote backends."""

import json
from pathlib import Path
from typing import ClassVar

import pytest

import kda.judge.server as server_mod
from kda import docker_daemon
from kda.judge.evaluator import RawResult
from kda.judge.packaging import pack_submission
from kda.judge.server import JudgeServer, main
from kda.tasks import resolve_task

pytestmark = pytest.mark.usefixtures("docker_host")


def test_task_size_policies_classify_moe_and_gdn2_backward():
    moe = resolve_task("moe")
    assert moe.size_policy.classify({"seq_len": 4096}) == "large"
    assert moe.size_policy.classify({"seq_len": 8}) == "small"

    gdn2 = resolve_task("gdn2_backward")
    assert gdn2.size_policy.classify({"total_tokens": 8192}) == "large"
    assert gdn2.size_policy.classify({"total_tokens": 1024}) == "small"


def test_main_accepts_more_than_fifty_consecutive_submissions(tmp_path, monkeypatch):
    def fake_runner(_dir, _spec):
        return RawResult(
            rows=[
                {"id": "w", "axes": {"seq_len": 4096}, "passed": True, "speedup": 3.0}
            ],
            benchmarks_sha="a" * 40,
            image_digest="sha256:" + "c" * 64,
            gpu_model="NVIDIA B300 SXM6 AC",
            driver_version="580",
            cuda_version="13.2",
        )

    executor_calls = []

    class FakeDockerExecutor:
        backend = "docker"

        def __init__(self, image, *, gpu_indices=None, **kwargs):
            executor_calls.append({"image": image, "gpu_indices": gpu_indices})

    monkeypatch.setattr(server_mod, "DockerExecutor", FakeDockerExecutor)
    monkeypatch.setattr(server_mod, "JudgeRunner", lambda executor, **kw: fake_runner)
    monkeypatch.setattr(
        JudgeServer,
        "serve",
        lambda self, *, interval=0.5, should_stop=None: self.poll_once(),
    )

    subs = tmp_path / "subs"
    results = tmp_path / "results"
    sol = tmp_path / "sol"
    sol.mkdir()
    (sol / "kernel.py").write_text("def run(): ...")
    submission_ids = [f"s{i}" for i in range(51)]
    for sid in submission_ids:
        sub = subs / "cell-1" / sid
        sub.mkdir(parents=True)
        pack_submission(sol, sub / "submission.tar.gz")
        (sub / "request.json").write_text(
            json.dumps(
                {
                    "submission_id": sid,
                    "kernel": "moe",
                    "entrypoint": "solution/kernel.py",
                    "token": "cell-1",
                }
            )
        )
        (sub / "READY").touch()

    rc = main(
        [
            "--submissions-dir",
            str(subs),
            "--results-dir",
            str(results),
            "--work-root",
            str(tmp_path / "work"),
            "--ledger",
            str(tmp_path / "ledger.csv"),
            "--per-workload-dir",
            str(tmp_path / "pw"),
            "--gpu-indices",
            "4,5,6,7",
        ]
    )
    assert rc == 0
    assert [c["gpu_indices"] for c in executor_calls] == [(4, 5, 6, 7)]
    for sid in submission_ids:
        fb = (results / "cell-1" / sid / "feedback.txt").read_text()
        assert "ACCEPTED" in fb and "large (primary): 3.0000x" in fb
    assert len((tmp_path / "ledger.csv").read_text().splitlines()) == 52


def test_main_evaluates_external_task_via_task_dir(tmp_path, monkeypatch):
    ext_task = tmp_path / "ext" / "ext_single"
    ext_task.mkdir(parents=True)
    (ext_task / "TASK.md").write_text("# Ext\n", encoding="utf-8")
    (ext_task / "eval.py").write_text("# eval\n", encoding="utf-8")
    (ext_task / "baseline.py").write_text("def run(): pass\n", encoding="utf-8")
    (ext_task / "task.toml").write_text(
        'name = "ext_single"\nlanguages = ["cute"]\n'
        '[eval]\nrunner = "script"\nentry = "eval.py"\n'
        "[size_policy]\nall_large = true\n",
        encoding="utf-8",
    )

    def fake_runner(_dir, spec):
        assert spec.task.name == "ext_single"
        return RawResult(
            rows=[{"id": "w1", "axes": {}, "passed": True, "speedup": 2.0}],
            benchmarks_sha="b" * 40,
            image_digest="sha256:" + "d" * 64,
            gpu_model="NVIDIA B300",
            driver_version="580",
            cuda_version="13.2",
        )

    monkeypatch.setattr(server_mod, "JudgeRunner", lambda executor, **kw: fake_runner)
    monkeypatch.setattr(
        JudgeServer,
        "serve",
        lambda self, *, interval=0.5, should_stop=None: self.poll_once(),
    )

    subs = tmp_path / "subs"
    results = tmp_path / "results"
    sol = tmp_path / "sol"
    sol.mkdir()
    (sol / "kernel.py").write_text("def run(): ...")
    sub = subs / "cell-1" / "s-ext"
    sub.mkdir(parents=True)
    pack_submission(sol, sub / "submission.tar.gz")
    (sub / "request.json").write_text(
        json.dumps(
            {
                "submission_id": "s-ext",
                "kernel": "ext_single",
                "entrypoint": "solution/kernel.py",
                "token": "cell-1",
            }
        )
    )
    (sub / "READY").touch()

    rc = main(
        [
            "--submissions-dir",
            str(subs),
            "--results-dir",
            str(results),
            "--work-root",
            str(tmp_path / "work"),
            "--ledger",
            str(tmp_path / "ledger.csv"),
            "--per-workload-dir",
            str(tmp_path / "pw"),
            "--task-dir",
            str(ext_task),
        ]
    )
    assert rc == 0
    assert "ACCEPTED" in (results / "cell-1/s-ext/feedback.txt").read_text()


def test_main_evaluates_in_the_image_the_cell_was_staged_for(
    tmp_path, monkeypatch, capsys
):
    images = []

    class FakeDockerExecutor:
        backend = "docker"

        def __init__(self, image, **kwargs):
            images.append(image)

    monkeypatch.setattr(server_mod, "DockerExecutor", FakeDockerExecutor)
    monkeypatch.setattr(
        JudgeServer,
        "serve",
        lambda self, *, interval=0.5, should_stop=None: self.close(),
    )

    rc = main(
        [
            "--submissions-dir",
            str(tmp_path / "subs"),
            "--results-dir",
            str(tmp_path / "results"),
            "--work-root",
            str(tmp_path / "work"),
            "--ledger",
            str(tmp_path / "ledger.csv"),
            "--per-workload-dir",
            str(tmp_path / "pw"),
            "--image",
            "example:tirx",
        ]
    )
    assert rc == 0
    assert images == ["example:tirx"]
    assert "example:tirx" in capsys.readouterr().out


def test_main_rejects_an_image_on_the_docker_free_path(tmp_path):
    with pytest.raises(SystemExit):
        main(
            [
                "--submissions-dir",
                str(tmp_path / "subs"),
                "--results-dir",
                str(tmp_path / "results"),
                "--work-root",
                str(tmp_path / "work"),
                "--ledger",
                str(tmp_path / "ledger.csv"),
                "--per-workload-dir",
                str(tmp_path / "pw"),
                "--native-python",
                "/opt/env/bin/python",
                "--image",
                "example:tirx",
            ]
        )


def test_main_native_mode_builds_a_docker_free_runner(tmp_path, monkeypatch, capsys):
    kwargs_seen = {}

    class FakeNativeExecutor:
        backend = "native"
        pinned_environment: ClassVar = {"/opt/env/bin/python": "sha"}
        env_roots = (Path("/opt/env"), Path("/opt/tirx/tirx-kernels"))

        def __init__(self, python, **kwargs):
            kwargs_seen["python"] = python
            kwargs_seen.update(kwargs)

    monkeypatch.setattr(server_mod, "NativeExecutor", FakeNativeExecutor)
    monkeypatch.setattr(
        JudgeServer,
        "serve",
        lambda self, *, interval=0.5, should_stop=None: self.close(),
    )

    rc = main(
        [
            "--submissions-dir",
            str(tmp_path / "subs"),
            "--results-dir",
            str(tmp_path / "results"),
            "--work-root",
            str(tmp_path / "work"),
            "--ledger",
            str(tmp_path / "ledger.csv"),
            "--per-workload-dir",
            str(tmp_path / "pw"),
            "--native-python",
            "/opt/env/bin/python",
            "--native-env",
            "PYTHONPATH=/opt/tirx",
            "--native-env",
            "LD_LIBRARY_PATH=/a:/b=c",
            "--native-env-root",
            "/opt/tirx/tirx-kernels",
        ]
    )
    assert rc == 0
    assert str(kwargs_seen["python"]) == "/opt/env/bin/python"
    assert kwargs_seen["env"] == {
        "PYTHONPATH": "/opt/tirx",
        "LD_LIBRARY_PATH": "/a:/b=c",
    }
    assert [str(p) for p in kwargs_seen["env_roots"]] == ["/opt/tirx/tirx-kernels"]
    assert (
        "native /opt/env/bin/python, 1 files pinned across 2 root(s)"
        in capsys.readouterr().out
    )


def test_main_kcoral_and_slurm_backends_run_without_docker_daemon(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.setattr(
        docker_daemon, "rootless_socket", lambda: tmp_path / "missing.sock"
    )
    created = []
    monkeypatch.setattr(
        JudgeServer,
        "serve",
        lambda self, *, interval=0.5, should_stop=None: (
            created.append(self.evaluator.runner.executor),
            self.close(),
        ),
    )

    base_args = [
        "--submissions-dir",
        str(tmp_path / "subs"),
        "--results-dir",
        str(tmp_path / "results"),
        "--work-root",
        str(tmp_path / "work"),
        "--ledger",
        str(tmp_path / "ledger.csv"),
        "--per-workload-dir",
        str(tmp_path / "pw"),
    ]
    assert (
        main(
            [
                *base_args,
                "--backend",
                "kcoral",
                "--kcoral-url",
                "http://127.0.0.1:8080",
                "--remote-datasets-dir",
                "/mnt/ds",
            ]
        )
        == 0
    )
    assert isinstance(created[-1], server_mod.KcoralExecutor)
    assert "(backend kcoral)" in capsys.readouterr().out

    slurm_cfg = tmp_path / "slurm.json"
    slurm_cfg.write_text(
        json.dumps(
            {
                "host": "login.example.invalid",
                "remote_root": "/scratch/kda",
                "image": "/images/kda.sqsh",
                "account": "proj",
                "partition": "gpu",
            }
        ),
        encoding="utf-8",
    )
    assert (
        main(
            [
                *base_args,
                "--backend",
                "slurm",
                "--slurm-config",
                str(slurm_cfg),
            ]
        )
        == 0
    )
    assert isinstance(created[-1], server_mod.SlurmExecutor)
    assert "(backend slurm)" in capsys.readouterr().out


def test_main_rejects_native_env_without_native_python(tmp_path):
    with pytest.raises(SystemExit):
        main(
            [
                "--submissions-dir",
                str(tmp_path / "subs"),
                "--results-dir",
                str(tmp_path / "results"),
                "--work-root",
                str(tmp_path / "work"),
                "--ledger",
                str(tmp_path / "ledger.csv"),
                "--per-workload-dir",
                str(tmp_path / "pw"),
                "--native-env",
                "PYTHONPATH=/opt/tirx",
            ]
        )


def test_main_never_falls_back_to_the_rootful_daemon(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.setattr(
        docker_daemon, "rootless_socket", lambda: tmp_path / "missing.sock"
    )
    with pytest.raises(SystemExit):
        main(
            [
                f"--{name}={tmp_path / name}"
                for name in (
                    "submissions-dir",
                    "results-dir",
                    "work-root",
                    "ledger",
                    "per-workload-dir",
                )
            ]
        )
    assert "DOCKER_HOST=unix:///var/run/docker.sock" in capsys.readouterr().err
