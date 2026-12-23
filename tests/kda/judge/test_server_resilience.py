# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from kda.judge import server as judge_server
from kda.judge.server import JudgeServer, main

pytestmark = pytest.mark.usefixtures("docker_host")


def test_serve_survives_a_host_error(monkeypatch, tmp_path) -> None:
    calls = []

    def poll_once(self, *, wait=True):
        calls.append(1)
        if len(calls) == 1:
            raise OSError(28, "No space left on device")
        return []

    monkeypatch.setattr(judge_server.JudgeServer, "poll_once", poll_once)
    monkeypatch.setattr(judge_server.time, "sleep", lambda s: None)
    srv = JudgeServer(
        tmp_path / "submissions",
        tmp_path / "results",
        evaluator=None,
        ledger_path=tmp_path / "ledger.csv",
        per_workload_dir=tmp_path / "pw",
    )
    srv.serve(interval=0.0, should_stop=lambda: len(calls) >= 2)
    assert len(calls) == 2


@pytest.mark.parametrize("backend", ["docker", "native", "kcoral", "slurm"])
def test_main_passes_max_parallel_to_the_server(tmp_path, monkeypatch, backend):
    seen = []

    class FakeNativeExecutor:
        backend = "native"
        pinned_environment = ()
        env_roots = ()

        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(judge_server, "NativeExecutor", FakeNativeExecutor)
    monkeypatch.setattr(
        JudgeServer,
        "serve",
        lambda self, *, interval=0.5, should_stop=None: (
            seen.append(self.max_parallel),
            self.close(),
        ),
    )
    argv = [
        f"--{name}={tmp_path / name}"
        for name in (
            "submissions-dir",
            "results-dir",
            "work-root",
            "ledger",
            "per-workload-dir",
        )
    ] + ["--max-parallel", "3", "--backend", backend]
    if backend == "native":
        argv += ["--native-python", "/opt/env/bin/python"]
    elif backend == "kcoral":
        argv += ["--kcoral-url", "http://127.0.0.1:8080"]
    elif backend == "slurm":
        cfg = tmp_path / "slurm.json"
        cfg.write_text(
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
        argv += ["--slurm-config", str(cfg)]
    assert main(argv) == 0
    assert seen == [3]
