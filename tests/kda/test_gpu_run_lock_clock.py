# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""gpu-run --lock-clock: container client options/protocol and Docker-free lock around the command."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import socket
import threading
from pathlib import Path

import pytest

from kda import gpu_run

ROOT = Path(__file__).parents[2]


def _client():
    path = ROOT / "src" / "kda" / "resources" / "gpu-run"
    loader = importlib.machinery.SourceFileLoader("_gpu_run_client", str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("argv", "parsed"),
    [
        (["nvidia-smi"], (None, 1, None, "start", False, ["nvidia-smi"])),
        (["-d", "nvidia-smi"], (None, 1, None, "detach", False, ["nvidia-smi"])),
        (
            ["--wait", "--timeout", "60", "--", "ncu", "x"],
            (60, 1, None, "end", False, ["ncu", "x"]),
        ),
        (
            ["--lock-clock", "1005", "--timeout=60", "--detach", "--", "b"],
            (60, 1, 1005, "detach", False, ["b"]),
        ),
        (
            [
                "--timeout",
                "60",
                "--lock-clock=1950",
                "--gpus",
                "2",
                "--json",
                "bench",
                "--fast",
            ],
            (60, 2, 1950, "start", True, ["bench", "--fast"]),
        ),
        (["--gpus", "0", "b"], None),
        (["--lock-clock", "0", "b"], None),
        (["--lock-clock", "max", "b"], None),
        (["--lock-clock"], None),
        (["--lock-clock", "1005"], None),
    ],
)
def test_the_client_reads_its_options_in_any_order(argv, parsed) -> None:
    assert _client()._options(argv) == parsed


@pytest.mark.parametrize(
    ("argv", "parsed"),
    [
        (["b"], (gpu_run.DEFAULT_TIMEOUT_S, 1, None, "start", False, ["b"])),
        (
            ["--lock-clock", "1005", "--timeout", "60", "--", "b"],
            (60, 1, 1005, "start", False, ["b"]),
        ),
        (
            ["--gpus=2", "--lock-clock", "1005", "b"],
            (gpu_run.DEFAULT_TIMEOUT_S, 2, 1005, "start", False, ["b"]),
        ),
        (["--lock-clock", "0", "b"], None),
        (["--lock-clock", "10001", "b"], None),
    ],
)
def test_the_docker_free_gpu_run_reads_the_same_options(argv, parsed) -> None:
    assert gpu_run._parse_full(argv) == parsed


def _broker(frames: list[dict], requests: list[dict]) -> socket.socket:
    """A broker that reads one request and answers with ``frames``."""
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind("gpu.sock")
    server.listen(1)

    def serve() -> None:
        conn, _ = server.accept()
        with conn, conn.makefile("rwb") as fh:
            requests.append(json.loads(fh.readline()))
            for frame in frames:
                fh.write((json.dumps(frame) + "\n").encode())
            fh.flush()

    threading.Thread(target=serve, daemon=True).start()
    return server


@pytest.mark.parametrize(
    ("argv", "frames", "code"),
    [
        (
            ["--wait", "--lock-clock", "1005", "bench"],
            [{"n": "SM clock of GPU 0 locked at 1005 MHz", "clock": 1005}, {"exit": 7}],
            7,
        ),
        (
            ["--wait", "--lock-clock", "1005", "bench"],
            [{"n": "cannot lock", "clock": None}, {"exit": 4}],
            4,
        ),
        (
            ["--wait", "--lock-clock", "1005", "bench"],
            [{"d": "12 us\n"}, {"exit": 0}],
            4,
        ),
        (["--wait", "bench"], [{"d": "12 us\n"}, {"exit": 0}], 0),
    ],
)
def test_the_client_returns_a_locked_run_only_when_the_broker_locked_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv, frames, code
) -> None:
    monkeypatch.chdir(tmp_path)
    client = _client()
    monkeypatch.setattr(client, "SOCKET_PATH", "gpu.sock")
    requests: list[dict] = []
    server = _broker(frames, requests)
    try:
        assert client.main(argv) == code
    finally:
        server.close()
    [request] = requests
    assert request.get("lock_clock_mhz") == (1005 if "--lock-clock" in argv else None)
