# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import socket

import pytest

from kda import docker_daemon


def test_an_explicit_docker_host_is_kept(monkeypatch, tmp_path):
    monkeypatch.setenv("DOCKER_HOST", "unix:///var/run/docker.sock")
    monkeypatch.setattr(
        docker_daemon, "rootless_socket", lambda: tmp_path / "missing.sock"
    )

    assert docker_daemon.select() == "unix:///var/run/docker.sock"


def test_the_rootless_daemon_is_the_default(monkeypatch, tmp_path):
    path = tmp_path / "docker.sock"
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(str(path))
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.setattr(docker_daemon, "rootless_socket", lambda: path)
    try:
        assert docker_daemon.select() == f"unix://{path}"
        assert docker_daemon.os.environ["DOCKER_HOST"] == f"unix://{path}"
    finally:
        listener.close()


def test_no_rootless_daemon_is_an_error_never_the_rootful_one(monkeypatch, tmp_path):
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.setattr(
        docker_daemon, "rootless_socket", lambda: tmp_path / "missing.sock"
    )

    with pytest.raises(RuntimeError, match="DOCKER_HOST=unix:///var/run/docker.sock"):
        docker_daemon.select()
    assert "DOCKER_HOST" not in docker_daemon.os.environ
