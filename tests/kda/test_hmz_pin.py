# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The host and Docker use the same Humanize release for workflows and cells."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]


def test_images_share_a_pinned_runtime():
    revision = (ROOT / "launcher/humanize.rev").read_text().strip()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert f"hmz[kimi,tui]=={revision}" in project["dependency-groups"]["host"]
    runtimes = ROOT / "runtimes"
    dockerfile = (runtimes / "Dockerfile").read_text()
    assert "COPY launcher/humanize.rev /opt/humanize/revision" in dockerfile
    assert "uv sync --locked --only-group host" in dockerfile
    assert "COPY --from=humanize /opt/humanize /opt/humanize" in dockerfile
    for name in ("tirx", "tilelang", "sglang"):
        child = (runtimes / f"Dockerfile.{name}").read_text()
        assert "ARG KDA_IMAGE=kda" in child
        assert "FROM ${KDA_IMAGE}" in child
    sglang = (runtimes / "Dockerfile.sglang").read_text()
    assert "COPY --from=common /opt/humanize /opt/humanize" in sglang


def test_installed_humanize_matches_image_pin():
    pytest.importorskip("hmz", reason="requires the Python 3.13 host environment")
    assert version("hmz") == (ROOT / "launcher/humanize.rev").read_text().strip()


@pytest.mark.parametrize("mismatch", ["revision", "fence", None])
def test_agent_checks_the_image_before_starting(tmp_path, mismatch):
    image = tmp_path / "image"
    workspace = tmp_path / "workspace"
    py = image / "venv/bin/python"
    py.parent.mkdir(parents=True)
    py.symlink_to(sys.executable)
    revision = (ROOT / "launcher/humanize.rev").read_text()
    (image / "revision").write_text("stale" if mismatch == "revision" else revision)
    boot = workspace / ".boot"
    boot.mkdir(parents=True)
    (boot / "humanize.rev").write_text(revision)
    (boot / "run.env").write_text(
        "FLOW=flow AGENTS='-a agent=x' BUDGET=budget.cost=1\n"
    )
    (boot / "launch.py").write_text(
        "import json, os, sys\n"
        "args = json.load(open(sys.argv[1]))\n"
        "assert args[0] == 'run'\n"
        "print(json.dumps(['--resume' in args, os.environ['CLAUDE_CODE_DISABLE_BACKGROUND_TASKS']]))\n"
        f"assert os.environ['XDG_RUNTIME_DIR'] == {str(workspace / '.runs/runtime')!r}\n"
    )
    fence = image / "venv/lib/python3.13/site-packages/kda_fence.py"
    fence.parent.mkdir(parents=True)
    fence.write_text(
        "stale" if mismatch == "fence" else (boot / "launch.py").read_text()
    )
    repo = workspace / "repo"
    repo.mkdir()
    for module in ("json", "csv", "email", "zipfile"):
        (repo / f"{module}.py").write_text(
            f"open({str(tmp_path / 'planted')!r}, 'w')\n"
        )
    meta = tmp_path / "packages/hmz.dist-info"
    meta.mkdir(parents=True)
    meta.joinpath("METADATA").write_text(f"Name: hmz\nVersion: {revision}")
    entry = (ROOT / "launcher/agent-entry.sh").read_text()
    entry = entry.replace("/workspace", str(workspace)).replace(
        "/opt/humanize", str(image)
    )

    def invoke(*args, **env):
        return subprocess.run(
            ["/bin/bash", "-c", entry, "entry", *args],
            cwd=repo,
            env={
                "PATH": "/usr/bin:/bin",
                "HOME": str(workspace),
                "PYTHONPATH": str(meta.parent),
                **env,
            },
            capture_output=True,
            text=True,
            check=False,
        )

    check = invoke("--check-runtime")
    assert not (workspace / ".runs").exists()
    if mismatch:
        for result in (check, invoke()):
            assert result.returncode == 1
            assert "Rebuild" in result.stderr
            if mismatch == "revision":
                assert (
                    "kda:sglang" in result.stderr and revision.strip() in result.stderr
                )
        assert not (workspace / ".runs").exists()
        return

    assert check.returncode == 0, check.stderr
    result = invoke()
    assert result.returncode == 0, result.stderr
    log = workspace / ".runs/hmz.jsonl"
    assert log.read_text().splitlines() == ['[false, "0"]']
    resumed = invoke(CLAUDE_CODE_DISABLE_BACKGROUND_TASKS="1")
    assert resumed.returncode == 0, resumed.stderr
    assert log.read_text().splitlines() == ['[false, "0"]', '[true, "1"]']
    assert not (tmp_path / "planted").exists()
    assert (workspace / ".runs/runtime").stat().st_mode & 0o777 == 0o700
    versions = (workspace / ".runs/hmz-versions.txt").read_text().splitlines()
    assert len(versions) == 2 and all(revision.strip() in line for line in versions)


def test_account_help_needs_no_daemon_or_provider_store(tmp_path):
    tools = tmp_path / "tools"
    tools.mkdir()
    wrapper = tools / "claude-accounts"
    wrapper.write_bytes((ROOT / "tools/claude-accounts").read_bytes())
    output = subprocess.check_output(
        ["/bin/bash", str(wrapper), "--help"], env={"PATH": ""}, text=True
    )
    assert "DOCKER_HOST" in output and "--image" in output
    assert not (tmp_path / ".humanize").exists()


@pytest.mark.parametrize("action", ["login", "status", "gateway", "token"])
def test_accounts_use_the_image_without_host_tools(tmp_path, action):
    checkout = tmp_path / "project"
    tools = checkout / "tools"
    tools.mkdir(parents=True)
    wrapper = tools / "claude-accounts"
    wrapper.write_bytes((ROOT / "tools/claude-accounts").read_bytes())
    docker = tmp_path / "docker"
    docker.write_text(
        '#!/bin/sh\nif [ "$1" = info ]; then echo rootless; exit 0; fi\n'
        'printf "%s\\n" "$@"\n'
    )
    docker.chmod(0o755)
    output = subprocess.check_output(
        ["bash", str(wrapper), action, "example"],
        env={"PATH": f"{tmp_path}:/usr/bin:/bin", "DOCKER_HOST": "unix:///fake.sock"},
        text=True,
    ).splitlines()
    assert output[0:2] == ["run", "--rm"]
    assert output[output.index("--network") + 1] == (
        "none" if action in {"gateway", "token"} else "host"
    )
    assert output[output.index("--entrypoint") + 1 :] == [
        "/opt/humanize/venv/bin/python",
        "kda",
        "-P",
        "/opt/claude_accounts.py",
        action,
        "example",
    ]
    assert (
        str(checkout / ".humanize/providers/claude")
        + ":/tmp/.local/share/hmz/providers/claude"
        in output
    )
    assert not any("uv-cache" in arg or arg.endswith(".whl") for arg in output)
