# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract and helper tests for :mod:`kda.backends.executor`."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from kda.backends.executor import (
    DEFAULT_EXEC_HOOKS,
    DatasetBinding,
    ExecHooks,
    ExecPaths,
    ExecProvenance,
    ExecRequest,
    ExecResult,
    ExecutorCapacityError,
    ExecutorConfigError,
    ExecutorError,
    GpuExecutor,
    LeaseAttempt,
    MountSpec,
    QueueUpdate,
    normalize_rel_cwd,
    parse_cuda_version,
    prepend_pythonpath,
    resolve_exec_command,
    resolve_working_dir,
    rewrite_workspace_argv,
    sanitize_env,
    sanitize_job_env,
)

ROOT = Path(__file__).parents[3]


class _DummyExecutor:
    @property
    def backend(self):
        return "native"

    @property
    def capacity(self):
        return 1

    async def execute(
        self, request: ExecRequest, hooks: ExecHooks = DEFAULT_EXEC_HOOKS
    ) -> ExecResult:
        hooks.on_status(QueueUpdate(backend="native", phase="running", gpus=("0",)))
        hooks.on_output("out", f"ran {request.exec_id}\n")
        return ExecResult(
            exit_code=0,
            provenance=ExecProvenance(
                runtime_digest="native:abc",
                gpu_model="Test GPU",
                driver_version="580.00",
                cuda_version="13.2",
            ),
            attempts=(
                LeaseAttempt(
                    leased_at=1.0,
                    gpus=("0",),
                    started_at=1.1,
                    ended_at=1.5,
                    outcome="exit",
                    exit_code=0,
                ),
            ),
        )

    def runtime_identity(self) -> str | None:
        return None

    async def aclose(self) -> None:
        return None


def test_gpu_executor_protocol_and_error_hierarchy(tmp_path):
    executor = _DummyExecutor()
    assert isinstance(executor, GpuExecutor)
    assert issubclass(ExecutorConfigError, ExecutorError)
    assert issubclass(ExecutorCapacityError, ExecutorError)

    attempt = LeaseAttempt(
        leased_at=10.0,
        gpus=("0", "1"),
        started_at=11.0,
        ended_at=12.5,
        outcome="exit",
        exit_code=0,
    )
    assert attempt.to_dict() == {
        "leased": 10.0,
        "gpus": ["0", "1"],
        "outcome": "exit",
        "started": 11.0,
        "ended": 12.5,
        "exit": 0,
    }


def test_exec_request_and_mount_validation(tmp_path):
    req = ExecRequest(
        exec_id="j-1234",
        work_dir=tmp_path,
        cwd="./solution/",
        argv=("python3", "kernel.py"),
        mounts=(MountSpec(source=tmp_path / "TASK.md", target="/workspace/TASK.md"),),
    )
    assert req.cwd == "solution"

    with pytest.raises(
        ValueError, match="exactly one of build_command or non-empty argv"
    ):
        ExecRequest(exec_id="j-1", work_dir=tmp_path)

    with pytest.raises(
        ValueError, match="exactly one of build_command or non-empty argv"
    ):
        ExecRequest(
            exec_id="j-1",
            work_dir=tmp_path,
            argv=("echo", "hi"),
            build_command=lambda _p: (["echo", "hi"], {}),
        )

    with pytest.raises(ValueError, match="positive integer"):
        ExecRequest(exec_id="j-1", work_dir=tmp_path, argv=("true",), gpus=0)

    with pytest.raises(ValueError, match="positive integer"):
        ExecRequest(exec_id="j-1", work_dir=tmp_path, argv=("true",), gpus=True)

    with pytest.raises(ValueError, match="timeout_s must be positive"):
        ExecRequest(exec_id="j-1", work_dir=tmp_path, argv=("true",), timeout_s=0)
    with pytest.raises(ValueError, match="lease_timeout_s must be positive"):
        ExecRequest(exec_id="j", work_dir=tmp_path, argv=("true",), lease_timeout_s=0)

    with pytest.raises(ValueError, match="absolute POSIX path"):
        MountSpec(source=tmp_path, target="relative/path")

    binding = DatasetBinding(names=("ds",), target_rel="./dataset/datasets/")
    assert binding.target_rel == "dataset/datasets"
    with pytest.raises(ValueError, match="non-empty relative path"):
        DatasetBinding(names=("ds",), target_rel=".")


def test_sanitize_env_strips_broker_toolkit_and_credentials():
    raw = {
        "TORCH_CUDA_ARCH_LIST": "10.0a",
        "PATH": "/opt/kda/.venv/bin:/usr/bin",
        "CUDA_VISIBLE_DEVICES": "0,1",
        "LOCKED_GPU_CLOCK_MHZ": "1500",
        "HOME": "/workspace",
        "USER": "root",
        "HOSTNAME": "container-1",
        "TMPDIR": "/tmp/agent",
        "NVIDIA_VISIBLE_DEVICES": "all",
        "NVIDIA_DRIVER_CAPABILITIES": "all",
        "NVIDIA_REQUIRE_CUDA": "cuda>=13.0",
        "CLAUDE_CODE_ENTRYPOINT": "cli",
        "HUMANIZE_RUN_ID": "run-1",
        "ANTHROPIC_API_KEY": "sk-ant-secret",
        "OPENAI_BASE_URL": "https://example.invalid",
        "CODEX_HOME": "/workspace/.codex",
        "HF_TOKEN": "hf_secret",
        "WANDB_API_KEY": "wandb_secret",
        "AWS_CLIENT_SECRET": "aws_secret",
        "DB_PASSWORD": "pw",
    }
    cleaned, dropped = sanitize_env(raw)
    assert sanitize_job_env is sanitize_env
    assert cleaned == {
        "TORCH_CUDA_ARCH_LIST": "10.0a",
        "PATH": "/opt/kda/.venv/bin:/usr/bin",
    }
    assert set(dropped) == set(raw) - set(cleaned)
    assert dropped == sorted(dropped)


@pytest.mark.parametrize(
    "scratch",
    [
        "/tmp/hmz-fence-abcdefgh",  # the fence of humanize dcba7b5
        "/tmp/hmz.1f2e3d4c",  # the fence of humanize main
    ],
)
def test_sanitize_env_strips_the_agent_sandbox_without_listing_it(scratch):
    proxy = "http://127.0.0.1:37949"
    raw = {
        "TORCH_CUDA_ARCH_LIST": "10.0a",
        "TMPDIR": scratch,
        "TMP": scratch,
        "TEMP": scratch,
        "UV_CACHE_DIR": f"{scratch}/cache/uv_cache_dir",
        "XDG_CACHE_HOME": f"{scratch}/cache/xdg_cache_home",
        "HTTPS_PROXY": proxy,
        "http_proxy": proxy,
        "NO_PROXY": "",
        "NODE_USE_ENV_PROXY": "1",
        # The agent's own, beside the sandbox's.
        "PIP_CACHE_DIR": "/workspace/.cache/pip",
        "PATH": f"{scratch}/bin:/usr/bin",
        "HF_TOKEN": "hf_secret",
    }
    cleaned, dropped = sanitize_env(raw)
    assert cleaned == {
        "TORCH_CUDA_ARCH_LIST": "10.0a",
        "PIP_CACHE_DIR": "/workspace/.cache/pip",
        "PATH": f"{scratch}/bin:/usr/bin",
    }
    assert dropped == ["HF_TOKEN"]


def test_sanitize_env_keeps_a_proxy_that_is_not_the_sandbox():
    raw = {
        "HTTPS_PROXY": "http://proxy.corp.example:3128",
        "NO_PROXY": "localhost,.corp.example",
        "TMPDIR": "/tmp",
        "UV_CACHE_DIR": "/tmp/uv",
    }
    cleaned, dropped = sanitize_env(raw)
    assert cleaned == {
        "HTTPS_PROXY": "http://proxy.corp.example:3128",
        "NO_PROXY": "localhost,.corp.example",
        "UV_CACHE_DIR": "/tmp/uv",
    }
    assert dropped == ["TMPDIR"]


def test_prepend_pythonpath_preserves_existing_order_without_duplicates():
    image_path = "/opt/site:/opt/extra"
    assert (
        prepend_pythonpath("/kda-resources", image_path)
        == f"/kda-resources:{image_path}"
    )
    assert (
        prepend_pythonpath("/kda-resources", f"/other:/kda-resources:{image_path}")
        == f"/kda-resources:/other:{image_path}"
    )
    assert prepend_pythonpath("/kda-resources", None) == "/kda-resources"
    assert prepend_pythonpath("/kda-resources", "") == "/kda-resources"
    assert prepend_pythonpath(None, image_path) == image_path


def test_cwd_normalization_and_workspace_argv_rewriting():
    assert normalize_rel_cwd("") == ""
    assert normalize_rel_cwd(".") == ""
    assert normalize_rel_cwd("./a/b/") == "a/b"
    assert resolve_working_dir("/workspace/repo", "") == "/workspace/repo"
    assert (
        resolve_working_dir("/tmp/sandbox/work/", "solution")
        == "/tmp/sandbox/work/solution"
    )

    for invalid in ("/etc/passwd", "../outside", "a/../../b", "a\\b"):
        with pytest.raises(ValueError):
            normalize_rel_cwd(invalid)

    argv = [
        "python3",
        "/workspace/repo/.claude/skills/kernel-profiling/scripts/analyze_reports.py",
        "--repo",
        "/workspace/repo",
        "--candidate=/workspace/repo/solution/kernel.py",
        "--other=/workspace/repository/keep.py",
    ]
    assert rewrite_workspace_argv(argv, "/scratch/work") == [
        "python3",
        "/scratch/work/.claude/skills/kernel-profiling/scripts/analyze_reports.py",
        "--repo",
        "/scratch/work",
        "--candidate=/scratch/work/solution/kernel.py",
        "--other=/workspace/repository/keep.py",
    ]
    assert rewrite_workspace_argv(argv, "/workspace/repo") == argv


def test_resolve_exec_command_handles_job_and_judge_modes(tmp_path):
    job_req = ExecRequest(
        exec_id="j-job",
        work_dir=tmp_path,
        argv=("bash", "scripts/bench_kernel.sh", "/workspace/repo/solution/kernel.py"),
        env={"ANTHROPIC_API_KEY": "secret", "CUSTOM_FLAG": "1"},
    )
    job_paths = ExecPaths(
        workspace="/tmp/job/work", resources=None, python="/opt/kda/.venv/bin/python"
    )
    argv, env, dropped = resolve_exec_command(job_req, job_paths)
    assert argv == [
        "bash",
        "scripts/bench_kernel.sh",
        "/tmp/job/work/solution/kernel.py",
    ]
    assert env == {"CUSTOM_FLAG": "1"}
    assert dropped == ["ANTHROPIC_API_KEY"]

    judge_req = ExecRequest(
        exec_id="eval-1",
        work_dir=tmp_path,
        resources_dir=tmp_path / "snap",
        prepend_pythonpath=True,
        build_command=lambda p: (
            [
                p.python,
                f"{p.resources}/task/eval.py",
                "--candidate",
                f"{p.workspace}/submission/kernel.py",
            ],
            {"HOME": p.workspace, "BENCH_REPO_ROOT": p.resources or ""},
        ),
    )
    judge_paths = ExecPaths(
        workspace="/workspace/eval",
        resources="/kda-resources",
        python="/opt/kda/.venv/bin/python",
    )
    j_argv, j_env, j_dropped = resolve_exec_command(
        judge_req,
        judge_paths,
        base_pythonpath="/opt/site:/opt/extra",
    )
    assert j_dropped == []
    assert j_argv == [
        "/opt/kda/.venv/bin/python",
        "/kda-resources/task/eval.py",
        "--candidate",
        "/workspace/eval/submission/kernel.py",
    ]
    assert j_env["HOME"] == "/workspace/eval"
    assert j_env["BENCH_REPO_ROOT"] == "/kda-resources"
    assert j_env["PYTHONPATH"] == "/kda-resources:/opt/site:/opt/extra"


def test_parse_cuda_version():
    nvcc = (
        "nvcc: NVIDIA (R) Cuda compiler driver\n"
        "Cuda compilation tools, release 13.2, V13.2.105\n"
    )
    assert parse_cuda_version(nvcc) == "13.2"
    assert parse_cuda_version("unavailable") == "unknown"


def test_kcoral_is_an_optional_dependency():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    optional = pyproject["project"]["optional-dependencies"]
    assert optional["kcoral"] == [
        "kcoral @ git+https://github.com/mlc-ai/kcoral.git@dfcf30cce88d20d83ca892448722dd5fe1ab6f65"
    ]
    assert all(
        not dep.startswith("kcoral") for dep in pyproject["project"]["dependencies"]
    )
