# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and local integration tests for the unified ``JudgeRunner``."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from kda import datasets
from kda.backends import native as native_mod
from kda.backends.executor import (
    DEFAULT_EXEC_HOOKS,
    ExecHooks,
    ExecPaths,
    ExecProvenance,
    ExecRequest,
    ExecResult,
    ExecutorError,
    LeaseAttempt,
    QueueUpdate,
)
from kda.backends.native import NativeExecutor
from kda.judge.evaluator import SubmissionSpec
from kda.judge.runner import (
    EvaluationError,
    JudgeRunner,
    _run_seconds,
    crash_error,
    drop_caches,
    parse_verified,
    require_task_datasets,
)
from kda.tasks.loader import load_task_toml


def _sign_envelope(
    rows: list[dict[str, Any]],
    *,
    auth_key: str,
    benchmarks_sha: str,
    nonce: str = "nonce-1",
    workload_count: int | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "op": "custom_op",
        "benchmarks_sha": benchmarks_sha,
        "nonce": nonce,
        "workload_count": len(rows) if workload_count is None else workload_count,
        "rows": rows,
    }
    payload = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()
    sig = hmac.new(auth_key.encode(), payload, hashlib.sha256).hexdigest()
    return {**body, "hmac": sig}


def _make_prewarm_dataset_task(
    root: Path, name: str = "custom_ds_task", *, judge_only: bool = False
) -> Path:
    task_dir = root / name
    (task_dir / "manifests").mkdir(parents=True)
    (task_dir / "TASK.md").write_text("# Custom Task\n", encoding="utf-8")
    (task_dir / "baseline.py").write_text(
        "def run(x):\n    return x\n", encoding="utf-8"
    )
    for dataset in ("ds-alpha", "ds-alpha-hidden")[: 1 + judge_only]:
        (task_dir / "manifests" / f"{dataset}.json").write_text(
            json.dumps(
                {
                    "name": dataset,
                    "repo_id": "kda/ds-alpha",
                    "revision": "rev-1",
                    "folder": dataset,
                    "files": {
                        "weights.bin": {
                            "sha256": hashlib.sha256(b"abcd").hexdigest(),
                            "size": 4,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
    (task_dir / "eval.py").write_text(
        """\
import argparse, hashlib, hmac, json, os, secrets
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--candidate", default=None)
parser.add_argument("--prewarm", action="store_true")
args = parser.parse_args()

home = Path(os.environ["HOME"])
if args.prewarm:
    (home / ".nv").mkdir(parents=True, exist_ok=True)
    (home / ".nv" / "jit.bin").write_text("warmed", encoding="utf-8")
    raise SystemExit(0)

assert os.environ.get("FLASHINFER_NO_DOWNLOAD") == "1"
assert (home / ".nv" / "jit.bin").read_text(encoding="utf-8") == "warmed"
assert Path(args.candidate).is_file()

repo_root = Path(os.environ["BENCH_REPO_ROOT"])
assert (repo_root / "datasets" / "ds-alpha" / "weights.bin").read_bytes() == b"abcd"
digest = hashlib.sha256()
ignored = {"bench_results", "submission", "datasets"}
files = [
    p
    for p in repo_root.rglob("*")
    if p.is_file()
    and not ignored.intersection(p.relative_to(repo_root).parts)
    and not p.relative_to(repo_root).parts[0].startswith(".")
    and "__pycache__" not in p.parts
    and p.suffix not in {".pyc", ".pyo"}
]
for p in sorted(files):
    digest.update(p.relative_to(repo_root).as_posix().encode())
    digest.update(b"\\0")
    digest.update(p.read_bytes())
    digest.update(b"\\0")
secret = os.environ["BENCH_INPUT_SECRET"]
rows = [{"id": "w1", "axes": {}, "passed": True, "speedup": 2.25, "status": "ok"}]
body = {
    "op": "custom_ds_task",
    "benchmarks_sha": digest.hexdigest(),
    "nonce": secrets.token_hex(8),
    "workload_count": 1,
    "rows": rows,
}
payload = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
body["hmac"] = hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()
out = Path(os.environ["BENCH_OUTPUT_JSONL"])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(body) + "\\n", encoding="utf-8")
""",
        encoding="utf-8",
    )
    (task_dir / "task.toml").write_text(
        f"""\
name = "{name}"
languages = ["cute"]
datasets = ["ds-alpha"]
judge_datasets = {'["ds-alpha-hidden"]' if judge_only else "[]"}

[eval]
runner = "script"
entry = "eval.py"
prewarm = true
prewarm_timeout_s = 120
timeout_s = 300

[size_policy]
all_large = true
""",
        encoding="utf-8",
    )
    return task_dir


def _prepare_ready_dataset(ds_root: Path) -> None:
    target = ds_root / "ds-alpha"
    target.mkdir(parents=True, exist_ok=True)
    (target / "weights.bin").write_bytes(b"abcd")
    (target / ".ready").write_text("rev-1\n", encoding="utf-8")


def _set_datasets_root(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    monkeypatch.setattr(datasets, "datasets_root", lambda: root)
    monkeypatch.setattr(native_mod, "datasets_root", lambda: root)


def test_parse_verified_enforces_hmac_digest_nonce_and_count() -> None:
    rows = [{"id": "w1", "passed": True}]
    env1 = _sign_envelope(rows, auth_key="k1", benchmarks_sha="sha-ok", nonce="n1")
    env2 = _sign_envelope(
        [{"id": "w2", "passed": True}],
        auth_key="k1",
        benchmarks_sha="sha-ok",
        nonce="n2",
    )
    text = json.dumps(env1) + "\n" + json.dumps(env2) + "\n"
    assert parse_verified(text, auth_key="k1", benchmarks_sha="sha-ok") == [
        {"id": "w1", "passed": True},
        {"id": "w2", "passed": True},
    ]

    with pytest.raises(EvaluationError, match="authentication key is empty"):
        parse_verified(text, auth_key="", benchmarks_sha="sha-ok")

    with pytest.raises(EvaluationError, match="authentication failed"):
        parse_verified(text, auth_key="wrong-key", benchmarks_sha="sha-ok")

    with pytest.raises(EvaluationError, match="resource digest mismatch"):
        parse_verified(text, auth_key="k1", benchmarks_sha="other-sha")

    dup = json.dumps(env1) + "\n" + json.dumps(env1) + "\n"
    with pytest.raises(EvaluationError, match="nonce is missing or reused"):
        parse_verified(dup, auth_key="k1", benchmarks_sha="sha-ok")

    short = _sign_envelope(
        rows, auth_key="k1", benchmarks_sha="sha-ok", nonce="n3", workload_count=2
    )
    with pytest.raises(EvaluationError, match="incomplete result: 1/2"):
        parse_verified(json.dumps(short), auth_key="k1", benchmarks_sha="sha-ok")

    empty = _sign_envelope([], auth_key="k1", benchmarks_sha="sha-ok", nonce="n4")
    with pytest.raises(EvaluationError, match="produced no workloads"):
        parse_verified(json.dumps(empty), auth_key="k1", benchmarks_sha="sha-ok")


def test_crash_error_redacts_holdout_stderr_except_semantic_errors() -> None:
    plain = crash_error("benchmark", 1, "secret holdout shape M=9999\ncrashed")
    assert "M=9999" not in str(plain)
    assert "exited 1" in str(plain)

    semantic = crash_error(
        "benchmark",
        2,
        "holdout details\nSEMANTIC ERROR: illegal global store in kernel\n",
    )
    assert "SEMANTIC ERROR: illegal global store in kernel" in str(semantic)
    assert "holdout details" not in str(semantic)


def test_drop_caches_preserves_submission_and_results(tmp_path: Path) -> None:
    for cache in (".nv", ".triton", ".cache"):
        (tmp_path / cache).mkdir()
        (tmp_path / cache / "blob").write_text("x", encoding="utf-8")
    (tmp_path / "submission").mkdir()
    (tmp_path / "bench_results").mkdir()
    drop_caches(tmp_path)
    for cache in (".nv", ".triton", ".cache"):
        assert not (tmp_path / cache).exists()
    assert (tmp_path / "submission").is_dir()
    assert (tmp_path / "bench_results").is_dir()


class _ScriptedExecutor:
    def __init__(self, backend: str, *, handler=None) -> None:
        self.backend = backend
        self.identity: str | None = f"{backend}:sha256:test"
        self.requests: list[tuple[ExecRequest, list[str], dict[str, str]]] = []
        self._handler = handler

    def runtime_identity(self) -> str | None:
        return self.identity

    async def execute(
        self, request: ExecRequest, hooks: ExecHooks = DEFAULT_EXEC_HOOKS
    ) -> ExecResult:
        assert request.resources_dir is not None
        paths = ExecPaths(
            workspace=str(request.work_dir),
            resources=str(request.resources_dir),
            python="/usr/bin/python3",
        )
        assert request.build_command is not None
        argv, env = request.build_command(paths)
        self.requests.append((request, argv, env))
        if self._handler is not None:
            return self._handler(request, argv, env, hooks)

        if "--prewarm" in argv:
            (request.work_dir / ".nv").mkdir(parents=True, exist_ok=True)
            (request.work_dir / ".nv" / "jit.bin").write_text(
                "warmed", encoding="utf-8"
            )
            return ExecResult(
                exit_code=0,
                provenance=ExecProvenance(
                    runtime_digest=f"{self.backend}:sha256:test",
                    gpu_model="NVIDIA B200",
                    driver_version="575.00",
                    cuda_version="12.9",
                ),
            )

        assert (request.work_dir / ".nv" / "jit.bin").read_text(
            encoding="utf-8"
        ) == "warmed"
        out_path = Path(env["BENCH_OUTPUT_JSONL"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        signed = _sign_envelope(
            [{"id": "w1", "axes": {}, "passed": True, "speedup": 1.75}],
            auth_key=env["BENCH_INPUT_SECRET"],
            benchmarks_sha=Path(env["BENCH_REPO_ROOT"]).name,
        )
        out_path.write_text(json.dumps(signed) + "\n", encoding="utf-8")
        return ExecResult(
            exit_code=0,
            provenance=ExecProvenance(
                runtime_digest=f"{self.backend}:sha256:test",
                gpu_model="NVIDIA B200",
                driver_version="575.00",
                cuda_version="12.9",
            ),
            attempts=(
                LeaseAttempt(leased_at=10.0, ended_at=12.0, gpus=(0,), outcome="ok"),
            ),
        )

    async def aclose(self) -> None:
        return None


@pytest.mark.parametrize("backend", ["docker", "native"])
def test_judge_runner_requires_datasets_reuses_prewarm_and_cleans_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    task_dir = _make_prewarm_dataset_task(tmp_path / "tasks")
    task = load_task_toml(task_dir)
    cand = tmp_path / "cand"
    (cand / "solution").mkdir(parents=True)
    (cand / "solution" / "kernel.py").write_text("def run(x): return x\n")

    # Missing datasets must fail closed.
    _set_datasets_root(monkeypatch, tmp_path / "missing-ds")
    ex = _ScriptedExecutor(backend)
    runner = JudgeRunner(
        ex,
        work_root=tmp_path / "work",
        image="kda" if backend == "docker" else None,
    )
    try:
        with pytest.raises(EvaluationError, match="ds-alpha"):
            runner(cand, SubmissionSpec("s0", task, "solution/kernel.py"))

        ds_root = tmp_path / "ready-ds"
        _prepare_ready_dataset(ds_root)
        _set_datasets_root(monkeypatch, ds_root)

        r1 = runner(cand, SubmissionSpec("s1", task, "solution/kernel.py"))
        r2 = runner(cand, SubmissionSpec("s2", task, "solution/kernel.py"))
        assert r1.rows[0]["speedup"] == 1.75
        assert r2.rows[0]["speedup"] == 1.75
        assert r1.gpu_model == "NVIDIA B200"
        assert all(req.datasets for req, _argv, _env in ex.requests)

        # Prewarm ran exactly ONCE and was reused for s2!
        prewarms = [argv for _req, argv, _env in ex.requests if "--prewarm" in argv]
        evals = [
            (req, env) for req, argv, env in ex.requests if "--prewarm" not in argv
        ]
        assert len(prewarms) == 1
        assert len(evals) == 2
        assert evals[0][1]["BENCH_INPUT_SECRET"] != evals[1][1]["BENCH_INPUT_SECRET"]
        assert evals[0][1]["FLASHINFER_NO_DOWNLOAD"] == "1"
        assert evals[0][0].allow_network is False

        # Caches cleaned from eval_dir in finally:, lease JSONL recorded.
        assert not (tmp_path / "work" / "s1" / ".nv").exists()
        leases = (tmp_path / "work" / "gpu-evals.jsonl").read_text().splitlines()
        assert len(leases) == 2
        assert json.loads(leases[0])["backend"] == backend
    finally:
        runner.close()


def test_prewarm_is_reused_only_on_the_same_known_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_dir = _make_prewarm_dataset_task(tmp_path / "tasks")
    task = load_task_toml(task_dir)
    _prepare_ready_dataset(tmp_path / "ready-ds")
    _set_datasets_root(monkeypatch, tmp_path / "ready-ds")
    cand = tmp_path / "cand"
    (cand / "solution").mkdir(parents=True)
    (cand / "solution" / "kernel.py").write_text("def run(x): return x\n")
    ex = _ScriptedExecutor("docker")
    runner = JudgeRunner(ex, work_root=tmp_path / "work", image="kda")
    submissions = iter(range(100))

    def prewarms(identity: str | None) -> int:
        ex.identity = identity
        before = len(ex.requests)
        name = f"s{next(submissions)}"
        runner(cand, SubmissionSpec(name, task, "solution/kernel.py"))
        return sum("--prewarm" in argv for _r, argv, _e in ex.requests[before:])

    try:
        assert [prewarms("image-1"), prewarms("image-1")] == [1, 0]
        # Rebuilt under the same tag, or on another GPU model.
        assert [prewarms("image-2"), prewarms("image-2")] == [1, 0]
        assert prewarms("image-1") == 0
        assert [prewarms(None), prewarms(None)] == [1, 1]
        # Rebuilt while the cache was being warmed: warmed for nobody knows what.
        identities = iter(["image-3", "image-4"])
        with monkeypatch.context() as patch:
            patch.setattr(ex, "runtime_identity", lambda: next(identities))
            assert prewarms("image-3") == 1
        assert prewarms("image-3") == 1
    finally:
        runner.close()


@pytest.mark.parametrize("judge_only", [False, True])
@pytest.mark.parametrize("backend", ["kcoral", "slurm"])
def test_judge_runner_remote_backends_work_without_local_datasets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, judge_only: bool
) -> None:
    task_dir = _make_prewarm_dataset_task(tmp_path / "tasks", judge_only=judge_only)
    names = ("ds-alpha", "ds-alpha-hidden")[: 1 + judge_only]
    task = load_task_toml(task_dir)
    cand = tmp_path / "cand"
    (cand / "solution").mkdir(parents=True)
    (cand / "solution" / "kernel.py").write_text("def run(x): return x\n")

    # Orchestrator host has NO local datasets downloaded!
    _set_datasets_root(monkeypatch, tmp_path / "absent-on-orchestrator")
    ex = _ScriptedExecutor(backend)
    runner = JudgeRunner(ex, work_root=tmp_path / "work")
    try:
        res = runner(cand, SubmissionSpec("s-remote", task, "solution/kernel.py"))
        assert res.rows == [{"id": "w1", "axes": {}, "passed": True, "speedup": 1.75}]
        assert res.image_digest == f"{backend}:sha256:test"
        eval_reqs = [req for req, argv, _env in ex.requests if "--prewarm" not in argv]
        assert len(eval_reqs) == 1
        binding = eval_reqs[0].dataset_binding
        assert binding is not None
        # The judge-only dataset too, with its manifest's revision to check.
        assert binding.names == names
        assert set(binding.manifests) == set(names)

        prewarms = [req for req, argv, _e in ex.requests if "--prewarm" in argv]
        assert len(prewarms) == 1
        assert prewarms[0].dataset_binding == binding
    finally:
        runner.close()


def test_a_local_judge_needs_the_judge_only_datasets_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = load_task_toml(
        _make_prewarm_dataset_task(tmp_path / "tasks", judge_only=True)
    )
    _prepare_ready_dataset(tmp_path / "ready-ds")
    _set_datasets_root(monkeypatch, tmp_path / "ready-ds")
    with pytest.raises(EvaluationError, match="ds-alpha-hidden"):
        require_task_datasets(task)


def test_judge_runner_retries_baseline_aba_drift_and_fails_when_persistent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_dir = _make_prewarm_dataset_task(tmp_path / "tasks")
    ds_root = tmp_path / "ready-ds"
    _prepare_ready_dataset(ds_root)
    _set_datasets_root(monkeypatch, ds_root)
    task = load_task_toml(task_dir)
    cand = tmp_path / "cand"
    (cand / "solution").mkdir(parents=True)
    (cand / "solution" / "kernel.py").write_text("def run(x): return x\n")

    calls = 0

    def flaky_handler(req: ExecRequest, argv: list[str], env: dict[str, str], _hooks):
        nonlocal calls
        if "--prewarm" in argv:
            (req.work_dir / ".nv").mkdir(parents=True, exist_ok=True)
            (req.work_dir / ".nv" / "jit.bin").write_text("warmed", encoding="utf-8")
            return ExecResult(exit_code=0)
        calls += 1
        row = (
            {
                "id": "w1",
                "status": "error",
                "passed": False,
                "note": "baseline A/B/A drift exceeded 5%",
            }
            if calls < 3
            else {"id": "w1", "status": "ok", "passed": True, "speedup": 1.5}
        )
        out = Path(env["BENCH_OUTPUT_JSONL"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                _sign_envelope(
                    [row],
                    auth_key=env["BENCH_INPUT_SECRET"],
                    benchmarks_sha=Path(env["BENCH_REPO_ROOT"]).name,
                    nonce=f"n-{calls}",
                )
            )
            + "\n",
            encoding="utf-8",
        )
        return ExecResult(exit_code=0)

    ex = _ScriptedExecutor("docker", handler=flaky_handler)
    runner = JudgeRunner(ex, work_root=tmp_path / "work", image="kda")
    try:
        res = runner(cand, SubmissionSpec("s-drift", task, "solution/kernel.py"))
        assert calls == 3
        assert res.rows[0]["speedup"] == 1.5
    finally:
        runner.close()


def test_judge_runner_end_to_end_over_real_native_executor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_dir = _make_prewarm_dataset_task(tmp_path / "tasks")
    ds_root = tmp_path / "ready-ds"
    _prepare_ready_dataset(ds_root)
    _set_datasets_root(monkeypatch, ds_root)
    task = load_task_toml(task_dir)

    cand = tmp_path / "cand"
    (cand / "solution").mkdir(parents=True)
    (cand / "solution" / "kernel.py").write_text(
        "def run(x):\n    return x\n", encoding="utf-8"
    )

    executor = NativeExecutor(
        Path(sys.executable),
        lease_gpus=False,
        pin_environment=False,
    )
    runner = JudgeRunner(executor, work_root=tmp_path / "work")
    try:
        raw = runner(cand, SubmissionSpec("s-native", task, "solution/kernel.py"))
        assert raw.rows == [
            {"id": "w1", "axes": {}, "passed": True, "speedup": 2.25, "status": "ok"}
        ]
        assert len(raw.benchmarks_sha) == 64
    finally:
        runner.close()
    # One row: the executor reports its attempt as it ends and returns it too.
    (row,) = _lease_rows(tmp_path)
    assert (row["submission"], row["outcome"]) == ("s-native", "exit")


def _plain_task(root: Path, name: str = "plain_task"):
    task_dir = root / name
    task_dir.mkdir(parents=True)
    (task_dir / "TASK.md").write_text("# Task\n", encoding="utf-8")
    (task_dir / "baseline.py").write_text("def run(x):\n    return x\n")
    (task_dir / "eval.py").write_text("raise SystemExit(0)\n", encoding="utf-8")
    (task_dir / "task.toml").write_text(
        f'name = "{name}"\nlanguages = ["cute"]\n\n[eval]\nrunner = "script"\n'
        'entry = "eval.py"\n\n[size_policy]\nall_large = true\n',
        encoding="utf-8",
    )
    return load_task_toml(task_dir)


def _candidate(root: Path) -> Path:
    cand = root / "cand"
    (cand / "solution").mkdir(parents=True)
    (cand / "solution" / "kernel.py").write_text("def run(x): return x\n")
    return cand


def _signed_line(env: dict[str, str], row: dict[str, Any], nonce: str) -> str:
    signed = _sign_envelope(
        [row],
        auth_key=env["BENCH_INPUT_SECRET"],
        benchmarks_sha=Path(env["BENCH_REPO_ROOT"]).name,
        nonce=nonce,
    )
    return json.dumps(signed) + "\n"


def test_rows_of_an_attempt_the_executor_aborted_are_never_scored(
    tmp_path: Path,
) -> None:
    def foreign_retry(req: ExecRequest, _argv, env: dict[str, str], hooks: ExecHooks):
        # One execute() call, as DockerExecutor makes when a foreign process lands on
        # the card: the same request, command and secret, run twice.
        out = Path(env["BENCH_OUTPUT_JSONL"])
        out.parent.mkdir(parents=True)
        contaminated = {"id": "w1", "passed": True, "speedup": 9.9}
        with out.open("a") as aborted:
            aborted.write(_signed_line(env, contaminated, "first"))
            aborted.flush()
            hooks.on_output("err", "SEMANTIC ERROR: of the aborted attempt\n")
            hooks.on_attempt_reset(2, "foreign process", req.work_dir)
            assert sorted(p.name for p in req.work_dir.iterdir()) == ["submission"]
            # The aborted container is removed only later and still has its mount.
            aborted.write(_signed_line(env, contaminated, "late"))
        out.parent.mkdir(parents=True)
        with out.open("a") as clean:
            clean.write(
                _signed_line(env, {"id": "w1", "passed": True, "speedup": 1.0}, "n2")
            )
        return ExecResult(exit_code=0)

    runner = JudgeRunner(
        _ScriptedExecutor("docker", handler=foreign_retry), work_root=tmp_path / "work"
    )
    try:
        raw = runner(
            _candidate(tmp_path),
            SubmissionSpec("s-foreign", _plain_task(tmp_path), "solution/kernel.py"),
        )
    finally:
        runner.close()
    assert raw.rows == [{"id": "w1", "passed": True, "speedup": 1.0}]


def test_every_attempt_starts_from_a_clean_directory_snapshot_and_secret(
    tmp_path: Path,
) -> None:
    seen: list[dict[str, str]] = []

    def drifting(req: ExecRequest, _argv, env: dict[str, str], _hooks):
        assert [p.name for p in req.work_dir.iterdir()] == ["submission"]
        kernel = req.work_dir / "submission" / "solution" / "kernel.py"
        assert kernel.read_text() == "def run(x): return x\n"
        harness = req.resources_dir / "kda" / "harness" / "trace_judge.py"
        assert "# planted" not in harness.read_text()
        # No judge state is under the agent's reach, wherever its HOME points.
        assert req.resources_dir.is_relative_to(tmp_path / "work")

        out = Path(env["BENCH_OUTPUT_JSONL"])
        out.parent.mkdir(parents=True)
        seen.append(env)
        drift = {"id": "w1", "status": "error", "note": "baseline A/B/A drift exceeded"}
        clean = {"id": "w1", "status": "ok", "passed": True, "speedup": 1.5}
        out.write_text(_signed_line(env, clean if len(seen) == 3 else drift, "n"))
        # What a candidate could leave for the next attempt.
        for path in (
            req.work_dir / "kda" / "harness" / "trace_judge.py",
            req.work_dir / ".local/lib/python3.12/site-packages/usercustomize.py",
            kernel,
            harness,
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# planted\n")
        return ExecResult(exit_code=0)

    work = tmp_path / "work"
    runner = JudgeRunner(
        _ScriptedExecutor("docker", handler=drifting), work_root=work, image="img"
    )
    try:
        raw = runner(
            _candidate(tmp_path),
            SubmissionSpec("s-drift", _plain_task(tmp_path), "solution/kernel.py"),
        )
    finally:
        runner.close()
    assert raw.rows[0]["speedup"] == 1.5
    assert len({env["BENCH_INPUT_SECRET"] for env in seen}) == 3
    # Nothing of the snapshots or of the aborted attempts stays behind.
    assert {p.name for p in work.iterdir()} == {"s-drift"}


def test_an_evaluation_gives_up_when_no_gpu_comes_free(tmp_path: Path) -> None:
    waits: list[float | None] = []

    def no_gpu(req: ExecRequest, _argv, _env, _hooks):
        waits.append(req.lease_timeout_s)
        return ExecResult(
            exit_code=1, lease_timed_out=True, error_note="1 clean GPU(s) did not come"
        )

    runner = JudgeRunner(
        _ScriptedExecutor("docker", handler=no_gpu),
        work_root=tmp_path / "work",
        image="img",
    )
    try:
        with pytest.raises(EvaluationError, match="did not come"):
            runner(
                _candidate(tmp_path),
                SubmissionSpec("s-wait", _plain_task(tmp_path), "solution/kernel.py"),
            )
    finally:
        runner.close()
    assert waits == [20 * 60]


def test_results_are_not_read_through_a_link_the_candidate_left(tmp_path: Path) -> None:
    def linked(req: ExecRequest, _argv, env: dict[str, str], _hooks):
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        (req.work_dir / "bench_results").symlink_to(elsewhere)
        out = Path(env["BENCH_OUTPUT_JSONL"])
        out.write_text(_signed_line(env, {"id": "w1", "passed": True}, "n"))
        return ExecResult(exit_code=0)

    runner = JudgeRunner(
        _ScriptedExecutor("docker", handler=linked), work_root=tmp_path / "work"
    )
    try:
        with pytest.raises(EvaluationError, match="produced no results file"):
            runner(
                _candidate(tmp_path),
                SubmissionSpec("s-link", _plain_task(tmp_path), "solution/kernel.py"),
            )
    finally:
        runner.close()


def test_concurrent_evaluations_each_report_their_own_status(tmp_path: Path) -> None:
    both_running = threading.Barrier(2)

    class Executor(_ScriptedExecutor):
        async def execute(self, request, hooks=DEFAULT_EXEC_HOOKS):
            await asyncio.to_thread(both_running.wait, 10)
            # On the event loop's thread, which both evaluations share.
            hooks.on_status(
                QueueUpdate("docker", "running", note=f"on {request.exec_id}")
            )
            return ExecResult(exit_code=1)

    runner = JudgeRunner(Executor("docker"), work_root=tmp_path / "work")
    task, cand = _plain_task(tmp_path), _candidate(tmp_path)
    seen: dict[str, list[str | None]] = {"a": [], "b": []}

    def judge(sid: str) -> None:
        with (
            pytest.raises(EvaluationError),
            runner.status_listener(lambda update: seen[sid].append(update.note)),
        ):
            runner(cand, SubmissionSpec(sid, task, "solution/kernel.py"))

    threads = [threading.Thread(target=judge, args=(sid,)) for sid in seen]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    runner.close()
    assert seen == {"a": ["on judge-a-1"], "b": ["on judge-b-1"]}


def _native_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, eval_py: str
) -> tuple[JudgeRunner, SubmissionSpec]:
    """A judge on this host's GPU 0 for a task whose eval.py is ``eval_py``."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    task = _plain_task(tmp_path)
    (task.task_dir / "eval.py").write_text(eval_py, encoding="utf-8")
    executor = NativeExecutor(
        Path(sys.executable), lease_gpus=False, pin_environment=False
    )
    runner = JudgeRunner(executor, work_root=tmp_path / "work")
    return runner, SubmissionSpec("s-lease", task, "solution/kernel.py")


def _lease_rows(tmp_path: Path) -> list[dict[str, Any]]:
    lines = (tmp_path / "work" / "gpu-evals.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_an_evaluation_cancelled_on_its_gpu_keeps_its_lease_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = tmp_path / "started"
    eval_py = (
        "import pathlib, time\n"
        f"pathlib.Path({str(started)!r}).touch()\n"
        "time.sleep(60)\n"
    )
    runner, spec = _native_judge(tmp_path, monkeypatch, eval_py)
    cand = _candidate(tmp_path)
    raised: list[BaseException] = []

    def judge() -> None:
        try:
            runner(cand, spec)
        except BaseException as exc:  # noqa: BLE001 - what ended it is the point
            raised.append(exc)

    thread = threading.Thread(target=judge)
    thread.start()
    deadline = time.monotonic() + 20
    while not started.exists():
        assert time.monotonic() < deadline
        time.sleep(0.02)
    runner.close()  # its executor cancels what still runs
    thread.join(20)
    assert not thread.is_alive()
    assert [type(exc).__name__ for exc in raised] == ["CancelledError"]
    (row,) = _lease_rows(tmp_path)
    assert (row["submission"], row["outcome"], row["gpus"]) == (
        "s-lease",
        "cancelled",
        ["0"],
    )
    assert row["requested"] <= row["leased"] <= row["released"]


def test_an_evaluation_whose_executor_fails_after_the_lease_keeps_its_lease_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, spec = _native_judge(tmp_path, monkeypatch, "raise SystemExit(0)\n")

    def verify(_self, when: str) -> None:
        if when == "during":
            raise ExecutorError("the toolchain changed during the measurement")

    monkeypatch.setattr(NativeExecutor, "_verify_environment", verify)
    try:
        with pytest.raises(EvaluationError, match="toolchain changed"):
            runner(_candidate(tmp_path), spec)
    finally:
        runner.close()
    (row,) = _lease_rows(tmp_path)
    assert (row["submission"], row["outcome"], row["gpus"]) == (
        "s-lease",
        "error",
        ["0"],
    )


def test_the_wall_time_is_the_last_attempts_run_without_gpu_queueing() -> None:
    discarded = LeaseAttempt(
        leased_at=1.0, gpus=("0",), started_at=2.0, ended_at=9.0, outcome="foreign"
    )
    ran = LeaseAttempt(leased_at=30.0, gpus=("1",), started_at=40.0, ended_at=52.5)
    assert _run_seconds(ExecResult(exit_code=0, attempts=(discarded, ran))) == 12.5
    assert _run_seconds(ExecResult(exit_code=0)) is None
    # A wall clock stepped back mid-run measures nothing: unknown, not invalid.
    stepped = LeaseAttempt(leased_at=30.0, gpus=("1",), started_at=40.0, ended_at=39.0)
    assert _run_seconds(ExecResult(exit_code=0, attempts=(stepped,))) is None
