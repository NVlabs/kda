# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Out-of-container evaluation: turn a submission into an authoritative report.

The judge runs entirely outside the agent's container. It:
  1. extracts ONLY the whitelisted files from the submitted archive — rejecting
     symlinks/hardlinks, path escapes, unexpected paths, and oversized/too-many
     files, so a submission can never write outside its own kernel artifact;
  2. hands the extracted artifact to a ``runner`` that evaluates it against
     KDA-owned benchmark resources on an exclusive GPU (nothing from the
     agent's container is trusted — see ``runner``);
  3. maps the runner's per-workload result into the immutable report schema,
     with ``size_class`` derived from the task's declarative ``SizePolicy``.

The runner is injected so this orchestration is unit-testable without a GPU.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tarfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from kda.harness.size_policy import LARGE
from kda.tasks.loader import timed_hidden_rows
from kda.tasks.spec import TaskSpec

from .report import (
    HOLDOUT_WORKLOAD_ID,
    InvalidReport,
    Provenance,
    SubmissionReport,
    WorkloadResult,
    build_report,
)

DEFAULT_ALLOWED_SUFFIXES = (".py", ".cuh", ".cu", ".h", ".hpp", ".cpp", ".cc", ".json")
DEFAULT_MAX_FILE_BYTES = 2_000_000
DEFAULT_MAX_FILES = 32
DEFAULT_MAX_MEMBERS = 4096


class SubmissionRejected(ValueError):
    """Raised when a submission archive violates the artifact contract."""


@dataclass(frozen=True)
class SubmissionSpec:
    submission_id: str
    task: TaskSpec
    entrypoint: str  # relative path of the kernel file within the submission

    @property
    def kernel(self) -> str:
        return self.task.name


@dataclass(frozen=True)
class RawResult:
    """What a runner returns after evaluating trusted resources on an exclusive GPU."""

    rows: list  # per-workload dicts: {"id","axes","passed","speedup"}
    benchmarks_sha: str
    image_digest: str
    gpu_model: str
    driver_version: str
    cuda_version: str
    # How long the benchmark ran, GPU queueing left out; None when unknown.
    wall_time_s: float | None = None
    accuracy: tuple[dict, ...] = ()


# A runner evaluates an extracted submission and returns a RawResult.
Runner = Callable[[Path, SubmissionSpec], RawResult]


@dataclass(frozen=True)
class AuthoritativeEvaluator:
    """Single authoritative evaluator driven by ``TaskSpec.size_policy``."""

    runner: Runner

    def evaluate(
        self,
        spec: SubmissionSpec,
        submission_dir: Path,
        relpaths: list[str],
        *,
        created_at_utc: str,
        source: str = "authoritative",
        check_syntax: bool = True,
    ) -> SubmissionReport:
        return evaluate(
            spec,
            submission_dir,
            relpaths,
            self.runner,
            created_at_utc=created_at_utc,
            source=source,
            check_syntax=check_syntax,
        )


def _safe_member(
    member: tarfile.TarInfo, *, allowed_prefix: str, allowed_suffixes, max_file_bytes
) -> bool:
    name = member.name
    if member.issym() or member.islnk() or member.isdev() or member.isfifo():
        raise SubmissionRejected(f"disallowed entry type: {name!r}")
    if name.startswith("/") or ".." in Path(name).parts:
        raise SubmissionRejected(f"path escape rejected: {name!r}")
    if member.isdir():
        return False
    if not member.isfile():
        raise SubmissionRejected(f"not a regular file: {name!r}")
    if not name.startswith(allowed_prefix):
        raise SubmissionRejected(f"outside allowed prefix {allowed_prefix!r}: {name!r}")
    if Path(name).suffix not in allowed_suffixes:
        raise SubmissionRejected(f"disallowed suffix: {name!r}")
    if member.size > max_file_bytes:
        raise SubmissionRejected(f"file too large ({member.size} bytes): {name!r}")
    return True


def extract_archive(
    tar_path: Path,
    dest: Path,
    *,
    allowed_prefix: str = "solution/",
    allowed_suffixes=DEFAULT_ALLOWED_SUFFIXES,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_files: int = DEFAULT_MAX_FILES,
    max_members: int = DEFAULT_MAX_MEMBERS,
) -> list[str]:
    """Extract only the whitelisted files from a submission tarball.

    Fail-closed: any symlink/hardlink/dev entry, path escape, path outside
    ``allowed_prefix``, disallowed suffix, oversize file, more than ``max_files``
    eligible files, or more than ``max_members`` total archive entries rejects the
    whole submission. Entries are scanned incrementally (not ``getmembers()``) so a
    header-bomb cannot exhaust memory before the count guard trips.
    """
    dest.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    with tarfile.open(tar_path, "r:*") as tar:
        files = []
        for total, member in enumerate(tar, start=1):
            if total > max_members:
                raise SubmissionRejected(f"too many archive entries: > {max_members}")
            if _safe_member(
                member,
                allowed_prefix=allowed_prefix,
                allowed_suffixes=allowed_suffixes,
                max_file_bytes=max_file_bytes,
            ):
                files.append(member)
                if len(files) > max_files:
                    raise SubmissionRejected(f"too many files: > {max_files}")
        if not files:
            raise SubmissionRejected("submission contains no eligible files")
        for member in files:
            src = tar.extractfile(member)
            data = src.read() if src else b""
            out = dest / member.name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            extracted.append(member.name)
    return sorted(extracted)


_SYNTAX_CHECK_PER_FILE_TIMEOUT_S = 5.0
_SYNTAX_CHECK_MAX_TIMEOUT_S = 30.0
_SYNTAX_CHECK_SCRIPT = """
import ast, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
for rel in json.loads(sys.argv[2]):
    try:
        ast.parse((root / rel).read_bytes(), filename=rel)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        lineno = getattr(exc, "lineno", None)
        msg = getattr(exc, "msg", None) or str(exc) or type(exc).__name__
        where = f"{rel}:{lineno}" if lineno else rel
        print(json.dumps({"where": where, "msg": msg}))
        sys.exit(2)
"""


def validate_python_syntax(submission_dir: Path, relpaths: Sequence[str]) -> None:
    """Stage 0 host pre-check: reject Python syntax errors before leasing a GPU.

    Runs ``ast.parse`` in a short-lived isolated child process (with warnings
    suppressed and stderr discarded) so adversarial inputs (deeply nested
    expressions causing ``RecursionError``, memory spikes, ``SyntaxWarning``
    floods, or slow parses) cannot crash or bloat the resident judge daemon.
    """
    py_files = [rel for rel in sorted(relpaths) if Path(rel).suffix == ".py"]
    if not py_files:
        return
    timeout_s = min(
        _SYNTAX_CHECK_MAX_TIMEOUT_S, _SYNTAX_CHECK_PER_FILE_TIMEOUT_S * len(py_files)
    )
    try:
        done = subprocess.run(
            [
                sys.executable,
                "-I",
                "-W",
                "ignore",
                "-c",
                _SYNTAX_CHECK_SCRIPT,
                str(submission_dir),
                json.dumps(py_files),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise SubmissionRejected("Python syntax check timed out") from exc
    if done.returncode == 0:
        return
    if done.returncode == 2:
        try:
            detail = json.loads(done.stdout.strip())
            where = detail["where"]
            msg = detail["msg"]
        except (ValueError, KeyError, TypeError):
            raise SubmissionRejected("Python syntax error in submission") from None
        raise SubmissionRejected(f"Python syntax error in {where}: {msg}")
    raise SubmissionRejected(
        "Python syntax check failed (unparseable or overly complex source)"
    )


def artifact_digest(files_dir: Path, relpaths: list[str]) -> str:
    """Content digest over the submitted files (stable, order-independent)."""
    h = hashlib.sha256()
    for rel in sorted(relpaths):
        h.update(rel.encode())
        h.update(b"\0")
        h.update((files_dir / rel).read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def _status_for(passed: bool, speedup, explicit=None) -> str:
    # A failed workload is "error" only if the runner explicitly says so (a runtime
    # exception rather than a numerical mismatch); passed rows never become error,
    # keeping status consistent with passed for validate_report.
    if not passed:
        return "error" if explicit == "error" else "incorrect"
    return "ok" if speedup else "candidate_only"


def _diagnostics_for(row, passed: bool):
    """Failure diagnostics of a public workload; the holdout and the hidden
    workloads never carry any."""
    diagnostics = row.get("diagnostics")
    if passed or str(row["id"]) == HOLDOUT_WORKLOAD_ID or row.get("hidden"):
        return None
    return diagnostics if isinstance(diagnostics, dict) else None


def evaluate(
    spec: SubmissionSpec,
    submission_dir: Path,
    relpaths: list[str],
    runner: Runner,
    *,
    created_at_utc: str,
    source: str = "authoritative",
    check_syntax: bool = True,
) -> SubmissionReport:
    """Evaluate an already-extracted submission into an immutable report.

    The runner does the pinned-snapshot + exclusive-GPU evaluation; this maps its
    per-workload rows into the schema and stamps provenance (including the content
    digest of the exact submitted files).
    """
    if check_syntax:
        validate_python_syntax(submission_dir, relpaths)
    raw = runner(submission_dir, spec)
    workloads = []
    for row in raw.rows:
        # Only a hidden-scored task's judge-only rows have a timed flag and a weight.
        scoring = spec.task.scoring.mode == "hidden" and bool(row.get("hidden"))
        passed = bool(row["passed"])
        speedup = row.get("speedup")
        row_id = str(row["id"])
        size_class = (
            LARGE
            if row_id == HOLDOUT_WORKLOAD_ID
            else spec.task.size_policy.classify(
                row["axes"],
                row_size_class=row.get("size_class"),
                task_name=spec.task.name,
            )
        )
        raw_stage = row.get("stage")
        stage = str(raw_stage) if isinstance(raw_stage, str) and raw_stage else None
        workloads.append(
            WorkloadResult(
                workload_id=(
                    f"{row['source_definition']}:{row['uuid']}"
                    if "source_definition" in row and "uuid" in row
                    else row_id
                ),
                size_class=size_class,
                passed=passed,
                status=_status_for(passed, speedup, row.get("status")),
                speedup=speedup if passed else None,
                note=str(row.get("note", "")),
                diagnostics=_diagnostics_for(row, passed),
                hidden=bool(row.get("hidden")),
                stage=stage,
                baseline_ms=row.get("baseline_ms") if passed else None,
                kernel_ms=row.get("kernel_ms") if passed else None,
                timed=bool(row.get("timed", True)) if scoring else True,
                weight=row.get("weight", 1.0) if scoring else 1.0,
            )
        )
    task = spec.task
    if (
        task.scoring.mode == "hidden"
        and source == "authoritative"
        and all(w.passed for w in workloads)
        and sum(w.hidden and w.timed for w in workloads)
        != timed_hidden_rows(task.task_dir / task.eval.entry, task.name)
    ):
        # A missing row would otherwise just leave the score to the others.
        raise InvalidReport("the run did not time every timed judge-only row")
    timing_mode = raw.rows[0].get("timing_mode") if raw.rows else None
    if any(row.get("timing_mode") != timing_mode for row in raw.rows):
        raise InvalidReport("inconsistent timing_mode across workloads")
    provenance = Provenance(
        benchmarks_sha=raw.benchmarks_sha,
        timing_mode=timing_mode,
        artifact_digest=artifact_digest(submission_dir, relpaths),
        judge_image_digest=raw.image_digest,
        gpu_model=raw.gpu_model,
        driver_version=raw.driver_version,
        cuda_version=raw.cuda_version,
    )
    return build_report(
        submission_id=spec.submission_id,
        kernel=spec.kernel,
        created_at_utc=created_at_utc,
        provenance=provenance,
        workloads=tuple(workloads),
        source=source,
        scoring_mode=spec.task.scoring.mode,
        wall_time_s=raw.wall_time_s,
        accuracy=raw.accuracy,
    )
