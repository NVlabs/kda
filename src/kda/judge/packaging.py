# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Package a kernel solution into a submission archive and run the submit path.

The docker-internal agent packs its ``solution/`` files into a tar.gz that is
whitelist-compatible with the judge's :func:`evaluator.extract_archive`, then hands
it to the judge. ``submit`` is the end-to-end path used by a local judge: pack ->
extract (whitelisted) -> evaluate trusted resources on an exclusive GPU -> record ->
feedback. A networked judge would move the extract/evaluate half behind an HTTP
endpoint; the artifact contract (this packer) is unchanged.

The agent commits on every real improvement and submits
on a concrete trigger — the candidate artifact changed AND a local advisory smoke
check passed. That policy lives
in the workspace's ``scripts/commit_and_submit.sh``; here we provide the artifact
contract (``pack_submission``) and the one-call submit path the wrapper invokes.
"""

from __future__ import annotations

import shutil
import tarfile
import tempfile
from pathlib import Path

from .evaluator import (
    DEFAULT_ALLOWED_SUFFIXES,
    AuthoritativeEvaluator,
    SubmissionSpec,
    extract_archive,
)
from .service import handle_submission


def pack_submission(
    solution_dir: Path,
    out_tar: Path,
    *,
    arcprefix: str = "solution",
    allowed_suffixes=DEFAULT_ALLOWED_SUFFIXES,
) -> list[str]:
    """Tar the eligible files under ``solution_dir`` as ``solution/<rel>`` entries.

    Only regular files with an allowed suffix are added (no symlinks), so the archive
    round-trips through the judge's whitelist extraction. Returns the archive names.
    """
    solution_dir = Path(solution_dir)
    names = []
    with tarfile.open(out_tar, "w:gz") as tar:
        for path in sorted(solution_dir.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            if path.suffix not in allowed_suffixes:
                continue
            arcname = f"{arcprefix}/{path.relative_to(solution_dir).as_posix()}"
            tar.add(path, arcname=arcname, recursive=False)
            names.append(arcname)
    return sorted(names)


def submit(
    solution_dir: Path,
    spec: SubmissionSpec,
    evaluator: AuthoritativeEvaluator,
    *,
    ledger_path: Path,
    per_workload_dir: Path,
    created_at_utc: str,
    work_dir: Path | None = None,
):
    """Full local submit: pack the solution, extract under the whitelist, evaluate, record.

    ``spec.entrypoint`` must be one of the packed files (e.g. ``solution/kernel.py``).
    """
    auto_work_dir = work_dir is None
    work_dir = Path(work_dir or tempfile.mkdtemp())
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        tar_path = work_dir / f"{spec.submission_id}.tar.gz"
        pack_submission(solution_dir, tar_path)
        extract_dir = work_dir / "extracted"
        if extract_dir.exists():
            shutil.rmtree(extract_dir)  # never mix a prior submission's files in
        relpaths = extract_archive(tar_path, extract_dir)
        return handle_submission(
            spec,
            extract_dir,
            relpaths,
            evaluator,
            ledger_path=ledger_path,
            per_workload_dir=per_workload_dir,
            created_at_utc=created_at_utc,
        )
    finally:
        if auto_work_dir:
            shutil.rmtree(work_dir, ignore_errors=True)
