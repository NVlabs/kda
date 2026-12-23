# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
from pathlib import Path

SNAPSHOT_KDA_INIT = (
    "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
    "# SPDX-License-Identifier: Apache-2.0\n"
)
RESOURCE_ROOT = Path(__file__).parent / "resources"
_IGNORED_DIGEST_DIRS = frozenset({"bench_results", "submission", "datasets"})


def harness_root() -> Path:
    return Path(__file__).parent / "harness"


def agent_workspace_root() -> Path:
    return RESOURCE_ROOT / "agent_workspace"


def gpu_environment_root() -> Path:
    return RESOURCE_ROOT / "gpu_env"


def resource_digest(root: Path) -> str:
    digest = hashlib.sha256()
    files = (
        path
        for path in root.rglob("*")
        if path.is_file()
        and not _IGNORED_DIGEST_DIRS.intersection(path.relative_to(root).parts)
        and not path.relative_to(root).parts[0].startswith(".")
        and "__pycache__" not in path.parts
        and path.suffix not in {".pyc", ".pyo"}
    )
    for path in sorted(files):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()
