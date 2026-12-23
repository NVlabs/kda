# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A trace task's workload rows, and which of them are judge-only."""

from __future__ import annotations

import json
from pathlib import Path


def _read(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def workload_rows(
    config_dir: Path, workloads: list[str], *, dev: bool = False
) -> list[dict]:
    """The rows of a trace config's ``workloads`` files, in file order.

    Visibility follows the file. Only a sibling named <stem>.hidden.jsonl
    supplies private rows, and development runs never open it.
    """
    rows = []
    for rel in workloads:
        path = Path(config_dir) / rel
        rows.extend({**row, "hidden": False} for row in _read(path))
        companion = path.with_suffix(".hidden.jsonl")
        if not dev and companion.is_file():
            rows += [{**row, "hidden": True} for row in _read(companion)]
    return rows
