# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The benchmark harness in a cell's repo, which its agent must not change.

``launcher/cellctl.sh`` binds each of these read-only over the cell's own mount in the agent
container, and ``launcher/broker.py`` does the same in every GPU job, so the agent can read and
run the harness but neither it nor a command it runs can write to it:

    python -m kda.harness volumes --repo <cell>/repo --target /workspace/repo

prints those mounts as ``docker run`` arguments, one per line. The list is the one the workspace's
``scripts/bench_record.py`` hashes into every recorded run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path, PurePosixPath

PROTECTED = ("dataset", "baseline_kernels", "scripts", "pyproject.toml", "uv.lock")


def harness_mounts(
    repo: Path, target: PurePosixPath
) -> list[tuple[Path, PurePosixPath]]:
    """(host path, path in the container) for each part of the harness the repo holds."""
    return [
        (repo / name, target / name) for name in PROTECTED if (repo / name).exists()
    ]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="KDA benchmark harness")
    sub = parser.add_subparsers(dest="cmd", required=True)
    volumes = sub.add_parser(
        "volumes", help="print the read-only docker -v arguments for the harness"
    )
    volumes.add_argument("--repo", type=Path, required=True, help="the cell's repo")
    volumes.add_argument(
        "--target", default="/workspace/repo", help="the repo in the container"
    )
    args = parser.parse_args(argv)
    for host, container in harness_mounts(
        args.repo.resolve(), PurePosixPath(args.target)
    ):
        print(f"-v\n{host}:{container}:ro")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
