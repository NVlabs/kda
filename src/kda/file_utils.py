# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import shutil
from collections.abc import Iterable
from pathlib import Path


def copy_files(
    src_dir: Path,
    dst_dir: Path,
    files: Iterable[tuple[str, str]],
) -> None:
    for src_rel, dst_rel in files:
        src = src_dir / src_rel
        dst = dst_dir / dst_rel

        dst.parent.mkdir(parents=True, exist_ok=True)

        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
