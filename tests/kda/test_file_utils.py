# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from stat import S_IMODE

from kda.file_utils import copy_files


def test_copy_files_copies_file_to_nested_destination(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    src_dir.mkdir()

    source = src_dir / "source.txt"
    source.write_text("hello\n", encoding="utf-8")
    source.chmod(0o744)

    copy_files(src_dir, dst_dir, [("source.txt", "nested/copied.txt")])

    copied = dst_dir / "nested" / "copied.txt"
    assert copied.read_text(encoding="utf-8") == "hello\n"
    assert S_IMODE(copied.stat().st_mode) == 0o744


def test_copy_files_copies_directory_tree_and_merges(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    (src_dir / "tree" / "nested").mkdir(parents=True)
    (src_dir / "tree" / "root.txt").write_text("root\n", encoding="utf-8")
    (src_dir / "tree" / "nested" / "leaf.txt").write_text("leaf\n", encoding="utf-8")

    existing = dst_dir / "bundle" / "nested" / "existing.txt"
    existing.parent.mkdir(parents=True)
    existing.write_text("existing\n", encoding="utf-8")

    copy_files(src_dir, dst_dir, [("tree", "bundle")])

    assert (dst_dir / "bundle" / "root.txt").read_text(encoding="utf-8") == "root\n"
    assert (dst_dir / "bundle" / "nested" / "leaf.txt").read_text(
        encoding="utf-8"
    ) == "leaf\n"
    assert existing.read_text(encoding="utf-8") == "existing\n"


def test_copy_files_overwrites_existing_file(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    src_dir.mkdir()
    (dst_dir / "nested").mkdir(parents=True)

    (src_dir / "replacement.txt").write_text("new\n", encoding="utf-8")
    destination = dst_dir / "nested" / "target.txt"
    destination.write_text("old\n", encoding="utf-8")

    copy_files(src_dir, dst_dir, [("replacement.txt", "nested/target.txt")])

    assert destination.read_text(encoding="utf-8") == "new\n"


def test_copy_files_processes_multiple_entries(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    dst_dir = tmp_path / "dst"
    (src_dir / "config").mkdir(parents=True)
    (src_dir / "readme.md").write_text("# Title\n", encoding="utf-8")
    (src_dir / "config" / "settings.toml").write_text(
        "enabled = true\n", encoding="utf-8"
    )

    copy_files(
        src_dir,
        dst_dir,
        [
            ("readme.md", "docs/README.md"),
            ("config", "runtime/config"),
        ],
    )

    assert (dst_dir / "docs" / "README.md").read_text(encoding="utf-8") == "# Title\n"
    assert (dst_dir / "runtime" / "config" / "settings.toml").read_text(
        encoding="utf-8"
    ) == "enabled = true\n"
