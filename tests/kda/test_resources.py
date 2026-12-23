# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from kda.resources import resource_digest


def test_resource_digest_ignores_python_bytecode(tmp_path) -> None:
    (tmp_path / "benchmark.py").write_text("VALUE = 1\n", encoding="utf-8")
    before = resource_digest(tmp_path)

    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "benchmark.cpython-312.pyc").write_bytes(b"volatile")

    assert resource_digest(tmp_path) == before


def test_resource_digest_follows_a_resource_change(tmp_path) -> None:
    # A resident judge must not keep scoring against a digest of the old tree.
    (tmp_path / "benchmark.py").write_text("VALUE = 1\n", encoding="utf-8")
    before = resource_digest(tmp_path)
    (tmp_path / "benchmark.py").write_text("VALUE = 2\n", encoding="utf-8")
    assert resource_digest(tmp_path) != before
