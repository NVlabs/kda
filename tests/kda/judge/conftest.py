# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest


@pytest.fixture
def docker_host(monkeypatch):
    """The judge's main() picks a docker daemon; give it one on any host."""
    monkeypatch.setenv("DOCKER_HOST", "unix:///test/docker.sock")


@pytest.fixture
def hidden_task(tmp_path):
    """Make a hidden-scored trace task with one public row and ``timed`` timed
    hidden rows."""
    import json

    from kda.tasks import load_task_toml

    def make(timed=1):
        task = tmp_path / "hidden_task"
        task.mkdir()
        (task / "TASK.md").write_text("# Hidden task\n")
        (task / "baseline.py").write_text("def run(*args): return args\n")
        (task / "trace.json").write_text(json.dumps({"workloads": ["w.jsonl"]}))
        row = json.dumps({"workload": {"axes": {}}}) + "\n"
        (task / "w.jsonl").write_text(row)
        (task / "w.hidden.jsonl").write_text(row * timed)
        (task / "task.toml").write_text(
            'name = "hidden_task"\nlanguages = ["cute"]\n'
            '[eval]\nrunner = "trace"\nentry = "trace.json"\n'
            '[scoring]\nmode = "hidden"\ntime_budget_s = 600\n'
        )
        return load_task_toml(task)

    return make
