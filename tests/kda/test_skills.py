# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path, PurePosixPath

import pytest

from kda import skills

ROOT = Path(__file__).parents[2] / "skills"


def test_registry_matches_the_bundled_skills():
    names = {path.parent.name for path in ROOT.glob("*/SKILL.md")}
    assert (
        names
        == set(skills.SKILLS)
        == {"sm90-hardware", "sm100-hardware", "kernel-profiling"}
    )
    for name in names:
        assert f"name: {name}\n" in (ROOT / name / "SKILL.md").read_text()


def test_explicit_selection():
    assert skills.parse_skills("") == ()
    assert skills.agents_section(()) == ""
    assert skills.parse_skills(" kernel-profiling, kernel-profiling ") == (
        "kernel-profiling",
    )
    with pytest.raises(ValueError, match="one hardware skill"):
        skills.parse_skills("sm90-hardware,sm100-hardware")
    with pytest.raises(ValueError, match="unknown skill"):
        skills.parse_skills("../other")


def test_snapshot_preserves_probes_and_reference_data(tmp_path):
    names = skills.default_skills("b300")
    skills.snapshot_skills(ROOT, tmp_path, names)
    probes = tmp_path / "sm100-hardware/scripts"
    assert (probes / "mma_cost.cu").is_file()
    assert (probes / "recorded/mma_cost.out").is_file()
    assert (tmp_path / "kernel-profiling/reference/ncu.md").is_file()
    assert (tmp_path / "kernel-profiling/scripts/analyze_reports.py").is_file()


def test_missing_skill_content_is_refused(tmp_path):
    name = "kernel-profiling"
    (tmp_path / name).mkdir()
    with pytest.raises(FileNotFoundError, match="skill has no SKILL.md"):
        skills.skill_mounts(tmp_path, [name], PurePosixPath("/r"))
    with pytest.raises(FileNotFoundError, match="skill has no SKILL.md"):
        skills.snapshot_skills(tmp_path, tmp_path / "dest", [name])


def test_manual_staging_copies_the_skills_into_each_agent_directory(tmp_path):
    sources = [ROOT / name for name in skills.default_skills("h200")]
    skills.stage_skills(tmp_path, sources)
    for destination in (".claude/skills", ".codex/skills", ".kimi-code/skills"):
        for source in sources:
            assert (tmp_path / destination / source.name / "SKILL.md").is_file()
    assert not (tmp_path / ".agents/skills").exists()


def test_snapshot_is_stable_across_seeds(tmp_path):
    name = "kernel-profiling"
    source, root = tmp_path / "skills", tmp_path / "experiment"
    (source / name).mkdir(parents=True)
    text = source / name / "SKILL.md"
    text.write_text("first revision")
    skills.snapshot_skills(source, root, [name])
    text.write_text("second revision")
    skills.snapshot_skills(source, root, [name])
    assert (root / name / "SKILL.md").read_text() == "first revision"
