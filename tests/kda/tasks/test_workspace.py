# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import importlib.util
import json
import subprocess
import tarfile
import tomllib
from pathlib import Path

import pytest

from kda.harness.size_policy import SizePolicy
from kda.tasks import Task, load_task_toml, resolve_task
from kda.tasks.workspace import stage_task_workspace

JUDGE_MATRIX = Path(__file__).resolve().parents[3] / "tools" / "judge_matrix.py"


def test_the_base_commit_carries_the_agents_instructions_whatever_git_ignores(
    tmp_path, monkeypatch
) -> None:
    ignored = tmp_path / "ignored"
    ignored.write_text(".claude/\nAGENTS.md\n")
    config = tmp_path / "gitconfig"
    config.write_text(f"[core]\n\texcludesFile = {ignored}\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))

    stage_task_workspace(resolve_task("gdn_prefill"), tmp_path / "work")

    held = subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path / "work/repo"),
            "ls-tree",
            "-r",
            "--name-only",
            "HEAD",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert {"AGENTS.md", ".claude/settings.json"} <= set(held)


def test_task_workspace_is_staged_from_harness_and_task_dir(tmp_path) -> None:
    task = resolve_task("gdn_prefill")

    stage_task_workspace(task, tmp_path)

    repo = tmp_path / "repo"
    assert (repo / "AGENTS.md").is_file()
    settings = json.loads((repo / ".claude/settings.json").read_text())
    # No Claude Code trailer on the cell's commits, whichever model wrote them.
    assert settings["attribution"] == {"commit": "", "pr": ""}
    assert not (repo / ".codex/config.toml").exists()
    assert (repo / "baseline_kernels/gdn_prefill.py").is_file()
    # A directory baseline's module reads the files staged beside it.
    assert (repo / "baseline_kernels/baseline_solution.json").is_file()
    assert not (repo / "baseline_kernels/kernel.py").exists()
    assert not (repo / "baseline_kernels/moe.py").exists()
    assert (repo / "scripts/bench_kernel.sh").is_file()
    assert not (repo / "scripts/bench_fast.py").exists()
    assert (repo / "dataset/kda/__init__.py").is_file()
    assert (repo / "dataset/kda/harness/bench_common.py").is_file()
    assert (repo / "dataset/kda/harness/candidate_worker.py").is_file()
    assert (repo / "dataset/task/eval.py").is_file()
    assert (repo / "dataset/task/task.toml").is_file()
    assert not (repo / "dataset/task/TASK.md").exists()
    assert (repo / "pyproject.toml").is_file()
    assert (repo / "uv.lock").is_file()
    assert (
        subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        == ""
    )
    assert (tmp_path / "repo_base_sha").read_text(encoding="utf-8").strip()


def test_dsa_workspace_exposes_one_baseline_interface(tmp_path) -> None:
    stage_task_workspace(resolve_task("dsa_attention"), tmp_path)

    repo = tmp_path / "repo"
    workloads = repo / "dataset/task/workloads"
    assert not (workloads / "baseline_solution.json").exists()
    inputs = json.loads((workloads / "definition.json").read_text())["inputs"]
    assert list(inputs)[-1] == "max_seq_len"
    source = (repo / "baseline_kernels/dsa_attention.py").read_text()
    run = next(
        fn
        for fn in ast.parse(source).body
        if isinstance(fn, ast.FunctionDef) and fn.name == "run"
    )
    assert [arg.arg for arg in run.args.args] == list(inputs)


def test_gdn2_backward_workspace_stages_eval_and_omits_holdout(tmp_path) -> None:
    stage_task_workspace(resolve_task("gdn2_backward"), tmp_path)

    repo = tmp_path / "repo"
    assert (repo / "baseline_kernels/gdn2_backward.py").is_file()
    assert (repo / "dataset/task/eval.py").is_file()
    assert (repo / "dataset/task/baseline.py").is_file()
    assert not (repo / "dataset/task/holdout.py").exists()


def test_kda_forward_workspace_omits_private_holdout(tmp_path) -> None:
    stage_task_workspace(resolve_task("kda_forward"), tmp_path)

    task_dir = tmp_path / "repo/dataset/task"
    assert (task_dir / "eval.py").is_file()
    assert (task_dir / "stress_probes.py").is_file()
    assert not (task_dir / "holdout.py").exists()


def test_kda_backward_workspace_stages_only_graph_free_baseline(tmp_path) -> None:
    stage_task_workspace(resolve_task("kda_backward"), tmp_path)

    task_dir = tmp_path / "repo/dataset/task"
    baseline = task_dir / "baseline.py"
    assert baseline.is_file()
    source = baseline.read_text()
    assert "chunk_kda_bwd(" in source
    assert "torch.autograd" not in source
    assert "chunk_kda(" not in source
    assert (task_dir / "eval.py").is_file()
    assert not (task_dir / "holdout.py").exists()


def test_staged_task_toml_strips_judge_only_and_excludes_secrets(
    tmp_path: Path,
) -> None:
    ext = tmp_path / "ext" / "secret_task"
    ext.mkdir(parents=True)
    (ext / "TASK.md").write_text("# Secret task\n", encoding="utf-8")
    (ext / "eval.py").write_text("# eval\n", encoding="utf-8")
    (ext / "baseline.py").write_text("def run(): pass\n", encoding="utf-8")
    (ext / "holdout.py").write_text("SECRET = 1\n", encoding="utf-8")
    (ext / "extra_holdout.py").write_text("SECRET = 2\n", encoding="utf-8")
    (ext / "workloads.hidden.jsonl").write_text("{}\n", encoding="utf-8")
    (ext / "private_probe.py").write_text("SECRET = 3\n", encoding="utf-8")
    (ext / "correct_reference.py").write_text("def run(): pass\n", encoding="utf-8")
    (ext / "task.toml").write_text(
        """
name = "secret_task"
languages = ["cute"]

[runtime]
default = "example:custom"

[eval]
runner = "script"
entry = "eval.py"

[size_policy]
all_large = true

[workspace]
baseline = "baseline.py"
judge_only = ["private_*.py"]
correct_reference = "correct_reference.py"
""".strip()
        + "\n",
        encoding="utf-8",
    )

    spec = load_task_toml(ext)
    work_dir = tmp_path / "work"
    stage_task_workspace(spec, work_dir)

    staged = work_dir / "repo" / "dataset" / "task"
    assert (staged / "eval.py").is_file()
    assert (staged / "baseline.py").is_file()
    for hidden in (
        "TASK.md",
        "holdout.py",
        "extra_holdout.py",
        "workloads.hidden.jsonl",
        "private_probe.py",
        "correct_reference.py",
    ):
        assert not (staged / hidden).exists(), hidden

    sanitized = tomllib.loads((staged / "task.toml").read_text(encoding="utf-8"))
    assert sanitized["runtime"] == {"default": "example:custom"}
    assert sanitized["workspace"] == {"baseline": "baseline.py"}


def test_staged_task_toml_keeps_hidden_scoring_without_a_size_policy(
    tmp_path: Path,
) -> None:
    ext = tmp_path / "ext" / "hidden_task"
    ext.mkdir(parents=True)
    (ext / "TASK.md").write_text("# Hidden task\n", encoding="utf-8")
    (ext / "baseline.py").write_text("def run(): pass\n", encoding="utf-8")
    (ext / "trace.json").write_text('{"workloads": ["w.jsonl"]}', encoding="utf-8")
    (ext / "w.jsonl").write_text('{"workload": {"axes": {}}}\n', encoding="utf-8")
    (ext / "w.hidden.jsonl").write_text('{"workload": {"axes": {}}}\n')
    (ext / "task.toml").write_text(
        'name = "hidden_task"\nlanguages = ["cute"]\n'
        '[eval]\nrunner = "trace"\nentry = "trace.json"\n'
        '[scoring]\nmode = "hidden"\ntime_budget_s = 300\n',
        encoding="utf-8",
    )
    stage_task_workspace(load_task_toml(ext), tmp_path / "work")

    staged = tmp_path / "work" / "repo" / "dataset" / "task" / "task.toml"
    sanitized = tomllib.loads(staged.read_text(encoding="utf-8"))
    assert sanitized["scoring"] == {"mode": "hidden", "time_budget_s": 300}
    assert "size_policy" not in sanitized
    # The agent's own bench runs load the same all-large policy as the judge.
    assert SizePolicy.load_from_task_toml(staged) == SizePolicy(all_large=True)


def _task_with_judge_only(root: Path, pattern: str) -> Path:
    task_dir = root / "probe_task"
    for rel in (
        "TASK.md",
        "eval.py",
        "baseline.py",
        "x",
        "public/x.py",
        "private/x",
        "private/sub/y.py",
        "holdout/z.py",
    ):
        path = task_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {rel}\n", encoding="utf-8")
    (task_dir / "task.toml").write_text(
        f"""
name = "probe_task"
languages = ["cute"]

[eval]
runner = "script"
entry = "eval.py"

[size_policy]
all_large = true

[workspace]
judge_only = ["{pattern}"]
""",
        encoding="utf-8",
    )
    return task_dir


@pytest.mark.parametrize(
    ("pattern", "hidden"),
    [
        ("private", {"private/x", "private/sub/y.py"}),
        ("./private", {"private/x", "private/sub/y.py"}),
        ("private/", {"private/x", "private/sub/y.py"}),
        ("./private/", {"private/x", "private/sub/y.py"}),
        ("private/**", {"private/x", "private/sub/y.py"}),
        ("private/**/*.py", {"private/sub/y.py"}),
        ("holdout/", {"holdout/z.py"}),
        ("**/holdout", {"holdout/z.py"}),
        ("x", {"x", "private/x"}),
        ("**/x", {"x", "private/x"}),
        ("./**/x", {"x", "private/x"}),
        ("private/x", {"private/x"}),
        ("sub", {"private/sub/y.py"}),
    ],
)
def test_judge_only_patterns_hide_what_they_name(
    tmp_path: Path, pattern: str, hidden: set[str]
) -> None:
    spec = load_task_toml(_task_with_judge_only(tmp_path, pattern))
    stage_task_workspace(spec, tmp_path / "work")

    def files(root: Path) -> set[str]:
        return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}

    staged = files(tmp_path / "work/repo/dataset/task")
    assert files(spec.task_dir) - staged == {"TASK.md", *hidden}


def test_a_baseline_bundle_is_copied_like_the_public_task_tree(tmp_path: Path) -> None:
    """The agent's workspace and the self-check's submission both get the bundle's public
    files: never a judge-only file, a holdout, or whatever a link names."""
    task_dir = tmp_path / "bundled"
    bundle = task_dir / "baseline"
    for rel in ("TASK.md", "eval.py", "baseline/kernel.py", "baseline/data.json"):
        (task_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (task_dir / rel).write_text(f"# {rel}\n", encoding="utf-8")
    (bundle / "secret.json").write_text("{}", encoding="utf-8")
    (bundle / "holdout.py").write_text("SECRET = 1\n", encoding="utf-8")
    (tmp_path / "outside.json").write_text("{}", encoding="utf-8")
    (bundle / "link.json").symlink_to(tmp_path / "outside.json")
    # A link elsewhere in the task, into a directory nobody may read, is passed over.
    (tmp_path / "locked").mkdir()
    (task_dir / "data").symlink_to(tmp_path / "locked" / "x.bin")
    (task_dir / "task.toml").write_text(
        'name = "bundled"\nlanguages = ["cute"]\n[eval]\nrunner = "script"\n'
        'entry = "eval.py"\n[size_policy]\nall_large = true\n'
        '[workspace]\nbaseline = "baseline"\njudge_only = ["baseline/secret.json"]\n',
        encoding="utf-8",
    )
    spec = load_task_toml(task_dir)
    module = importlib.util.spec_from_file_location("judge_matrix", JUDGE_MATRIX)
    judge_matrix = importlib.util.module_from_spec(module)
    module.loader.exec_module(judge_matrix)
    (tmp_path / "locked").chmod(0)
    try:
        stage_task_workspace(spec, tmp_path / "work")
        judge_matrix._drop(tmp_path / "matrix", "bundled-cute", spec)
    finally:
        (tmp_path / "locked").chmod(0o700)

    staged = tmp_path / "work/repo/baseline_kernels"
    assert {p.name for p in staged.rglob("*")} == {"bundled.py", "data.json"}
    archive = tmp_path / "matrix/submissions/matrix/bundled-cute/submission.tar.gz"
    with tarfile.open(archive) as tar:
        assert set(tar.getnames()) == {"solution/kernel.py", "solution/data.json"}


@pytest.mark.parametrize("pattern", ["privat", "Private/", "public/y.py", "eval.py/"])
def test_judge_only_pattern_matching_nothing_is_an_error(
    tmp_path: Path, pattern: str
) -> None:
    with pytest.raises(ValueError, match="matches nothing"):
        load_task_toml(_task_with_judge_only(tmp_path, pattern))


def test_dataset_backed_tasks_link_datasets_and_stage_manifest(tmp_path) -> None:
    from kda.datasets import datasets_root

    for task_name in ("kda_forward", "moe"):
        work = tmp_path / task_name
        stage_task_workspace(resolve_task(task_name), work)
        repo = work / "repo"
        link = repo / "dataset/datasets"
        assert link.is_symlink() and link.readlink() == datasets_root().resolve()
        assert (repo / "dataset/task/manifest.json").is_file()
        # The link is host-specific and never part of the committed workspace.
        status = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        assert status == ""


def test_judge_only_datasets_stay_out_of_the_agents_workspace_and_jobs(
    tmp_path: Path,
) -> None:
    from kda.backends.jobs import _discover_repo_datasets, snapshot_workspace

    task_dir = tmp_path / "tasks" / "ds_task"
    (task_dir / "manifests").mkdir(parents=True)
    for rel in ("TASK.md", "eval.py", "baseline.py"):
        (task_dir / rel).write_text("# x\n", encoding="utf-8")
    for name in ("pub", "pub-hidden"):
        manifest = {
            "name": name,
            "repo_id": "kda/ds",
            "revision": "a" * 40,
            "folder": name,
            "files": {"x.safetensors": {"size": 1, "sha256": "0" * 64}},
        }
        (task_dir / "manifests" / f"{name}.json").write_text(json.dumps(manifest))
    (task_dir / "task.toml").write_text(
        'name = "ds_task"\nlanguages = ["cute"]\ndatasets = ["pub"]\n'
        'judge_datasets = ["pub-hidden"]\n[eval]\nrunner = "script"\n'
        'entry = "eval.py"\n[size_policy]\nall_large = true\n',
        encoding="utf-8",
    )
    stage_task_workspace(load_task_toml(task_dir), tmp_path / "work")

    repo = tmp_path / "work" / "repo"
    staged = repo / "dataset" / "task"
    assert (staged / "manifests/pub.json").is_file()
    assert not (staged / "manifests/pub-hidden.json").exists()
    sanitized = tomllib.loads((staged / "task.toml").read_text(encoding="utf-8"))
    assert sanitized["datasets"] == ["pub"] and "judge_datasets" not in sanitized
    for path in repo.rglob("*"):
        if ".git" not in path.parts and path.is_file() and not path.is_symlink():
            assert b"pub-hidden" not in path.read_bytes(), path
    # What an agent's GPU job binds: the task's own datasets only.
    names = _discover_repo_datasets(repo)
    assert names == ("pub",)
    binding = snapshot_workspace(
        repo, tmp_path / "snap", job_id="j-1", backend="slurm", dataset_names=names
    )
    assert binding is not None and binding.names == ("pub",)


def test_tasks_without_datasets_stage_no_link(tmp_path) -> None:
    for task_name in ("kda_backward", "gdn_prefill"):
        work = tmp_path / task_name
        stage_task_workspace(resolve_task(task_name), work)
        assert not (work / "repo/dataset/datasets").exists()


def test_agents_md_has_a_skills_section_only_when_the_cell_mounts_skills(
    tmp_path,
) -> None:
    from kda.resources import agent_workspace_root
    from kda.skills import agents_section, default_skills

    template = (agent_workspace_root() / "AGENTS.md").read_text()
    name = "sparse_mla_prefill_h64_d512"
    Task.load(name).setup(tmp_path / "none")
    assert (tmp_path / "none/repo/AGENTS.md").read_text() == template

    selected = default_skills("gb300")
    Task.load(name, language="cuda").setup(tmp_path / "cuda", selected)
    repo = tmp_path / "cuda/repo"
    agents = (repo / "AGENTS.md").read_text()
    assert agents == template + agents_section(selected)
    assert "## Skills" in agents
    # The section is part of the workspace's first commit.
    status = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert status.stdout == ""


def test_a_tasks_reference_folder_is_staged_for_the_agent(tmp_path: Path) -> None:
    task_dir = _task_with_judge_only(tmp_path, "private")
    for rel in (
        "reference/stock.cu",
        "reference/family/kda_fwd.py",
        "reference/w.hidden.jsonl",
    ):
        path = task_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {rel}\n", encoding="utf-8")
    stage_task_workspace(load_task_toml(task_dir), tmp_path / "work")

    repo = tmp_path / "work/repo"
    ref = repo / "reference"
    staged = {p.relative_to(ref).as_posix() for p in ref.rglob("*") if p.is_file()}
    assert staged == {"stock.cu", "family/kda_fwd.py"}
    assert not (repo / "dataset/task/reference").exists()
    agents = (repo / "AGENTS.md").read_text()
    assert "`reference/` holds material chosen for this task" in agents
    held = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "reference"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert sorted(held) == ["reference/family/kda_fwd.py", "reference/stock.cu"]


def test_a_task_without_references_stages_none_and_says_nothing(
    tmp_path: Path,
) -> None:
    spec = load_task_toml(_task_with_judge_only(tmp_path, "private"))
    stage_task_workspace(spec, tmp_path / "work")

    repo = tmp_path / "work/repo"
    assert not (repo / "reference").exists()
    assert "reference" not in (repo / "AGENTS.md").read_text().lower()


def test_a_link_in_the_task_is_never_followed_into_the_workspace(
    tmp_path: Path,
) -> None:
    task_dir = _task_with_judge_only(tmp_path, "private")
    (task_dir / "reference").mkdir()
    (task_dir / "reference/notes.py").symlink_to(task_dir / "private/x")
    (task_dir / "public/y.py").symlink_to(task_dir / "holdout/z.py")
    stage_task_workspace(load_task_toml(task_dir), tmp_path / "work")

    repo = tmp_path / "work/repo"
    assert not (repo / "reference").exists()
    assert not (repo / "dataset/task/public/y.py").exists()
