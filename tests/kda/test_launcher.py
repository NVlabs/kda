# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The experiment launcher stages cells the way cellctl.sh and the judge expect."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import shlex
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from kda import skills

ROOT = Path(__file__).parents[2]


@pytest.fixture
def stage_cells():
    path = ROOT / "launcher" / "stage_cells.py"
    spec = importlib.util.spec_from_file_location("_test_stage_cells", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    # --gpu is required: a test that does not name a GPU stages for a GB300.
    main = module.main
    module.main = lambda argv: main(
        argv if "--gpu" in argv else [*argv, "--gpu", "gb300"]
    )
    return module


def _env(cell: Path) -> dict[str, str]:
    """cell.env as the shell that sources it reads it."""
    pairs = (
        line.split("=", 1) for line in (cell / "cell.env").read_text().splitlines()
    )
    return {key: "".join(shlex.split(value)) for key, value in pairs}


def test_a_cell_is_staged_with_its_judge_state_outside_it(stage_cells, tmp_path):
    root = tmp_path / "experiment"
    argv = [str(root), "s1", "kda_forward", "--gpus", "0,1", "--skills", ""]
    assert stage_cells.main(argv) == 0

    cell = root / "kda_forward/ralph_loop_offline/claude-opus-5-5-max/s1"
    label = "kda_forward__ralph_loop_offline__claude-opus-5-5-max__s1"
    # Neither the cell's path nor its token, both of which its agent sees, name the flow.
    assert cell.is_symlink() and cell.resolve().parent == (root / ".store").resolve()
    token = _env(cell)["JUDGE_TOKEN"]
    assert token == cell.resolve().name and len(token) == 13
    assert (cell / "TASK.md").is_file() and (cell / "repo/AGENTS.md").is_file()
    assert "--lock-clock" in (cell / "repo/AGENTS.md").read_text()
    assert _env(cell) == {
        "BACKEND": "docker",
        "GPU": "0,1",
        "IMAGE": "kda",
        "AGENT_IMAGE": "kda",
        "TASK_ID": "kda_forward",
        "TASK_DIR": str((ROOT / "tasks/mlsys27/kda_forward").resolve()),
        "GPU_COUNT": "1",
        "DATASETS": "kda-forward",
        "JUDGE_TOKEN": token,
        "AGENTS": "-a agent=claude/claude-opus-5-5:max",
        "FLOW": "/opt/kda-flows/ralph_loop_offline",
        "DURATION_S": str(12 * 3600),
        "BUDGET": f"budget.duration={12 * 3600}s",
        "SKILLS": "",
        "NETWORK": "",
        "FLOW_PARAMS": "",
        "CELLS_ROOT": str(root.resolve()),
        "JUDGE_DIR": str((root / ".store" / f"{token}.judge").resolve()),
        "LABEL": label,
    }
    # No container that mounts the cell sees the judge's state.
    assert not (cell / ".judge").exists()
    for direction in ("submissions", "results"):
        assert (
            root / ".judge/cells" / token / "transport" / direction / token
        ).is_dir()
    assert (root / ".judge/per_workload").is_dir()
    with pytest.raises(SystemExit, match="already exists"):
        stage_cells.main(argv)


def test_a_cells_images_budget_flow_and_network_follow_its_flags(stage_cells, tmp_path):
    root = tmp_path / "experiment"
    agents = (
        "-a first_chaser=claude@a1/claude-opus-5-5:max -a second_chaser=codex/gpt-6"
    )
    argv = [str(root), "s2", "kda_forward", "--language", "tirx", "--skills", ""]
    argv += ["--gpus", "3", "--hours", "2", "--tokens", "10", "--dollars", "50"]
    argv += ["--flow", "flame_chase_offline", "--agents", agents]
    argv += ["--flow-params", "first_turn_note=hi"]
    argv += ["--network", "bridge"]
    assert stage_cells.main(argv) == 0

    (cell,) = root.glob("kda_forward/flame_chase_offline/*/s2")
    env = _env(cell)
    assert env["IMAGE"] == env["AGENT_IMAGE"] == "kda:tirx"
    assert env["FLOW"] == "/opt/kda-flows/flame_chase_offline"
    assert env["FLOW_PARAMS"] == "first_turn_note=hi"
    assert env["BUDGET"] == (
        "budget.duration=7200s,budget.output_tokens=10000000,budget.cost=50.0"
    )
    assert env["DURATION_S"] == str(7200 + stage_cells.GRACE_S)
    assert env["NETWORK"] == "bridge"
    assert cell.parent.name == "claude-opus-5-5-max+gpt-6"


def test_only_local_flows_can_be_staged(stage_cells, tmp_path):
    for flow in ("ralph_loop", "flame_chase", "goal"):
        argv = [str(tmp_path / "experiment"), "s3", "kda_forward", "--flow", flow]
        with pytest.raises(SystemExit):
            stage_cells.main(argv)


@pytest.mark.parametrize(
    "gpu,arch,hardware",
    [
        ("h100", "sm_90a", "sm90-hardware"),
        ("h200", "sm_90a", "sm90-hardware"),
        ("b200", "sm_100a", "sm100-hardware"),
        ("gb200", "sm_100a", "sm100-hardware"),
        ("b300", "sm_103a", "sm100-hardware"),
        ("gb300", "sm_103a", "sm100-hardware"),
    ],
)
def test_gpu_selects_the_arch_and_two_local_skills(
    stage_cells, tmp_path, gpu, arch, hardware
):
    root = tmp_path / "experiment"
    task = ROOT / "examples/custom_task_example/score_topk_selector"
    assert (
        stage_cells.main([str(root), "s1", str(task), "--gpu", gpu, "--gpus", "0"]) == 0
    )
    (cell,) = root.glob("score_topk_selector/*/*/s1")
    repo = cell / "repo"
    names = [hardware, "kernel-profiling"]
    assert _env(cell)["SKILLS"] == ",".join(names)
    assert sorted(p.name for p in (root / ".skills").iterdir()) == sorted(names)
    agents = (repo / "AGENTS.md").read_text()
    assert f"build for {arch}" in agents
    assert agents.endswith(skills.agents_section(names))
    for name in names:
        skill = root / ".skills" / name
        assert (skill / "SKILL.md").read_bytes() == (
            ROOT / "skills" / name / "SKILL.md"
        ).read_bytes()
        assert not (skill / ".git").exists()
        for destination in skills.SKILL_DESTINATIONS:
            assert not any((repo / destination / name).iterdir())
    assert f"/.claude/skills/{hardware}/" in (repo / ".git/info/exclude").read_text()
    assert not subprocess.check_output(["git", "-C", repo, "status", "--porcelain"])
    out = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "kda.skills",
            "volumes",
            "--root",
            root / ".skills",
            _env(cell)["SKILLS"],
        ],
        text=True,
    ).splitlines()
    assert out == [
        arg
        for name in names
        for dest in skills.SKILL_DESTINATIONS
        for arg in ("-v", f"{root / '.skills' / name}:/workspace/repo/{dest}/{name}:ro")
    ]


def test_shared_store_and_explicit_skill_selection(stage_cells, tmp_path):
    root = tmp_path / "experiment"
    store = tmp_path / "store"
    args = [
        "kda_forward",
        "--gpus",
        "0",
        "--skills",
        "kernel-profiling",
        "--store",
        str(store),
    ]
    assert stage_cells.main([str(root), "s1", *args]) == 0
    shown = root / "kda_forward/ralph_loop_offline/claude-opus-5-5-max/s1"
    assert shown.is_symlink() and shown.resolve().parent == store.resolve()
    assert (root / ".skills").is_symlink()
    env = _env(shown)
    assert env["CELLS_ROOT"] == str(root.resolve())
    assert env["LABEL"] == "kda_forward__ralph_loop_offline__claude-opus-5-5-max__s1"
    assert env["JUDGE_TOKEN"].startswith("c") and len(env["JUDGE_TOKEN"]) == 13
    assert (root / ".judge/cells" / env["JUDGE_TOKEN"]).is_symlink()
    assert env["SKILLS"] == "kernel-profiling"
    assert not (root / ".skills/sm100-hardware").exists()
    report = root / ".skills/kernel-profiling/scripts/analyze_reports.py"
    assert report.is_file()


def test_an_unknown_skill_or_task_is_refused(stage_cells, tmp_path):
    with pytest.raises(SystemExit, match="unknown skill"):
        stage_cells.main([str(tmp_path / "e"), "s1", "kda_forward", "--skills", "x"])
    with pytest.raises(SystemExit, match="unknown task"):
        stage_cells.main([str(tmp_path / "e"), "s1", "missing"])


def test_the_compaction_hook_lists_the_projects_skills(tmp_path):
    for name, description in (("alpha", "Use for alpha."), ("beta", "Use for beta.")):
        skill = tmp_path / ".claude/skills" / name
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: {description}\n---\n# body\n"
        )
    (tmp_path / ".claude/skills/no-frontmatter").mkdir()
    (tmp_path / ".claude/skills/no-frontmatter/SKILL.md").write_text("# none\n")
    # A folded description, as the kernel skills write theirs.
    (tmp_path / ".claude/skills/gamma").mkdir()
    (tmp_path / ".claude/skills/gamma/SKILL.md").write_text(
        "---\nname: gamma\ndescription: >-\n  Use for gamma,\n  over two lines.\nlicense: x\n---\n"
    )

    out = subprocess.run(
        ["bash", ROOT / "launcher/hooks/skill-listing.sh"],
        env={**os.environ, "CLAUDE_PROJECT_DIR": str(tmp_path)},
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert out.splitlines() == [
        "The following skills are available for use with the Skill tool:",
        "",
        "- alpha: Use for alpha.",
        "- beta: Use for beta.",
        "- gamma: Use for gamma, over two lines.",
    ]


def test_cellctl_refuses_a_cell_holding_judge_state(stage_cells, tmp_path):
    root = tmp_path / "experiment"
    assert stage_cells.main([str(root), "s1", "kda_forward", "--skills", ""]) == 0
    (cell,) = root.glob("*/*/*/s1")
    (cell / ".judge").mkdir()
    done = subprocess.run(
        ["bash", ROOT / "launcher/cellctl.sh", "services", cell],
        check=False,
        env={**os.environ, "DOCKER_HOST": "unix:///test/docker.sock"},
        capture_output=True,
        text=True,
    )
    assert done.returncode == 1
    assert "inside the agent's mount" in done.stderr


def test_inference_cells_run_their_agents_in_the_runtime_image(stage_cells, tmp_path):
    root = tmp_path / "experiment"
    argv = [str(root), "s1", "sparse_mla_prefill_h64_d512", "--skills", ""]
    assert stage_cells.main(argv) == 0

    (cell,) = root.glob("sparse_mla_prefill_h64_d512/*/*/s1")
    env = _env(cell)
    assert env["IMAGE"] == env["AGENT_IMAGE"] == "kda:sglang"


def test_stage_cells_supports_external_tasks_dir_and_direct_task_path(
    stage_cells, tmp_path
):
    ext_root = tmp_path / "ext_repo"
    ext_task = ext_root / "custom_single"
    ext_task.mkdir(parents=True)
    (ext_task / "TASK.md").write_text("# Custom ({language.title})\n", encoding="utf-8")
    (ext_task / "eval.py").write_text("# eval\n", encoding="utf-8")
    (ext_task / "baseline.py").write_text("def run(): pass\n", encoding="utf-8")
    (ext_task / "task.toml").write_text(
        'name = "custom_single"\nlanguages = ["cuda"]\n'
        '[eval]\nrunner = "script"\nentry = "eval.py"\n'
        "[size_policy]\nall_large = true\n",
        encoding="utf-8",
    )

    exp1 = tmp_path / "exp1"
    assert (
        stage_cells.main(
            [
                str(exp1),
                "s1",
                "custom_single",
                "--tasks-dir",
                str(ext_root),
                "--skills",
                "",
            ]
        )
        == 0
    )
    (cell1,) = exp1.glob("custom_single/*/*/s1")
    assert _env(cell1)["TASK_DIR"] == str(ext_task.resolve())

    exp2 = tmp_path / "exp2"
    assert stage_cells.main([str(exp2), "s1", str(ext_task), "--skills", ""]) == 0
    (cell2,) = exp2.glob("custom_single/*/*/s1")
    assert _env(cell2)["TASK_DIR"] == str(ext_task.resolve())


def test_dedicated_workspace_uses_direct_commands_and_a_clean_base(
    stage_cells, tmp_path
):
    root = tmp_path / "experiment"
    assert (
        stage_cells.main(
            [
                str(root),
                "s1",
                "kda_forward",
                "--skills",
                "",
                "--gpus",
                "3",
                "--backend",
                "dedicated",
                "--flow",
                "ralph_loop_offline",
            ]
        )
        == 0
    )
    (cell,) = root.glob("*/*/*/s1")
    assert _env(cell)["BACKEND"] == "dedicated"
    assert "gpu-run" not in (cell / "TASK.md").read_text()
    agents_md = (cell / "repo/AGENTS.md").read_text()
    assert "This container owns one GPU" in agents_md
    assert "only kernel entry point" in agents_md
    assert "## Sandbox" in agents_md
    text = (cell / "repo/scripts/commit_and_submit.sh").read_text()
    assert "if ! timeout 1800" in text
    assert "if ! gpu-run" not in text
    assert (
        subprocess.check_output(
            ["git", "-C", str(cell / "repo"), "status", "--porcelain"], text=True
        )
        == ""
    )
    assert (cell / "repo_base_sha").read_text() == subprocess.check_output(
        ["git", "-C", str(cell / "repo"), "rev-parse", "HEAD"], text=True
    )


def test_dedicated_mode_rejects_unsupported_configuration(stage_cells, tmp_path):
    root = tmp_path / "experiment"
    with pytest.raises(SystemExit):
        stage_cells.main(
            [
                str(root),
                "s1",
                "kda_forward",
                "--skills",
                "",
                "--gpus",
                "0,1",
                "--backend",
                "dedicated",
            ]
        )
    assert not root.exists()

    # Multi-GPU task must also be refused in dedicated mode.
    multi = tmp_path / "multi_gpu_task"
    multi.mkdir()
    (multi / "TASK.md").write_text("# Multi\n", encoding="utf-8")
    (multi / "eval.py").write_text("# eval\n", encoding="utf-8")
    (multi / "baseline.py").write_text("def run(): pass\n", encoding="utf-8")
    (multi / "task.toml").write_text(
        'name = "multi_gpu_task"\nlanguages = ["cute"]\ngpu_count = 2\n'
        '[eval]\nrunner = "script"\nentry = "eval.py"\n'
        "[size_policy]\nall_large = true\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        stage_cells.main(
            [
                str(root),
                "s1",
                str(multi),
                "--skills",
                "",
                "--gpus",
                "0",
                "--backend",
                "dedicated",
            ]
        )
    assert not root.exists()


def test_the_smoke_gpu_run_fakes_a_passing_bench_and_runs_nothing_else(tmp_path):
    gpu_run = ROOT / "launcher/smoke/gpu-run"
    (tmp_path / "k.py").write_text("def run(*args):\n    return args\n")
    task = tmp_path / "dataset/task"
    task.mkdir(parents=True)
    (task / "task.toml").write_text('name = "kda_forward"\n')
    bench = ["bash", "scripts/bench_kernel.sh", "k.py", "--fast"]
    done = subprocess.run(
        [gpu_run, "--timeout", "60", "--", *bench], check=False, cwd=tmp_path
    )
    assert done.returncode == 0
    (out,) = tmp_path.glob(".runs/jobs/*/out/bench_results/kda_forward_fast_*.jsonl")
    assert not (tmp_path / "bench_results").exists()
    assert json.loads(out.read_text())["rows"][0]["passed"] is True
    (tmp_path / "bad.py").write_text("def run(:\n")
    bad = subprocess.run(
        [gpu_run, "--", *bench[:2], "bad.py"], check=False, cwd=tmp_path
    )
    other = subprocess.run(
        [gpu_run, "--", "python", "-c", "print(1)"], check=False, cwd=tmp_path
    )
    assert bad.returncode == other.returncode == 1


def _service_commands(cell: Path, tmp_path: Path) -> list[list[str]]:
    """What `cellctl.sh services` starts for a cell, under a stand-in interpreter."""
    fake_root = tmp_path / "fake_checkout"
    (fake_root / "launcher").mkdir(parents=True)
    script = fake_root / "launcher/cellctl.sh"
    script.write_text((ROOT / "launcher/cellctl.sh").read_text(encoding="utf-8"))
    invocations = tmp_path / "invocations.jsonl"
    fake_py = fake_root / ".venv/bin/python"
    fake_py.parent.mkdir(parents=True)
    fake_py.write_text(
        f"""#!{sys.executable}
import json, os, socket, sys, time
from pathlib import Path
with Path({str(invocations)!r}).open('a', encoding='utf-8') as fh:
    fh.write(json.dumps(sys.argv[1:]) + '\\n')
if '--cell' in sys.argv:
    os.chdir(Path(sys.argv[sys.argv.index('--cell') + 1]) / '.runs')
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind('gpu.sock')
    s.listen(1)
time.sleep(60)
""",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)
    judge = cell.parents[3] / ".judge/cells" / _env(cell)["JUDGE_TOKEN"]
    try:
        done = subprocess.run(
            ["bash", str(script), "services", str(cell)],
            env={**os.environ, "DOCKER_HOST": "unix:///test/docker.sock"},
            check=False,
            capture_output=True,
            text=True,
        )
    finally:
        for pid_file in (cell / ".runs/broker.pid", judge / "judge.pid"):
            if pid_file.is_file():
                with contextlib.suppress(ProcessLookupError):
                    os.kill(int(pid_file.read_text()), signal.SIGTERM)
    assert done.returncode == 0, done.stderr
    commands = [json.loads(line) for line in invocations.read_text().splitlines()]
    assert len(commands) == 2
    return commands


@pytest.mark.parametrize(
    ("task", "language", "image"),
    [
        ("sparse_mla_prefill_h64_d512", "cuda", "kda:sglang"),
        ("moe", "tirx", "kda:tirx"),
        ("gdn_prefill", "tilelang", "kda:tilelang"),
    ],
)
def test_cellctl_services_run_on_the_cells_gpus_and_image(
    stage_cells, tmp_path, task, language, image
):
    root = tmp_path / "exp"
    argv = [str(root), "s1", task, "--language", language, "--skills", ""]
    assert stage_cells.main([*argv, "--gpus", "2,5"]) == 0
    (cell,) = root.glob(f"{task}/*/*/s1")
    env = _env(cell)
    assert env["IMAGE"] == env["AGENT_IMAGE"] == image

    broker, judge = _service_commands(cell, tmp_path)
    for command in (broker, judge):
        assert command[command.index("--gpu-indices") + 1] == "2,5"
        assert command[command.index("--image") + 1] == image
        assert "--language" not in command
    assert judge[judge.index("--task-dir") + 1] == env["TASK_DIR"]


@pytest.mark.parametrize("backend", ["kcoral", "slurm"])
def test_remote_worker_matches_the_selected_image(stage_cells, tmp_path, backend):
    if backend == "slurm":
        cfg = tmp_path / "slurm.json"
        cfg.write_text(
            json.dumps(
                {
                    "host": "login.example.invalid",
                    "remote_root": "/scratch/example",
                    "image": "/images/kda-tirx.sqsh",
                    "runtime": "kda:tirx",
                }
            )
        )
        options = ["--slurm-config", str(cfg)]
    else:
        options = [
            "--kcoral-url",
            "http://127.0.0.1:8080",
            "--kcoral-runtime",
            "kda:tirx",
        ]

    root = tmp_path / "exp"
    argv = [
        str(root),
        "s1",
        "kda_forward",
        "--backend",
        backend,
        "--skills",
        "",
        *options,
    ]
    with pytest.raises(SystemExit):
        stage_cells.main([*argv, "--language", "tilelang"])
    assert stage_cells.main([*argv, "--language", "tirx"]) == 0
    (cell,) = root.glob("kda_forward/*/*/s1")
    assert _env(cell)["AGENT_IMAGE"] == "kda:tirx"
    for command in _service_commands(cell, tmp_path):
        assert "--language" not in command
        assert "--image" not in command


def test_stage_cells_supports_kcoral_and_slurm_backends(stage_cells, tmp_path):
    kc_root = tmp_path / "exp_kc"
    assert (
        stage_cells.main(
            [
                str(kc_root),
                "s1",
                "kda_forward",
                "--backend",
                "kcoral",
                "--kcoral-url",
                "http://127.0.0.1:8080",
                "--remote-datasets-dir",
                "/mnt/ds",
                "--skills",
                "",
                "--gpu",
                "b200",
            ]
        )
        == 0
    )
    (kc_cell,) = kc_root.glob("kda_forward/*/*/s1")
    kc_env = _env(kc_cell)
    assert kc_env["BACKEND"] == "kcoral"
    assert kc_env["GPU"] == ""
    assert kc_env["KCORAL_URL"] == "http://127.0.0.1:8080"
    assert kc_env["REMOTE_DATASETS_DIR"] == "/mnt/ds"

    slurm_cfg = tmp_path / "slurm.json"
    slurm_cfg.write_text(
        json.dumps(
            {
                "host": "login.example.invalid",
                "remote_root": "/scratch/kda",
                "image": "/images/kda.sqsh",
                "account": "proj",
                "partition": "gpu",
            }
        ),
        encoding="utf-8",
    )
    sl_root = tmp_path / "exp_sl"
    assert (
        stage_cells.main(
            [
                str(sl_root),
                "s1",
                "kda_forward",
                "--backend",
                "slurm",
                "--slurm-config",
                str(slurm_cfg),
                "--skills",
                "",
                "--gpu",
                "gb300",
            ]
        )
        == 0
    )
    (sl_cell,) = sl_root.glob("kda_forward/*/*/s1")
    sl_env = _env(sl_cell)
    assert sl_env["BACKEND"] == "slurm"
    assert sl_env["GPU"] == ""
    assert sl_env["SLURM_CONFIG"] == str(slurm_cfg.resolve())
    # Neither remote backend can lock SM clocks, so their workspaces do not offer it.
    for cell in (kc_cell, sl_cell):
        agents_md = (cell / "repo/AGENTS.md").read_text()
        assert "[--lock-clock MHZ]" not in agents_md
        assert "This backend cannot lock SM clocks" in agents_md
        assert not subprocess.check_output(
            ["git", "-C", str(cell / "repo"), "status", "--porcelain"], text=True
        )
    # --gpu names the GPU in AGENTS.md; a remote GB300's aarch64 hosts are named too.
    for cell, stated in (
        (
            sl_cell,
            (
                "NVIDIA GB300 (compute capability 10.3; build for sm_103a). Their hosts are aarch64: build programs that"
                " run there inside the job, not in this container"
            ),
        ),
        (kc_cell, "NVIDIA B200 (compute capability 10.0; build for sm_100a)"),
    ):
        assert f"GPU jobs run on {stated}." in (cell / "repo/AGENTS.md").read_text()
    with pytest.raises(SystemExit):
        stage_cells.main(
            [str(tmp_path / "bad_gpu"), "s1", "kda_forward", "--gpu", "unknown"]
        )

    with pytest.raises(SystemExit):
        stage_cells.main(
            [str(tmp_path / "bad_kc"), "s1", "kda_forward", "--backend", "kcoral"]
        )
    with pytest.raises(SystemExit):
        stage_cells.main(
            [str(tmp_path / "bad_sl"), "s1", "kda_forward", "--backend", "slurm"]
        )


def test_a_task_with_its_own_image_is_not_staged_for_a_remote_backend(
    stage_cells, tmp_path, capsys
):
    task = "mixed_mla_decode_h64_d512_k8128_k4512"
    argv = [str(tmp_path / "x"), "s1", task, "--skills", ""]
    with pytest.raises(SystemExit):
        stage_cells.main([*argv, "--backend", "kcoral", "--kcoral-url", "http://h:1"])
    assert "needs kda:sglang" in capsys.readouterr().err
    assert not (tmp_path / "x").exists()


def test_cellctl_slurm_services_do_not_pass_local_docker_image(stage_cells, tmp_path):
    slurm_cfg = tmp_path / "slurm.json"
    slurm_cfg.write_text(
        json.dumps(
            {
                "host": "login.example.invalid",
                "remote_root": "/scratch/kda",
                "image": "/images/kda.sqsh",
                "account": "proj",
                "partition": "gpu",
            }
        ),
        encoding="utf-8",
    )
    sl_root = tmp_path / "exp_sl_svc"
    assert (
        stage_cells.main(
            [
                str(sl_root),
                "s1",
                "kda_forward",
                "--backend",
                "slurm",
                "--slurm-config",
                str(slurm_cfg),
                "--skills",
                "",
            ]
        )
        == 0
    )
    (cell,) = sl_root.glob("kda_forward/*/*/s1")

    for argv in _service_commands(cell, tmp_path):
        assert argv[argv.index("--backend") + 1] == "slurm"
        assert "--slurm-config" in argv
        assert "--image" not in argv
        assert "--gpu-indices" not in argv


def test_broker_resolves_datasets_and_rejects_removed_tasks_dir(stage_cells, tmp_path):
    path = ROOT / "launcher" / "broker.py"
    spec = importlib.util.spec_from_file_location("_test_broker", path)
    broker = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = broker
    spec.loader.exec_module(broker)

    task_dir = ROOT / "tasks/mlsys27/kda_forward"
    args_with_task = type("Args", (), {"task_dir": task_dir})()
    assert broker._resolve_dataset_names(args_with_task) == ("kda-forward",)

    args_no_task = type("Args", (), {"task_dir": None})()
    assert broker._resolve_dataset_names(args_no_task) is None

    # Staging a real cell and omitting --task-dir delegates workspace dataset discovery
    # to JobManager without failing on repo/dataset/task/task.toml's directory name.
    root = tmp_path / "exp"
    assert stage_cells.main([str(root), "s1", "kda_forward", "--skills", ""]) == 0
    (cell,) = root.glob("kda_forward/*/*/s1")
    manager = broker.JobManager(
        broker.KcoralExecutor("http://kcoral-test:8000"),
        cell,
        dataset_names=broker._resolve_dataset_names(args_no_task),
    )
    assert manager._dataset_names == ("kda-forward",)
    # The task's own list wins, even empty: the staged one may be stale.
    manager = broker.JobManager(
        broker.KcoralExecutor("http://kcoral-test:8000"), cell, dataset_names=()
    )
    assert manager._dataset_names == ()

    with pytest.raises(SystemExit) as exc:
        broker.main(["--cell", str(cell), "--tasks-dir", str(tmp_path)])
    assert exc.value.code == 2


def test_a_slurm_config_says_which_runtime_its_image_holds(stage_cells, tmp_path):
    def config(**fields):
        path = tmp_path / f"slurm-{len(fields)}.json"
        path.write_text(
            json.dumps({"host": "h", "remote_root": "/r", "image": "/i.sqsh", **fields})
        )
        return path

    task = "sparse_mla_prefill_h64_d512"
    argv = [str(tmp_path / "x"), "s1", task, "--skills", "", "--backend", "slurm"]
    with pytest.raises(SystemExit):
        stage_cells.main([*argv, "--slurm-config", str(config())])
    sglang = config(runtime="kda:sglang")
    assert stage_cells.main([*argv, "--slurm-config", str(sglang)]) == 0
