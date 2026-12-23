# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage KDA experiment cells for ``cellctl.sh``, one per task, from ``task.toml``.

    .venv/bin/python launcher/stage_cells.py <cells_root> <seed> [task_ref ...]
        [--task REF ...] [--tasks-dir DIR ...] [--language cuda] --gpu MODEL
        [--backend {docker,dedicated,kcoral,slurm}]
        [--gpus 0,1,...] [--kcoral-url URL] [--kcoral-runtime IMAGE]
        [--slurm-config PATH] [--remote-datasets-dir PATH]
        [--skills NAME,...]
        [--flow NAME] [--flow-params KEY=VALUE,...] [--agents '-a ROLE=CLI/MODEL:EFFORT ...']
        [--hours H] [--tokens T] [--dollars D]
        [--agent-image IMAGE] [--network NETWORK] [--store DIR]

Run from this repository's venv. Naming no task stages every discovered task.
Each ``task_ref`` may be a discovered task name OR a direct path to a
self-contained task directory containing ``task.toml``.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import secrets
import shlex
import subprocess
import sys
from pathlib import Path

from kda.backends import ExecutorConfigError, SlurmConfig
from kda.gpu_locks import parse_gpu_indices
from kda.skills import (
    GPU_TARGETS,
    SKILLS,
    default_skills,
    parse_skills,
    prepare_mountpoints,
    snapshot_skills,
)
from kda.tasks import Task, TaskSpec, discover_tasks
from kda.tasks.spec import KDA_RUNTIME_IMAGE

ROOT = Path(__file__).resolve().parents[1]
FLOWS = ROOT / "workflows"
AGENTS = "-a agent=claude/claude-opus-5-5:max"  # ralph_loop's one role
FLOW = "ralph_loop_offline"
LANGUAGE = "cuda"
DURATION_S = 12 * 3600
GRACE_S = 600


def host_gpus() -> str:
    """Every GPU index on this host (the broker and judge lease them), or "0" without nvidia-smi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return "0"
    found = [line.strip() for line in out.splitlines() if line.strip().isdigit()]
    return ",".join(found) or "0"


_GPU_RUN_PREFIX = re.compile(
    r'gpu-run(?:\s+(?:--wait|--json|--(?:gpus|timeout|lock-clock)(?:=\S+|\s+"?[^"\s]+"?)))*\s+--\s+'
)


def _to_direct_command(match: re.Match[str]) -> str:
    timeout = re.search(r"--timeout(?:=|\s+)(\d+)", match.group(0))
    return f"timeout {timeout.group(1)} " if timeout else ""


def direct_gpu_workspace(cell: Path) -> None:
    """Stage direct commands without changing the broker-mode task templates."""
    repo = cell / "repo"
    instructions = repo / "AGENTS.md"
    text = instructions.read_text()
    start, end = text.index("## GPU jobs"), text.index("## Rules")
    instructions.write_text(
        text[:start]
        + """## GPU jobs

This container owns one GPU for the entire experiment, available as `cuda:0`.
Run Python, benchmarks and profilers directly.
Use `timeout 3600 bash scripts/bench_kernel.sh solution/kernel.py` for
a full benchmark, and `uv run --no-sync ncu ... python ...` for profiling.
Finish GPU commands before submitting. Do not leave background CUDA processes
running: the native judge pauses the agent process tree while evaluating on
this same card, and refuses to evaluate while GPU processes remain.

## Benchmark

The benchmark command in `TASK.md` (`bash scripts/bench_kernel.sh solution/kernel.py`)
is the official local measurement and appends recorded rows to `benchmark.csv`;
pass `--fast` for quick iteration on a subset of workloads. When you make
progress, commit and submit to the in-container native judge via
`bash scripts/commit_and_submit.sh solution/kernel.py` (in dedicated mode,
`submit_kernel.py` blocks synchronously while the judge evaluates on this GPU).

"""
        + text[end:]
    )
    # Rewrite only the generated workspace. Preserve timeouts on direct commands.
    for path in (cell / "TASK.md", *repo.glob("scripts/*.sh")):
        content = path.read_text()
        content = _GPU_RUN_PREFIX.sub(_to_direct_command, content)
        content = content.replace("directly (without `gpu-run`)", "directly")
        content = content.replace("out-of-docker judge", "in-container judge")
        content = content.replace(
            "(uses `gpu-run --wait` for the smoke check and",
            "(uses the smoke check and",
        )
        content = content.replace(
            "(needs `gpu-run` for the smoke check and the\n# shared",
            "(needs the\n# shared",
        )
        content = content.replace(
            "# Runs need a GPU: submit through the broker, e.g.",
            "# Runs need a GPU, e.g.",
        )
        path.write_text(content)
    submit = repo / "scripts" / "submit_kernel.py"
    submit.write_text(
        submit.read_text()
        .replace("agent's GPU-less container", "agent's container")
        .replace("out-of-docker judge", "in-container judge")
        .replace("host judge", "native judge")
    )
    amend_base(cell)


# What repo/AGENTS.md says of --lock-clock, which a remote backend cannot honour, and what it says instead.
_CLOCK_TEXT = (
    (" [--lock-clock MHZ]", ""),
    (
        (
            " `--lock-clock MHZ` locks the job's SM\n"
            "  clock (exit code `4` if refused); `nvidia-smi -lgc` inside a job is refused."
        ),
        (
            " This backend cannot lock SM clocks\n"
            "  (`--lock-clock` exits 4), and `nvidia-smi -lgc` inside a job is refused."
        ),
    ),
)


def drop_clock_locking(cell: Path) -> None:
    """A backend that cannot lock SM clocks: repo/AGENTS.md says so instead of offering --lock-clock."""
    instructions = cell / "repo" / "AGENTS.md"
    text = instructions.read_text()
    for part, instead in _CLOCK_TEXT:
        if part not in text:
            raise SystemExit(f"stage_cells: AGENTS.md no longer says {part.strip()!r}")
        text = text.replace(part, instead)
    instructions.write_text(text)
    amend_base(cell)


# A remote backend's Grace Blackwell hosts are aarch64 while the agent container runs here: say where to build.
_REMOTE_AARCH64 = ("gb200", "gb300")


def state_gpu(cell: Path, gpu: str, backend: str = "docker") -> None:
    """repo/AGENTS.md names the GPU the cell's jobs run on, which a CUDA C++ build targets."""
    instructions = cell / "repo" / "AGENTS.md"
    text = instructions.read_text()
    heading = "## GPU jobs\n\n"
    if heading not in text:
        raise SystemExit("stage_cells: AGENTS.md no longer has a '## GPU jobs' section")
    target = GPU_TARGETS[gpu]
    where = f"NVIDIA {gpu.upper()} (compute capability {target.capability}; build for {target.arch})"
    if backend in ("kcoral", "slurm") and gpu in _REMOTE_AARCH64:
        where += ". Their hosts are aarch64: build programs that run there inside the job, not in this container"
    text = text.replace(heading, f"{heading}GPU jobs run on {where}.\n\n", 1)
    instructions.write_text(text)
    amend_base(cell)


def amend_base(cell: Path) -> None:
    """Fold the staged changes to AGENTS.md and scripts/ into the workspace's base commit."""
    repo = cell / "repo"
    subprocess.run(["git", "-C", str(repo), "add", "AGENTS.md", "scripts"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "--amend", "--no-edit"], check=True
    )
    sha = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    )
    (cell / "repo_base_sha").write_text(sha)


def agents_name(agents: str) -> str:
    """The cell path's <agents> part: `-a agent=claude/claude-opus-5-5:max` -> `claude-opus-5-5-max`."""
    specs = re.findall(r"(?:^|\s)-a\s+(\S+)", agents)
    if not specs:
        raise SystemExit(f"stage_cells: no `-a ROLE=SPEC` in --agents {agents!r}")
    names = [
        re.sub(r"[^A-Za-z0-9.-]+", "-", spec.split("=")[-1].split("/", 1)[-1])
        for spec in specs
    ]
    return "+".join(names)


def stage(
    cell: Path,
    token: str,
    judge: Path,
    task: Task,
    skills: tuple[str, ...],
    args: argparse.Namespace,
    shown: Path,
) -> None:
    task.setup(cell, skills)
    if args.backend == "dedicated":
        direct_gpu_workspace(cell)
    elif args.backend in ("kcoral", "slurm"):
        drop_clock_locking(cell)
    state_gpu(cell, args.gpu, args.backend)
    prepare_mountpoints(cell / "repo", skills)

    hours, tokens, dollars = (
        (args.hours or 0.0),
        (args.tokens or 0.0),
        (args.dollars or 0.0),
    )
    duration = int(hours * 3600) + GRACE_S if hours else DURATION_S
    limits = [f"budget.duration={round(hours * 3600)}s"] if hours else []
    limits += [f"budget.output_tokens={round(tokens * 1_000_000)}"] if tokens else []
    limits += [f"budget.cost={dollars}"] if dollars else []
    budget = ",".join(limits) or f"budget.duration={DURATION_S}s"
    flow = f"/opt/kda-flows/{args.flow}"
    params = args.flow_params or ""
    image = task.runtime_image
    resolved_agent_image = args.agent_image or task.agent_image
    datasets = ",".join(task.spec.datasets)
    (cell / ".claude" / "projects").mkdir(parents=True)

    remote_lines = ""
    if args.kcoral_url:
        remote_lines += f"KCORAL_URL={shlex.quote(args.kcoral_url)}\n"
    if args.slurm_config:
        remote_lines += (
            f"SLURM_CONFIG={shlex.quote(str(args.slurm_config.resolve()))}\n"
        )
    if args.remote_datasets_dir:
        remote_lines += f"REMOTE_DATASETS_DIR={shlex.quote(args.remote_datasets_dir)}\n"

    (cell / "cell.env").write_text(
        f"BACKEND={args.backend}\n"
        f"GPU={args.gpus or ''}\nIMAGE={image}\nAGENT_IMAGE={resolved_agent_image}\n"
        f"TASK_ID={task.name}\nTASK_DIR={shlex.quote(str(task.task_dir))}\n"
        f"GPU_COUNT={task.spec.gpu_count}\nDATASETS={datasets}\n"
        f'JUDGE_TOKEN={token}\nAGENTS="{args.agents}"\nFLOW={flow}\n'
        f"DURATION_S={duration}\nBUDGET={budget}\n"
        f"SKILLS={','.join(skills)}\nNETWORK={args.network or ''}\n"
        f"FLOW_PARAMS={shlex.quote(params) if params else ''}\n"
        + remote_lines
        + f"CELLS_ROOT={args.root}\nJUDGE_DIR={judge}\nLABEL={args.label}\n"
    )
    for d in ("submissions", "results"):
        (judge / "transport" / d / token).mkdir(parents=True, exist_ok=True)
    (cell / ".runs").mkdir(exist_ok=True)
    print(f"staged {shown} ({task.name}, backend {args.backend}, token {token})")


def _resolve_requested_tasks(
    refs: list[str], tasks_dirs: list[Path], language: str
) -> list[Task]:
    catalog = discover_tasks(tasks_dirs)
    specs: list[TaskSpec] = []
    if not refs:
        specs = list(catalog.all().values())
    else:
        for ref in refs:
            try:
                specs.append(catalog.resolve(ref))
            except (ValueError, FileNotFoundError) as exc:
                raise SystemExit(f"stage_cells: {exc}") from exc
    tasks: list[Task] = []
    for spec in specs:
        try:
            tasks.append(Task.load(spec.task_dir, language=language))
        except ValueError as exc:
            raise SystemExit(f"stage_cells: {exc}") from exc
    return tasks


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("cells_root", type=Path)
    parser.add_argument("seed")
    parser.add_argument("task_ids", nargs="*")
    parser.add_argument(
        "--task",
        action="append",
        default=[],
        help="task name or direct task directory path (repeatable)",
    )
    parser.add_argument(
        "--tasks-dir",
        type=Path,
        action="append",
        default=[],
        help="additional directory to scan for task.toml definitions (repeatable)",
    )
    parser.add_argument(
        "--language",
        default=LANGUAGE,
        help="kernel language: cuda, cute, triton, tilelang or tirx (default: %(default)s)",
    )
    parser.add_argument(
        "--backend",
        choices=("docker", "dedicated", "kcoral", "slurm"),
        default="docker",
        help="execution backend for GPU jobs and authoritative judging (default: docker)",
    )
    parser.add_argument(
        "--gpus",
        default=None,
        help="GPU indices the cell may lease on local docker/dedicated backends",
    )
    parser.add_argument(
        "--gpu",
        required=True,
        choices=sorted(GPU_TARGETS),
        help="the GPU the cells' jobs run on, named in AGENTS.md",
    )
    parser.add_argument(
        "--kcoral-url",
        default=None,
        help="remote KCoral server URL (required for --backend kcoral)",
    )
    parser.add_argument(
        "--kcoral-runtime",
        default=KDA_RUNTIME_IMAGE,
        help="runtime image installed on the KCoral worker (default: %(default)s)",
    )
    parser.add_argument(
        "--slurm-config",
        type=Path,
        default=None,
        help="Slurm JSON config file (required for --backend slurm)",
    )
    parser.add_argument(
        "--remote-datasets-dir",
        "--kcoral-datasets-dir",
        dest="remote_datasets_dir",
        default=None,
        help="remote datasets root on KCoral or Slurm workers",
    )
    parser.add_argument(
        "--skills",
        help="override the default hardware and profiling pair with a comma-separated list "
        f"({', '.join(SKILLS)}). Use '' for none.",
    )
    parser.add_argument(
        "--flow",
        default=FLOW,
        choices=sorted(p.parent.name for p in FLOWS.glob("*/__init__.py")),
        help="one of workflows/ (default: %(default)s)",
    )
    parser.add_argument(
        "--flow-params",
        default=None,
        help="the flow's own `hmz run -p KEY=VALUE,...` (default: the flow's own defaults)",
    )
    parser.add_argument(
        "--agents", default=AGENTS, help="the hmz `-a ROLE=SPEC` options, quoted"
    )
    parser.add_argument("--hours", type=float, default=None)
    parser.add_argument(
        "--tokens", type=float, default=None, help="millions of output tokens"
    )
    parser.add_argument("--dollars", type=float, default=None)
    parser.add_argument(
        "--agent-image",
        default=None,
        help="the agent container's image (default: from task.toml runtime policy)",
    )
    parser.add_argument(
        "--network",
        default=None,
        help="the docker network of the agent container (default: the daemon's default)",
    )
    parser.add_argument(
        "--store",
        type=Path,
        default=None,
        help="keep cells, judge state and skills here under names that say nothing "
        "(default: <cells_root>/.store)",
    )
    args = parser.parse_args(argv)

    root = args.cells_root.resolve()
    refs = [*args.task_ids, *args.task]
    tasks = _resolve_requested_tasks(refs, args.tasks_dir, args.language)

    remote = None
    if args.backend in ("docker", "dedicated"):
        args.gpus = args.gpus or host_gpus()
    if args.backend == "dedicated":
        try:
            indices = parse_gpu_indices(args.gpus)
        except ValueError as exc:
            parser.error(str(exc))
        if len(indices) != 1:
            parser.error("dedicated mode requires exactly one GPU index in --gpus")
        args.gpus = str(indices[0])
        for task in tasks:
            if task.spec.gpu_count != 1:
                parser.error(
                    f"dedicated mode only supports single-GPU tasks: {task.name}"
                )
    elif args.backend == "kcoral":
        if not args.kcoral_url or not args.kcoral_url.startswith(
            ("http://", "https://")
        ):
            parser.error("--backend kcoral requires --kcoral-url http(s)://...")
        remote = args.kcoral_runtime
    elif args.backend == "slurm":
        if args.slurm_config is None:
            parser.error("--backend slurm requires --slurm-config PATH")
        try:
            remote = SlurmConfig.from_json(args.slurm_config).runtime
        except ExecutorConfigError as exc:
            parser.error(str(exc))
    if remote is not None:
        for task in tasks:
            if task.runtime_image != remote:
                parser.error(
                    f"--backend {args.backend} runs every job in {remote}, "
                    f"but {task.name} needs {task.runtime_image}"
                )

    flow_name = args.flow
    cells = {
        task.name: (task, (task.name, flow_name, agents_name(args.agents), args.seed))
        for task in tasks
    }
    for _task, parts in cells.values():
        if root.joinpath(*parts).exists():
            raise SystemExit(f"stage_cells: {root.joinpath(*parts)} already exists")
    try:
        skills = (
            default_skills(args.gpu)
            if args.skills is None
            else parse_skills(args.skills)
        )
    except ValueError as exc:
        raise SystemExit(f"stage_cells: {exc}") from exc
    # An agent sees its cell's host paths (/proc/self/mountinfo) and its judge token
    # (JUDGE_TOKEN): neither may name the task's flow, agents or seed.
    store = (args.store or root / ".store").resolve()
    if not (root / ".skills").exists():
        digest = hashlib.sha256(str(root).encode()).hexdigest()[:12]
        (store / f"skills-{digest}").mkdir(parents=True, exist_ok=True)
        root.mkdir(parents=True, exist_ok=True)
        (root / ".skills").symlink_to(store / f"skills-{digest}")
    snapshot_skills(ROOT / "skills", root / ".skills", skills)
    (root / ".judge" / "per_workload").mkdir(parents=True, exist_ok=True)
    args.root = root
    for task, parts in cells.values():
        args.label = "__".join(parts)
        token = "c" + secrets.token_hex(6)
        cell, judge = store / token, store / f"{token}.judge"
        (root / ".judge" / "cells").mkdir(parents=True, exist_ok=True)
        (root / ".judge" / "cells" / token).symlink_to(judge)
        root.joinpath(*parts).parent.mkdir(parents=True, exist_ok=True)
        root.joinpath(*parts).symlink_to(cell)
        stage(cell, token, judge, task, skills, args, root.joinpath(*parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
