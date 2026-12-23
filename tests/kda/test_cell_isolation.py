# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a cell's container mounts, held against what its fenced agent may touch.

No container is started: ``cellctl.sh`` runs against a stand-in ``docker`` that records its
arguments, and the fence is the one ``launch.py`` draws, as paths.
"""

from __future__ import annotations

import importlib.util
import itertools
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).parents[2]
GPU_UUID = "GPU-00000000-0000-0000-0000-000000000000"
JUDGE_ROOTS = ("/judge", "/opt/kda-source")


def _load(name: str):
    path = ROOT / "launcher" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_isolation_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _script(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class _Cell:
    """A staged cell, and a cellctl whose docker and GPU are stand-ins."""

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch,
        backend: str,
        agents: str | None = None,
        runtimes: str | None = None,
        devices: str = "null",
        cdi_dirs: str = '["/etc/cdi"]',
    ) -> None:
        stage = _load("stage_cells")
        self.root = tmp_path / "experiment"
        argv = [str(self.root), "s1", "kda_forward", "--gpus", "0"]
        argv += ["--gpu", "gb300"]
        if agents is not None:
            argv += ["--agents", agents]
        assert stage.main([*argv, "--backend", backend]) == 0
        (self.dir,) = self.root.glob("*/*/*/s1")
        (self.judge,) = (self.root / ".judge/cells").iterdir()

        checkout = tmp_path / "checkout"
        self.checkout = checkout
        shutil.copytree(ROOT / "launcher", checkout / "launcher")
        for name in ("workflows", "runtimes", "src"):
            (checkout / name).symlink_to(ROOT / name)
        (checkout / "datasets").mkdir()
        # The preflight on stdin leases a GPU; all else is the real package.
        _script(
            checkout / ".venv/bin/python",
            f'#!/bin/bash\nif [[ "$1" == - ]]; then touch "$4" "$4.lock"; exit; fi\n'
            f'PYTHONPATH={ROOT / "src"} exec {sys.executable} "$@"\n',
        )
        self.argv_file = tmp_path / "docker-run"
        _script(
            tmp_path / "bin/docker",
            "#!/bin/bash\n"
            f'case "$1" in\n'
            f'  run) printf "%s\\0" "$@" > {self.argv_file}; echo cid\n'
            f'    echo "agent running" > {self.dir}/.runs/dedicated-status ;;\n'
            "  inspect) echo true ;;\n"
            # Given its runtimes, the daemon is a rootless one.
            + (
                f"  info) case $* in *Runtimes*) echo '{runtimes}' ;;"
                f" *DiscoveredDevices*) echo '{devices}' ;;"
                f" *CDISpecDirs*) echo '{cdi_dirs}' ;;"
                " *) echo '[\"name=rootless\"]' ;; esac ;;\n"
                if runtimes is not None
                else ""
            )
            + "esac\n",
        )
        _script(tmp_path / "bin/nvidia-smi", f"#!/bin/bash\necho {GPU_UUID}\n")
        self.cellctl = checkout / "launcher/cellctl.sh"
        self.env = {
            **os.environ,
            "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
            "HOME": str(tmp_path),
            "DOCKER_HOST": "unix:///test/docker.sock",
        }

    def control(self, command: str, *args: str) -> list[str]:
        """Run one cellctl command; the arguments of the ``docker run`` it made."""
        done = subprocess.run(
            ["bash", str(self.cellctl), command, str(self.dir), *args],
            env=self.env,
            check=False,
            capture_output=True,
            text=True,
        )
        assert done.returncode == 0, done.stderr
        return self.argv_file.read_text().split("\0")[:-1]


def _mounts(argv: list[str]) -> list[tuple[str, str, str]]:
    """(host path, container path, mode) of every ``-v``."""
    found = []
    for flag, value in itertools.pairwise(argv):
        if flag == "-v":
            source, target, *mode = value.split(":")
            found.append((source, target, mode[0] if mode else "rw"))
    return found


@pytest.fixture
def dedicated(tmp_path, monkeypatch):
    cell = _Cell(tmp_path, monkeypatch, "dedicated")
    try:
        cell.run = cell.control("start")
        yield cell
    finally:
        cell.control("stop")  # its stopper would sleep for the cell's whole duration


def test_only_selected_skills_are_mounted_read_only(dedicated):
    mounts = {
        (target, mode)
        for _, target, mode in _mounts(dedicated.run)
        if target.startswith("/workspace/repo/") and "/skills/" in target
    }
    assert mounts == {
        (f"/workspace/repo/{cli}/skills/{name}", "ro")
        for cli in (".claude", ".codex", ".kimi-code")
        for name in ("sm100-hardware", "kernel-profiling")
    }


def _agent_fence(monkeypatch, targets: list[str]):
    """The fence of an agent turn in a dedicated container with these mounts."""
    flows = pytest.importorskip("hmz.flows")
    harnessing = pytest.importorskip("hmz.runtime.flowing.harnessing")
    # What humanize draws for an offline flow's agent, before launch.py tightens it.
    drawn = harnessing.fenced(
        flows.Permission(network=False),
        workdir="/workspace/repo",
        home="/workspace",
        profile=None,
        environ={},
    )
    top = {"bin", "dev", "etc", "lib", "opt", "proc", "run", "sys", "tmp", "usr", "var"}
    listing = {
        "/": sorted(top | {target.split("/")[1] for target in targets}),
        "/opt": ["hooks", "humanize", "kda", "kda-source", "uv-python"],
    }
    with monkeypatch.context() as container:
        container.setattr(os, "listdir", lambda path: listing[str(path)])
        container.setattr(os.path, "isdir", lambda path: path == "/opt/kda-source")
        container.setattr(os.path, "exists", lambda path: True)
        launch = _load("launch")
        return launch.tightened(drawn, "/workspace")


def test_everything_of_a_dedicated_judge_is_mounted_where_its_agent_cannot_reach(
    dedicated, monkeypatch
):
    mounts = _mounts(dedicated.run)
    fence = _agent_fence(monkeypatch, [target for _source, target, _mode in mounts])
    transport = dedicated.judge.resolve() / "transport"
    agents_own = {}
    judges = set()
    for source, target, mode in mounts:
        if Path(source).is_relative_to(transport):
            agents_own[target] = mode
        elif source.startswith(str(dedicated.root / ".judge")) or target.startswith(
            JUDGE_ROOTS
        ):
            judges.add(target)
            assert target.startswith(JUDGE_ROOTS), (source, target)
            assert not fence.allows(target), target
            assert not fence.allows(target, write=True), target
    assert {
        "/judge/cell",
        "/judge/ledger.csv",
        "/judge/per_workload",
        "/judge/accuracy",
    } <= judges
    assert "/opt/kda-source/task/kda_forward" in judges
    # Its own transport: submissions to write, results to read.
    assert agents_own == {
        "/workspace/repo/.runs/judge/submissions": "rw",
        "/workspace/repo/.runs/judge/results": "ro",
    }

    entry = dedicated.run[
        dedicated.run.index("/opt/kda-source/launcher/dedicated.py") :
    ]
    assert entry[entry.index("--ledger") + 1] == "/judge/ledger.csv"
    assert entry[entry.index("--per-workload-dir") + 1] == "/judge/per_workload"
    # The datasets keep their host path, which the workspace links to, and are readable.
    (datasets,) = [t for s, t, _m in mounts if s == t]
    assert datasets.endswith("/datasets")


def test_a_dedicated_agent_can_read_datasets_wherever_the_host_keeps_them(monkeypatch):
    for target in ("/example/home/kda/datasets", "/data/kda/datasets", "/mnt/datasets"):
        fence = _agent_fence(monkeypatch, ["/judge/cell", target])
        assert fence.allows(target)
        assert not fence.allows(target, write=True)
        assert not fence.allows("/judge/cell/work/.snapshot-x/digest/task/holdout.py")


def test_the_dedicated_judge_keeps_everything_it_writes_out_of_its_agents_reach(
    monkeypatch, tmp_path
):
    fence = _agent_fence(monkeypatch, ["/judge/cell"])
    dedicated = _load("dedicated")
    task = ROOT / "tasks/mlsys27/kda_forward"
    (tmp_path / ".runs").mkdir()
    given = {}

    class Built(Exception):
        pass

    def build(**kwargs):
        given.update(kwargs)
        raise Built

    def container_path(raw):
        path = Path(raw)
        if path.is_relative_to("/workspace"):
            return tmp_path / path.relative_to("/workspace")
        return path

    monkeypatch.setattr(dedicated, "Path", container_path)
    monkeypatch.setattr(dedicated, "require_idle_gpu", lambda uuid: None)
    monkeypatch.setattr(dedicated, "build_native_server", build)
    with pytest.raises(Built):
        dedicated.run(
            SimpleNamespace(
                gpu=GPU_UUID,
                task=None,
                task_dir=task,
                ledger=Path("/judge/ledger.csv"),
                per_workload_dir=Path("/judge/per_workload"),
                command=["--", "true"],
            )
        )
    for name in (
        "submissions_dir",
        "results_dir",
        "work_root",
        "ledger",
        "per_workload_dir",
    ):
        assert not fence.allows(given[name]), name
        assert not fence.allows(given[name], write=True), name


def test_dedicated_agent_cannot_modify_the_bundled_runtime(monkeypatch):
    fence = _agent_fence(monkeypatch, ["/judge/cell"])
    assert not fence.allows("/opt/humanize/venv", write=True)


_NO_NVIDIA = '{"io.containerd.runc.v2":{},"runc":{}}'
_BY_INDEX = '{"Source":"cdi","ID":"nvidia.com/gpu=0"}'
_BY_UUID = f'{{"Source":"cdi","ID":"nvidia.com/gpu={GPU_UUID}"}}'


@pytest.mark.parametrize(
    ("runtimes", "devices", "attach"),
    [
        (
            _NO_NVIDIA,
            f"[{_BY_INDEX},{_BY_UUID}]",
            ["--device", f"nvidia.com/gpu={GPU_UUID}"],
        ),
        # A spec that names cards by index, and a daemon too old to list its devices.
        (_NO_NVIDIA, f"[{_BY_INDEX}]", ["--device", "nvidia.com/gpu=0"]),
        (_NO_NVIDIA, "null", ["--device", "nvidia.com/gpu=0"]),
        ('{"nvidia":{},"runc":{}}', "null", ["--runtime", "nvidia"]),
    ],
)
def test_a_rootless_dedicated_cell_gets_its_card_through_cdi_without_the_nvidia_runtime(
    tmp_path, monkeypatch, runtimes, devices, attach
):
    cell = _Cell(tmp_path, monkeypatch, "dedicated", runtimes=runtimes, devices=devices)
    try:
        argv = cell.control("start")
    finally:
        cell.control("stop")
    assert argv[argv.index("--user") + 1] == "0:0"
    assert attach in list(map(list, itertools.pairwise(argv)))
    assert ["--runtime", "runc"] not in list(map(list, itertools.pairwise(argv)))
    assert "--gpus" not in argv


def test_a_rootless_dedicated_cell_without_the_nvidia_runtime_or_cdi_does_not_start(
    tmp_path, monkeypatch
):
    cell = _Cell(tmp_path, monkeypatch, "dedicated", runtimes=_NO_NVIDIA, cdi_dirs="[]")
    done = subprocess.run(
        ["bash", str(cell.cellctl), "start", str(cell.dir)],
        env=cell.env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert done.returncode != 0
    assert "neither the nvidia runtime nor CDI" in done.stderr
    # Only the preflight container ran. It holds no GPU and sees no credentials.
    check = cell.argv_file.read_text().split("\0")
    assert "--check-runtime" in check
    assert check[check.index("--runtime") + 1] == "runc"
    assert check[check.index("--network") + 1] == "none"
    assert "--gpus" not in check and "--device" not in check
    assert [target for _, target, _ in _mounts(check)] == ["/workspace/.boot"]


def test_a_broker_cell_agent_container_runs_without_the_nvidia_runtime(
    tmp_path, monkeypatch
):
    # A daemon whose default runtime is nvidia would otherwise hand it every card the image's
    # NVIDIA_VISIBLE_DEVICES=all names.
    argv = _Cell(tmp_path, monkeypatch, "docker").control("exec", "true")
    assert ["--runtime", "runc"] in list(map(list, itertools.pairwise(argv)))
    assert not {"--gpus", "--device"} & set(argv)
    assert not [a for a in argv if a.startswith("NVIDIA_VISIBLE_DEVICES=")]


def test_an_agent_only_reads_the_results_of_a_broker_cell(tmp_path, monkeypatch):
    cell = _Cell(tmp_path, monkeypatch, "docker")
    views = {
        target: mode
        for source, target, mode in _mounts(cell.control("exec", "true"))
        if Path(source).is_relative_to(cell.judge.resolve())
    }
    assert views == {
        "/workspace/repo/.runs/judge/submissions": "rw",
        "/workspace/repo/.runs/judge/results": "ro",
    }


def test_a_named_claude_account_mounts_its_provider_store(tmp_path, monkeypatch):
    cell = _Cell(
        tmp_path,
        monkeypatch,
        "docker",
        agents="-a agent=claude@acct1/claude-opus-5-5:max",
    )
    provider = cell.checkout / ".humanize/providers/claude/acct1"
    provider.mkdir(parents=True)

    argv = cell.control("exec", "true")
    assert (
        str(provider),
        "/workspace/.local/share/hmz/providers/claude/acct1",
        "rw",
    ) in _mounts(argv)


def test_an_unnamed_agy_role_mounts_only_the_hosts_agy_token(tmp_path, monkeypatch):
    cell = _Cell(
        tmp_path,
        monkeypatch,
        "docker",
        agents="-a agent=agy/gemini-4-carbon-high",
    )
    token = tmp_path / ".gemini/antigravity-cli/antigravity-oauth-token"
    token.parent.mkdir(parents=True)
    token.write_text("{}\n")

    argv = cell.control("exec", "true")
    gemini = [m for m in _mounts(argv) if "/.gemini" in m[1]]
    assert gemini == [
        (
            str(token),
            "/workspace/.gemini/antigravity-cli/antigravity-oauth-token",
            "rw",
        )
    ]


def _hmzs_python(tmp_path: Path) -> Path:
    """The Python site directory installed by the image build."""
    site = tmp_path / "site-packages"
    site.mkdir()
    shutil.copy(ROOT / "launcher/launch.py", site / "kda_fence.py")
    (site / "kda_fence.pth").write_text("import kda_fence\n")
    return site


def test_every_process_of_hmzs_python_draws_the_tightened_fence(tmp_path):
    """Humanize draws an agent's fence in its daemon's processes, not in launch.py's."""
    pytest.importorskip("hmz.runtime.flowing.harnessing")
    probe = (
        "import site, sys\n"
        "site.addsitedir(sys.argv[1])\n"  # as the interpreter does its own site-packages
        "from hmz.flows import Permission\n"
        "from hmz.runtime.flowing import harnessing\n"
        "fence = harnessing.fenced(Permission(network=False), workdir=sys.argv[2],"
        " home=sys.argv[3], profile=None, environ={})\n"
        "print(harnessing.fenced.tightened, '/' in fence.read, sys.argv[3] in fence.read)\n"
    )
    home = tmp_path / "home"
    done = subprocess.run(
        [sys.executable, "-P", "-c", probe, str(_hmzs_python(tmp_path))]
        + [str(home / "repo"), str(home)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["True", "False", "False"]


def test_hmz_does_not_start_where_its_python_draws_humanizes_own_fence(tmp_path):
    pytest.importorskip("hmz")
    argv = tmp_path / "argv.json"
    argv.write_text('["--version"]')
    done = subprocess.run(
        [sys.executable, str(ROOT / "launcher/launch.py"), str(argv)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 1
    assert "kda_fence" in done.stderr


def test_cell_checks_the_runtime_from_the_current_checkout(tmp_path, monkeypatch):
    cell = _Cell(tmp_path, monkeypatch, "docker")
    cell.control("exec", "true")
    assert (cell.dir / ".boot/humanize.rev").read_bytes() == (
        ROOT / "launcher/humanize.rev"
    ).read_bytes()


def test_invalid_runtime_stops_before_broker_and_judge(tmp_path, monkeypatch):
    cell = _Cell(tmp_path, monkeypatch, "docker")
    _script(tmp_path / "bin/docker", '#!/bin/bash\n[[ "$*" != *--check-runtime* ]]\n')
    result = subprocess.run(
        ["bash", str(cell.cellctl), "start", str(cell.dir)],
        env=cell.env,
        check=False,
        capture_output=True,
    )
    assert result.returncode != 0
    assert not (cell.dir / ".runs/broker.pid").exists()
    assert not (cell.judge / "judge.pid").exists()
