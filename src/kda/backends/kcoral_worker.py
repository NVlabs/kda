# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib remote worker module executed inside a KCoral sandbox.

Uploaded via ``Program.upload(kind="module", ...)`` so it must import only the
Python standard library. Handles:

- Safe filesystem walking (skipping VCS/agent state, caches, credentials, and
  symlinks, including dangling symlinks on GPU-less orchestrator hosts).
- Read-only protection on uploaded Judge resource snapshots (restored in
  ``finally`` so KCoral's sandbox teardown succeeds).
- Remote dataset directory linking and optional ``.ready`` revision checks.
- Seeding ``$HOME`` with the JIT caches of a trusted prewarm request, and returning
  them from one. Nothing is kept on the server between requests.
- Non-clobbering ``PYTHONPATH`` prepend and path placeholder substitution.
- Hardware provenance capture (``nvidia-smi`` + ``nvcc``).
- Diff-only output artifact collection into ``outputs/``.
"""

from __future__ import annotations

import fnmatch
import hashlib
import io
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import time
from collections.abc import Iterator
from pathlib import Path

WORK_TOKEN = "__KDA_KCORAL_WORKSPACE__"
RESOURCES_TOKEN = "__KDA_KCORAL_RESOURCES__"
PYTHON_TOKEN = "__KDA_KCORAL_PYTHON__"

CACHES_FILE = "kda-caches.tar.gz"

_PREWARM_CACHE_SUBDIRS = (".nv", ".triton", ".tilelang", ".cache")
_JUDGE_CACHE_ENV = (
    ("CUDA_CACHE_PATH", ".nv/ComputeCache"),
    ("TRITON_CACHE_DIR", ".triton"),
    ("XDG_CACHE_HOME", ".cache"),
)
_NVCC_RELEASE_RE = re.compile(r"release\s+([0-9]+\.[0-9]+)")
_SECRET_NAME = re.compile(r"TOKEN|KEY|SECRET|PASSWORD|CREDENTIAL|JWT", re.IGNORECASE)

SKIPPED_DIRS = frozenset(
    {
        ".git",
        ".runs",
        ".judge",
        ".claude",
        ".codex",
        ".agents",
        ".kimi-code",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".cache",
        ".nv",
        ".triton",
        ".tilelang",
        ".cupy",
    }
)

RESOURCE_SKIPPED_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "bench_results",
    }
)

SKIPPED_FILES = frozenset(
    {
        ".git",
        ".credentials.json",
        ".claude.json",
        "auth.json",
        ".netrc",
        ".env",
    }
)

SKIPPED_SUFFIXES = (".pem", ".key", ".pyc", ".pyo")


def paths(root: Path, *, skip_dirs: frozenset[str] = SKIPPED_DIRS) -> Iterator[Path]:
    """Walk transferable directories and regular files without following symlinks."""
    for top, dirs, names in os.walk(root, followlinks=False):
        directory = Path(top)
        dirs[:] = sorted(
            name
            for name in dirs
            if name not in skip_dirs and not (directory / name).is_symlink()
        )
        for name in dirs:
            yield directory / name
        for name in sorted(names):
            path = directory / name
            if (
                name in SKIPPED_FILES
                or name.endswith(SKIPPED_SUFFIXES)
                or path.is_symlink()
            ):
                continue
            if path.is_file():
                yield path


def resources_paths(root: Path) -> Iterator[Path]:
    """Walk a Judge resource snapshot tree without following symlinks."""
    return paths(root, skip_dirs=RESOURCE_SKIPPED_DIRS)


def _prepend_pythonpath(entry: str, existing: str | None) -> str:
    parts = [part for part in (existing or "").split(":") if part]
    if not entry:
        return ":".join(parts)
    entry_parts = [part for part in entry.split(":") if part]
    rest = [part for part in parts if part not in entry_parts]
    return ":".join([*entry_parts, *rest])


def _resolve_worker_python(base_env: dict[str, str]) -> str:
    venv = base_env.get("UV_PROJECT_ENVIRONMENT", "").strip()
    if venv:
        candidate = Path(venv) / "bin" / "python"
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def _substitute_token(
    value: str,
    *,
    work_str: str,
    resources_str: str,
    python_str: str,
    work_mount: str,
) -> str:
    replaced = value.replace(WORK_TOKEN, work_str).replace(PYTHON_TOKEN, python_str)
    if resources_str:
        replaced = replaced.replace(RESOURCES_TOKEN, resources_str)
    mount = work_mount.rstrip("/") or "/"
    if mount != work_str:
        if replaced == mount:
            return work_str
        prefix = f"{mount}/"
        if replaced.startswith(prefix):
            return f"{work_str}/{replaced[len(prefix) :]}"
        if "=" in replaced:
            flag, sep, tail = replaced.partition("=")
            if tail == mount:
                return f"{flag}{sep}{work_str}"
            if tail.startswith(prefix):
                return f"{flag}{sep}{work_str}/{tail[len(prefix) :]}"
    return replaced


def _set_read_only(root: Path) -> None:
    """Lock files and directories under ``root`` read-only (bottom-up)."""
    for top, dirs, files in os.walk(root, topdown=False, followlinks=False):
        top_path = Path(top)
        for name in files:
            path = top_path / name
            if path.is_symlink():
                continue
            mode = stat.S_IMODE(path.stat().st_mode)
            path.chmod(mode & ~0o222)
        for name in dirs:
            path = top_path / name
            if path.is_symlink():
                continue
            path.chmod(0o555)
    if root.exists() and not root.is_symlink():
        root.chmod(0o555)


def _restore_writable(root: Path) -> None:
    """Restore owner write bits so KCoral's post-request cleanup never hits EACCES."""
    if not root.exists() or root.is_symlink():
        return
    try:
        root.chmod(0o700)
    except OSError:
        return
    for top, dirs, files in os.walk(root, topdown=True, followlinks=False):
        top_path = Path(top)
        for name in dirs:
            path = top_path / name
            if not path.is_symlink():
                try:
                    path.chmod(0o700)
                except OSError:
                    pass
        for name in files:
            path = top_path / name
            if not path.is_symlink():
                try:
                    mode = stat.S_IMODE(path.stat().st_mode)
                    path.chmod(mode | 0o600)
                except OSError:
                    pass


def _capture_provenance(env: dict[str, str]) -> dict[str, str]:
    gpu_model = "unknown"
    driver_version = "unknown"
    cuda_version = "unknown"

    visible = env.get("CUDA_VISIBLE_DEVICES", "").strip()
    first_gpu = visible.split(",")[0].strip() if visible else ""
    smi_cmds: list[list[str]] = []
    if first_gpu:
        smi_cmds.append(
            [
                "nvidia-smi",
                "-i",
                first_gpu,
                "--query-gpu=name,driver_version",
                "--format=csv,noheader",
            ]
        )
    smi_cmds.append(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version",
            "--format=csv,noheader",
        ]
    )
    for cmd in smi_cmds:
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode == 0 and proc.stdout.strip():
            line = proc.stdout.strip().splitlines()[0]
            parts = [part.strip() for part in line.split(",", 1)]
            if parts and parts[0]:
                gpu_model = parts[0]
            if len(parts) > 1 and parts[1]:
                driver_version = parts[1]
            break

    try:
        nvcc = subprocess.run(
            ["nvcc", "--version"],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if nvcc.returncode == 0:
            match = _NVCC_RELEASE_RE.search(nvcc.stdout)
            if match:
                cuda_version = match.group(1)
    except (OSError, subprocess.SubprocessError):
        pass

    return {
        "gpu_model": gpu_model,
        "driver_version": driver_version,
        "cuda_version": cuda_version,
    }


def _bind_datasets(
    binding: dict,
    *,
    work: Path,
    resources: Path | None,
    base_env: dict[str, str],
) -> str | None:
    base_kind = binding.get("base", "work")
    raw_remote = binding.get("remote_datasets_dir")
    remote_dir = str(raw_remote).strip() if raw_remote else ""
    datasets_src: Path | None = None
    if remote_dir:
        datasets_src = Path(remote_dir)
    else:
        venv = base_env.get("UV_PROJECT_ENVIRONMENT", "").strip()
        if venv:
            candidate = Path(venv).parent / "datasets"
            if candidate.is_dir():
                datasets_src = candidate
    if datasets_src is None and base_kind == "work":
        print(
            "[kda-kcoral] skipping dataset bind: no remote datasets directory configured",
            file=sys.stderr,
            flush=True,
        )
        return None
    if datasets_src is None or not datasets_src.is_dir():
        return (
            "remote KCoral datasets directory is unavailable "
            f"(configured: {remote_dir or 'none'})"
        )

    names = binding.get("names") or ()
    manifests = binding.get("manifests") or {}
    for ds_name in names:
        ds_dir = datasets_src / str(ds_name)
        if not ds_dir.is_dir():
            return (
                f"dataset {ds_name!r} is missing on KCoral worker under {datasets_src}"
            )
        expected_rev = None
        if isinstance(manifests, dict):
            entry = manifests.get(str(ds_name))
            if isinstance(entry, dict):
                expected_rev = entry.get("revision")
        if expected_rev:
            ready = ds_dir / ".ready"
            if not ready.is_file() or ready.read_text(encoding="utf-8").strip() != str(
                expected_rev
            ):
                return (
                    f"dataset {ds_name!r} on KCoral worker does not match pinned "
                    f"revision {expected_rev}"
                )

    anchor = resources if base_kind == "resources" and resources is not None else work
    target = anchor / str(binding["target_rel"])
    if target.is_symlink():
        target.unlink()
    elif target.is_dir():
        shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(datasets_src)
    return None


def _run_subprocess(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_s: float | None,
) -> tuple[int, bool]:
    proc = subprocess.Popen(
        argv,
        cwd=cwd,
        env=env,
        start_new_session=True,
    )
    try:
        returncode = proc.wait(timeout=timeout_s)
        return returncode, False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        proc.wait()
        return 124, True


class CacheArchive(tarfile.TarFile):
    """Keep Ninja's object timestamps exact across both cache transfers."""

    def utime(self, tarinfo: tarfile.TarInfo, targetpath: str) -> None:
        raw = tarinfo.pax_headers.get("KDA.mtime_ns")
        if not tarinfo.isreg() or tarinfo.mtime is None or raw is None:
            return super().utime(tarinfo, targetpath)
        try:
            ns = int(raw)
            os.utime(targetpath, ns=(ns, ns), follow_symlinks=False)
        except (ValueError, OverflowError, OSError) as exc:
            raise tarfile.ExtractError("invalid cache timestamp") from exc


def pack_caches(home: Path) -> bytes:
    """Archive the JIT caches with their mtimes: build systems compare those."""

    # TarFile converts standard pax timestamps to floats on read, losing
    # nanoseconds. Ninja treats newer object files as stale dependencies.
    def preserve_time(info: tarfile.TarInfo) -> tarfile.TarInfo:
        if info.isreg():
            info.pax_headers["KDA.mtime_ns"] = str(
                (home / info.name).stat().st_mtime_ns
            )
        return info

    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz", compresslevel=1) as tar:
        for name in _PREWARM_CACHE_SUBDIRS:
            if (home / name).is_dir():
                tar.add(home / name, arcname=name, filter=preserve_time)
    return archive.getvalue()


def _seed_caches(archive: Path, home: Path) -> None:
    # The judge uploaded it and a trusted prewarm wrote it, so its links may stay.
    with CacheArchive.open(archive) as tar:
        tar.extractall(home, filter="tar")


def prebuild(arch: str, budget: float) -> float:
    """Build trusted task dependencies without a GPU, sharing the prewarm budget."""
    start = time.monotonic()
    here = Path.cwd().resolve()
    home = here / "work"
    home.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not _SECRET_NAME.search(k)}
    env.update(HOME=str(home), CUDA_VISIBLE_DEVICES="", USER="agent")
    for key, rel in _JUDGE_CACHE_ENV:
        env[key] = str(home / rel)
    python = _resolve_worker_python(env)
    resources = here / "resources"
    script = resources / "task" / "kcoral_prebuild.py"
    try:
        _set_read_only(resources)
        code, timed_out = _run_subprocess(
            [python, "-I", "-B", str(script), arch], cwd=home, env=env, timeout_s=budget
        )
    finally:
        _restore_writable(resources)
    if timed_out:
        return 0.0
    if code:
        raise RuntimeError(f"CPU prebuild failed with exit code {code}")
    return max(0.0, budget - (time.monotonic() - start))


def execute_sandbox(
    argv: list[str],
    cwd: str,
    overrides: dict[str, str],
    work_mount: str,
    before: dict[str, str],
    executable: list[str],
    work_dirs: list[str],
    has_resources: bool = False,
    resource_dirs: list[str] = (),
    prepend_pythonpath: bool = False,
    dataset_binding: dict | None = None,
    timeout_s: float | None = None,
    collect_artifacts: bool = True,
    artifact_glob: list[str] = (),
    return_caches: bool = False,
) -> dict:
    """Execute one KDA request inside the KCoral sandbox and collect diff artifacts."""
    sandbox_root = Path.cwd().resolve()
    work = (sandbox_root / "work").resolve()
    work.mkdir(exist_ok=True)
    outputs = (sandbox_root / "outputs").resolve()
    outputs.mkdir(exist_ok=True)

    if timeout_s == 0:
        return {
            "returncode": 124,
            "timed_out": True,
            "executable": [],
            "sandboxed": str(sandbox_root) == "/work",
        }

    for rel in work_dirs:
        (work / rel).mkdir(parents=True, exist_ok=True)
    for rel in executable:
        target = work / rel
        if target.is_file() and not target.is_symlink():
            target.chmod(0o700)

    resources: Path | None = None
    if has_resources:
        resources = (sandbox_root / "resources").resolve()
        resources.mkdir(exist_ok=True)
        for rel in resource_dirs:
            (resources / rel).mkdir(parents=True, exist_ok=True)

    base_env = {k: v for k, v in os.environ.items() if not _SECRET_NAME.search(k)}
    worker_python = _resolve_worker_python(base_env)
    python_bin = str(Path(worker_python).parent)
    existing_path = base_env.get("PATH", "")
    if python_bin and python_bin not in existing_path.split(":"):
        base_env["PATH"] = (
            f"{python_bin}:{existing_path}" if existing_path else python_bin
        )

    provenance = _capture_provenance(base_env)

    work_str = str(work)
    resources_str = str(resources) if resources is not None else ""

    if dataset_binding is not None:
        err = _bind_datasets(
            dataset_binding,
            work=work,
            resources=resources,
            base_env=base_env,
        )
        if err is not None:
            print(f"[kda-kcoral] {err}", file=sys.stderr, flush=True)
            return {
                "returncode": 2,
                "timed_out": False,
                "executable": [],
                "provenance": provenance,
                "error_note": err,
                # The server's datasets, not the job: never reported as its exit status.
                "setup_error": err,
            }

    resolved_argv = [
        _substitute_token(
            str(arg),
            work_str=work_str,
            resources_str=resources_str,
            python_str=worker_python,
            work_mount=work_mount,
        )
        for arg in argv
    ]
    resolved_overrides = {
        str(k): _substitute_token(
            str(v),
            work_str=work_str,
            resources_str=resources_str,
            python_str=worker_python,
            work_mount=work_mount,
        )
        for k, v in overrides.items()
    }

    env = dict(base_env)
    override_py = resolved_overrides.pop("PYTHONPATH", None)
    env.update(resolved_overrides)
    if override_py is not None:
        env["PYTHONPATH"] = _prepend_pythonpath(override_py, base_env.get("PYTHONPATH"))
    if prepend_pythonpath and resources is not None:
        env["PYTHONPATH"] = _prepend_pythonpath(resources_str, env.get("PYTHONPATH"))
    if "HOME" not in resolved_overrides:
        env["HOME"] = str(sandbox_root)
    if has_resources:
        home = Path(env["HOME"])
        for key, rel in _JUDGE_CACHE_ENV:
            if key not in resolved_overrides:
                env[key] = str(home / rel)

    try:
        if resources is not None:
            _set_read_only(resources)

        caches = sandbox_root / CACHES_FILE
        if caches.is_file():
            _seed_caches(caches, Path(env["HOME"]))

        run_cwd = (work / cwd) if cwd else work
        returncode, timed_out = _run_subprocess(
            resolved_argv,
            cwd=run_cwd,
            env=env,
            timeout_s=timeout_s,
        )

        output_executable: list[str] = []
        if return_caches:
            (outputs / CACHES_FILE).write_bytes(pack_caches(Path(env["HOME"])))
        if collect_artifacts:
            patterns = tuple(artifact_glob)
            for path in paths(work):
                if path.is_dir():
                    continue
                name = path.relative_to(work).as_posix()
                if patterns and not any(fnmatch.fnmatch(name, pat) for pat in patterns):
                    continue
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() == before.get(name):
                    continue
                destination = outputs / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
                if path.stat().st_mode & 0o111:
                    output_executable.append(name)

        return {
            "returncode": returncode,
            "timed_out": timed_out,
            "executable": output_executable,
            "provenance": provenance,
            # KCoral's bubblewrap sandbox runs every request in /work.
            "sandboxed": str(sandbox_root) == "/work",
        }
    finally:
        if resources is not None:
            _restore_writable(resources)
