# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trusted prologue of every Slurm job: verify, probe the hardware, then ``exec``.

:mod:`kda.backends.slurm` passes this file to the container's interpreter as
``python -I -c <source>``, so no job can reach or replace it, and sends one JSON
request line on stdin, so evaluation secrets never appear on a command line. The
worker checks the judge snapshot and the dataset revisions, gives the job user and
mount namespaces of its own with a private /dev/shm (the steps on a node share theirs
otherwise) and, when asked to, a network of only a loopback device, prints exactly one
JSON line and replaces itself with the command. Where the cluster allows no user
namespace, the job holds its node alone and the worker empties /dev/shm of what
earlier steps left instead.

That line is the whole result protocol. It is written before any untrusted code
runs, and afterwards no trusted process is left inside the container: stdout and
stderr are raw job output and the exit status is the one Slurm reports.
"""

import ctypes
import fcntl
import hashlib
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys

_CLONE_NEWNS = 0x00020000
_CLONE_NEWUSER = 0x10000000
_CLONE_NEWNET = 0x40000000
_MS_NOSUID, _MS_NODEV, _MS_REC, _MS_PRIVATE = 0x2, 0x4, 0x4000, 0x40000
_SIOCSIFFLAGS = 0x8914
_IFF_UP = 0x1
_PROBE_TIMEOUT_S = 30
_CACHE_DIRS = (".cache", ".nv", ".triton", ".tilelang", ".cupy")
_WARMED_ON = ".kda-warmed-on.json"
_SECRET_NAME = re.compile(r"TOKEN|KEY|SECRET|PASSWORD|CREDENTIAL|JWT", re.IGNORECASE)
# Shared by the steps on a node, unlike /tmp.
_SHM_DIR = "/dev/shm"


def tree_digest(root):
    """SHA-256 over every file under ``root`` except the ``datasets`` mountpoint."""
    root = str(root)
    digest = hashlib.sha256()
    for top, dirs, names in os.walk(root):
        if top == root:
            dirs[:] = [name for name in dirs if name != "datasets"]
        dirs.sort()
        links = [name for name in dirs if os.path.islink(os.path.join(top, name))]
        for name in sorted(names + links):
            path = os.path.join(top, name)
            digest.update(os.path.relpath(path, root).encode() + b"\0")
            if os.path.islink(path):
                digest.update(b"link\0" + os.readlink(path).encode() + b"\0")
            else:
                with open(path, "rb") as handle:
                    digest.update(hashlib.file_digest(handle, "sha256").digest())
    return digest.hexdigest()


def _probe(*argv):
    try:
        proc = subprocess.run(
            argv,
            check=False,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            text=True,
            timeout=_PROBE_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return proc.stdout.strip() if proc.returncode == 0 else ""


def visible_gpus():
    """GPU tokens of this Slurm allocation."""
    for key in ("CUDA_VISIBLE_DEVICES", "SLURM_STEP_GPUS", "SLURM_JOB_GPUS"):
        raw = os.environ.get(key, "").strip()
        if raw and raw.lower() not in ("none", "nodevfiles"):
            return [token.strip() for token in raw.split(",") if token.strip()]
    listing = _probe("nvidia-smi", "--query-gpu=index", "--format=csv,noheader")
    return [line.strip() for line in listing.splitlines() if line.strip()]


def query_provenance(gpus):
    """GPU model, driver version and CUDA release seen inside the container."""
    smi = _probe(
        "nvidia-smi",
        "--query-gpu=name,driver_version",
        "--format=csv,noheader",
        *(["-i", gpus[0]] if gpus else []),
    )
    model, _, driver = smi.partition("\n")[0].partition(",")
    release = re.search(r"release\s+([0-9]+\.[0-9]+)", _probe("nvcc", "--version"))
    return {
        "gpu_model": model.strip() or "unknown",
        "driver_version": driver.strip() or "unknown",
        "cuda_version": release.group(1) if release else "unknown",
    }


def check_datasets(root, revisions):
    """Refuse datasets whose ``.ready`` marker is not the pinned revision."""
    for name, revision in revisions.items():
        try:
            with open(os.path.join(root, name, ".ready"), encoding="utf-8") as handle:
                found = handle.read().strip()
        except OSError as exc:
            raise ValueError(f"dataset {name!r} is not ready: {exc}") from exc
        if not revision or found != revision:
            raise ValueError(
                f"dataset {name!r} is at revision {found!r}, not the pinned {revision!r}"
            )


def seed_caches(caches, home, hardware):
    """Copy prewarmed caches to ``home``, unless they were built for other hardware."""
    with open(os.path.join(caches, _WARMED_ON), encoding="utf-8") as handle:
        warmed_on = json.load(handle)
    if warmed_on != hardware:
        raise ValueError(
            f"the prewarmed caches are of {warmed_on} and this node is {hardware}; "
            "use a partition of one GPU model, and delete the judge's .prewarm-cache "
            "directory to rebuild them after a driver change"
        )
    for name in _CACHE_DIRS:
        source = os.path.join(caches, name)
        if os.path.isdir(source):
            target = os.path.join(home, name)
            shutil.copytree(source, target, symlinks=True, dirs_exist_ok=True)


def isolate(offline):
    """Enter user and mount namespaces with a /dev/shm of the job's own and, when
    ``offline``, a network namespace that has only a loopback device.

    The job keeps this account's uid and gid, and no capability once it is exec'd: it
    cannot unmount its /dev/shm to reach the node's.
    """
    hint = "set SlurmConfig.isolate_network = false if this cluster disallows user namespaces"
    uid, gid = os.getuid(), os.getgid()
    libc = ctypes.CDLL(None, use_errno=True)

    def call(result):
        if result != 0:
            errno = ctypes.get_errno()
            raise OSError(errno, os.strerror(errno))

    flags = _CLONE_NEWUSER | _CLONE_NEWNS | (_CLONE_NEWNET if offline else 0)
    try:
        call(libc.unshare(flags))
        for name, text in (
            ("setgroups", "deny"),
            ("uid_map", f"{uid} {uid} 1"),
            ("gid_map", f"{gid} {gid} 1"),
        ):
            with open(f"/proc/self/{name}", "w") as handle:
                handle.write(text)
        # Nothing mounted here propagates out, and /dev/shm is a new, empty tmpfs.
        private = ctypes.c_ulong(_MS_REC | _MS_PRIVATE)
        call(libc.mount(b"none", b"/", None, private, None))
        tmpfs = ctypes.c_ulong(_MS_NOSUID | _MS_NODEV)
        call(libc.mount(b"tmpfs", _SHM_DIR.encode(), b"tmpfs", tmpfs, b"mode=1777"))
        if offline:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                request = struct.pack("16sH14x", b"lo", _IFF_UP)
                fcntl.ioctl(sock, _SIOCSIFFLAGS, request)
    except OSError as exc:
        raise OSError(exc.errno, f"cannot isolate the job: {exc} ({hint})") from exc


def empty_shm(path=None):
    """Remove what this account owns in /dev/shm: an earlier step on this node left it.

    Only for a job that holds its node alone: it would remove a running neighbour's.
    """
    uid = os.getuid()
    with os.scandir(path or _SHM_DIR) as entries:
        for entry in entries:
            is_dir = entry.is_dir(follow_symlinks=False)
            if entry.stat(follow_symlinks=False).st_uid == uid:
                (shutil.rmtree if is_dir else os.unlink)(entry.path)
            elif is_dir and os.access(entry.path, os.R_OK | os.X_OK):
                empty_shm(entry.path)


def job_environment(job):
    """The container environment without login-node secrets, plus the request's."""
    env = {k: v for k, v in os.environ.items() if not _SECRET_NAME.search(k)}
    env.update(job["env"])
    if job["resources"] or "PYTHONPATH" in job["env"]:
        # Preserve image paths after the judge snapshot and task-specific modules.
        entries = env.get("PYTHONPATH", "").split(":")
        entries += os.environ.get("PYTHONPATH", "").split(":")
        env["PYTHONPATH"] = ":".join(dict.fromkeys(e for e in entries if e))
    return env


def prepare(job):
    """Everything that must hold before untrusted code may start."""
    if job.get("readonly_root") and not os.statvfs("/").f_flag & os.ST_RDONLY:
        raise ValueError("refusing a writable shared Pyxis root")
    if os.path.exists(job["remote_root"]):
        # Every job's work, and every evaluation's snapshot, is under it, as one account.
        raise ValueError(
            f"the container sees {job['remote_root']}: the cluster mounts it into every "
            "job; choose a remote_root that it does not mount"
        )
    if not job["userns"]:
        # No namespace of its own: the job holds its node alone, and what /dev/shm
        # holds was left by an earlier step.
        empty_shm()
    resources = job["resources"]
    if resources and tree_digest(resources["dir"]) != resources["digest"]:
        raise ValueError("the judge snapshot on the cluster differs from the local one")
    if job["datasets"]:
        check_datasets(job["datasets"]["dir"], job["datasets"]["revisions"])
    # The step's own GPUs (srun --gpus): a cluster that shows it more gets them hidden.
    gpus = visible_gpus()
    if len(gpus) > job["gpus"]:
        gpus = gpus[: job["gpus"]]
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)
    hardware = query_provenance(gpus)
    if seed := job.get("cuda_seed"):
        home = job["env"]["HOME"]
        source = os.path.join(home, ".cuda-seed")
        if os.path.isdir(source):
            if seed == hardware:
                os.mkdir(os.path.join(home, ".nv"))
                os.rename(source, os.path.join(home, ".nv", "ComputeCache"))
            else:
                shutil.rmtree(source)
    if job["caches"]:
        seed_caches(job["caches"], job["env"]["HOME"], hardware)
    if job["prewarms"]:
        with open(os.path.join(job["env"]["HOME"], _WARMED_ON), "w") as handle:
            json.dump(hardware, handle)
    ready = {
        "ready": job["run"],
        "job_id": os.environ.get("SLURM_JOB_ID", ""),
        "step_id": os.environ.get("SLURM_STEP_ID", ""),
        "gpus": gpus,
        **hardware,
    }
    if job["userns"]:
        isolate(not job["network"])
    return ready


def main():
    job = json.loads(sys.stdin.readline())
    try:
        ready = prepare(job)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"[kda-slurm] refused to start the job: {exc}") from exc
    print(json.dumps(ready), flush=True)
    try:
        os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
        os.chdir(job["cwd"])
        os.execvpe(job["argv"][0], job["argv"], job_environment(job))
    except OSError as exc:
        print(f"[kda-slurm] cannot run {job['argv'][0]!r}: {exc}", file=sys.stderr)
        raise SystemExit(127) from exc


if __name__ == "__main__":
    main()
