# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared GPU arbitration for the broker and the out-of-docker judge.

An agent cell's ``gpu-run`` (served by its broker's JobManager) and a judge evaluation
run in **separate processes**, so they cannot share the broker's in-memory free
queue. They share a filesystem ``flock`` domain instead: one advisory lock file per
card in a common directory (:data:`DEFAULT_LOCK_DIR`). A card whose lock is held by
the other process is treated exactly like a card carrying a foreign compute
process — skipped, never co-tenanted — so cell timing and judge timing never land
on the same physical GPU. The NVML foreign-process probe lives here once so both
sides screen cards identically.
"""

from __future__ import annotations

import fcntl
import os
import sys
from collections.abc import Iterable
from pathlib import Path

# One directory, shared by the broker and every judge on this host, so a card
# locked by either is visible to the other.
DEFAULT_LOCK_DIR = Path(os.environ.get("TMPDIR", "/tmp")) / "kda-gpu-locks"

_nvml_warned = False


def normalize_gpu_indices(
    indices: Iterable[int | str] | None,
) -> tuple[int, ...] | None:
    """Validate and normalize an explicit physical-GPU allowlist."""
    if indices is None:
        return None
    normalized = []
    seen = set()
    for raw in indices:
        if isinstance(raw, bool) or not isinstance(raw, (int, str)):
            raise TypeError(f"invalid GPU index type: {raw!r}")
        try:
            index = int(raw)
        except ValueError as exc:
            raise ValueError(f"invalid GPU index: {raw!r}") from exc
        if index < 0:
            raise ValueError(f"GPU index must be non-negative: {index}")
        if index in seen:
            raise ValueError(f"duplicate GPU index: {index}")
        seen.add(index)
        normalized.append(index)
    if not normalized:
        raise ValueError("GPU index allowlist must not be empty")
    return tuple(normalized)


def parse_gpu_indices(value: str) -> tuple[int, ...]:
    """Parse a comma-separated physical-GPU allowlist."""
    parts = value.split(",")
    if any(not part.strip() for part in parts):
        raise ValueError("GPU indices must be comma-separated integers")
    return normalize_gpu_indices(part.strip() for part in parts) or ()


def foreign_pids(gpu_index, container_id: str | None = None) -> list[int]:
    """Compute PIDs on the card, excluding our own job container.

    ``container_id`` (when given) drops PIDs whose cgroup names that container, so
    a job never counts itself as interference. Fails open (returns ``[]``) without
    NVML so GPU-less hosts (tests/CI) still run — with no interference guard.
    """
    global _nvml_warned
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(int(gpu_index))
            pids = [p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)]
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001 - NVML is optional on CPU-only hosts.
        if not _nvml_warned:
            _nvml_warned = True
            sys.stderr.write(
                "kda: NVML probe unavailable; foreign-process detection disabled\n"
            )
        return []

    if container_id is None:
        return pids
    foreign = []
    for pid in pids:
        try:
            if container_id in Path(f"/proc/{pid}/cgroup").read_text():
                continue
        except OSError:
            # A vanished process is harmless; a live one whose cgroup we cannot
            # read is not provably ours — fail closed and count it.
            if not Path(f"/proc/{pid}").exists():
                continue
        foreign.append(pid)
    return foreign


def card_lock_path(gpu, lock_dir: Path = DEFAULT_LOCK_DIR) -> Path:
    """The advisory lock file for one card, shared by broker and judge."""
    return Path(lock_dir) / f"gpu-{gpu}.lock"


def try_lock_card(gpu, lock_dir: Path = DEFAULT_LOCK_DIR) -> int | None:
    """Non-blocking exclusive ``flock`` on the card's lock file.

    Returns the held fd (release it with :func:`unlock_card`), or ``None`` if
    another process — a judge evaluation or the broker — already holds it.
    """
    lock_dir = Path(lock_dir)
    lock_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(card_lock_path(gpu, lock_dir), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


def unlock_card(fd: int | None) -> None:
    if fd is None:
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def is_card_locked_elsewhere(gpu, lock_dir: Path = DEFAULT_LOCK_DIR) -> bool:
    """True if another process currently holds this card's cross-process lock."""
    fd = try_lock_card(gpu, lock_dir)
    if fd is None:
        return True
    unlock_card(fd)
    return False
