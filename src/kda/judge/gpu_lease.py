# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exclusive GPU lease for the judge.

A submission must be timed on a physically exclusive card — co-tenancy perturbs
the latency measurement — so the judge shares the broker's arbitration: it uses
the same :mod:`kda.gpu_locks` NVML probe (never lease a card a foreign
compute process occupies) and the same per-card ``flock`` domain, so a card held
by an agent cell's ``gpu-run`` and a card held by a judge evaluation are never the
same physical GPU. The flock also prevents two concurrent judge evaluations on
this host from grabbing the same card, and fails open on a GPU-less host.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from ..gpu_locks import (
    DEFAULT_LOCK_DIR,
    card_lock_path,
    foreign_pids,
    normalize_gpu_indices,
    try_lock_card,
    unlock_card,
)

__all__ = [
    "DEFAULT_LOCK_DIR",
    "NoGpuAvailable",
    "card_lock_path",
    "cuda_visible_devices",
    "exclusive_gpus",
    "foreign_pids",
    "gpu_uuids",
    "visible_gpu_indices",
]


class NoGpuAvailable(RuntimeError):
    """Raised when no clean, unlocked GPU can be leased."""


def visible_gpu_indices(*, cuda_python: Path | None = None) -> list[int]:
    """The GPU indices this process may use (respecting CUDA_VISIBLE_DEVICES)."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not visible.strip():
        return []
    if os.environ.get("SLURM_JOB_ID"):
        # Slurm cgroups can renumber CUDA ordinals. Resolve the devices CUDA
        # actually sees through their UUIDs, then use physical NVML indices for
        # the shared locks and occupancy probes.
        import pynvml

        if cuda_python is None:
            environment = os.environ.get("UV_PROJECT_ENVIRONMENT")
            cuda_python = (
                Path(environment) / "bin/python"
                if environment
                else Path(sys.executable)
            )
        command = [
            str(cuda_python),
            "-c",
            (
                "import json, torch; print(json.dumps([str(torch.cuda.get_device_properties(i).uuid) "
                "for i in range(torch.cuda.device_count())]))"
            ),
        ]
        try:
            probe = subprocess.run(command, capture_output=True, text=True, check=True)
        except (OSError, subprocess.SubprocessError) as exc:
            raise NoGpuAvailable(
                f"cannot ask torch in {cuda_python} for the cards of this Slurm job; "
                f"name them explicitly ({exc})"
            ) from exc
        # The probe exits before occupancy is screened, so its CUDA contexts
        # cannot be mistaken for a foreign workload on the allocated cards.
        uuids = json.loads(probe.stdout)

        pynvml.nvmlInit()
        try:
            return [
                pynvml.nvmlDeviceGetIndex(
                    pynvml.nvmlDeviceGetHandleByUUID("GPU-" + uuid.removeprefix("GPU-"))
                )
                for uuid in uuids
            ]
        finally:
            pynvml.nvmlShutdown()
    if visible and all(value.strip().isdecimal() for value in visible.split(",")):
        return [int(x) for x in visible.split(",") if x.strip() != ""]
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            if visible:
                # A MIG slice is not an exclusive card, and NVML would answer with
                # its index within its parent, which names another physical card.
                return [
                    pynvml.nvmlDeviceGetIndex(
                        pynvml.nvmlDeviceGetHandleByUUID(value.strip())
                    )
                    for value in visible.split(",")
                    if not value.strip().startswith("MIG-")
                ]
            return list(range(pynvml.nvmlDeviceGetCount()))
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001 - fail open when NVML is unavailable.
        return []


def gpu_uuids(gpus) -> list[str]:
    """The UUIDs of the cards at these NVML indices."""
    import pynvml

    pynvml.nvmlInit()
    try:
        ids = [
            pynvml.nvmlDeviceGetUUID(pynvml.nvmlDeviceGetHandleByIndex(gpu))
            for gpu in gpus
        ]
    finally:
        pynvml.nvmlShutdown()
    return [value.decode() if isinstance(value, bytes) else value for value in ids]


def cuda_visible_devices(gpus) -> str:
    """Use UUIDs inside allocations/containers where CUDA can renumber devices."""
    container_devices = os.environ.get("NVIDIA_VISIBLE_DEVICES", "")
    uuid_visible = any(
        token.strip().startswith(("GPU-", "MIG-"))
        for token in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    )
    if (
        not os.environ.get("SLURM_JOB_ID")
        and container_devices in ("", "void", "none")
        and not uuid_visible
    ):
        return ",".join(str(gpu) for gpu in gpus)
    return ",".join(gpu_uuids(gpus))


@contextlib.contextmanager
def exclusive_gpus(
    *,
    gpu_count: int = 1,
    cuda_python: Path | None = None,
    gpu_indices=None,
    lock_dir: Path = DEFAULT_LOCK_DIR,
    occupancy=foreign_pids,
    wait_timeout_s: float = 0.0,
    poll_interval_s: float = 1.0,
):
    """Lease a complete group of clean cards; release partial groups before waiting."""
    if isinstance(gpu_count, bool) or not isinstance(gpu_count, int) or gpu_count < 1:
        raise ValueError("GPU count must be a positive integer")
    lock_dir.mkdir(parents=True, exist_ok=True)
    candidates = list(
        normalize_gpu_indices(gpu_indices) or ()
        if gpu_indices is not None
        else visible_gpu_indices(cuda_python=cuda_python)
    )
    if gpu_indices is not None and os.environ.get("SLURM_JOB_ID"):
        visible = visible_gpu_indices(cuda_python=cuda_python)
        candidates = [gpu for gpu in candidates if gpu in visible]
    deadline = time.monotonic() + max(0.0, wait_timeout_s)
    while len(candidates) >= gpu_count:
        held = []
        try:
            for gpu in candidates:
                fd = try_lock_card(gpu, lock_dir)
                if fd is None:
                    continue
                held.append((gpu, fd))
                if occupancy(gpu):
                    unlock_card(held.pop()[1])
                    continue
                if len(held) == gpu_count:
                    yield [card for card, _fd in held]
                    return
        finally:
            for _gpu, fd in held:
                unlock_card(fd)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(poll_interval_s, remaining))
    raise NoGpuAvailable(
        f"cannot lease {gpu_count} clean, unlocked GPU(s) among {candidates}"
    )
