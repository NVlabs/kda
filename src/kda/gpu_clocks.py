# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lock and reset a card's SM clock from the host, for a ``gpu-run`` job that asks for it.

A job's container cannot change clocks: on a rootful B300 host ``nvidia-smi -lgc`` was refused
in the broker's job container (the agent's uid with an ambient SYS_ADMIN), as container root with
docker's default capabilities, and in the judge's container; only container root with SYS_ADMIN
may, which is close to host root and is not given to an agent. So the broker (or the Docker-free
``gpu-run``) locks every card of the job on the host before the job starts and resets them after
the job, with ``sudo -n nvidia-smi`` (plain ``nvidia-smi`` when it runs as root). A host that does
not let that user change clocks refuses the lock, and the job is not run.
"""

from __future__ import annotations

import os
import subprocess

# What a job sees when its card is locked.
ENV = "LOCKED_GPU_CLOCK_MHZ"
# gpu-run's exit status when the host does not allow locking (as the skills' run_on_exclusive_gpu.sh).
NO_PERMISSION = 4
MAX_MHZ = 10_000

_TIMEOUT_S = 60
# A refusal, in sudo's words (the user may not run nvidia-smi without a password) or in
# nvidia-smi's (it ran without the privilege).
_DENIED = (
    "a password is required",
    "a terminal is required",
    "is not allowed to execute",
    "is not in the sudoers file",
    "may not run sudo",
    "does not have permission",
    "insufficient permissions",
)


class ClockLockDenied(RuntimeError):
    """This host does not let the caller change GPU clocks."""


class ClockLockFailed(RuntimeError):
    """nvidia-smi did not lock the clock for another reason (a clock it rejects, a driver error)."""


def valid_mhz(value: object) -> int | None:
    """``value`` as a clock to lock at, or ``None`` when it is not one (1 to ``MAX_MHZ``)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 0 < value <= MAX_MHZ else None


def _smi(gpu: int | str, *args: str) -> subprocess.CompletedProcess[str]:
    sudo = [] if os.geteuid() == 0 else ["sudo", "-n"]
    return subprocess.run(
        [*sudo, "nvidia-smi", "-i", str(gpu), *args],
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_S,
        check=False,
    )


def lock_sm_clock(gpu: int | str, mhz: int) -> None:
    """Lock card ``gpu``'s SM clock at ``mhz`` (its least and its most).

    Raises:
      ClockLockDenied: the host does not let this user change clocks.
      ClockLockFailed: nvidia-smi failed otherwise; the card may be locked, so reset it.
    """
    try:
        done = _smi(gpu, "-lgc", f"{mhz},{mhz}")
    except FileNotFoundError as exc:  # no sudo on this host
        raise ClockLockDenied(f"{exc.filename} not found") from exc
    except subprocess.TimeoutExpired as exc:
        raise ClockLockFailed(f"nvidia-smi took over {_TIMEOUT_S}s") from exc
    if done.returncode == 0:
        return
    output = " ".join((done.stdout + done.stderr).split())
    if any(marker in output.lower() for marker in _DENIED):
        raise ClockLockDenied(output)
    raise ClockLockFailed(output or f"nvidia-smi exited {done.returncode}")


def applied_sm_clock(gpu: int | str) -> int | None:
    """The SM clock card ``gpu`` runs at right after :func:`lock_sm_clock`, or ``None`` if unknown.

    A card holds a locked clock even when idle, and snaps a request to one of its supported clocks (an H200
    locked 1501 at 1515 and anything above 1830 at 1830), so this is the clock the job really gets.
    """
    try:
        done = subprocess.run(
            ["nvidia-smi", "-i", str(gpu), "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    try:
        return int(done.stdout.strip()) if done.returncode == 0 else None
    except ValueError:
        return None


def reset_sm_clock(gpu: int | str) -> bool:
    """Undo :func:`lock_sm_clock` on card ``gpu``; whether it worked."""
    try:
        return _smi(gpu, "-rgc").returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False
