# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Locking a card's SM clock from the host: the command, and a refusal told from a failure."""

from __future__ import annotations

import subprocess

import pytest

from kda import gpu_clocks


@pytest.fixture
def smi(monkeypatch: pytest.MonkeyPatch):
    """nvidia-smi as the helpers run it: records each command, answers with ``answer``."""
    calls: list[list[str]] = []
    answer = {"code": 0, "out": "", "err": ""}

    def run(cmd, **_kwargs):
        calls.append(cmd)
        if isinstance(answer.get("raise"), BaseException):
            raise answer["raise"]
        return subprocess.CompletedProcess(
            cmd, answer["code"], answer["out"], answer["err"]
        )

    monkeypatch.setattr(gpu_clocks.subprocess, "run", run)
    monkeypatch.setattr(gpu_clocks.os, "geteuid", lambda: 1003)
    return calls, answer


def test_a_lock_is_one_clock_through_passwordless_sudo(smi) -> None:
    calls, _ = smi
    gpu_clocks.lock_sm_clock("3", 1005)
    assert gpu_clocks.reset_sm_clock("3") is True
    assert calls == [
        ["sudo", "-n", "nvidia-smi", "-i", "3", "-lgc", "1005,1005"],
        ["sudo", "-n", "nvidia-smi", "-i", "3", "-rgc"],
    ]


def test_root_needs_no_sudo(smi, monkeypatch: pytest.MonkeyPatch) -> None:
    calls, _ = smi
    monkeypatch.setattr(gpu_clocks.os, "geteuid", lambda: 0)
    gpu_clocks.lock_sm_clock(0, 1950)
    assert calls == [["nvidia-smi", "-i", "0", "-lgc", "1950,1950"]]


@pytest.mark.parametrize(
    ("code", "out", "err"),
    [
        (1, "", "sudo: a password is required\n"),
        (
            1,
            "",
            "Sorry, user agent is not allowed to execute '/usr/bin/nvidia-smi' as root.\n",
        ),
        # nvidia-smi run without the privilege (as in a job container, 2026-10-09)
        (
            4,
            (
                "The current user does not have permission to change clocks for GPU "
                "00000000:FE:00.0.\nTerminating early due to previous errors.\n"
            ),
            "",
        ),
    ],
)
def test_a_refusal_is_denied(smi, code: int, out: str, err: str) -> None:
    _, answer = smi
    answer.update(code=code, out=out, err=err)
    with pytest.raises(gpu_clocks.ClockLockDenied):
        gpu_clocks.lock_sm_clock(0, 1005)


def test_a_host_without_sudo_is_denied(smi) -> None:
    _, answer = smi
    answer["raise"] = FileNotFoundError(2, "No such file or directory", "sudo")
    with pytest.raises(gpu_clocks.ClockLockDenied, match="sudo not found"):
        gpu_clocks.lock_sm_clock(0, 1005)


@pytest.mark.parametrize(
    "outcome",
    [
        {"code": 2, "out": "Invalid combination of input arguments.\n", "err": ""},
        {"raise": subprocess.TimeoutExpired(["nvidia-smi"], 60)},
    ],
)
def test_any_other_failure_is_a_failed_lock(smi, outcome: dict) -> None:
    _, answer = smi
    answer.update(outcome)
    with pytest.raises(gpu_clocks.ClockLockFailed):
        gpu_clocks.lock_sm_clock(0, 1005)


@pytest.mark.parametrize(
    "outcome", [{"code": 1}, {"raise": subprocess.TimeoutExpired(["nvidia-smi"], 60)}]
)
def test_a_reset_that_does_not_work_says_so(smi, outcome: dict) -> None:
    _, answer = smi
    answer.update(outcome)
    assert gpu_clocks.reset_sm_clock(0) is False


@pytest.mark.parametrize(
    ("value", "mhz"),
    [
        (1005, 1005),
        (1, 1),
        (10_000, 10_000),
        (0, None),
        (10_001, None),
        (True, None),
        ("1005", None),
    ],
)
def test_valid_mhz(value: object, mhz: int | None) -> None:
    assert gpu_clocks.valid_mhz(value) == mhz


def test_the_applied_clock_is_read_back(smi) -> None:
    calls, answer = smi
    answer["out"] = "1830\n"
    assert gpu_clocks.applied_sm_clock(2) == 1830
    assert calls == [["nvidia-smi", "-i", "2", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"]]
    answer["out"] = "[N/A]\n"
    assert gpu_clocks.applied_sm_clock(2) is None
