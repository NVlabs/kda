# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private, per-comparison measurements for the judge's signed result."""

from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar

# Task-owned holdouts call compare_outputs directly, sometimes several times.
# Scope collection to one workload without changing the verifier's public tuple.
_active = ContextVar("accuracy", default=None)


@contextmanager
def capture(events, phase, trial=None):
    token = _active.set((events, phase, trial) if events is not None else None)
    try:
        yield
    finally:
        _active.reset(token)


def begin(*, rebind=False):
    active = _active.get()
    if active is None:
        return None
    events, phase, trial = active
    event = {"phase": "rebind" if rebind else phase, "passed": False, "outputs": []}
    if trial is not None:
        event["trial"] = trial
    events.append(event)
    return event


def number(value):
    return value if math.isfinite(value) else None


def output(event, name, check):
    if event is None:
        return None
    row = {"output": name, "check": check}
    event["outputs"].append(row)
    return row
