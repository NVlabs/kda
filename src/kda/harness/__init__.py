# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""KDA benchmark harness package.

Top-level imports stay stdlib-only so host-side callers (``cellctl.sh``,
``broker.py``, and CPU-only tests) never require ``torch``.
"""

from __future__ import annotations

from .mounts import PROTECTED, harness_mounts

__all__ = ["PROTECTED", "harness_mounts"]
