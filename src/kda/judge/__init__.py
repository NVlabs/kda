# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Out-of-container authoritative kernel evaluation (judge)."""

from __future__ import annotations

from .evaluator import (
    AuthoritativeEvaluator,
    RawResult,
    Runner,
    SubmissionRejected,
    SubmissionSpec,
    evaluate,
    extract_archive,
)
from .runner import EvaluationError, JudgeRunner, parse_bench_jsonl, parse_verified
from .server import JudgeServer, build_native_server, build_server

__all__ = [
    "AuthoritativeEvaluator",
    "EvaluationError",
    "JudgeRunner",
    "JudgeServer",
    "RawResult",
    "Runner",
    "SubmissionRejected",
    "SubmissionSpec",
    "build_native_server",
    "build_server",
    "evaluate",
    "extract_archive",
    "parse_bench_jsonl",
    "parse_verified",
]
