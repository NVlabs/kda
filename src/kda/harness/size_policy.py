# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Declarative per-task workload size classifier loaded from ``task.toml``."""

from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SMALL = "small"
LARGE = "large"
VALID_SIZE_CLASSES = (SMALL, LARGE)


class UnknownWorkload(ValueError):
    """Raised when a workload cannot be classified by the task's size policy."""


def _validate_threshold(axis: Any, large_min: Any) -> AxisThreshold:
    if not isinstance(axis, str) or not axis.strip():
        raise ValueError(f"invalid [size_policy] axis: {axis!r}")
    if (
        isinstance(large_min, bool)
        or not isinstance(large_min, (int, float))
        or not math.isfinite(large_min)
    ):
        raise ValueError(f"invalid [size_policy] large_min for {axis!r}: {large_min!r}")
    return AxisThreshold(axis=axis, large_min=large_min)


@dataclass(frozen=True)
class AxisThreshold:
    axis: str
    large_min: int | float


@dataclass(frozen=True)
class SizePolicy:
    """Declarative per-task workload size classifier loaded from ``task.toml``."""

    all_large: bool = False
    any_of: tuple[AxisThreshold, ...] = ()
    from_row: bool = False

    def __post_init__(self) -> None:
        active = int(self.all_large) + int(bool(self.any_of)) + int(self.from_row)
        if active != 1:
            raise ValueError(
                "SizePolicy requires exactly one of all_large, any_of, or from_row"
            )
        for item in self.any_of:
            _validate_threshold(item.axis, item.large_min)

    def classify(
        self,
        axes: Mapping[str, Any],
        *,
        row_size_class: str | None = None,
        task_name: str = "",
    ) -> str:
        """Return ``'small'`` or ``'large'``, failing closed on missing/invalid axes."""
        if self.all_large:
            return LARGE
        if self.from_row:
            if row_size_class in VALID_SIZE_CLASSES:
                return row_size_class
            raise UnknownWorkload(
                f"{task_name}: from_row size_policy requires valid row size_class, "
                f"got {row_size_class!r}"
            )
        for rule in self.any_of:
            val = axes.get(rule.axis)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
            ):
                raise UnknownWorkload(
                    f"{task_name}: missing or non-numeric size axis {rule.axis!r} "
                    f"in axes={dict(axes)}"
                )
        for rule in self.any_of:
            if axes[rule.axis] >= rule.large_min:
                return LARGE
        return SMALL

    @classmethod
    def from_toml_dict(cls, data: Mapping[str, Any]) -> SizePolicy:
        if not isinstance(data, Mapping):
            raise TypeError("[size_policy] must be a table")
        allowed = {"axis", "large_min", "any", "all_large", "mode"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"unknown [size_policy] keys: {sorted(unknown)}")
        has_single = "axis" in data or "large_min" in data
        has_any = "any" in data
        has_all = "all_large" in data
        has_mode = "mode" in data
        if int(has_single) + int(has_any) + int(has_all) + int(has_mode) != 1:
            raise ValueError(
                "[size_policy] must set exactly one of: (axis+large_min), any, "
                "all_large=true, or mode='from_row'"
            )
        if has_all:
            if data["all_large"] is not True:
                raise ValueError("[size_policy].all_large must be true when set")
            return cls(all_large=True)
        if has_mode:
            if data["mode"] != "from_row":
                raise ValueError(f"unsupported [size_policy].mode: {data['mode']!r}")
            return cls(from_row=True)
        if has_single:
            if "axis" not in data or "large_min" not in data:
                raise ValueError("[size_policy] requires both 'axis' and 'large_min'")
            return cls(any_of=(_validate_threshold(data["axis"], data["large_min"]),))
        raw_any = data["any"]
        if not isinstance(raw_any, list) or not raw_any:
            raise ValueError("[size_policy].any must be a non-empty list of tables")
        thresholds = []
        for entry in raw_any:
            if not isinstance(entry, Mapping) or set(entry) != {"axis", "large_min"}:
                raise ValueError(
                    "[size_policy].any entries require exact keys axis & large_min: "
                    f"{entry!r}"
                )
            thresholds.append(_validate_threshold(entry["axis"], entry["large_min"]))
        return cls(any_of=tuple(thresholds))

    @classmethod
    def load_from_task_toml(cls, task_toml: Path) -> SizePolicy:
        data = tomllib.loads(task_toml.read_text(encoding="utf-8"))
        if "size_policy" in data:
            return cls.from_toml_dict(data["size_policy"])
        # Hidden scoring ranks by no size class: every row counts as large.
        if data.get("scoring", {}).get("mode") == "hidden":
            return cls(all_large=True)
        raise ValueError(f"{task_toml}: missing required [size_policy] table")
