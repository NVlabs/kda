# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a trace definition declares a call returns, checked on every candidate call.

The count, dtype and shape of each output come from ``definition["outputs"]``; a symbolic
dimension takes its value from a ``const`` axis or from the inputs of the same call. Where
the trace config sets ``"contiguous_outputs": true`` (the engine's patch point needs dense
outputs), a view is refused too; otherwise views stay fine, as stock kernels return them.

The judge checks this on every call of the candidate, the private holdout's included, so a
task's own checker cannot let a wrong-typed or wrong-shaped output through.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch


def _dtype(name: Any) -> str | None:
    """A declared dtype as torch prints it (``torch.bfloat16``); None if torch has no such name."""
    return f"torch.{name}" if isinstance(name, str) and hasattr(torch, name) else None


def _shape(spec: Any) -> tuple | None:
    shape = spec.get("shape") if isinstance(spec, Mapping) else None
    return tuple(shape) if isinstance(shape, (list, tuple)) else None


@dataclass(frozen=True)
class OutputContract:
    inputs: tuple[tuple[str, tuple | None], ...]
    outputs: tuple[tuple[str, tuple | None, str | None], ...]
    consts: Mapping[str, int] = field(default_factory=dict)
    contiguous: bool = False

    @classmethod
    def from_definition(
        cls, definition: Mapping[str, Any], *, contiguous: bool = False
    ) -> OutputContract | None:
        """None where the definition declares no outputs."""
        outputs = definition.get("outputs")
        if not isinstance(outputs, Mapping) or not outputs:
            return None
        consts = {
            name: axis["value"]
            for name, axis in (definition.get("axes") or {}).items()
            if isinstance(axis, Mapping)
            and axis.get("type") == "const"
            and isinstance(axis.get("value"), int)
        }
        return cls(
            inputs=tuple(
                (name, _shape(spec))
                for name, spec in (definition.get("inputs") or {}).items()
            ),
            outputs=tuple(
                (name, _shape(spec), _dtype((spec or {}).get("dtype")))
                for name, spec in outputs.items()
            ),
            consts=consts,
            contiguous=contiguous,
        )

    def _bound(self, args: Sequence[Any]) -> dict[str, int]:
        bound = dict(self.consts)
        for (_, shape), arg in zip(self.inputs, args):
            if (
                shape is None
                or not isinstance(arg, torch.Tensor)
                or arg.dim() != len(shape)
            ):
                continue
            for dim, size in zip(shape, arg.shape):
                if isinstance(dim, str):
                    bound.setdefault(dim, int(size))
        return bound

    def violations(
        self, args: Sequence[Any], outputs: Sequence[Any], strided: Sequence[int] = ()
    ) -> list[str]:
        """What the outputs break of the declared contract; empty when they keep it."""
        if len(outputs) != len(self.outputs):
            declared = ", ".join(n for n, _, _ in self.outputs)
            return [
                f"returns {len(outputs)} outputs; the definition declares "
                + f"{len(self.outputs)} ({declared})"
            ]
        bound = self._bound(args)
        found = []
        for index, ((name, shape, dtype), out) in enumerate(zip(self.outputs, outputs)):
            if out is None:
                continue  # an optional output the definition declares absent
            if dtype is not None and str(out.dtype) != dtype:
                found.append(f"output {name!r} is {out.dtype}, declared {dtype}")
            if shape is not None:
                want = [
                    dim if isinstance(dim, int) else bound.get(dim) for dim in shape
                ]
                got = list(out.shape)
                if len(got) != len(want) or any(
                    w is not None and w != g for w, g in zip(want, got)
                ):
                    shown = [w if w is not None else d for w, d in zip(want, shape)]
                    found.append(f"output {name!r} has shape {got}, declared {shown}")
            if self.contiguous and index in strided:
                found.append(
                    f"output {name!r} is a non-contiguous view; this task needs dense outputs"
                )
        return found
