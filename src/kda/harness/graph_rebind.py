# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which of a captured graph's inputs a rebind replaces.

After timing a captured graph, the candidate worker copies fresh contents into the tensors the
graph read and replays it once, and bench_common checks that replay against the reference over
the values the graph then sees. Both walk the arguments with :func:`rebind`, so they agree on
which tensors change. It imports nothing: each caller passes its own tensor type, which the
worker binds before any candidate code runs.
"""

from __future__ import annotations


def rebind(captured_args, fresh_args, refresh, take, tensor_type) -> tuple:
    """``captured_args`` with ``take(captured, fresh)`` in place of each tensor a rebind
    replaces: every floating tensor, and every tensor under an argument at a ``refresh``
    position, inside lists, tuples and dicts at any depth. Other tensors (index tensors
    define the layout baked into the graph) and non-tensors keep their captured values, and
    a container in which nothing was replaced is the captured one itself."""

    def walk(captured, fresh, refreshed):
        if isinstance(captured, tensor_type):
            if captured.is_floating_point() or refreshed:
                return take(captured, fresh)
            return captured
        if isinstance(captured, dict):
            if captured.keys() != fresh.keys():
                raise RuntimeError("graph rebind arity mismatch")
            items = {
                key: walk(item, fresh[key], refreshed) for key, item in captured.items()
            }
            if all(items[key] is item for key, item in captured.items()):
                return captured
            return items
        if isinstance(captured, (list, tuple)):
            if len(captured) != len(fresh):
                raise RuntimeError("graph rebind arity mismatch")
            items = [walk(item, new, refreshed) for item, new in zip(captured, fresh)]
            if all(new is old for new, old in zip(items, captured)):
                return captured
            # A NamedTuple takes its fields one by one; list, tuple and torch.Size an iterable.
            return getattr(type(captured), "_make", type(captured))(items)
        return captured

    if len(captured_args) != len(fresh_args):
        raise RuntimeError("graph rebind arity mismatch")
    return tuple(
        walk(captured, fresh, index in refresh)
        for index, (captured, fresh) in enumerate(zip(captured_args, fresh_args))
    )
