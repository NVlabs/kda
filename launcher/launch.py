# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run `hmz` in the agent container with its agents shut out of everything but their work.

    <hmz's python> launch.py <argv.json>

agent-entry.sh's last step. <argv.json> holds hmz's command line (a JSON list); it is read and
deleted before humanize starts, so the process's own command line names no flow, budget or
param. Then every fence humanize draws around an agent turn (`harnessing.fenced`) loses the two
roots a flow's permission grants to read -- `/` (its system scope) and the home, /workspace (its
user scope) -- and gets instead every top-level directory but /workspace and /tmp (the image's
own: /etc, /opt with its toolchains and the hooks Claude Code runs, /var, ...; /proc, /sys and
/dev keep what the fence's minimum gives them), TASK.md and the git identity. What humanize adds
for the CLI itself (its programs and its own state) and the workdir, /workspace/repo, stay as
they were. So an agent cannot read the cell's bookkeeping (cell.env, .runs), humanize's runs
(.local/share/hmz), the flow's code (.boot), another session's temporary files, or anything else of
another session: nothing that says how long it has or what drives it.

Humanize draws those fences in its daemon's processes, not in this one, so the Docker build
installs this file in hmz's Python as `kda_fence`, with a `.pth` that imports it in every
process of that Python: there it tightens `harnessing.fenced` as humanize imports it. This
process only checks that it did, and refuses to start hmz otherwise.

In a dedicated-GPU container (cellctl mounts the native judge's source at /opt/kda-source) the
agent runs CUDA inside the fence, so it may also write /proc (cuInit names its threads) and the
toolchains' caches in the home, and it cannot read the judge: its source, with the private
holdout checks (/opt/kda-source), and everything it keeps (/judge: its transport, its work root
with the benchmark snapshots, the experiment's ledger). So nothing the judge or humanize itself
relies on may be under one of CACHES, and no judge path may be mounted anywhere else: every other
top-level directory is read by the agent.
"""

import dataclasses
import importlib.abc
import importlib.util
import json
import os
import sys

HARNESSING = "hmz.runtime.flowing.harnessing"
CACHES = (
    "/workspace/.cache",
    "/workspace/.triton",
    "/workspace/.tilelang",
    "/workspace/.nv",
)


def dedicated() -> bool:
    return os.path.isdir("/opt/kda-source")


def readable() -> tuple[str, ...]:
    """What an agent reads besides its workdir: listed when a fence is drawn, never on import
    (every process of hmz's Python imports this, some of them inside a fence)."""
    hidden = {"workspace", "tmp", "proc", "sys", "dev"}
    if dedicated():
        hidden |= {"judge", "opt"}
    return (
        *(
            os.path.join(os.sep, name)
            for name in sorted(os.listdir(os.sep))
            if name not in hidden
        ),
        *(
            os.path.join(os.sep, "opt", name)
            for name in (sorted(os.listdir("/opt")) if dedicated() else ())
            if name != "kda-source"
        ),
        "/workspace/TASK.md",
        "/workspace/.gitconfig",
    )


def writable() -> tuple[str, ...]:
    return ("/proc", *CACHES) if dedicated() else ()


def tightened(fence, home):
    """``fence`` without the roots a flow's permission grants to read, and with ours."""
    roots = {os.sep, os.path.normpath(home)}
    kept = tuple(one for one in fence.read if one not in roots)
    return dataclasses.replace(
        fence,
        read=(*kept, *(one for one in readable() if os.path.exists(one))),
        write=(*fence.write, *writable()),
    )


def tighten(harnessing) -> None:
    """Make humanize's `harnessing.fenced` draw :func:`tightened` fences."""
    drawn = harnessing.fenced

    def fenced(permission, *, workdir, home, profile, environ):
        fence = drawn(
            permission, workdir=workdir, home=home, profile=profile, environ=environ
        )
        return tightened(fence, home)

    fenced.tightened = True
    harnessing.fenced = fenced


class _Tightening(importlib.abc.MetaPathFinder):
    """Tightens `harnessing` as soon as it is imported, and finds nothing itself."""

    def find_spec(self, name, path=None, target=None):
        if name != HARNESSING:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            tighten(module)

        spec.loader.exec_module = exec_module
        return spec


def install() -> None:
    """What the `.pth` does in every process of hmz's Python."""
    if HARNESSING in sys.modules:
        tighten(sys.modules[HARNESSING])
    else:
        sys.meta_path.insert(0, _Tightening())


def main() -> int:
    with open(sys.argv[1]) as f:
        argv = json.load(f)
    os.unlink(sys.argv[1])
    for cache in writable()[1:]:
        os.makedirs(cache, exist_ok=True)

    from hmz.runtime.flowing import harnessing

    if not getattr(harnessing.fenced, "tightened", False):
        print(
            "launch.py: hmz's Python does not import kda_fence, so its daemon would fence "
            "agents with humanize's own fence: rebuild the KDA image",
            file=sys.stderr,
        )
        return 1

    from hmz.cli import main as hmz

    return hmz(argv)


if __name__ == "__main__":
    raise SystemExit(main())
if __name__ == "kda_fence":
    install()
