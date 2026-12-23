# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run one native job and leave none of its processes behind, like a container's PID 1.

:class:`~kda.backends.native.NativeExecutor` starts this file as a plain script and writes
``{"argv": ..., "env": ...}`` as one JSON line to its stdin. The job ends when its first
process exits or when stdin closes: on a timeout, on a cancellation, or because the executor
itself died. Every process the job started is then killed, whatever session it moved to.
"""

import contextlib
import ctypes
import json
import os
import select
import signal
import subprocess
import sys
from pathlib import Path

PR_SET_DUMPABLE = 4
PR_SET_CHILD_SUBREAPER = 36


def main() -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    # Orphans of the job become children of this process instead of init's, and the job
    # cannot read the secrets in this process's memory.
    if libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) or libc.prctl(
        PR_SET_DUMPABLE, 0, 0, 0, 0
    ):
        raise OSError(ctypes.get_errno(), "prctl")
    children = Path("/proc/thread-self/children")
    children.read_text()  # without it, do not start what could not be ended
    spec = json.loads(sys.stdin.readline())
    try:
        job = subprocess.Popen(
            spec["argv"],
            env=spec["env"],
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        sys.stderr.write(f"cannot run {spec['argv'][0]}: {exc.strerror}\n")
        return 127
    select.select([sys.stdin, os.pidfd_open(job.pid)], [], [])
    job.kill()
    code = job.wait()
    while True:
        for pid in children.read_text().split():
            with contextlib.suppress(PermissionError):
                os.kill(int(pid), signal.SIGKILL)
        try:
            os.waitpid(-1, 0)
        except ChildProcessError:
            return code if code >= 0 else 128 - code


if __name__ == "__main__":
    sys.exit(main())
