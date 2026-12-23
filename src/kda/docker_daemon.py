# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The docker daemon KDA talks to: this user's rootless daemon, unless DOCKER_HOST names another.

The system's rootful daemon is root on the host to anyone who can reach it, so nothing falls
back to it: it is used only when ``DOCKER_HOST`` names it
(``DOCKER_HOST=unix:///var/run/docker.sock``). The docker SDK reads ``DOCKER_HOST`` and not the
CLI's context, so the choice is made by setting it, for this process and every ``docker``
command it starts.
"""

from __future__ import annotations

import os
from pathlib import Path


def rootless_socket() -> Path:
    """Where this user's rootless daemon listens."""
    return Path(f"/run/user/{os.getuid()}/docker.sock")


def select() -> str:
    """Set ``DOCKER_HOST`` to this user's rootless daemon unless it is already set; return it.

    Raises:
      RuntimeError: ``DOCKER_HOST`` is unset and this user has no rootless daemon.
    """
    host = os.environ.get("DOCKER_HOST")
    if host:
        return host
    socket = rootless_socket()
    if not socket.is_socket():
        raise RuntimeError(
            f"no rootless docker daemon at {socket}: start it with `systemctl --user start "
            "docker` (set it up once with `dockerd-rootless-setuptool.sh install`), or set "
            "DOCKER_HOST=unix:///var/run/docker.sock to use the system's rootful daemon"
        )
    host = os.environ["DOCKER_HOST"] = f"unix://{socket}"
    return host
