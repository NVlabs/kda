# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Files in a directory tree an agent controls, as the host's broker must handle them.

The agent can replace any file or directory of its tree by a link, a FIFO or a device at any
moment. So nothing here resolves a path: each component is opened relative to the descriptor
of its parent, without following links, and what was opened is checked on its descriptor. A
component swapped at the wrong moment makes an operation fail; it cannot redirect it.
"""

from __future__ import annotations

import contextlib
import errno
import os
import stat
from collections.abc import Collection, Iterator
from pathlib import Path, PurePosixPath

# One descriptor is held per level while walking.
_MAX_DEPTH = 64
_CHUNK = 1 << 20


@contextlib.contextmanager
def open_dir(root: Path, rel: str = "", *, create: bool = False) -> Iterator[int]:
    """The directory ``rel`` below ``root``, whose own path the agent does not control."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        for name in PurePosixPath(rel).parts:
            if create:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(name, dir_fd=fd)
            child = os.open(name, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def open_file(dir_fd: int, name: str, flags: int = os.O_RDONLY) -> int:
    """Open a regular file of ``dir_fd``; ``OSError`` for anything else."""
    # O_NONBLOCK: opening a FIFO nobody else has open must not wait.
    fd = os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o644, dir_fd=dir_fd)
    if stat.S_ISREG(os.fstat(fd).st_mode):
        return fd
    os.close(fd)
    raise OSError(errno.EINVAL, "not a regular file", name)


def read_file(root: Path, rel: str, limit: int) -> bytes:
    """At most ``limit`` bytes of a regular file below ``root``; empty when there is none."""
    path = PurePosixPath(rel)
    try:
        with (
            open_dir(root, str(path.parent)) as parent,
            os.fdopen(open_file(parent, path.name), "rb") as file,
        ):
            return file.read(limit)
    except FileNotFoundError:
        return b""


def replace_file(dir_fd: int, name: str) -> int:
    """Create ``name`` in ``dir_fd``, instead of whatever has that name now."""
    with contextlib.suppress(FileNotFoundError):
        os.unlink(name, dir_fd=dir_fd)
    return os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644, dir_fd=dir_fd)


def same_contents(one: int, other: int) -> bool:
    """Whether two open files hold the same bytes."""
    offset = 0
    while (chunk := os.pread(one, _CHUNK, offset)) == os.pread(other, _CHUNK, offset):
        if not chunk:
            return True
        offset += len(chunk)
    return False


def copy_file(src: int, dst: int) -> None:
    """Copy the contents, executable bit and times of an open file, as long as it is now."""
    info = os.fstat(src)
    offset = 0
    while (left := info.st_size - offset) > 0:
        try:  # shares the blocks where the file system can
            copied = os.copy_file_range(src, dst, left, offset_src=offset)
        except OSError:
            copied = os.sendfile(dst, src, offset, left)
        if not copied:  # truncated meanwhile
            break
        offset += copied
    os.fchmod(dst, 0o755 if info.st_mode & stat.S_IXUSR else 0o644)
    os.utime(dst, ns=(info.st_atime_ns, info.st_mtime_ns))


def walk(
    dir_fd: int, skip_dirs: Collection[str], prefix: str = ""
) -> Iterator[tuple[str, os.DirEntry[str], int]]:
    """``(relative path, entry, descriptor of its directory)`` for everything below ``dir_fd``."""
    with os.scandir(dir_fd) as listing:
        entries = sorted(listing, key=lambda entry: entry.name)
    for entry in entries:
        path = prefix + entry.name
        is_dir = entry.is_dir(follow_symlinks=False)
        if is_dir and entry.name in skip_dirs:
            continue
        yield path, entry, dir_fd
        if is_dir:
            if path.count("/") >= _MAX_DEPTH:
                raise OSError(errno.ELOOP, "directories nested too deeply", path)
            try:
                child = os.open(
                    entry.name,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=dir_fd,
                )
            except FileNotFoundError:  # removed meanwhile
                continue
            try:
                yield from walk(child, skip_dirs, path + "/")
            finally:
                os.close(child)
