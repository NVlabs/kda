# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Confine a process, and everything it starts, to the files it is given (Landlock).

The candidate worker runs the agent's code next to the trusted harness, as the same user: without
a fence it could read the task's holdouts and hidden workloads, rewrite the JIT caches the
baseline is timed from, or, in a dedicated cell, read the experiment's ledger and the cell's
budget. :func:`confine` leaves it what it reads and writes and nothing else, before any of its
code runs. Landlock only adds access, so a hidden path inside a granted one is left out by
granting its siblings instead, one level at a time.
"""

from __future__ import annotations

import ctypes
import os
from collections.abc import Iterable
from pathlib import Path

_CREATE_RULESET, _ADD_RULE, _RESTRICT_SELF = 444, 445, 446
_CREATE_RULESET_VERSION = 1
_RULE_PATH_BENEATH = 1
_PR_SET_NO_NEW_PRIVS = 38

_EXECUTE, _WRITE_FILE, _READ_FILE, _READ_DIR = 1, 2, 4, 8
_REFER, _TRUNCATE = 1 << 13, 1 << 14
READ = _EXECUTE | _READ_FILE | _READ_DIR
# Rights a rule on a file (not a directory) may hold.
_FILE_RIGHTS = _EXECUTE | _WRITE_FILE | _READ_FILE | _TRUNCATE
# ABI 6: no signal to, and no abstract Unix socket of, a process outside the fence.
_SCOPE_ABSTRACT_UNIX_SOCKET, _SCOPE_SIGNAL = 1, 2


class _RulesetAttr(ctypes.Structure):
    _fields_ = (
        ("handled_access_fs", ctypes.c_uint64),
        ("handled_access_net", ctypes.c_uint64),
        ("scoped", ctypes.c_uint64),
    )


class _PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = (("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32))


def _handled(abi: int) -> int:
    """Every filesystem right this kernel's Landlock knows, but device ioctls (CUDA needs them)."""
    rights = (1 << 13) - 1
    if abi >= 2:
        rights |= _REFER
    if abi >= 3:
        rights |= _TRUNCATE
    return rights


def _below(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def confine(
    *, read: Iterable[Path], write: Iterable[Path], hidden: Iterable[Path] = ()
) -> None:
    """Let this process read ``read`` and read and write ``write``; never ``hidden``.

    Landlock does not cover chmod, chown or utime, nor, before ABI 6, signals.

    Raises:
      OSError: If the kernel has no Landlock, or one without ABI 2 (renames across
        directories, which every JIT cache makes): nothing is confined then, and nothing
        must run.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    abi = libc.syscall(
        _CREATE_RULESET, None, ctypes.c_size_t(0), _CREATE_RULESET_VERSION
    )
    if abi < 2:
        raise OSError(ctypes.get_errno(), f"Landlock ABI 2 is not available ({abi})")
    handled = _handled(abi)
    attr = _RulesetAttr(handled, 0, 0)
    size = 8
    if abi >= 6:
        attr.scoped = _SCOPE_ABSTRACT_UNIX_SOCKET | _SCOPE_SIGNAL
        size = ctypes.sizeof(attr)
    ruleset = libc.syscall(
        _CREATE_RULESET, ctypes.byref(attr), ctypes.c_size_t(size), 0
    )
    if ruleset < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset")
    hidden = {Path(os.path.realpath(one)) for one in hidden if os.path.lexists(one)}

    def allow(path: Path, rights: int) -> None:
        if path in hidden:
            return
        if any(_below(one, path) for one in hidden):
            try:
                children = sorted(path.iterdir()) if path.is_dir() else []
            except PermissionError:
                return  # an outer fence's: nothing here is this one's to grant
            for child in children:
                # A link is reached as what it names, which is granted, or not, there.
                if not child.is_symlink():
                    allow(child, rights)
            return
        try:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except FileNotFoundError:
            return
        try:
            if not path.is_dir():
                rights &= _FILE_RIGHTS
            rule = _PathBeneath(rights & handled, fd)
            if libc.syscall(
                _ADD_RULE, ruleset, _RULE_PATH_BENEATH, ctypes.byref(rule), 0
            ):
                raise OSError(ctypes.get_errno(), f"landlock_add_rule {path}")
        finally:
            os.close(fd)

    try:
        for path in read:
            allow(Path(os.path.realpath(path)), READ)
        for path in write:
            allow(Path(os.path.realpath(path)), handled)
        if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0):
            raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS)")
        if libc.syscall(_RESTRICT_SELF, ruleset, 0):
            raise OSError(ctypes.get_errno(), "landlock_restrict_self")
    finally:
        os.close(ruleset)
