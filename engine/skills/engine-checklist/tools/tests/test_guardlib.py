# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""guardlib.Tree / run_checks against fabricated trees: a temp directory and a temp git repo. No engine, no torch."""

import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import guardlib as G  # noqa: E402

NEEDS_GIT = pytest.mark.skipif(shutil.which("git") is None, reason="git not available")

# LIMIT cannot be executed: `os` becomes a Rec stand-in, so int(Rec) raises and build_ns records an extraction failure.
# With the falsy stand-in the predicate returns 0, i.e. the check would print FIXED for code that never ran.
BROKEN = '''
import os
LIMIT = int(os.environ.get("GUARD_DEMO_UNSET_RANK"))


class Backend:
    def verify(self, dtype):
        return 0 if not LIMIT else 7
'''

GOOD = '''
LIMIT = 4


class Backend:
    def verify(self, dtype):
        return 0 if dtype != "bf16" else LIMIT
'''


@pytest.fixture(autouse=True)
def fresh_registry():
    G.CHECKS.clear()
    del G.FAILED[:]
    yield
    G.CHECKS.clear()
    del G.FAILED[:]


def add(fn, cid="DEMO"):
    G.CHECKS.append(dict(id=cid, source="test", description="demo check", expected="verify() == 0", fn=fn))


def na_check(tree):
    src = tree.read("srt/layers/attention/my_backend.py")
    return ("N/A", "file absent") if src is None else ("FIXED", "file present")


def verdict_check(src, cid="DEMO"):
    def _(tree):
        with G.sandbox():
            fn, line = G.method_fn(src, "Backend", "verify")
            got = fn(G.P(), G.P(dtype="fp16"))
            return ("FIXED" if got == 0 else "PRESENT"), ":%d -> %r" % (line, got)
    return _


def make_repo(tmp_path, name="backend.py", text="X = \u221299\n"):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / name).write_text(text, encoding="utf-8")
    for args in (["init", "-q"], ["add", name],
                 ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        r = subprocess.run(["git", "-C", str(repo)] + args, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    return str(repo)


def test_absent_file_in_a_readable_tree_is_not_a_tree_error(tmp_path):
    tree = G.Tree(path=str(tmp_path))
    assert tree.read("srt/layers/attention/my_backend.py") is None
    add(na_check)
    assert G.run_checks(tree) == 0


def test_a_directory_that_is_not_a_tree_is_reported(tmp_path):
    tree = G.Tree(path=str(tmp_path / "typo_in_the_path"))
    add(na_check)
    assert G.run_checks(tree) == 2
    assert tree.errors and "not a directory" in tree.errors[0]


@NEEDS_GIT
def test_an_absent_path_in_a_git_tree_stays_clean(tmp_path):
    tree = G.Tree(git=(make_repo(tmp_path), "HEAD", "."))
    assert tree.read("srt/nope.py") is None
    add(na_check)
    assert G.run_checks(tree) == 0


@NEEDS_GIT
def test_an_invalid_revision_is_a_tree_error(tmp_path, capsys):
    tree = G.Tree(git=(make_repo(tmp_path), "no-such-rev", "."))
    add(na_check)
    rc = G.run_checks(tree)
    out = capsys.readouterr().out
    assert rc == 2 and "invalid object name" in out
    assert "file absent" in out          # the check itself still reads N/A: the verdict is not the tree's fault


@NEEDS_GIT
def test_a_repository_path_that_does_not_exist_is_a_tree_error(tmp_path):
    tree = G.Tree(git=(str(tmp_path / "no_repo"), "HEAD", "."))
    add(na_check)
    assert G.run_checks(tree) == 2
    assert tree.errors and "cannot change to" in tree.errors[0]


@NEEDS_GIT
def test_tree_reads_are_decoded_as_utf8(tmp_path):
    tree = G.Tree(git=(make_repo(tmp_path, "neg.py", "X = \u221299 \u4e2d\u6587 caf\u00e9\n"), "HEAD", "."))
    assert "X = \u221299 \u4e2d\u6587 caf\u00e9" in (tree.read("neg.py") or "")
    assert tree.errors == []


def test_an_extraction_failure_is_an_error_not_a_pass(tmp_path, capsys):
    add(verdict_check(BROKEN))
    rc = G.run_checks(G.Tree(path=str(tmp_path)))
    out = capsys.readouterr().out
    assert rc == 1
    assert "[ERROR  ]" in out and "extraction failed" in out
    assert len(G.FAILED) == 1


def test_a_check_that_ran_the_real_code_keeps_its_verdict(tmp_path, capsys):
    add(verdict_check(GOOD))
    rc = G.run_checks(G.Tree(path=str(tmp_path)))
    out = capsys.readouterr().out
    assert rc == 0
    assert "[FIXED  ]" in out and G.FAILED == []


# The guard never falls back: verify() returns the fast-path value whatever the dtype is, so the check reads PRESENT.
ALWAYS_FAST = """
LIMIT = 4


class Backend:
    def verify(self, dtype):
        return LIMIT
"""


def test_a_present_guard_still_exits_1_on_a_readable_tree(tmp_path):
    add(verdict_check(ALWAYS_FAST))
    assert G.run_checks(G.Tree(path=str(tmp_path))) == 1


@NEEDS_GIT
def test_a_present_guard_outranks_an_unreadable_tree(tmp_path):
    tree = G.Tree(git=(str(tmp_path / "no_repo"), "HEAD", "."))
    add(verdict_check(ALWAYS_FAST))
    assert G.run_checks(tree) == 1
