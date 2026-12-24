# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""jit_validate.py must audit every rank log of a TP run, not just the one it happens to open first.

A TP run writes one `srv_*.log` per rank, and the validator read only `sl[0]` of an unordered glob, so a crash in
another rank's log read as "0 Traceback" while a run whose ready line came from a later log read as "never logged
ready". Both directions are pinned here, with the crashing log placed first and last so no verdict depends on
directory order.
"""
import gzip
import io
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(os.path.dirname(HERE), "jit_validate.py")
READY = "The server is fired up and ready to roll!"
MODS = ["triton.runtime.jit", "triton.compiler.compiler", "torch.cuda.graphs", "torch"]
LABEL = "L"
SEG = "p1"
PIDS = list(range(1000, 1008))


def build_run(root, logs):
    """Write a run directory that passes every check; `logs` maps a file name to str or bytes (".gz" names are gzipped)."""
    out = os.path.join(str(root), "run")
    os.makedirs(os.path.join(out, "probe"))
    res = os.path.join(str(root), "res")
    os.makedirs(res)
    w = lambda name, text: io.open(os.path.join(out, name), "w", encoding="utf-8", newline="\n").write(text)
    w("summary.json", json.dumps({"windows": [[f"{SEG}_w0", 132.0, 139.0]]}))
    w("phases.txt", f"boot 100.0\nup 130.0\nclient_start {SEG} 131.0\nclient_end {SEG} 140.0\n"
                    f"start {SEG}_w0 132.0\nend {SEG}_w0 139.0\n")
    w("summary.md", "py patch errors: 0\n")
    w("events_after_up.tsv", "name\tcount\n")
    w("analyze.log", "ok 42 events\n")
    w("kl.log", "kl_md5 abc123\n")
    io.open(os.path.join(res, f"{LABEL}_{SEG}.json"), "w", encoding="utf-8").write(
        json.dumps({"records": [{"n_out": 7}, {"n_out": 3}]}))
    for pid in PIDS:
        with io.open(os.path.join(out, "probe", f"cupti.{pid}.log"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\t".join(["140000000000", "a", "b", "CTX", "d", "e", "f"]) + "\n")
            f.write("\t".join(["150000000000", "a", "b", "kernel", "d", "e", "f"]) + "\n")
        with io.open(os.path.join(out, "probe", f"py.{pid}.log"), "w", encoding="utf-8", newline="\n") as f:
            for m in MODS:
                f.write(json.dumps({"patched": True, "mod": m}) + "\n")
    for name, text in logs.items():
        p = os.path.join(out, name)
        binary = isinstance(text, bytes)
        if name.endswith(".gz"):
            with gzip.open(p, "wb") as f:
                f.write(text if binary else text.encode("utf-8"))
        elif binary:
            open(p, "wb").write(text)
        else:
            io.open(p, "w", encoding="utf-8", newline="").write(text)
    return out, res


def validate(out, res, *extra):
    r = subprocess.run([sys.executable, TOOL, "--out", out, "--label", LABEL, "--results", res,
                        "--tp", str(len(PIDS))] + list(extra), capture_output=True, text=True)
    assert r.returncode in (0, 1), f"validator crashed (rc {r.returncode}):\n{r.stdout}\n{r.stderr}"
    vp = os.path.join(out, "validate.json")
    assert os.path.exists(vp), f"no validate.json written (rc {r.returncode}): {r.stderr.strip()[-300:]}"
    report = json.load(io.open(vp, encoding="utf-8"))
    return r.returncode, report["valid"], {c["check"]: c for c in report["checks"]}


def test_a_two_rank_run_without_a_crash_is_valid(tmp_path):
    out, res = build_run(tmp_path, {"srv_a.log": READY + "\n", "srv_b.log": "scheduler up\n"})
    rc, valid, checks = validate(out, res)
    assert (rc, valid) == (0, True)
    assert checks["0 Traceback"]["ok"] and checks["ready line"]["ok"]


@pytest.mark.parametrize("crash", ["srv_a.log", "srv_b.log"])
def test_a_traceback_in_any_rank_log_invalidates_the_run(tmp_path, crash):
    other = "srv_b.log" if crash == "srv_a.log" else "srv_a.log"
    out, res = build_run(tmp_path, {crash: READY + "\nTraceback (most recent call last):\n",
                                    other: "scheduler up\n"})
    rc, valid, checks = validate(out, res)
    assert rc == 1 and not valid
    assert not checks["0 Traceback"]["ok"]


def test_a_traceback_in_a_gzipped_rank_log_invalidates_the_run(tmp_path):
    out, res = build_run(tmp_path, {"srv_a.log": READY + "\n",
                                    "srv_z.log.gz": "scheduler up\nTraceback (most recent call last):\n"})
    rc, valid, checks = validate(out, res)
    assert rc == 1 and not valid
    assert not checks["0 Traceback"]["ok"]


def test_the_ready_line_may_come_from_any_rank_log(tmp_path):
    out, res = build_run(tmp_path, {"srv_a.log": "booting\n", "srv_b.log": READY + "\n"})
    rc, valid, checks = validate(out, res)
    assert (rc, valid) == (0, True), f"only a later rank logged ready, so the run is healthy: {checks['ready line']}"


def test_no_rank_log_reporting_ready_is_invalid(tmp_path):
    out, res = build_run(tmp_path, {"srv_a.log": "booting\n", "srv_b.log": "scheduler up\n"})
    rc, valid, checks = validate(out, res)
    assert rc == 1 and not valid
    assert not checks["ready line"]["ok"]


def test_a_run_without_engine_log_fails_instead_of_reading_clean(tmp_path):
    out, res = build_run(tmp_path, {"srv_a.log": READY + "\n"})
    os.remove(os.path.join(out, "srv_a.log"))
    rc, valid, checks = validate(out, res)
    assert rc == 1 and not valid
    assert not checks["engine log"]["ok"]


def test_the_report_names_the_logs_that_were_audited(tmp_path):
    out, res = build_run(tmp_path, {"srv_a.log": READY + "\n", "srv_b.log": "scheduler up\n",
                                   "srv_c.log.gz": "scheduler up\n"})
    rc, valid, checks = validate(out, res)
    assert (rc, valid) == (0, True)
    detail = checks["engine log"]["detail"]
    for name in ("srv_a.log", "srv_b.log", "srv_c.log.gz"):
        assert name in detail, f"{name} is not in the audited list: {detail}"


def test_engine_log_narrows_the_group_to_that_one_file_on_purpose(tmp_path):
    out, res = build_run(tmp_path, {"srv_a.log": READY + "\n", "srv_b.log": "Traceback (most recent call last):\n"})
    rc, valid, _ = validate(out, res, "--engine-log", os.path.join(out, "srv_a.log"))
    assert rc == 0 and valid, "--engine-log is an explicit single-file override"


def test_a_non_ascii_byte_before_the_marker_does_not_hide_it(tmp_path):
    """Read with the machine codec on a GBK box, the lead byte before "Traceback" swallows its T."""
    crash = b"warn caf" + bytes([0xE9]) + b"Traceback (most recent call last):" + bytes([10])
    out, res = build_run(tmp_path, {"srv_a.log": crash, "srv_b.log": READY + "\n"})
    rc, valid, checks = validate(out, res)
    assert rc == 1 and not valid, f"the crash is in the log text: {checks['0 Traceback']}"
    assert not checks["0 Traceback"]["ok"]


def test_an_unreadable_engine_log_is_reported_not_skipped(tmp_path):
    out, res = build_run(tmp_path, {"srv_a.log": READY + "\n"})
    rc, valid, checks = validate(out, res, "--engine-log", os.path.join(out, "srv_gone.log"))
    assert rc == 1 and not valid, "an engine log that cannot be opened must fail the check, not die"
    assert not checks["engine log"]["ok"]
