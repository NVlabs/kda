# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""masktest_cls.py's paired standard error, run as a script on fabricated JSONL. No engine, no torch."""

import json
import os
import re
import statistics as st
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
TOOL = os.path.join(TOOLS, "masktest_cls.py")

PAIRED = re.compile(r"paired mean\|d\| (.+?)\s*: ([+-][\d.]+) \(std err ([^,]+), n (\d+)")


def rec(classes, deltas):
    """One forward: `classes[i]` is the node class, `deltas[i]` its mean |d logit| under perturbation."""
    return {"kind": "mixed", "R": 2, "cls": classes, "mean_p": [0.0] + deltas, "maxd_p": [0.0] + deltas,
            "am_p": [0] + [1] * len(deltas), "mean_c": [0.0] * (len(deltas) + 1),
            "maxd_c": [0.0] * (len(deltas) + 1), "am_c": [0] * (len(deltas) + 1),
            "rid": "r", "step": 1}


def run(tmp_path, records, name="recs.jsonl"):
    p = os.path.join(str(tmp_path), name)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return subprocess.run([sys.executable, TOOL, p], capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def paired_lines(out):
    return {m.group(1).strip(): (float(m.group(2)), m.group(3).strip(), int(m.group(4)))
            for m in PAIRED.finditer(out)}


def test_paired_std_err_is_the_sample_standard_error(tmp_path):
    ds = [0.9, 1.3]
    out = run(tmp_path, [rec([0, 1], [d]) for d in ds], "se2.jsonl").stdout
    got = paired_lines(out)["v - other request"][1]
    assert got == "%.5f" % (st.stdev(ds) / len(ds) ** 0.5)
    assert got != "%.5f" % (st.pstdev(ds) / len(ds) ** 0.5)      # the population form understates it by 29% at n 2


def test_paired_std_err_with_five_forwards(tmp_path):
    ds = [0.9, 1.3, 0.5, 1.1, 0.7]
    out = run(tmp_path, [rec([0, 1], [d]) for d in ds], "se5.jsonl").stdout
    got = paired_lines(out)["v - other request"][1]
    assert got == "%.5f" % (st.stdev(ds) / len(ds) ** 0.5)


def test_a_single_paired_forward_has_no_standard_error(tmp_path):
    out = run(tmp_path, [rec([0, 1], [0.9])], "one.jsonl").stdout
    mean, sem, n = paired_lines(out)["v - other request"]
    assert n == 1 and sem == "n/a" and mean == 0.9
    assert "std err 0.00000" not in out                           # one forward must not read as zero uncertainty


def test_all_three_paired_lines_use_the_sample_standard_error(tmp_path):
    recs = [rec([0, 1, 2, 3], [a, b, c]) for a, b, c in ((0.9, 0.4, 0.7), (1.3, 0.2, 1.1))]
    lines = paired_lines(run(tmp_path, recs, "three.jsonl").stdout)
    assert set(lines) == {"v - other request", "(v + ancestors) - other request", "other non-desc - other request"}
    expect = {"v - other request": [0.9, 1.3],
              "(v + ancestors) - other request": [st.mean([0.4, 0.9]), st.mean([0.2, 1.3])],
              "other non-desc - other request": [0.7, 1.1]}
    for name, ps in expect.items():
        assert lines[name][1] == "%.5f" % (st.stdev(ps) / len(ps) ** 0.5), name


def test_forwards_without_an_unperturbed_row_are_still_skipped(tmp_path):
    r = rec([0, 1], [0.9])
    r["R"] = 1
    out = run(tmp_path, [r], "single_row.jsonl").stdout
    assert "paired mean|d|" not in out
    assert "== all tests" in out                                  # the per-class report is unchanged


def test_the_class_report_and_exit_code_are_unchanged(tmp_path):
    decode = rec([0, 4], [2.5])
    decode["kind"], decode["R"] = "decode", 1
    r = run(tmp_path, [rec([0, 1, 4], [0.9, 2.5]), decode], "report.jsonl")
    assert "== all tests" in r.stdout and "descendant (must change)" in r.stdout
    assert "2 tests (decode 1, mixed 1), R 1..2" in r.stdout


def test_no_records_with_cls_still_exits_2(tmp_path):
    assert run(tmp_path, [{"kind": "mixed", "R": 2}], "nocls.jsonl").returncode == 2
