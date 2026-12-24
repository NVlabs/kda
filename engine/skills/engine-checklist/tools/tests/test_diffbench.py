# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""diffbench.py cmp on fabricated run files: no engine needed, CPU only."""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
TOOL = os.path.join(TOOLS, "diffbench.py")

ROW = [[1, -0.1], [2, -2.0]]
OTHER_ROW = [[1, -0.2], [2, -1.5]]


def item(rows):
    return {"status": 200, "sec": 1.0, "in": 8, "out_ids": [7, 8, 9], "finish": {"type": "length"},
            "text": "abc", "in_top": [rows[0], rows[1], rows[2]], "out_top": [rows[0], rows[1], rows[2]]}


def ref_run():
    return {"_meta": {"groups": ["TF"], "bounds": [100]}, "health_TF": {"status": 200, "sec": 0.1},
            "TF.100": item([ROW, OTHER_ROW, ROW])}


def compare(tmp_path, ref, other, extra=()):
    a, b = tmp_path / "ref.json", tmp_path / "other.json"
    a.write_text(json.dumps(ref), encoding="utf-8")
    b.write_text(json.dumps(other), encoding="utf-8")
    return subprocess.run([sys.executable, TOOL, "cmp", str(a), str(b), *extra], capture_output=True,
                          text=True, encoding="utf-8", errors="replace")


def test_identical_runs_pass(tmp_path):
    r = ref_run()
    out = compare(tmp_path, r, json.loads(json.dumps(r)))
    assert out.returncode == 0, out.stdout + out.stderr
    assert "<<<" not in out.stdout


def test_compared_input_logprob_positions_are_printed(tmp_path):
    r = ref_run()
    out = compare(tmp_path, r, json.loads(json.dumps(r)))
    assert "inKL[3/3]" in out.stdout


def test_input_logprob_positions_missing_from_other_are_flagged(tmp_path):
    r, o = ref_run(), ref_run()
    o["TF.100"]["in_top"] = o["TF.100"]["in_top"][:2]
    out = compare(tmp_path, r, o)
    assert out.returncode == 1, out.stdout
    assert "in_top ref 3 rows / other 2" in out.stdout


def test_empty_input_logprob_row_is_flagged(tmp_path):
    r, o = ref_run(), ref_run()
    o["TF.100"]["in_top"][2] = []
    out = compare(tmp_path, r, o)
    assert out.returncode == 1, out.stdout
    assert "2 comparable" in out.stdout


def test_absent_input_logprob_payload_is_flagged(tmp_path):
    r, o = ref_run(), ref_run()
    del o["TF.100"]["in_top"]
    out = compare(tmp_path, r, o)
    assert out.returncode == 1, out.stdout
    assert "in_top ref 3 rows / other 0, none comparable" in out.stdout


def test_output_logprobs_on_one_side_only_are_flagged(tmp_path):
    r, o = ref_run(), ref_run()
    del o["TF.100"]["out_top"]
    out = compare(tmp_path, r, o)
    assert out.returncode == 1, out.stdout
    assert "out_top ref 3 rows / other 0" in out.stdout


def test_items_without_logprobs_on_either_side_still_pass(tmp_path):
    r, o = ref_run(), ref_run()
    for x in (r, o):
        del x["TF.100"]["in_top"]
        del x["TF.100"]["out_top"]
    out = compare(tmp_path, r, o)
    assert out.returncode == 0, out.stdout


def test_a_failing_other_status_is_not_double_flagged_for_payload(tmp_path):
    r, o = ref_run(), ref_run()
    o["TF.100"] = {"status": 500, "error": "boom"}
    out = compare(tmp_path, r, o)
    assert out.returncode == 1, out.stdout
    assert "status 200/500" in out.stdout
    assert "in_top" not in out.stdout


def test_unreadable_input_exits_2(tmp_path):
    r = ref_run()
    a = tmp_path / "ref.json"
    a.write_text(json.dumps(r), encoding="utf-8")
    missing = tmp_path / "nope.json"
    bad = tmp_path / "bad.json"
    bad.write_text("{not json at all", encoding="utf-8")
    for other in (missing, bad):
        out = subprocess.run([sys.executable, TOOL, "cmp", str(a), str(other)], capture_output=True,
                             text=True, encoding="utf-8", errors="replace")
        assert out.returncode == 2, out.stdout + out.stderr
        assert "unreadable other" in out.stdout
        assert "Traceback" not in out.stderr
