# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""`make_case` / `verdict` on summaries alone (no torch): an unmeasured case must not read as a pass."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from precbench_metrics import Acc, make_case, verdict


def summary(n, rel_l2, off_nearest=0.0):
    return {"relL2": rel_l2, "max_rowrms": 0.0, "off_nearest": off_nearest, "gt1ulp": 0.0, "n": n}


def test_unrun_case_is_no_data_not_pass():
    assert verdict([make_case("gemv", "M=8", summary(0, 0.0), summary(0, 0.0))])["gemv"]["call"] == "NO DATA"


def test_fresh_accumulator_is_not_a_pass():
    empty = Acc("bf16").summary()
    assert empty["n"] == 0
    out = verdict([make_case("norm", "rows=1", empty, Acc("bf16").summary())])["norm"]
    assert out["call"] == "NO DATA"
    assert out["n"] == 0 and out["n_no_data"] == 1


def test_unrun_case_cannot_dilute_a_measured_family():
    cases = [
        make_case("gemv", "measured", summary(64, 1.03, 0.5), summary(64, 1.0, 0.5)),
        make_case("gemv", "unrun", summary(0, 0.0), summary(64, 1.0, 0.5)),
    ]
    out = verdict(cases)["gemv"]
    assert out["n"] == 1 and out["n_no_data"] == 1
    assert out["call"] == "FLAG"


def test_measured_family_still_passes():
    case = make_case("gemv", "M=8 N=8192", summary(4096, 0.02, 2e-4), summary(4096, 0.02, 2e-4))
    assert verdict([case])["gemv"]["call"] == "PASS"


def test_zero_norm_reference_does_not_hide_error():
    acc = Acc("bf16")
    acc.se, acc.sr, acc.n = 3.0, 0.0, 8
    assert acc.summary()["relL2"] == math.inf
