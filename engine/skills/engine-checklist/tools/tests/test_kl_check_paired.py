# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""`paired`'s concentration figure: a share cannot exceed 100 %, and it must survive a sign-balanced family."""

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parents[1]))

from kl_check import paired

A = [[0, -0.4], [1, -1.0], [2, -1.6], [3, -2.0], [4, -2.4], [5, -2.8], [6, -3.2], [7, -3.6]]
B = [[0, -0.9], [1, -1.1], [2, -1.5], [3, -2.1], [4, -2.3], [5, -2.9], [6, -3.0], [7, -3.8]]
C = [[0, -0.6], [1, -1.3], [2, -1.4], [3, -2.4], [4, -2.2], [5, -3.1], [6, -2.9], [7, -4.1]]


def _report(tmp_path, x_rows, y_rows, capsys):
    paths = []
    for name, rows in (("R", [A] * len(x_rows)), ("X", x_rows), ("Y", y_rows)):
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps({"s0": {"prefill": rows, "decode": []}}))
        paths.append(str(path))
    paired(SimpleNamespace(files=paths))
    out = capsys.readouterr().out
    return out, re.search(r"top10 share(?: of \|d\|)?=(\S+?)(?: |$)", out).group(1)


def test_share_of_a_concentrated_family_stays_under_100(tmp_path, capsys):
    # Ten positions move KL one way, two the other: the signed total is smaller than the top-10 magnitude,
    # so dividing the top-10 by the total reported 125 %.
    out, share = _report(tmp_path, [B] * 10 + [C] * 2, [C] * 10 + [B] * 2, capsys)
    assert share == "83%", out


def test_a_balanced_family_reports_its_concentration(tmp_path, capsys):
    # Equal and opposite deltas cancel to exactly zero: the old denominator printed "n/a" for the
    # sign-balanced-and-concentrated shape the header names as the trajectory-noise signature.
    out, share = _report(tmp_path, [B, C], [C, B], capsys)
    assert "sum(Y-X)=+0.000e+00" in out
    assert share == "100%", out
