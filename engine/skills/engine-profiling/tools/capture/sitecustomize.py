# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Arms kcap in every Python process that has this directory on PYTHONPATH and KCAP_SPEC, KCAP_DIR set.

A sitecustomize found further down sys.path (some images ship one) still runs, after kcap is armed.
"""

import importlib.machinery
import importlib.util
import os
import sys

if os.environ.get("KCAP_SPEC") and os.environ.get("KCAP_DIR"):
    try:
        import kcap

        kcap.install()
    except Exception as e:  # never break the engine's start
        sys.stderr.write(f"kcap: not armed ({type(e).__name__}: {e})\n")

_here = os.path.dirname(os.path.abspath(__file__))
_rest = [p for p in sys.path if os.path.abspath(p or ".") != _here]
_next = importlib.machinery.PathFinder.find_spec("sitecustomize", _rest)
if _next is not None and _next.origin and os.path.dirname(os.path.abspath(_next.origin)) != _here:
    _mod = importlib.util.module_from_spec(_next)
    _next.loader.exec_module(_mod)
