# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys

from .mounts import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
