# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``python -m kda.judge``: run KDA's out-of-docker judge daemon."""

from .server import main

if __name__ == "__main__":
    raise SystemExit(main())
