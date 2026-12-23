#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# lock.sh base|boost <program> [args...]: run a program at an SM clock held by Nsight Compute.
# ncu profiles the program's first kernel in one pass (--metrics gpc__cycles_elapsed.max), which makes it hold the
# clock for the rest of that process (tested with ncu 2026.3.1). Check ncu prints "- 1 pass": a multi-pass profile
# (the default sections) holds nothing, silently. While the program lives, every process on the GPU runs at that clock.
# Under the lock every later launch carries tens of microseconds of host-side cost: time graph replays queued behind
# a long blocker kernel, or count cycles inside the kernel. Check the clock the kernel saw during the timed load
# (clock64 over %globaltimer): under the power cap a boost lock does not hold.
set -euo pipefail
mode=${1:?usage: lock.sh base|boost program [args...]}
shift
exec ncu --clock-control "$mode" --cache-control none --launch-count 1 --metrics gpc__cycles_elapsed.max "$@"
