# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict cold-start client start-up sequence (measurement only).

Copies what a real client sends between "engine ready" and its first timed request, and nothing else. "Ready" = the
time the engine reported it can take requests (SGLang logs "The server is fired up and ready to roll!"). Run it right
after that moment: it waits until <t_up> + --wait-s (default 0: no wait), then sends one GET per path in --paths, in
order (default: SGLang's /health_generate then /get_server_info; replace them with what your real client sends). Start
the timed client right after it, with no warm-up and no entry probe. Whether the client flushes the cache before each
run is the client's own setting: copy the real client, and run each way once. Prints the wait, the time it finished
waiting, and each path's status and latency.

usage: cold_opening.py <t_up epoch seconds> [--url http://localhost:30000] [--wait-s 0]
                       [--paths /health_generate,/get_server_info]
example (a client that waits a few seconds after ready): cold_opening.py "$T_UP" --wait-s 5
"""
import argparse, time, urllib.request

ap = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0], usage=__doc__.split("usage:")[1].split("\n\n")[0].strip())
ap.add_argument("t_up", type=float, help="time the engine reported ready (epoch seconds)")
ap.add_argument("--url", default="http://localhost:30000")
ap.add_argument("--wait-s", type=float, default=0.0)
ap.add_argument("--paths", default="/health_generate,/get_server_info", help="comma-separated GET paths, in order")
a = ap.parse_args()
paths = ["/" + p.lstrip("/") for p in a.paths.split(",") if p.strip()]
w = max(0.0, a.wait_s - (time.time() - a.t_up))
time.sleep(w)
print(f"opening_wait {w:.1f} opening_t {time.time():.6f}", flush=True)
for path in paths:
    t0 = time.time()
    try:  # a health check may block until the first forward finishes, so allow it long
        code = urllib.request.urlopen(a.url.rstrip("/") + path, timeout=600).status
    except Exception as e:  # noqa: BLE001
        code = repr(e)[:120]
    print(f"{path.strip('/')} {code} {time.time() - t0:.3f}", flush=True)
