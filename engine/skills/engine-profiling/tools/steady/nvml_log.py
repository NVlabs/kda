#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-GPU power / energy / clock logger (NVML via ctypes, no pip deps). Measurement only.

  nvml_log.py <out.csv> [period_ms=50] [max_s=7200]

Every period: time.monotonic() (same clock as prof_req_rec's perf_counter = CLOCK_MONOTONIC), then for every GPU
the cumulative energy counter (mJ since driver load), average power (mW, NVML's own window), SM clock (MHz), clocks-event
(throttle) reason bits and temperature. J per interval = difference of the energy counter, so average power over any step logged by
the request / step recorder (prof_req_rec) can be read (counter update granularity permitting: the energy counter was seen to move only about every
100 ms, so per-step energy of 10-25 ms decode steps is interpolated; trust per-kind aggregates, not single steps).
Run it as a separate process for the whole launch (not under nsys). First lines are '#' comments: wall/monotonic anchor,
GPU index -> PCI bus id / UUID / power limit. Stops on SIGTERM / SIGINT / max_s.
"""
import ctypes, signal, sys, time

out = sys.argv[1]
period = float(sys.argv[2]) / 1000 if len(sys.argv) > 2 else 0.05
max_s = float(sys.argv[3]) if len(sys.argv) > 3 else 7200
nv = ctypes.CDLL("libnvidia-ml.so.1")
assert nv.nvmlInit_v2() == 0
n = ctypes.c_uint()
nv.nvmlDeviceGetCount_v2(ctypes.byref(n))
H = []
for i in range(n.value):
    h = ctypes.c_void_p()
    assert nv.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h)) == 0
    H.append(h)
stop = False


def _stop(*_):
    global stop
    stop = True


signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)
E, P, C, R, T = ctypes.c_ulonglong(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_ulonglong(), ctypes.c_uint()
f = open(out, "w", buffering=1)
f.write(f"# anchor wall {time.time():.6f} mono {time.monotonic():.6f}\n")
for i, h in enumerate(H):
    b = ctypes.create_string_buffer(96)
    bus = "?"
    class PCI(ctypes.Structure):
        _fields_ = [("busIdLegacy", ctypes.c_char * 16), ("domain", ctypes.c_uint), ("bus", ctypes.c_uint), ("device", ctypes.c_uint),
                    ("pciDeviceId", ctypes.c_uint), ("pciSubSystemId", ctypes.c_uint), ("busId", ctypes.c_char * 32)]
    p = PCI()
    if nv.nvmlDeviceGetPciInfo_v3(h, ctypes.byref(p)) == 0:
        bus = p.busId.decode()
    nv.nvmlDeviceGetUUID(h, b, 96)
    lim = ctypes.c_uint()
    nv.nvmlDeviceGetEnforcedPowerLimit(h, ctypes.byref(lim))
    f.write(f"# gpu {i} bus {bus} uuid {b.value.decode()} plimit_mW {lim.value}\n")
f.write("# cols: mono, then per gpu: E_mJ P_mW smMHz reasons tempC\n")
t_end = time.monotonic() + max_s
nxt = time.monotonic()
while not stop and time.monotonic() < t_end:
    row = [f"{time.monotonic():.4f}"]
    for h in H:
        e = nv.nvmlDeviceGetTotalEnergyConsumption(h, ctypes.byref(E))
        nv.nvmlDeviceGetPowerUsage(h, ctypes.byref(P))
        nv.nvmlDeviceGetClockInfo(h, 1, ctypes.byref(C))  # NVML_CLOCK_SM
        nv.nvmlDeviceGetCurrentClocksThrottleReasons(h, ctypes.byref(R))
        nv.nvmlDeviceGetTemperature(h, 0, ctypes.byref(T))
        row += [str(E.value if e == 0 else -1), str(P.value), str(C.value), str(R.value), str(T.value)]
    f.write(",".join(row) + "\n")
    nxt += period
    d = nxt - time.monotonic()
    if d > 0:
        time.sleep(d)
    else:
        nxt = time.monotonic()
f.write(f"# end wall {time.time():.6f} mono {time.monotonic():.6f}\n")
f.close()
