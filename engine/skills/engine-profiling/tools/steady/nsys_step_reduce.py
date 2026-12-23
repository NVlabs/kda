#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""nsys step reducer: one captured window of a multi-GPU engine (nsys sqlite, all TP ranks in one report) + optional
request / step recorder (prof_req_rec) + optional NVML log (nvml_log.py) -> compact per-step tables.

  nsys_step_reduce.py --sqlite run.sqlite --out tables/ [--rec-dir rec/] [--nvml-csv pwr.csv] [--rep-json client.json]
                      [--ref-wall SECONDS] [--subs T,Dm,Dk] [--sample-steps 16]

Needs the step NVTX ranges of prof_step_nvtx.py (S|... on each rank's scheduler thread, H|..., sub-range tags).
  --rec-dir   prof_req_rec output (sched_*.jsonl gives the step id; without it, rank-0 steps are numbered 0..n-1)
  --nvml-csv  nvml_log.py output (CLOCK_MONOTONIC rows; per-step energy / power / clock)
  --rep-json  client output with records [{rid, t_send (CLOCK_MONOTONIC s), e2e, ...}] (top level "records" or
              "reps": [{"records": [...]}], one entry per benchmark run): bounds of the measured window (column in_rep = inside
              it) and the per-request table
  --ref-wall  wall seconds of the same workload run uncaptured in the same engine launch (profiler overhead check)
Writes to --out:
  steps.csv.gz        one row per scheduler step `it`, per-rank GPU columns, accept counts, NVML energy
  step_rank.csv.gz    long form: one row per (step, rank)
  kernels_full.*      every GPU activity (kernel / memcpy / memset) of every rank: parquet if pyarrow imports, else npz
  kernels_sample.csv.gz  same columns, all ranks, <= N evenly spaced steps of each kind
  kernel_names.csv    name id -> short name, demangled name (first 400 chars)
  kern_sum.csv        kind x kernel: instances, steps, total / exclusive ns, share of the kind's GPU busy time, rank min/max
  kern_sum_sub.csv    kind x sub range x kernel
  comm.csv.gz         collectives: one row per (step, call index), per-rank start / duration, skews
  host_gaps.csv.gz    per (step, rank): CPU span of run_batch, CPU gap before it and what the loop did there (H| ranges, osrt)
  pwr_steps.csv.gz    per (step, GPU): NVML energy / power / SM clock / throttle bits over the step's GPU span
  pwr_window.csv.gz   NVML rows inside the window, with nsys-clock column
  req.csv / req_steps.csv.gz   per request (client + recorder timestamps) / per (step, request) new tokens
  window.json         clock offset, wall share per kind, GPU idle share, power per kind, profiler overhead
Times: `*_ns` = nsys session clock (ns, as in the sqlite); `*_mono` = CLOCK_MONOTONIC seconds (recorder / NVML / client).
Exclusive time: `excl_ns` = whoever started first owns the overlap; `excl_main_ns` = main stream (most kernels in
steps) first, other streams only get time the main stream is idle. Both are accounting, not critical path: a side
kernel running under a big GEMM gets 0 in one and its full length in the other.
"""
import collections, glob, gzip, json, os, re, sqlite3, time

import numpy as np

COMM = re.compile(r"nccl|all_?reduce|allgather|all_gather|reduce_?scatter|barrier|cross_device|one_shot|two_shot|oneshot|twoshot|"
                  r"sp_push|a2a|all_?to_?all|dispatch|combine|lamport|custom_ar|multimem|symm|_ar_|push_", re.I)
SUBS = ["-", "S", "T", "Dm", "Dk"]  # "-" = not launched inside a step (other thread / between steps); set by --subs
KINDS = ["prefill", "mixed", "extend", "decode", "other"]
HTYPES = ["recv", "in", "ing", "next", "res"]
T0 = time.time()


def log(*a):
    print(f"[reduce {time.time() - T0:7.1f}s]", *a, flush=True)


def cols(con, t):
    try:
        return [r[1] for r in con.execute(f"pragma table_info({t})")]
    except sqlite3.Error:
        return []


def fetch(con, table, exprs, chunk=4_000_000):
    """int64 column arrays of `select exprs from table` (NULL -> -1)."""
    cur = con.execute("select " + ", ".join(f"coalesce({e}, -1)" for e in exprs) + f" from {table}")
    ncol = len(exprs)
    parts = []
    while True:
        rows = cur.fetchmany(chunk)
        if not rows:
            break
        parts.append(np.array(rows, dtype=np.int64).reshape(-1, ncol))
    a = np.concatenate(parts) if parts else np.zeros((0, ncol), np.int64)
    return [a[:, i].copy() for i in range(ncol)]


def parse_label(t):
    f = t.split("|")
    d = {"mode": f[1] if len(f) > 1 else "?"}
    for x in f[2:]:
        if "=" in x:
            k, v = x.split("=", 1)
            d[k] = v
    def iv(k, dflt):
        v = d.get(k, dflt)
        try:
            return int(v)
        except (TypeError, ValueError):
            return dflt
    out = {"mode": d["mode"], "bs": iv("bs", -1), "tok": iv("tok", -1), "it": iv("it", -1), "m": iv("m", -1), "R": iv("R", 0),
           "key": "|".join(x for x in f[1:] if not (x.startswith("it=") or x.startswith("m=")))}
    for k in ("P", "E"):
        n, tk = (d.get(k, "0:0").split(":") + ["0"])[:2]
        out["n" + k], out["t" + k] = int(n), int(tk)
    md = out["mode"]
    if md == "decode":
        kind = "decode"
    elif md == "mixed":
        kind = "mixed"
    elif md == "extend":
        kind = "prefill" if out["nP"] > 0 else "extend"
    else:
        kind = "other"
    pe = ("P" if out["nP"] else "") + ("E" if out["nE"] else "")
    out["kind"] = kind
    out["kind2"] = md if md in ("decode",) or md not in ("extend", "mixed") else f"{md}_{pe or '0'}"
    return out


def union_segments(s, e):
    """merged union of intervals (any order) -> (us, ue, cum) with cum[i] = total length of segments before i."""
    if len(s) == 0:
        z = np.zeros(0, np.int64)
        return z, z, z
    o = np.argsort(s, kind="stable")
    s, e = s[o], e[o]
    cm = np.maximum.accumulate(e)
    prev = np.concatenate([[np.iinfo(np.int64).min], cm[:-1]])
    new = s > prev
    idx = np.flatnonzero(new)
    us = s[idx]
    ue = np.maximum.reduceat(e, idx)
    ue = np.maximum.accumulate(ue)
    ue = np.minimum(ue, np.concatenate([us[1:], [np.iinfo(np.int64).max]]))  # guard (segments are disjoint by construction)
    cum = np.concatenate([[0], np.cumsum(ue - us)[:-1]])
    return us, ue, cum


def busy_upto(us, ue, cum, t):
    t = np.asarray(t, np.int64)
    if len(us) == 0:
        return np.zeros_like(t)
    i = np.searchsorted(us, t, side="right") - 1
    ii = np.clip(i, 0, None)
    v = cum[ii] + np.clip(t - us[ii], 0, ue[ii] - us[ii])
    return np.where(i < 0, 0, v)


def excl_time(s, e):
    """per activity: part of [s, e) not covered by any earlier-started activity (same device). Sum = union busy."""
    n = len(s)
    if n == 0:
        return np.zeros(0, np.int64)
    o = np.lexsort((e, s))
    ss, ee = s[o], e[o]
    cm = np.maximum.accumulate(ee)
    prev = np.concatenate([[np.iinfo(np.int64).min], cm[:-1]])
    x = np.clip(ee - np.maximum(ss, prev), 0, None)
    out = np.empty(n, np.int64)
    out[o] = x
    return out


class CsvW:
    def __init__(self, path, header):
        self.f = gzip.open(path, "wt", compresslevel=6) if path.endswith(".gz") else open(path, "w")
        self.f.write(",".join(header) + "\n")

    def rows(self, cols_):
        n = len(cols_[0]) if cols_ else 0
        cs = [c.tolist() if isinstance(c, np.ndarray) else c for c in cols_]
        B = 200000
        for a in range(0, n, B):
            self.f.write("".join(",".join(_fmt(v) for v in r) + "\n" for r in zip(*(c[a:a + B] for c in cs))))

    def close(self):
        self.f.close()


def _fmt(v):
    if isinstance(v, float):
        return "" if v != v else (f"{v:.6g}" if abs(v) < 1e5 else f"{v:.3f}")
    if v is None:
        return ""
    return str(v)


def write_csv(path, header, cols_):
    w = CsvW(path, header)
    w.rows(cols_)
    w.close()


def main():
    import argparse
    global SUBS
    ap = argparse.ArgumentParser()
    ap.add_argument("--sqlite", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rec-dir", default="")
    ap.add_argument("--nvml-csv", default="")
    ap.add_argument("--rep-json", default="")
    ap.add_argument("--ref-wall", type=float, default=0.0)
    ap.add_argument("--subs", default="T,Dm,Dk")
    ap.add_argument("--sample-steps", type=int, default=16)
    args = ap.parse_args()
    SUBS = ["-", "S"] + [x for x in args.subs.split(",") if x]
    nsamp = args.sample_steps
    db = os.path.abspath(args.sqlite)
    run = os.path.basename(db).rsplit(".", 1)[0]
    tdir = args.out
    os.makedirs(tdir, exist_ok=True)
    rec_dir = args.rec_dir
    meta = {}
    rep_lo = rep_hi = None  # the measured window (client clock = CLOCK_MONOTONIC): first send .. last done
    rep_recs = []
    if args.rep_json and os.path.exists(args.rep_json):
        J = json.load(open(args.rep_json))
        rep_recs = list(J.get("records", [])) + [x for rep in J.get("reps", []) for x in rep.get("records", [])]
        ts = [(x["t_send"], x["t_send"] + x["e2e"]) for x in rep_recs if x.get("t_send") is not None and x.get("e2e") is not None]
        if ts:
            rep_lo, rep_hi = min(a for a, b in ts), max(b for a, b in ts)
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    tabs = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
    log(db, "tables:", len(tabs))
    S = dict(con.execute("select id, value from StringIds"))
    # ------------------------------------------------------------------ NVTX
    nc = cols(con, "NVTX_EVENTS")
    tsel = "text, textId" if "textId" in nc else "text, NULL"
    Sr = collections.defaultdict(list); Sub = collections.defaultdict(list); Hr = collections.defaultdict(list)
    for s, e, t, tid_, gt in con.execute(f"select start, end, {tsel}, globalTid from NVTX_EVENTS where eventType in (59, 60) and end is not null"):
        if t is None and tid_ is not None:
            t = S.get(tid_)
        if not t:
            continue
        if t.startswith("S|"):
            Sr[gt].append((s, e, t))
        elif t in SUBS[2:]:
            Sub[gt].append((s, e, SUBS.index(t)))
        elif t.startswith("H|"):
            h = t[2:]
            if h in HTYPES:
                Hr[gt].append((s, e, HTYPES.index(h)))
    for d in (Sr, Sub, Hr):
        for k in d:
            d[k].sort()
    log("NVTX: step threads", len(Sr), "steps", {k: len(v) for k, v in Sr.items()})
    # ------------------------------------------------------------------ kernels / memcpy / memset
    kc = cols(con, "CUPTI_ACTIVITY_KIND_KERNEL")
    gp = "globalPid" if "globalPid" in kc else "globalTid"
    has_dm = "demangledName" in kc
    gn = "graphNodeId" if "graphNodeId" in kc else "NULL"
    K = fetch(con, "CUPTI_ACTIVITY_KIND_KERNEL", ["start", "end", "deviceId", "streamId", "correlationId", gp, "shortName",
              "demangledName" if has_dm else "shortName", "gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ", gn])
    ks, ke, kd, kstm, kcor, kg, kname, kdem, gx, gy, gz, bx, by, bz, gnode = K
    ktype = np.zeros(len(ks), np.int8)  # 0 kernel, 1 memcpy, 2 memset
    extra = []
    for tab, code in (("CUPTI_ACTIVITY_KIND_MEMCPY", 1), ("CUPTI_ACTIVITY_KIND_MEMSET", 2)):
        c = cols(con, tab)
        if not c:
            continue
        g2 = "globalPid" if "globalPid" in c else "globalTid"
        kindc = "copyKind" if (code == 1 and "copyKind" in c) else "NULL"
        A = fetch(con, tab, ["start", "end", "deviceId", "streamId", "correlationId", g2, kindc, "bytes" if "bytes" in c else "NULL"])
        extra.append((code, A))
    for code, A in extra:
        s_, e_, d_, st_, co_, g_, ck, by_ = A
        n = len(s_)
        ks = np.concatenate([ks, s_]); ke = np.concatenate([ke, e_]); kd = np.concatenate([kd, d_]); kstm = np.concatenate([kstm, st_])
        kcor = np.concatenate([kcor, co_]); kg = np.concatenate([kg, g_])
        # name ids for copies / sets: CUPTI copyKind 0..9 -> -10..-19, 10 (PtoP, e.g. SP all-gather pulls from a peer GPU)
        # -> -21, anything else -> -10 (unknown); memset -> -20. Do not clip 10 into 9 (that labels P2P as HtoH).
        ck = np.where((ck >= 0) & (ck <= 10), ck, 0)
        cid = np.where(ck == 10, -21, -10 - ck) if code == 1 else np.full(n, -20, np.int64)
        kname = np.concatenate([kname, cid.astype(np.int64)])
        kdem = np.concatenate([kdem, by_])  # bytes for copies / sets
        z = np.zeros(n, np.int64)
        gx = np.concatenate([gx, z]); gy = np.concatenate([gy, z]); gz = np.concatenate([gz, z])
        bx = np.concatenate([bx, z]); by = np.concatenate([by, z]); bz = np.concatenate([bz, z]); gnode = np.concatenate([gnode, z - 1])
        ktype = np.concatenate([ktype, np.full(n, code, np.int8)])
    kpid = (kg >> 24) & 0xFFFFFF
    NA = len(ks)
    log("activities", NA, "kernels", int((ktype == 0).sum()))
    # pid -> device (rank)
    pk_, pc_ = np.unique((kpid[ktype == 0] << 16) | (kd[ktype == 0] & 0xFFFF), return_counts=True)
    pid_dev = {}
    for q in np.argsort(-pc_, kind="stable").tolist():
        pid_dev.setdefault(int(pk_[q] >> 16), int(pk_[q] & 0xFFFF))
    # ------------------------------------------------------------------ steps per rank (scheduler thread)
    tid_rank = {}
    for gt, rs in Sr.items():
        p = (gt >> 24) & 0xFFFFFF
        r = pid_dev.get(p, -1)
        tid_rank[gt] = r
    sinst = {"tid": [], "rank": [], "s0": [], "s1": [], "it": [], "m": [], "lab": []}
    tid_off = {}
    for gt in sorted(Sr, key=lambda g: tid_rank[g]):
        tid_off[gt] = len(sinst["tid"])
        for s, e, t in Sr[gt]:
            L = parse_label(t)
            sinst["tid"].append(gt); sinst["rank"].append(tid_rank[gt]); sinst["s0"].append(s); sinst["s1"].append(e)
            sinst["it"].append(L["it"]); sinst["m"].append(L["m"]); sinst["lab"].append(L)
    NS = len(sinst["tid"])
    s_rank = np.array(sinst["rank"], np.int64); s_s0 = np.array(sinst["s0"], np.int64); s_s1 = np.array(sinst["s1"], np.int64)
    s_it = np.array(sinst["it"], np.int64); s_m = np.array(sinst["m"], np.int64)
    ranks = sorted(set(s_rank.tolist()) - {-1})
    log("step instances", NS, "ranks", ranks)
    # Step id. The NVTX `it` is read before run_batch: extend / mixed batches still have forward_iter None there and decode
    # batches carry an older value, so it is NOT the step id. The id is the recorder's s_run `it` (rank 0, read after run_batch):
    # rank-0 steps are matched to s_run by time (s_run t0 - m = 20-50 us); every other rank's step sequence is aligned to rank 0's
    # by the label (mode / bs / tok / P / E / R), offset searched in +-6 steps.
    runs = []
    for f in sorted(glob.glob(os.path.join(rec_dir, "sched_*.jsonl"))) if rec_dir else []:
        with open(f) as fh:
            for ln in fh:
                if '"s_run"' in ln:
                    x = json.loads(ln)
                    runs.append((x[0], x[4]))
    runs.sort()
    rt = np.array([r[0] for r in runs], np.float64); rit = np.array([r[1] if r[1] is not None else -1 for r in runs], np.int64)
    seq = {}
    for r in ranks:
        idx = np.flatnonzero(s_rank == r)
        seq[r] = idx[np.argsort(s_s0[idx], kind="stable")]
    new_it = np.full(NS, -1, np.int64)
    align = {}
    if ranks and not len(rt):  # no recorder: rank-0 steps in time order are the ids
        i0 = seq[ranks[0]]
        new_it[i0] = np.arange(len(i0))
        align[ranks[0]] = {"rec_matched": None, "ids": "rank-0 order (no recorder)"}
        k0 = [sinst["lab"][q]["key"] for q in i0]
        for r in ranks[1:]:
            ir = seq[r]; kr = [sinst["lab"][q]["key"] for q in ir]
            best, bm = 0, -1
            for o in range(-6, 7):
                m_ = sum(1 for k in range(len(ir)) if 0 <= k + o < len(i0) and kr[k] == k0[k + o])
                if m_ > bm:
                    best, bm = o, m_
            n_ov = sum(1 for k in range(len(ir)) if 0 <= k + best < len(i0))
            for k in range(len(ir)):
                if 0 <= k + best < len(i0):
                    new_it[ir[k]] = new_it[i0[k + best]]
            align[r] = {"offset": best, "label_match": round(bm / max(1, n_ov), 4)}
    if ranks and len(rt):
        r0_ = ranks[0]; i0 = seq[r0_]
        mm = s_m[i0] / 1e9
        j = np.searchsorted(rt, mm - 1e-4); jc = np.clip(j, 0, len(rt) - 1)
        okm = (j < len(rt)) & (s_m[i0] > 0) & (np.abs(rt[jc] - mm) < 0.005)
        new_it[i0[okm]] = rit[jc[okm]]
        align[r0_] = {"rec_matched": round(float(okm.mean()), 4) if len(okm) else None, "dt_us_p50": round(float(np.median(rt[jc[okm]] - mm[okm]) * 1e6), 1) if okm.any() else None}
        k0 = [sinst["lab"][q]["key"] for q in i0]
        for r in ranks[1:]:
            ir = seq[r]; kr = [sinst["lab"][q]["key"] for q in ir]
            best, bm = 0, -1
            for o in range(-6, 7):
                m_ = sum(1 for k in range(len(ir)) if 0 <= k + o < len(i0) and kr[k] == k0[k + o])
                if m_ > bm:
                    best, bm = o, m_
            n_ov = sum(1 for k in range(len(ir)) if 0 <= k + best < len(i0))
            for k in range(len(ir)):
                if 0 <= k + best < len(i0):
                    new_it[ir[k]] = new_it[i0[k + best]]
            align[r] = {"offset": best, "label_match": round(bm / max(1, n_ov), 4)}
    s_it = new_it
    for q in range(NS):
        sinst["it"][q] = int(new_it[q]); sinst["lab"][q]["it"] = int(new_it[q])
    log("step ids", align)
    # clock: mono_ns = nsys_ns + off
    ok = s_m > 0
    res = s_m[ok] - s_s0[ok]
    off = int(np.median(res)) if ok.any() else None
    clk = {"off_ns": off, "n": int(ok.sum())}
    if ok.any():
        q = np.percentile(res - off, [1, 50, 99])
        clk.update({"res_p1_us": float(q[0] / 1e3), "res_p99_us": float(q[2] / 1e3)})
    log("clock", clk)

    def mono(ns):
        return (np.asarray(ns, np.float64) + off) / 1e9 if off is not None else np.full(np.shape(ns), np.nan)

    if rep_lo is not None and off is not None:
        s_inrep = ((s_s0 + off) / 1e9 >= rep_lo - 0.002) & ((s_s0 + off) / 1e9 <= rep_hi + 0.002)
    else:
        s_inrep = np.ones(NS, bool)
    # ------------------------------------------------------------------ runtime calls -> step instance, sub
    rc = cols(con, "CUPTI_ACTIVITY_KIND_RUNTIME")
    rn = "nameId" if "nameId" in rc else "NULL"
    Rt = fetch(con, "CUPTI_ACTIVITY_KIND_RUNTIME", ["start", "end", "correlationId", "globalTid", rn])
    r_s, r_e, r_cor, r_tid, r_nm = Rt
    r_si = np.full(len(r_s), -1, np.int64); r_sub = np.zeros(len(r_s), np.int64)
    for gt in Sr:
        sel = np.flatnonzero(r_tid == gt)
        if not len(sel):
            continue
        a = Sr[gt]; st0 = np.array([x[0] for x in a]); st1 = np.array([x[1] for x in a])
        t = r_s[sel]
        i = np.searchsorted(st0, t, side="right") - 1
        good = (i >= 0) & (t <= st1[np.clip(i, 0, None)])
        r_si[sel[good]] = tid_off[gt] + i[good]
        sb = Sub.get(gt, [])
        if sb:
            b0 = np.array([x[0] for x in sb]); b1 = np.array([x[1] for x in sb]); bt = np.array([x[2] for x in sb])
            j = np.searchsorted(b0, t, side="right") - 1
            sub = np.full(len(t), 1, np.int64)  # "S"
            for jj in (j - 1, j):  # inner (later-started) range wins
                jc = np.clip(jj, 0, None)
                hit = (jj >= 0) & (t <= b1[jc]) & (t >= b0[jc])
                sub = np.where(hit, bt[jc], sub)
            r_sub[sel] = np.where(good, sub, 0)
        else:
            r_sub[sel[good]] = 1
    log("runtime calls", len(r_s), "in steps", int((r_si >= 0).sum()))
    # join activities to runtime (pid, correlationId)
    rkey = (((r_tid >> 24) & 0xFFFFFF) << 32) | (r_cor & 0xFFFFFFFF)
    o = np.argsort(rkey, kind="stable"); rkey_s = rkey[o]
    akey = (kpid << 32) | (kcor & 0xFFFFFFFF)
    j = np.searchsorted(rkey_s, akey)
    jc = np.clip(j, 0, len(rkey_s) - 1)
    hit = (j < len(rkey_s)) & (rkey_s[jc] == akey) if len(rkey_s) else np.zeros(NA, bool)
    a_si = np.where(hit, r_si[o][jc], -1) if len(rkey_s) else np.full(NA, -1, np.int64)
    a_sub = np.where(hit, r_sub[o][jc], 0) if len(rkey_s) else np.zeros(NA, np.int64)
    a_sub = np.where(a_si >= 0, a_sub, 0)
    a_rank = kd.copy()
    log("activities in steps", int((a_si >= 0).sum()), "of", NA)
    # ------------------------------------------------------------------ per device: union busy, exclusive time
    a_excl = np.zeros(NA, np.int64)
    a_exm = np.zeros(NA, np.int64)  # main-stream priority, see the module docstring
    main_stream = {}
    U = {}
    for r in sorted(set(a_rank.tolist())):
        sel = np.flatnonzero(a_rank == r)
        a_excl[sel] = excl_time(ks[sel], ke[sel])
        U[r] = union_segments(ks[sel], ke[sel])
        kk = sel[ktype[sel] == 0]
        kin = kk[a_si[kk] >= 0] if (a_si[kk] >= 0).any() else kk
        if not len(kin):
            continue
        vals, cnts = np.unique(kstm[kin], return_counts=True)
        ms = int(vals[np.argmax(cnts)]); main_stream[r] = ms
        mm = sel[kstm[sel] == ms]; oo = sel[kstm[sel] != ms]
        a_exm[mm] = excl_time(ks[mm], ke[mm])
        if len(oo):
            o2 = np.lexsort((ke[oo], ks[oo])); ss, ee = ks[oo][o2], ke[oo][o2]
            cm = np.maximum.accumulate(ee)
            prev = np.concatenate([[np.iinfo(np.int64).min], cm[:-1]])
            a0 = np.minimum(np.maximum(ss, prev), ee)
            Um = union_segments(ks[mm], ke[mm])
            cov = busy_upto(*Um, ee) - busy_upto(*Um, a0)
            x = np.clip((ee - a0) - cov, 0, None)
            tmp = np.empty(len(oo), np.int64); tmp[o2] = x
            a_exm[oo] = tmp
    log("main streams", main_stream)
    # per step instance: GPU span
    g0 = np.full(NS, np.iinfo(np.int64).max, np.int64); g1 = np.full(NS, np.iinfo(np.int64).min, np.int64)
    m_ = a_si >= 0
    np.minimum.at(g0, a_si[m_], ks[m_]); np.maximum.at(g1, a_si[m_], ke[m_])
    has_g = g1 > np.iinfo(np.int64).min
    g0 = np.where(has_g, g0, -1); g1 = np.where(has_g, g1, -1)
    nact = np.bincount(a_si[m_], minlength=NS)
    ksum = np.bincount(a_si[m_], weights=(ke - ks)[m_], minlength=NS)
    busy = np.zeros(NS, np.int64); gap_prev = np.full(NS, -1, np.int64); s_gap_prev = np.full(NS, -1, np.int64)
    for r in ranks:
        sel = np.flatnonzero((s_rank == r) & has_g)
        us, ue, cum = U.get(r, (np.zeros(0, np.int64),) * 3)
        busy[sel] = busy_upto(us, ue, cum, g1[sel]) - busy_upto(us, ue, cum, g0[sel])
        oo = sel[np.argsort(g0[sel])]
        gap_prev[oo[1:]] = g0[oo[1:]] - g1[oo[:-1]]
        so = np.flatnonzero(s_rank == r)
        so = so[np.argsort(s_s0[so])]
        s_gap_prev[so[1:]] = s_s0[so[1:]] - s_s1[so[:-1]]
    span = np.where(has_g, g1 - g0, 0)
    # ------------------------------------------------------------------ recorder (rank 0): accept counts, requests
    recs = []
    for f in sorted(glob.glob(os.path.join(rec_dir, "*.jsonl"))) if rec_dir else []:
        role = os.path.basename(f).split("_")[0]
        with open(f) as fh:
            for ln in fh:
                try:
                    recs.append((role, json.loads(ln)))
                except ValueError:
                    pass
    okm_ = s_m > 0  # window in CLOCK_MONOTONIC from the steps' m= anchors
    w_mono0, w_mono1 = (float(s_m[okm_].min()) / 1e9, float(s_m[okm_].max()) / 1e9) if okm_.any() else (0.0, 1e18)
    res_by_it = {}; run_by_it = {}; req_steps = []; rr = collections.defaultdict(dict)
    for role, x in recs:
        if role == "sched" and len(x) > 1:
            k = x[1]
            if k == "s_res" and w_mono0 - 5 <= x[0] <= w_mono1 + 5:
                it = x[4]
                rows = x[6]
                res_by_it[it] = (len(rows), sum(r[1] for r in rows), sum(1 for r in rows if r[2]), x[0], x[2], x[3])
                for rid, nn, fin in rows:
                    req_steps.append((it, rid, nn, int(bool(fin))))
                    d = rr[rid]
                    if nn > 0 and "first_tok_mono" not in d:
                        d["first_tok_mono"] = x[2]; d["first_tok_it"] = it
                    if fin:
                        d["fin_mono"] = x[2]; d["fin_it"] = it
                    d["n_steps"] = d.get("n_steps", 0) + 1
            elif k == "s_run" and w_mono0 - 5 <= x[0] <= w_mono1 + 5:
                run_by_it[x[4]] = (x[0], x[2], x[3])
                if x[5] in ("extend", "mixed"):
                    for q in x[8]:
                        d = rr[q[0]]
                        if "first_run_mono" not in d:
                            d.update(first_run_mono=x[0], first_run_it=x[4], prefix_len=q[2], host_hit=q[3])
                        d["ext_tokens"] = d.get("ext_tokens", 0) + q[1]
                        d["n_chunks"] = d.get("n_chunks", 0) + 1
            elif k in ("s_recv", "s_enq") and w_mono0 - 5 <= x[0] <= w_mono1 + 5:
                rr[x[2]].setdefault(k + "_mono", x[0])
        elif role == "tm" and len(x) > 1 and x[1] in ("tm_in", "tm_disp") and w_mono0 - 5 <= x[0] <= w_mono1 + 5:
            rr[x[2]].setdefault(x[1] + "_mono", x[0])
    log("recorder rows", len(recs), "steps with results", len(res_by_it))
    # ------------------------------------------------------------------ NVML
    pw = None
    pf = args.nvml_csv
    if pf and os.path.exists(pf):
        rows = []; hdr_gpu = {}
        for ln in open(pf):
            if ln.startswith("# gpu "):
                f = ln.split()
                hdr_gpu[int(f[2])] = {"bus": f[4].lower(), "uuid": f[6]}
            if ln.startswith("#") or not ln.strip():
                continue
            v = ln.strip().split(",")
            rows.append([float(z) for z in v])
        if rows:
            A = np.array(rows)
            A = A[(A[:, 0] >= w_mono0 - 30) & (A[:, 0] <= w_mono1 + 30)]
            ng = (A.shape[1] - 1) // 5
            pw = {"t": A[:, 0], "E": A[:, 1::5][:, :ng], "P": A[:, 2::5][:, :ng], "C": A[:, 3::5][:, :ng],
                  "R": A[:, 4::5][:, :ng].astype(np.int64), "T": A[:, 5::5][:, :ng], "ng": ng}
    # CUDA device id (= rank) -> NVML index, via uuid or PCI bus id (identity if neither matches)
    dev_nv = {r: r for r in ranks}
    gmap = "identity"
    if pw is not None and "TARGET_INFO_GPU" in tabs:
        gc = cols(con, "TARGET_INFO_GPU")
        sel = [c for c in ("id", "uuid", "busLocation") if c in gc]
        if "id" in sel:
            info = [dict(zip(sel, r)) for r in con.execute(f"select {', '.join(sel)} from TARGET_INFO_GPU")]
            def nb(b):
                b = str(b).lower()
                return b.split(":", 1)[1] if b.count(":") == 2 else b
            for d in info:
                for g, h in hdr_gpu.items():
                    if ("uuid" in d and d["uuid"] and str(d["uuid"]).lower().replace("gpu-", "") == h["uuid"].lower().replace("gpu-", "")) or \
                       ("busLocation" in d and d["busLocation"] and nb(d["busLocation"]) == nb(h["bus"])):
                        dev_nv[int(d["id"])] = g; gmap = "uuid/bus"
    log("device -> NVML", gmap, dev_nv)
    # ------------------------------------------------------------------ steps (one row per it, rank-0 label canonical)
    by_it = collections.defaultdict(dict)
    for i in range(NS):
        by_it[sinst["it"][i]][sinst["rank"][i]] = i
    its = sorted(k for k in by_it if k >= 0)
    r0 = ranks[0] if ranks else 0
    lab_of = {}
    for it in its:
        d = by_it[it]
        i0 = d.get(r0, next(iter(d.values())))
        lab_of[it] = sinst["lab"][i0]
    # per (step, GPU) energy
    Ec = [np.ascontiguousarray(pw["E"][:, g]) for g in range(pw["ng"])] if pw is not None else []

    def energy(gi, a, b):
        t = pw["t"]; E = Ec[gi]
        ea = np.interp(a, t, E); eb = np.interp(b, t, E)
        return (eb - ea) / 1000.0

    # long table step_rank + pwr_steps
    sr_cols = collections.defaultdict(list)
    pw_cols = collections.defaultdict(list)
    for it in its:
        for r, i in sorted(by_it[it].items()):
            L = sinst["lab"][i]
            sr_cols["it"].append(it); sr_cols["rank"].append(r); sr_cols["kind"].append(L["kind"]); sr_cols["in_rep"].append(int(s_inrep[i]))
            sr_cols["cpu_s0_ns"].append(int(s_s0[i])); sr_cols["cpu_s1_ns"].append(int(s_s1[i]))
            sr_cols["cpu_gap_prev_ns"].append(int(s_gap_prev[i]))
            sr_cols["g0_ns"].append(int(g0[i])); sr_cols["g1_ns"].append(int(g1[i])); sr_cols["gpu_span_ns"].append(int(span[i]))
            sr_cols["gpu_busy_ns"].append(int(busy[i])); sr_cols["gpu_idle_in_ns"].append(int(span[i] - busy[i]))
            sr_cols["gpu_gap_prev_ns"].append(int(gap_prev[i])); sr_cols["n_act"].append(int(nact[i])); sr_cols["sum_dur_ns"].append(int(ksum[i]))
            sr_cols["launch_lag_ns"].append(int(g0[i] - s_s0[i]) if has_g[i] else -1)
            gq = dev_nv.get(r, r)
            if pw is not None and off is not None and has_g[i] and 0 <= gq < pw["ng"]:
                a, b = (g0[i] + off) / 1e9, (g1[i] + off) / 1e9
                J = energy(gq, a, b)
                t = pw["t"]; lo = np.searchsorted(t, a - 0.025); hi = np.searchsorted(t, b + 0.025)
                if hi <= lo:
                    lo = max(0, min(len(t) - 1, np.searchsorted(t, (a + b) / 2))); hi = lo + 1
                pw_cols["it"].append(it); pw_cols["gpu"].append(r); pw_cols["kind"].append(L["kind"]); pw_cols["in_rep"].append(int(s_inrep[i]))
                pw_cols["t0_mono"].append(a); pw_cols["t1_mono"].append(b); pw_cols["J"].append(float(J))
                pw_cols["W_energy"].append(float(J / (b - a)) if b > a else float("nan"))
                pw_cols["W_nvml_mean"].append(float(pw["P"][lo:hi, gq].mean() / 1000)); pw_cols["n_samples"].append(int(hi - lo))
                pw_cols["sm_mhz"].append(float(pw["C"][lo:hi, gq].mean()))
                pw_cols["reasons_or"].append(int(np.bitwise_or.reduce(pw["R"][lo:hi, gq])))
                pw_cols["temp_c"].append(float(pw["T"][lo:hi, gq].mean())); pw_cols["nvml_idx"].append(gq)
    hdr = list(sr_cols)
    write_csv(os.path.join(tdir, "step_rank.csv.gz"), hdr, [sr_cols[h] for h in hdr])
    if pw_cols:
        hdr = list(pw_cols)
        write_csv(os.path.join(tdir, "pwr_steps.csv.gz"), hdr, [pw_cols[h] for h in hdr])
    # wide steps table
    W = collections.defaultdict(list)
    pw_it = collections.defaultdict(lambda: [0.0, 0.0])
    if pw_cols:
        for it, J, a, b in zip(pw_cols["it"], pw_cols["J"], pw_cols["t0_mono"], pw_cols["t1_mono"]):
            pw_it[it][0] += J
    for it in its:
        L = lab_of[it]; d = by_it[it]; i0 = d.get(r0, next(iter(d.values())))
        W["it"].append(it); W["in_rep"].append(int(s_inrep[i0])); W["kind"].append(L["kind"]); W["kind2"].append(L["kind2"]); W["mode"].append(L["mode"])
        for k in ("bs", "tok", "nP", "tP", "nE", "tE", "R"):
            W[k].append(L[k])
        W["cpu_s0_ns"].append(int(s_s0[i0])); W["cpu_s1_ns"].append(int(s_s1[i0]))
        W["cpu_s0_mono"].append(float(mono(s_s0[i0])))
        gs = [g0[d[r]] for r in ranks if r in d and has_g[d[r]]]; ge = [g1[d[r]] for r in ranks if r in d and has_g[d[r]]]
        W["g0_min_ns"].append(int(min(gs)) if gs else -1); W["g1_max_ns"].append(int(max(ge)) if ge else -1)
        rs = res_by_it.get(it)
        W["rec_rows"].append(rs[0] if rs else -1); W["new_tokens"].append(rs[1] if rs else -1); W["n_finished"].append(rs[2] if rs else -1)
        W["accept_mean"].append(float(rs[1] / rs[0]) if rs and rs[0] else float("nan"))
        ru = run_by_it.get(it)
        W["rec_run_cpu_s"].append(float(ru[2]) if ru else float("nan"))
        W["energy_J_all"].append(round(pw_it[it][0], 4) if it in pw_it else float("nan"))
        for r in ranks:
            i = d.get(r)
            W[f"span_r{r}"].append(int(span[i]) if i is not None else -1)
            W[f"busy_r{r}"].append(int(busy[i]) if i is not None else -1)
            W[f"idle_r{r}"].append(int(span[i] - busy[i]) if i is not None else -1)
            W[f"gapprev_r{r}"].append(int(gap_prev[i]) if i is not None else -1)
    hdr = list(W)
    write_csv(os.path.join(tdir, "steps.csv.gz"), hdr, [W[h] for h in hdr])
    log("steps", len(its))
    # ------------------------------------------------------------------ kernel tables
    s_kind = np.array([KINDS.index(L["kind"]) for L in sinst["lab"]], np.int64) if NS else np.zeros(0, np.int64)
    a_it = np.where(a_si >= 0, s_it[np.clip(a_si, 0, None)] if NS else -1, -1)
    a_kind = np.where(a_si >= 0, s_kind[np.clip(a_si, 0, None)] if NS else 4, -1)
    is_comm_name = {}
    names_used, first_idx = np.unique(kname[ktype == 0], return_index=True)
    names_used = names_used.tolist()
    for n in names_used:
        is_comm_name[n] = bool(COMM.search(S.get(n, "")))
    comm_ids = np.array([n for n, v in is_comm_name.items() if v], np.int64)
    a_comm = np.isin(kname, comm_ids) & (ktype == 0)
    # names
    dem_used = dict(zip(names_used, kdem[ktype == 0][first_idx].tolist()))
    CPY = {-10: "[memcpy unknown]", -11: "[memcpy HtoD]", -12: "[memcpy DtoH]", -13: "[memcpy HtoA]", -14: "[memcpy AtoH]", -15: "[memcpy AtoA]",
           -16: "[memcpy AtoD]", -17: "[memcpy DtoA]", -18: "[memcpy DtoD]", -19: "[memcpy HtoH]", -20: "[memset]",
           -21: "[memcpy PtoP]"}
    with open(os.path.join(tdir, "kernel_names.csv"), "w") as f:
        f.write("name_id,short,demangled,is_comm\n")
        for n in sorted(dem_used):
            sh = S.get(n, "?").replace('"', "'"); dm = S.get(dem_used[n], "?")[:400].replace('"', "'")
            f.write(f'{n},"{sh}","{dm}",{int(is_comm_name.get(n, False))}\n')
        for code, lab in CPY.items():
            f.write(f'{code},"{lab}","{lab}",0\n')
    KC = ["rank", "it", "kind", "sub", "name_id", "start_ns", "dur_ns", "excl_ns", "excl_main_ns", "stream", "grid_x", "grid_y", "grid_z",
          "block_x", "block_y", "block_z", "graph_node", "bytes", "is_comm"]
    order = np.lexsort((ks, a_rank))

    KSTR = np.array(KINDS + ["none"]); SSTR = np.array(SUBS)

    def kcols(sel, strings=False):
        kk = np.where(a_kind[sel] < 0, len(KINDS), a_kind[sel])
        if strings:
            k_, s_ = KSTR[kk], SSTR[a_sub[sel]]
        else:
            import pyarrow as pa
            k_ = pa.DictionaryArray.from_arrays(pa.array(kk.astype(np.int32)), pa.array(KSTR.tolist()))
            s_ = pa.DictionaryArray.from_arrays(pa.array(a_sub[sel].astype(np.int32)), pa.array(SSTR.tolist()))
        return [a_rank[sel], a_it[sel], k_, s_, kname[sel], ks[sel], (ke - ks)[sel], a_excl[sel], a_exm[sel], kstm[sel],
                gx[sel], gy[sel], gz[sel], bx[sel], by[sel], bz[sel], gnode[sel], np.where(ktype[sel] > 0, kdem[sel], 0),
                a_comm[sel].astype(np.int8)]
    full_fmt = None
    try:
        import pyarrow as pa, pyarrow.parquet as pq
        t = pa.table({c: v for c, v in zip(KC, kcols(order))})
        pq.write_table(t, os.path.join(tdir, "kernels_full.parquet"), compression="zstd")
        full_fmt = "parquet"
    except Exception as e:
        log("pyarrow unavailable / failed:", type(e).__name__, e)
        np.savez_compressed(os.path.join(tdir, "kernels_full.npz"), **{c: v for c, v in zip(KC, kcols(order, True))})
        full_fmt = "npz"
    log("kernels_full", full_fmt, NA)
    # sample: <= nsamp evenly spaced its per kind, all ranks
    samp = set()
    for k in KINDS:
        ii = [it for it in its if lab_of[it]["kind"] == k]
        if ii:
            pick = np.unique(np.linspace(0, len(ii) - 1, min(nsamp, len(ii))).round().astype(int))
            samp.update(ii[p] for p in pick)
    ss = np.array(sorted(samp), np.int64)
    sel = order[np.isin(a_it[order], ss)]
    write_csv(os.path.join(tdir, "kernels_sample.csv.gz"), KC, [c for c in kcols(sel, True)])
    kcode = {i: k for i, k in enumerate(KINDS)}; kcode[-1] = "none"
    log("kernels_sample rows", len(sel), "steps", len(ss))
    # summaries
    n_steps_kind = collections.Counter(lab_of[it]["kind"] for it in its)
    busy_kind = collections.Counter()
    for i in range(NS):
        if has_g[i]:
            busy_kind[sinst["lab"][i]["kind"]] += int(busy[i])

    def summarize(keys, path, with_sub):
        kk = np.stack(keys, axis=1)
        uq, inv = np.unique(kk, axis=0, return_inverse=True)
        inv = inv.ravel()
        n = np.bincount(inv, minlength=len(uq)); dur = np.bincount(inv, weights=(ke - ks), minlength=len(uq))
        ex = np.bincount(inv, weights=a_excl, minlength=len(uq))
        exm = np.bincount(inv, weights=a_exm, minlength=len(uq))
        nst = np.zeros(len(uq), np.int64)
        st_pair = np.unique(np.stack([inv[a_si >= 0], a_si[a_si >= 0]], axis=1), axis=0) if (a_si >= 0).any() else np.zeros((0, 2), np.int64)
        np.add.at(nst, st_pair[:, 0], 1)
        pr = {}
        for r in ranks:
            m = a_rank == r
            pr[r] = np.bincount(inv[m], weights=a_exm[m], minlength=len(uq))
        P = np.stack([pr[r] for r in ranks], axis=1) if ranks else np.zeros((len(uq), 1))
        rows = []
        for q in range(len(uq)):
            kind = kcode[int(uq[q][0])]
            sub = SUBS[int(uq[q][1])] if with_sub else None
            name = int(uq[q][-1])
            kb = busy_kind.get(kind, 0)
            nsk = n_steps_kind.get(kind, 0)
            row = [kind] + ([sub] if with_sub else []) + [name, (CPY.get(name) if name < 0 else S.get(name, "?")).replace(",", ";")[:120],
                   int(n[q]), int(nst[q]), int(dur[q]), int(ex[q]), round(ex[q] / kb, 6) if kb else float("nan"),
                   round(ex[q] / max(1, nsk) / max(1, len(ranks)) / 1e3, 3), int(P[q].min()), int(P[q].max()),
                   int(exm[q]), round(exm[q] / kb, 6) if kb else float("nan"), round(exm[q] / max(1, nsk) / max(1, len(ranks)) / 1e3, 3)]
            rows.append(row)
        rows.sort(key=lambda r: (r[0], -r[-3]))
        hdr = ["kind"] + (["sub"] if with_sub else []) + ["name_id", "name", "n_inst", "n_step_inst", "dur_ns", "excl_ns",
               "share_of_kind_busy", "excl_us_per_step_rank", "excl_main_ns_rank_min", "excl_main_ns_rank_max",
               "excl_main_ns", "share_main_of_kind_busy", "excl_main_us_per_step_rank"]
        write_csv(path, hdr, [list(c) for c in zip(*rows)] if rows else [[] for _ in hdr])

    summarize([a_kind, kname], os.path.join(tdir, "kern_sum.csv"), False)
    summarize([a_kind, a_sub, kname], os.path.join(tdir, "kern_sum_sub.csv"), True)
    log("summaries done")
    # ------------------------------------------------------------------ comm calls
    cm = np.flatnonzero(a_comm & (a_si >= 0))
    cm = cm[np.lexsort((ks[cm], a_si[cm]))]
    ci = np.zeros(len(cm), np.int64)
    if len(cm):
        newg = np.concatenate([[True], a_si[cm][1:] != a_si[cm][:-1]])
        gstart = np.maximum.accumulate(np.where(newg, np.arange(len(cm)), 0))
        ci = np.arange(len(cm)) - gstart
    call = collections.defaultdict(dict)
    for q, c in zip(cm.tolist(), ci.tolist()):
        call[(int(a_it[q]), c)][int(a_rank[q])] = (int(ks[q]), int(ke[q] - ks[q]), int(kname[q]), int(a_sub[q]))
    CC = collections.defaultdict(list)
    for (it, c), d in sorted(call.items()):
        CC["it"].append(it); CC["kind"].append(lab_of.get(it, {"kind": "?"})["kind"]); CC["ci"].append(c)
        nm = collections.Counter(v[2] for v in d.values()).most_common(1)[0][0]
        CC["name_id"].append(nm); CC["sub"].append(SUBS[collections.Counter(v[3] for v in d.values()).most_common(1)[0][0]])
        CC["n_ranks"].append(len(d)); CC["name_mismatch"].append(int(any(v[2] != nm for v in d.values())))
        st = [v[0] for v in d.values()]; en = [v[0] + v[1] for v in d.values()]; du = [v[1] for v in d.values()]
        CC["start_skew_ns"].append(max(st) - min(st)); CC["end_skew_ns"].append(max(en) - min(en))
        CC["dur_min_ns"].append(min(du)); CC["dur_max_ns"].append(max(du))
        for r in ranks:
            v = d.get(r)
            CC[f"start_r{r}"].append(v[0] if v else -1); CC[f"dur_r{r}"].append(v[1] if v else -1)
    hdr = list(CC) or ["it"]
    write_csv(os.path.join(tdir, "comm.csv.gz"), hdr, [CC[h] for h in hdr])
    log("comm calls", len(call))
    # ------------------------------------------------------------------ host gaps (per rank, per step)
    oc = cols(con, "OSRT_API")
    osr = None
    if oc:
        osr = fetch(con, "OSRT_API", ["start", "end", "nameId", "globalTid"])
    r_name = {n: S.get(n, "") for n in set(r_nm.tolist())}
    sync_ids = np.array([n for n, s in r_name.items() if "ynchronize" in s or (s.startswith("cudaMemcpy") and "Async" not in s)], np.int64)
    r_dur = r_e - r_s
    r_sync = np.isin(r_nm, sync_ids)
    cpy_ids = np.array([n for n, s in r_name.items() if s.startswith("cudaMemcpy")], np.int64)
    api_in = np.bincount(r_si[r_si >= 0], weights=r_dur[r_si >= 0], minlength=NS) if NS else np.zeros(0)
    sync_in = np.bincount(r_si[(r_si >= 0) & r_sync], weights=r_dur[(r_si >= 0) & r_sync], minlength=NS) if NS else np.zeros(0)
    HG = collections.defaultdict(list)
    for gt, rs in Sr.items():
        base = tid_off[gt]; n = len(rs)
        s0 = s_s0[base:base + n]; s1 = s_s1[base:base + n]
        # sub-range CPU time inside each step
        subt = np.zeros((n, len(SUBS)))
        for b0, b1, bt in Sub.get(gt, []):
            i = int(np.searchsorted(s0, b0, side="right") - 1)
            if 0 <= i < n and b1 <= s1[i]:
                subt[i, bt] += b1 - b0
        # H ranges in the gap before step i (between s1[i-1] and s0[i])
        ht = np.zeros((n, len(HTYPES)))
        for h0, h1, hti in Hr.get(gt, []):
            i = int(np.searchsorted(s0, h0, side="left"))
            if 0 <= i < n:
                ht[i, hti] += h1 - h0
        # CUDA runtime calls on this thread outside run_batch, in the gap before step k (SGLang v0.5.23 baseline: HiCache page copies)
        gapi = np.zeros(n); gapn = np.zeros(n, np.int64); gapm = np.zeros(n, np.int64)
        selr = np.flatnonzero((r_tid == gt) & (r_si < 0))
        if len(selr):
            t_ = r_s[selr]; k_ = np.searchsorted(s0, t_, side="left")
            pe_ = np.where(k_ > 0, s1[np.clip(k_ - 1, 0, None)], -1)
            ok_ = (k_ < n) & (t_ >= pe_)
            kk_ = k_[ok_]
            gapi = np.bincount(kk_, weights=r_dur[selr][ok_], minlength=n)
            gapn = np.bincount(kk_, minlength=n)
            gapm = np.bincount(kk_[np.isin(r_nm[selr][ok_], cpy_ids)], minlength=n)
        ot = np.zeros(n); otop = [collections.Counter() for _ in range(n)]
        if osr is not None:
            selo = np.flatnonzero(osr[3] == gt)
            if len(selo):
                os0 = osr[0][selo]; os1 = osr[1][selo]; onm = osr[2][selo]
                i = np.searchsorted(s0, os0, side="left")
                prev_end = np.where(i > 0, s1[np.clip(i - 1, 0, None)], -1)
                ing = (i < n) & (os0 >= prev_end)
                for q in np.flatnonzero(ing).tolist():
                    ot[i[q]] += os1[q] - os0[q]
                    otop[i[q]][int(onm[q])] += int(os1[q] - os0[q])
        for k in range(n):
            gi = base + k
            HG["it"].append(int(s_it[gi])); HG["rank"].append(int(s_rank[gi])); HG["kind"].append(sinst["lab"][gi]["kind"]); HG["in_rep"].append(int(s_inrep[gi]))
            HG["cpu_s0_ns"].append(int(s0[k])); HG["cpu_dur_ns"].append(int(s1[k] - s0[k]))
            HG["cpu_gap_prev_ns"].append(int(s0[k] - s1[k - 1]) if k else -1)
            for q, nm in enumerate(HTYPES):
                HG[f"gap_H_{nm}_ns"].append(int(ht[k, q]))
            HG["gap_cuda_api_ns"].append(int(gapi[k])); HG["gap_cuda_calls"].append(int(gapn[k])); HG["gap_memcpy_calls"].append(int(gapm[k]))
            HG["gap_osrt_ns"].append(int(ot[k]))
            top = otop[k].most_common(1)
            HG["gap_osrt_top"].append(S.get(top[0][0], "?") if top else "")
            for q, nm in enumerate(SUBS[2:], start=2):
                HG[f"in_{nm}_cpu_ns"].append(int(subt[k, q]))
            HG["in_cuda_api_ns"].append(int(api_in[gi])); HG["in_cuda_sync_ns"].append(int(sync_in[gi]))
            HG["gpu_g0_ns"].append(int(g0[gi])); HG["gpu_gap_prev_ns"].append(int(gap_prev[gi]))
    hdr = list(HG)
    write_csv(os.path.join(tdir, "host_gaps.csv.gz"), hdr, [HG[h] for h in hdr])
    log("host gaps rows", len(HG["it"]))
    # ------------------------------------------------------------------ requests
    reqrows = []
    for x in rep_recs:
        d = rr.get(x.get("rid"), {})
        sp = x.get("spec") or {}
        reqrows.append([x.get("rid"), x.get("conv"), x.get("turn"), x.get("t_send"), x.get("ttft"), x.get("e2e"), x.get("n_out"),
                        x.get("prompt_tokens"), x.get("cached"), x.get("max_tokens"), sp.get("spec_accept_length"), sp.get("spec_verify_ct"),
                        d.get("tm_in_mono"), d.get("tm_disp_mono"), d.get("s_recv_mono"), d.get("s_enq_mono"), d.get("first_run_mono"),
                        d.get("first_run_it"), d.get("prefix_len"), d.get("host_hit"), d.get("ext_tokens"), d.get("n_chunks"),
                        d.get("first_tok_mono"), d.get("first_tok_it"), d.get("fin_mono"), d.get("fin_it"), d.get("n_steps")])
    RH = ["rid", "conv", "turn", "t_send_mono", "ttft_s", "e2e_s", "n_out", "prompt_tokens", "cached_client", "max_tokens", "spec_accept_length",
          "spec_verify_ct", "tm_in_mono", "tm_disp_mono", "s_recv_mono", "s_enq_mono", "first_run_mono", "first_run_it", "prefix_len",
          "host_hit", "ext_tokens", "n_chunks", "first_tok_mono", "first_tok_it", "fin_mono", "fin_it", "n_steps"]
    write_csv(os.path.join(tdir, "req.csv"), RH, [list(c) for c in zip(*reqrows)] if reqrows else [[] for _ in RH])
    write_csv(os.path.join(tdir, "req_steps.csv.gz"), ["it", "rid", "new_tokens", "finished"],
              [list(c) for c in zip(*req_steps)] if req_steps else [[], [], [], []])
    # NVML rows of the window
    if pw is not None and off is not None:
        m = (pw["t"] >= w_mono0 - 1) & (pw["t"] <= w_mono1 + 1)
        PC = {"t_mono": pw["t"][m], "t_ns": ((pw["t"][m] * 1e9) - off).astype(np.int64)}
        for g in range(pw["ng"]):
            PC[f"E_mJ_{g}"] = pw["E"][m, g].astype(np.int64); PC[f"P_W_{g}"] = pw["P"][m, g] / 1000
            PC[f"sm_mhz_{g}"] = pw["C"][m, g].astype(np.int64); PC[f"reasons_{g}"] = pw["R"][m, g]; PC[f"temp_{g}"] = pw["T"][m, g].astype(np.int64)
        write_csv(os.path.join(tdir, "pwr_window.csv.gz"), list(PC), [PC[h] for h in PC])
    # ------------------------------------------------------------------ window summary
    summ = {"run": run, "db": db, "clock": clk, "main_stream": {str(k): v for k, v in main_stream.items()}, "step_id_align": {str(k): v for k, v in align.items()}, "dev_to_nvml": {str(k): v for k, v in dev_nv.items()}, "dev_map": gmap, "meta": meta, "ranks": ranks, "n_steps": len(its), "n_activities": NA,
            "kernels_full_format": full_fmt, "steps_by_kind": dict(n_steps_kind)}
    def span_summary(mask, lo_ns=None, hi_ns=None):
        out = {}
        if not (its and ranks):
            return out
        rows = sorted((g0[by_it[it][r0]], g1[by_it[it][r0]], lab_of[it]["kind"]) for it in its
                      if r0 in by_it[it] and has_g[by_it[it][r0]] and mask[by_it[it][r0]])
        if not rows:
            return out
        w0 = lo_ns if lo_ns is not None else rows[0][0]
        w1 = hi_ns if hi_ns is not None else max(r[1] for r in rows)
        wall = max(1, w1 - w0)
        sh = collections.Counter()
        for a_, b_, k in rows:
            sh[k] += min(b_, w1) - max(a_, w0)
        out["wall_r0"] = {"t0_ns": int(w0), "t1_ns": int(w1), "wall_s": wall / 1e9, "share": {k: round(v / wall, 4) for k, v in sh.items()},
                          "share_outside_steps": round(1 - sum(sh.values()) / wall, 4)}
        out["steps_by_kind"] = dict(collections.Counter(k for _, _, k in rows))
        idle = {}
        for r in ranks:
            us, ue, cum = U[r]
            bz = int(busy_upto(us, ue, cum, [w1])[0] - busy_upto(us, ue, cum, [w0])[0])
            idle[r] = round(1 - bz / wall, 4)
        out["gpu_idle_share"] = idle
        ib = collections.defaultdict(lambda: [0, 0])
        for i in range(NS):
            if has_g[i] and mask[i]:
                k = sinst["lab"][i]["kind"]; ib[k][0] += int(span[i]); ib[k][1] += int(busy[i])
        out["gpu_idle_in_step_share_by_kind"] = {k: round(1 - v[1] / v[0], 4) if v[0] else None for k, v in ib.items()}
        if pw_cols:
            pk = collections.defaultdict(lambda: [0.0, 0.0])
            for k, J, a_, b_, ir in zip(pw_cols["kind"], pw_cols["J"], pw_cols["t0_mono"], pw_cols["t1_mono"], pw_cols["in_rep"]):
                if mask is s_inrep and not ir:
                    continue
                pk[k][0] += J; pk[k][1] += b_ - a_
            out["power_W_per_gpu_by_kind"] = {k: round(v[0] / v[1], 1) for k, v in pk.items() if v[1] > 0}
            if pw is not None and off is not None:
                a_, b_ = (w0 + off) / 1e9, (w1 + off) / 1e9
                out["window_power_W_per_gpu"] = [round(energy(g, a_, b_) / (b_ - a_), 1) for g in range(pw["ng"])]
                m = (pw["t"] >= a_) & (pw["t"] <= b_)
                if m.any():
                    out["window_sm_mhz_mean"] = [round(float(pw["C"][m, g].mean()), 0) for g in range(pw["ng"])]
                    out["window_reasons_or"] = [int(np.bitwise_or.reduce(pw["R"][m, g])) for g in range(pw["ng"])]
                    out["window_reasons_frac_nonzero"] = [round(float(((pw["R"][m, g] & ~1) != 0).mean()), 3) for g in range(pw["ng"])]
        return out

    summ.update(span_summary(np.ones(NS, bool)))
    if rep_lo is not None and off is not None:
        summ["rep"] = span_summary(s_inrep, int(rep_lo * 1e9 - off), int(rep_hi * 1e9 - off))
        summ["rep"]["t_mono"] = [rep_lo, rep_hi]
    ov = {}
    if rep_lo is not None:
        ov["captured_wall_s"] = round(rep_hi - rep_lo, 3)
        if args.ref_wall > 0:
            ov["uncaptured_wall_s"] = args.ref_wall
            ov["wall_ratio"] = round((rep_hi - rep_lo) / args.ref_wall, 4)
    summ["nsys_overhead"] = ov
    json.dump(summ, open(os.path.join(tdir, "window.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    sz = {f: os.path.getsize(os.path.join(tdir, f)) for f in sorted(os.listdir(tdir))}
    log("done", json.dumps(sz))
    print(json.dumps({k: summ.get(k) for k in ("run", "n_steps", "steps_by_kind", "wall_r0", "gpu_idle_share", "power_W_per_gpu_by_kind", "nsys_overhead", "clock")}, default=str))


if __name__ == "__main__":
    main()
