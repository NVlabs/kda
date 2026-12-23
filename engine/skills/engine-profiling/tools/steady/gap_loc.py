#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU gap localiser: every GPU idle gap of every rank inside the measured window, with the activity before / after it
and why the GPU waited. Reads the nsys sqlite directly (cuda,nvtx[,osrt] trace, --cuda-graph-trace=node, with the
prof_step_nvtx.py S| / sub / H| ranges).

  gap_loc.py <sqlite> <client json with records t_send / e2e (CLOCK_MONOTONIC s) | -> <out dir> [--big-us 20]
  env GAP_KSTEP=pat1,pat2 (default "barrier"): per-step time of kernels whose name contains a pattern (gap_kstep.csv)

Gap: per rank (device) the union of all GPU activities (kernel / memcpy / memset, any stream) is swept in start order; every hole
between busy segments is one gap = [end of the busy segment, start of the next activity]. prev = the activity whose end closed the
busy segment, next = the activity that starts the next one.
Step of an activity = the S| range (scheduler run_batch) on the launching thread that contains its launch API call (runtime record
with the same pid + correlationId; graph nodes carry the correlationId of their cudaGraphLaunch). The gap belongs to next's step
(prev's if next has none); bnd = 1 when prev and next are in different steps (the gap between two steps).
Classes:
  graph  prev and next are nodes of the same cudaGraphLaunch (same pid + correlationId): idle inside one graph
  host   next's launch API call started after the gap began (1 us slack): the GPU waited for the CPU
  launch next's launch API call started before the gap but returned after it began (1 us slack): the GPU idled while the launch
         call itself was still running (slow cudaGraphLaunch / launch queue)
  dep    next's launch call returned before the gap began: stream / event wait, cross-stream join, graph launch latency
  unk    next has no runtime record
For host gaps, on the launching thread: the last sync-type runtime call that returned in [gap start - 20 us, launch] (sync, sync_ret =
its return - gap start), the runtime call right before the launch (prev_api) and the CPU time between its return and the launch
(host_cpu), the innermost non-S NVTX range around the launch (ctx), the longest OS runtime call overlapping [gap start, launch] (osrt).
Per step and rank: wall = this step's last GPU end - previous step's last GPU end inside the client's measured window (same rank);
8-rank mean per step.
Writes gap_window.json, gap_class.csv, gap_pairs.csv, gap_sync.csv, gap_steps.csv, gap_big.csv.gz.
"""
import collections, csv, gzip, json, os, re, sqlite3, sys, time

import numpy as np

T0 = time.time()
SYNC = re.compile(r"Synchronize|^cudaMemcpy(_v\d+)?$|^cudaMemcpy[23]D(_v\d+)?$|^cuMemcpy[DH]to[DH](_v\d+)?$|^cuMemcpy(_v\d+)?$|"
                  r"StreamQuery|EventQuery|^cudaMemcpyFromSymbol(_v\d+)?$|^cudaMemcpyToSymbol(_v\d+)?$|^cudaMemset(_v\d+)?$|^cudaFree|^cuMemFree")
CPY = {0: "?", 1: "HtoD", 2: "DtoH", 3: "HtoA", 4: "AtoH", 5: "AtoA", 6: "AtoD", 7: "DtoA", 8: "DtoD", 9: "HtoH", 10: "PtoP"}
BUCKETS = [(0, 3_000, "<3us"), (3_000, 10_000, "3-10us"), (10_000, 50_000, "10-50us"), (50_000, 200_000, "50-200us"), (200_000, 1 << 62, ">=200us")]
CLS = ["graph", "host", "dep", "unk", "launch"]


def log(*a):
    print(f"[gap_loc {time.time() - T0:7.1f}s]", *a, flush=True)


def cols(con, t):
    try:
        return [r[1] for r in con.execute(f"pragma table_info({t})")]
    except sqlite3.Error:
        return []


def fetch(con, table, exprs, where="", chunk=4_000_000):
    cur = con.execute("select " + ", ".join(f"coalesce({e}, -1)" for e in exprs) + f" from {table} {where}")
    parts = []
    while True:
        rows = cur.fetchmany(chunk)
        if not rows:
            break
        parts.append(np.array(rows, dtype=np.int64).reshape(-1, len(exprs)))
    a = np.concatenate(parts) if parts else np.zeros((0, len(exprs)), np.int64)
    return [a[:, i].copy() for i in range(len(exprs))]


def parse_label(t):
    f = t.split("|")
    d = {"mode": f[1] if len(f) > 1 else "?"}
    for x in f[2:]:
        if "=" in x:
            k, v = x.split("=", 1)
            d[k] = v

    def iv(k, dflt):
        try:
            return int(d.get(k, dflt))
        except (TypeError, ValueError):
            return dflt
    out = {"mode": d["mode"], "bs": iv("bs", -1), "m": iv("m", -1)}
    for k in ("P", "E"):
        n = (d.get(k, "0:0").split(":") + ["0"])[0]
        out["n" + k] = int(n) if n.isdigit() else 0
    md = out["mode"]
    pe = ("P" if out["nP"] else "") + ("E" if out["nE"] else "")
    out["kind2"] = md if md == "decode" or md not in ("extend", "mixed") else f"{md}_{pe or '0'}"
    return out


def q(a, p):
    return float(np.percentile(a, p)) if len(a) else float("nan")


def main():
    db, repj, out = sys.argv[1], sys.argv[2], sys.argv[3]
    big_ns = int(float(sys.argv[sys.argv.index("--big-us") + 1]) * 1000) if "--big-us" in sys.argv else 20_000
    os.makedirs(out, exist_ok=True)
    W = {"sqlite": db, "rep_json": repj}
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    tabs = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
    S = dict(con.execute("select id, value from StringIds"))
    # ---------------------------------------------------------------- NVTX: steps (S|) and context ranges per thread
    nc = cols(con, "NVTX_EVENTS")
    tsel = "text, textId" if "textId" in nc else "text, NULL"
    SR = collections.defaultdict(list); CTX = collections.defaultdict(list)
    for s, e, t, tid_, gt in con.execute(f"select start, end, {tsel}, globalTid from NVTX_EVENTS where eventType in (59, 60) and end is not null"):
        if t is None and tid_ is not None:
            t = S.get(tid_)
        if not t:
            continue
        if t.startswith("S|"):
            SR[gt].append((s, e, t))
        else:
            CTX[gt].append((s, e, t.split("|m=")[0][:60]))
    for d_ in (SR, CTX):
        for k in d_:
            d_[k].sort()
    CTXS = {k: np.array([c[0] for c in v], np.int64) for k, v in CTX.items()}
    offs = [parse_label(t)["m"] - s for v in SR.values() for s, e, t in v if parse_label(t)["m"] > 0]
    off = int(np.median(offs)) if offs else None
    W["clock_off_ns"] = off
    rep_lo = rep_hi = None
    if repj != "-" and os.path.exists(repj):
        J = json.load(open(repj))
        recs = list(J.get("records", [])) + [x for rep in J.get("reps", []) for x in rep.get("records", [])]
        ts = [(x["t_send"], x["t_send"] + x["e2e"]) for x in recs if x.get("t_send") is not None and x.get("e2e") is not None]
        if ts:
            rep_lo, rep_hi = min(a for a, b in ts), max(b for a, b in ts)
    W["rep_mono"] = [rep_lo, rep_hi]
    if rep_lo is not None and off is not None:
        lo_ns, hi_ns = int((rep_lo - 0.002) * 1e9) - off, int((rep_hi + 0.002) * 1e9) - off
    else:
        lo_ns, hi_ns = -(1 << 62), 1 << 62
    W["rep_nsys_ns"] = [lo_ns, hi_ns]
    log("S| threads", len(SR), "steps", sum(len(v) for v in SR.values()), "ctx threads", len(CTX), "clock off", off)
    # ---------------------------------------------------------------- activities
    kc = cols(con, "CUPTI_ACTIVITY_KIND_KERNEL")
    gp = "globalPid" if "globalPid" in kc else "globalTid"
    gn = "graphNodeId" if "graphNodeId" in kc else "NULL"
    ks, ke, kd, kstm, kco, kg, kn, kgn = fetch(con, "CUPTI_ACTIVITY_KIND_KERNEL", ["start", "end", "deviceId", "streamId", "correlationId", gp, "shortName", gn])
    ktyp = np.zeros(len(ks), np.int8)
    for tab, code in (("CUPTI_ACTIVITY_KIND_MEMCPY", 1), ("CUPTI_ACTIVITY_KIND_MEMSET", 2)):
        c = cols(con, tab)
        if not c:
            continue
        g2 = "globalPid" if "globalPid" in c else "globalTid"
        kindc = "copyKind" if (code == 1 and "copyKind" in c) else "0"
        gn2 = "graphNodeId" if "graphNodeId" in c else "NULL"
        s_, e_, d_, st_, co_, g_, ck, gn_ = fetch(con, tab, ["start", "end", "deviceId", "streamId", "correlationId", g2, kindc, gn2])
        ks = np.concatenate([ks, s_]); ke = np.concatenate([ke, e_]); kd = np.concatenate([kd, d_]); kstm = np.concatenate([kstm, st_])
        kco = np.concatenate([kco, co_]); kg = np.concatenate([kg, g_]); kgn = np.concatenate([kgn, gn_])
        kn = np.concatenate([kn, -(100 * code) - np.clip(ck, 0, 99)])
        ktyp = np.concatenate([ktyp, np.full(len(s_), code, np.int8)])
    kpid = (kg >> 24) & 0xFFFFFF
    log("activities", len(ks))

    def aname(n):
        n = int(n)
        if n >= 0:
            return S.get(n, "?")[:90].replace(",", ";")
        code, ck = (-n) // 100, (-n) % 100
        return f"[memcpy {CPY.get(ck, ck)}]" if code == 1 else "[memset]"
    # pid -> device, device list
    pk_, pc_ = np.unique((kpid[ktyp == 0] << 16) | (kd[ktyp == 0] & 0xFFFF), return_counts=True)
    pid_dev = {}
    for i in np.argsort(-pc_, kind="stable").tolist():
        pid_dev.setdefault(int(pk_[i] >> 16), int(pk_[i] & 0xFFFF))
    devs = sorted(set(pid_dev.values()))
    W["pid_dev"] = {str(k): v for k, v in pid_dev.items()}
    # ---------------------------------------------------------------- runtime API: (pid, corr) -> call
    rs, re_, rt, rco, rn = fetch(con, "CUPTI_ACTIVITY_KIND_RUNTIME", ["start", "end", "globalTid", "correlationId", "nameId"])
    rpid = (rt >> 24) & 0xFFFFFF
    rkey = (rpid << 40) | (rco & ((1 << 40) - 1))
    ro = np.argsort(rkey, kind="stable"); rkey_s = rkey[ro]
    akey = (kpid << 40) | (kco & ((1 << 40) - 1))
    j = np.clip(np.searchsorted(rkey_s, akey), 0, max(len(rkey_s) - 1, 0))
    hit = (rkey_s[j] == akey) if len(rkey_s) else np.zeros(len(akey), bool)
    ari = np.where(hit, ro[j] if len(ro) else 0, -1)  # activity -> runtime row
    W["activities_with_runtime"] = round(float(hit.mean()), 4) if len(hit) else None
    rname = {int(n): S.get(int(n), "?") for n in np.unique(rn)}
    is_sync_n = {n: bool(SYNC.search(v)) for n, v in rname.items()}
    sync_ids = np.array(sorted(n for n, v in is_sync_n.items() if v), np.int64)
    rsync = np.isin(rn, sync_ids)
    # gap_sync.csv also tabulates graph / module / memory APIs (exec update, upload, instantiate, launch, module load, malloc)
    XAPI = re.compile(r"GraphExecUpdate|GraphUpload|GraphInstantiate|GraphLaunch|ModuleLoad|LibraryLoad|ModuleGetFunction|Malloc|cuMemCreate|cuMemMap")
    tab_ids = np.array(sorted(n for n, v in rname.items() if is_sync_n[n] or XAPI.search(v)), np.int64)
    log("runtime rows", len(rs), "activities matched", W["activities_with_runtime"], "sync-type names",
        sorted(v for n, v in rname.items() if is_sync_n[n])[:20])
    # per-thread runtime arrays (sorted by start) for host-side context
    RT = {}
    o2 = np.lexsort((rs, rt))
    tt = rt[o2]; cut = np.flatnonzero(np.diff(tt)) + 1
    for a, b in zip(np.r_[0, cut], np.r_[cut, len(tt)]):
        idx = o2[a:b]
        sy = idx[rsync[idx]]
        sy = sy[np.argsort(re_[sy], kind="stable")]
        RT[int(tt[a])] = (rs[idx], re_[idx], rn[idx], re_[sy], rs[sy], rn[sy])
    OS = {}
    if "OSRT_API" in tabs:
        os_s, os_e, os_t, os_n = fetch(con, "OSRT_API", ["start", "end", "globalTid", "nameId"])
        o3 = np.lexsort((os_s, os_t)); t3 = os_t[o3]; cut = np.flatnonzero(np.diff(t3)) + 1
        for a, b in zip(np.r_[0, cut], np.r_[cut, len(t3)]):
            idx = o3[a:b]
            OS[int(t3[a])] = (os_s[idx], os_e[idx], os_n[idx], np.maximum.accumulate(os_e[idx] - os_s[idx]))
        log("osrt rows", len(os_s))
    # ---------------------------------------------------------------- step of each activity
    steps = []  # (tid, s0, s1, label dict, rank)
    st_tid_off = {}
    for gt, v in SR.items():
        st_tid_off[gt] = len(steps)
        r = pid_dev.get((gt >> 24) & 0xFFFFFF, -1)
        for s, e, t in v:
            steps.append((gt, s, e, parse_label(t), r))
    NS = len(steps)
    st_s0 = np.array([x[1] for x in steps], np.int64); st_k2 = [x[3]["kind2"] for x in steps]
    st_bs = np.array([x[3]["bs"] for x in steps], np.int64); st_rank = np.array([x[4] for x in steps], np.int64)
    st_in = (st_s0 >= lo_ns) & (st_s0 <= hi_ns)
    a_api_s = np.where(ari >= 0, rs[np.maximum(ari, 0)], -1); a_api_e = np.where(ari >= 0, re_[np.maximum(ari, 0)], -1)
    a_tid = np.where(ari >= 0, rt[np.maximum(ari, 0)], -1); a_apin = np.where(ari >= 0, rn[np.maximum(ari, 0)], -1)
    a_step = np.full(len(ks), -1, np.int64)
    for gt, v in SR.items():
        m = a_tid == gt
        if not m.any():
            continue
        s0 = np.array([x[0] for x in v], np.int64); s1 = np.array([x[1] for x in v], np.int64)
        i = np.searchsorted(s0, a_api_s[m], "right") - 1
        ok = (i >= 0) & (a_api_s[m] <= s1[np.maximum(i, 0)])
        a_step[np.flatnonzero(m)] = np.where(ok, st_tid_off[gt] + i, -1)
    W["activities_in_step"] = round(float((a_step >= 0).mean()), 4) if len(a_step) else None
    log("activities in a step", W["activities_in_step"])
    # ---------------------------------------------------------------- per rank sweep
    K2 = sorted(set(st_k2)) + ["none"]
    k2i = {k: i for i, k in enumerate(K2)}
    G = collections.defaultdict(list)  # column -> list of arrays
    step_wall = np.full(NS, np.nan); step_first = np.full(NS, np.nan); step_last = np.full(NS, np.nan)
    for d in devs:
        sel = np.flatnonzero(kd == d)
        o = np.lexsort((ke[sel], ks[sel])); sel = sel[o]
        s, e = ks[sel], ke[sel]
        cm = np.maximum.accumulate(e)
        rsx = np.maximum.accumulate(np.where(e == cm, np.arange(len(s)), 0))
        jj = np.flatnonzero(s[1:] > cm[:-1]) + 1
        pp = rsx[jj - 1]
        gs, ge = cm[jj - 1], s[jj]
        A_n, A_p = sel[jj], sel[pp]
        stp = np.where(a_step[A_n] >= 0, a_step[A_n], a_step[A_p])
        inrep = np.where(stp >= 0, st_in[np.maximum(stp, 0)], (gs >= lo_ns) & (gs <= hi_ns))
        keep = inrep
        gs, ge, A_n, A_p, stp = gs[keep], ge[keep], A_n[keep], A_p[keep], stp[keep]
        G["rank"].append(np.full(len(gs), d)); G["gs"].append(gs); G["ge"].append(ge); G["an"].append(A_n); G["ap"].append(A_p); G["stp"].append(stp)
        # step walls on this rank (last GPU end of the step's own activities)
        m = a_step[sel] >= 0
        sa = a_step[sel][m]; se = e[m]; ss_ = s[m]
        if len(sa):
            oo = np.argsort(sa, kind="stable"); sa, se, ss_ = sa[oo], se[oo], ss_[oo]
            uq, first = np.unique(sa, return_index=True)
            last = np.maximum.reduceat(se, first); fst = np.minimum.reduceat(ss_, first)
            step_last[uq] = last; step_first[uq] = fst
            to = np.argsort(fst); pl = np.maximum.accumulate(last[to])
            w = np.full(len(uq), np.nan)
            w[to[1:]] = last[to[1:]] - pl[:-1]
            prev_in = np.zeros(len(uq), bool); prev_in[to[1:]] = st_in[uq[to[:-1]]]
            step_wall[uq] = np.where(prev_in & st_in[uq], w, np.nan)
        log("rank", d, "activities", len(sel), "gaps in rep", len(gs))
    for k in list(G):
        G[k] = np.concatenate(G[k]) if G[k] else np.zeros(0, np.int64)
    gs, ge, an, ap, stp, grk = G["gs"], G["ge"], G["an"], G["ap"], G["stp"], G["rank"]
    gap = ge - gs
    same_graph = (kgn[an] >= 0) & (kgn[ap] >= 0) & (kpid[an] == kpid[ap]) & (kco[an] == kco[ap])
    lag = np.where(ari[an] >= 0, a_api_s[an] - gs, np.iinfo(np.int64).min)
    lag_end = np.where(ari[an] >= 0, a_api_e[an] - gs, np.iinfo(np.int64).min)
    cls = np.where(same_graph, 0, np.where(ari[an] < 0, 3, np.where(lag > -1000, 1, np.where(lag_end > 1000, 4, 2))))
    bnd = (a_step[an] != a_step[ap]).astype(np.int8)
    st_k2i = np.array([k2i[x] for x in st_k2] + [k2i["none"]], np.int64)
    gk2 = st_k2i[np.where(stp >= 0, stp, NS)]
    log("gaps", len(gap), "class counts", {CLS[c]: int((cls == c).sum()) for c in range(len(CLS))})
    # ---------------------------------------------------------------- host-side context for host gaps (and every big gap)
    NG = len(gap)
    sync_n = np.full(NG, -1, np.int64); sync_ret = np.full(NG, np.nan); sync_dur = np.full(NG, np.nan)
    papi_n = np.full(NG, -1, np.int64); host_cpu = np.full(NG, np.nan)
    ctx = np.full(NG, "", dtype=object); osn = np.full(NG, -1, np.int64); osd = np.full(NG, np.nan)
    want = np.flatnonzero((cls == 1) | (cls == 4) | (gap >= big_ns))
    for i in want.tolist():
        t = int(a_tid[an[i]]); la = int(a_api_s[an[i]]); g0 = int(gs[i])
        if t < 0:
            continue
        R = RT.get(t)
        if R is not None:
            r_s, r_e, r_n, y_e, y_s, y_n = R
            k = int(np.searchsorted(r_s, la, "left"))
            if k > 0:
                papi_n[i] = r_n[k - 1]; host_cpu[i] = la - r_e[k - 1]
            y = int(np.searchsorted(y_e, la, "right")) - 1
            if y >= 0 and y_e[y] >= g0 - 20_000:
                sync_n[i] = y_n[y]; sync_ret[i] = y_e[y] - g0; sync_dur[i] = y_e[y] - y_s[y]
        C = CTX.get(t)
        if C:
            k = int(np.searchsorted(CTXS[t], la, "right")) - 1
            enc = [C[z] for z in range(k, max(k - 48, -1), -1) if C[z][0] <= la <= C[z][1]]
            enc.sort()
            ctx[i] = ">".join(c[2][2:] if c[2].startswith("F|") else c[2] for c in enc[-3:])
        O = OS.get(t)
        if O is not None:
            o_s, o_e, o_n, o_mx = O
            k = int(np.searchsorted(o_s, la, "left")) - 1
            bd, bn = 0, -1
            z = k
            while z >= 0 and (o_e[z] > g0 or o_mx[z] > g0 - o_s[z]) and k - z < 64:
                ov = min(int(o_e[z]), la) - max(int(o_s[z]), g0)
                if ov > bd:
                    bd, bn = ov, int(o_n[z])
                if o_s[z] < g0 - 50_000_000:
                    break
                z -= 1
            if bn >= 0:
                osn[i] = bn; osd[i] = bd
    log("host context done for", len(want), "gaps")
    # ---------------------------------------------------------------- per kind2: steps and wall (8-rank mean per step)
    kst = {}
    for k in K2[:-1]:
        m = np.array([x == k for x in st_k2]) & st_in & (st_rank >= 0)
        n_inst = int(m.sum()); nw = np.isfinite(step_wall[m])
        kst[k] = {"step_inst": n_inst, "ranks": int(len(set(st_rank[m].tolist()))), "wall_ms": float(np.nanmean(step_wall[m])) / 1e6 if nw.any() else float("nan"),
                  "bs_mean": float(st_bs[m].mean()) if n_inst else float("nan")}
    kst["none"] = {"step_inst": 0, "ranks": len(devs), "wall_ms": float("nan"), "bs_mean": float("nan")}
    nrank = max(1, len(devs))

    def per_step(k2):
        return max(1, kst[k2]["step_inst"]) if k2 != "none" else max(1, sum(v["step_inst"] for v in kst.values()))
    # gap_steps.csv: per kind2 totals
    with open(os.path.join(out, "gap_steps.csv"), "w") as f:
        w_ = csv.writer(f)
        w_.writerow(["kind2", "steps_8rank", "bs_mean", "wall_ms", "idle_us_per_step", "idle_share", "graph_us", "host_us", "dep_us", "unk_us",
                     "launch_us", "bnd_us", "n_gaps_per_step", "n_ge10us_per_step"])
        for k in K2:
            m = gk2 == k2i[k]; ps_ = per_step(k)
            tot = gap[m].sum() / ps_ / 1e3
            wl = kst[k]["wall_ms"]
            w_.writerow([k, round(kst[k]["step_inst"] / nrank, 1), round(kst[k]["bs_mean"], 2), round(wl, 4), round(tot, 2),
                         round(tot / 1e3 / wl, 5) if wl == wl and wl > 0 else ""] +
                        [round(gap[m & (cls == c)].sum() / ps_ / 1e3, 2) for c in range(len(CLS))] +
                        [round(gap[m & (bnd == 1)].sum() / ps_ / 1e3, 2), round(m.sum() / ps_, 2), round((m & (gap >= 10_000)).sum() / ps_, 2)])
    # gap_class.csv
    with open(os.path.join(out, "gap_class.csv"), "w") as f:
        w_ = csv.writer(f)
        w_.writerow(["kind2", "cls", "bnd", "bucket", "n_per_step", "us_per_step", "share_of_wall"])
        for k in K2:
            m0 = gk2 == k2i[k]; ps_ = per_step(k); wl = kst[k]["wall_ms"]
            for c in range(len(CLS)):
                for b in (0, 1):
                    for lo, hi, bl in BUCKETS:
                        m = m0 & (cls == c) & (bnd == b) & (gap >= lo) & (gap < hi)
                        if not m.any():
                            continue
                        us = gap[m].sum() / ps_ / 1e3
                        w_.writerow([k, CLS[c], b, bl, round(m.sum() / ps_, 3), round(us, 3), round(us / 1e3 / wl, 6) if wl == wl and wl > 0 else ""])
    # gap_pairs.csv: kind2 x cls x bnd x prev x next
    pn, nn = kn[ap], kn[an]
    key = np.stack([gk2, cls, bnd.astype(np.int64), pn, nn], 1)
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    tot = np.bincount(inv, weights=gap.astype(np.float64), minlength=len(uk))
    rows = []
    order = np.argsort(inv, kind="stable"); bounds = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(uk)))]
    for u in range(len(uk)):
        k2 = K2[uk[u, 0]]; ps_ = per_step(k2); us = tot[u] / ps_ / 1e3
        if us < 0.2 and not (uk[u, 1] == 1 and us >= 0.05):
            continue
        idx = order[bounds[u]:bounds[u + 1]]
        g_ = gap[idx]
        wl = kst[k2]["wall_ms"]

        def mode(arr, fn):
            arr = [x for x in arr if x not in (-1, "")]
            if not arr:
                return "", ""
            c_ = collections.Counter(arr).most_common(1)[0]
            return fn(c_[0]), round(c_[1] / len(idx), 3)
        ctx_m = mode(ctx[idx].tolist(), str)
        sy_m = mode(sync_n[idx].tolist(), lambda n: rname.get(int(n), "?"))
        pa_m = mode(papi_n[idx].tolist(), lambda n: rname.get(int(n), "?"))
        na_m = mode(a_apin[an[idx]].tolist(), lambda n: rname.get(int(n), "?"))
        os_m = mode(osn[idx].tolist(), lambda n: S.get(int(n), "?"))
        lg = lag[idx]; lg = lg[lg > np.iinfo(np.int64).min]
        ad = (a_api_e - a_api_s)[an[idx]][ari[an[idx]] >= 0]
        rows.append([k2, CLS[uk[u, 1]], int(uk[u, 2]), aname(uk[u, 3]), aname(uk[u, 4]), len(idx), round(len(idx) / ps_, 3), round(us, 3),
                     round(us / 1e3 / wl, 6) if wl == wl and wl > 0 else "", round(q(g_, 50) / 1e3, 2), round(q(g_, 90) / 1e3, 2),
                     round(q(lg, 50) / 1e3, 2), round(q(ad, 50) / 1e3, 2), round(q(ad, 90) / 1e3, 2), na_m[0], na_m[1], ctx_m[0], ctx_m[1], sy_m[0], sy_m[1],
                     round(float(np.nanmedian(sync_ret[idx])) / 1e3, 2) if np.isfinite(sync_ret[idx]).any() else "",
                     pa_m[0], pa_m[1], round(float(np.nanmedian(host_cpu[idx])) / 1e3, 2) if np.isfinite(host_cpu[idx]).any() else "",
                     os_m[0], os_m[1], len(set(grk[idx].tolist())), int(np.median(st_bs[stp[idx][stp[idx] >= 0]])) if (stp[idx] >= 0).any() else ""])
    rows.sort(key=lambda r: -r[7])
    with open(os.path.join(out, "gap_pairs.csv"), "w") as f:
        w_ = csv.writer(f)
        w_.writerow(["kind2", "cls", "bnd", "prev", "next", "n", "n_per_step", "us_per_step", "share_of_wall", "gap_p50_us", "gap_p90_us",
                     "lag_p50_us", "api_dur_p50_us", "api_dur_p90_us", "next_api", "next_api_share", "ctx", "ctx_share", "sync", "sync_share", "sync_ret_p50_us", "prev_api",
                     "prev_api_share", "host_cpu_p50_us", "osrt", "osrt_share", "ranks", "bs_p50"])
        w_.writerows(rows)
    # gap_ctx.csv: host / launch gaps by kind2 x NVTX chain at the late launch (outer>inner, last 3 levels)
    CT = collections.defaultdict(lambda: [0, 0.0])
    for i in np.flatnonzero((cls == 1) | (cls == 4)).tolist():
        z = CT[(K2[gk2[i]], CLS[cls[i]], ctx[i] or "-")]; z[0] += 1; z[1] += gap[i]
    with open(os.path.join(out, "gap_ctx.csv"), "w") as f:
        w_ = csv.writer(f)
        w_.writerow(["kind2", "cls", "ctx", "n_per_step", "us_per_step", "share_of_wall"])
        for (k2, c_, cx), (n_, g_) in sorted(CT.items(), key=lambda x: -x[1][1]):
            ps_ = per_step(k2); us = g_ / ps_ / 1e3; wl = kst[k2]["wall_ms"]
            w_.writerow([k2, c_, cx, round(n_ / ps_, 3), round(us, 3), round(us / 1e3 / wl, 6) if wl == wl and wl > 0 else ""])
    # gap_kern.csv: kernel time per kind2 x kernel name (8-rank mean per step), steps inside the measured window only
    ast = a_step >= 0
    ast[ast] = st_in[a_step[ast]]
    KK = collections.defaultdict(lambda: [0, 0])
    sel = np.flatnonzero(ast)
    for st_, n_, du in zip(a_step[sel].tolist(), kn[sel].tolist(), (ke - ks)[sel].tolist()):
        z = KK[(st_k2[st_], n_)]; z[0] += 1; z[1] += du
    with open(os.path.join(out, "gap_kern.csv"), "w") as f:
        w_ = csv.writer(f)
        w_.writerow(["kind2", "kernel", "n_per_step", "us_per_step", "us_mean"])
        for (k2, n_), (c_, du) in sorted(KK.items(), key=lambda x: -x[1][1]):
            ps_ = per_step(k2)
            if du / ps_ / 1e3 < 0.5:
                continue
            w_.writerow([k2, aname(n_), round(c_ / ps_, 3), round(du / ps_ / 1e3, 2), round(du / max(c_, 1) / 1e3, 3)])
    # gap_kstep.csv: per step instance inside the measured window, time of kernels whose name contains a GAP_KSTEP pattern (default "barrier"), for the standard error
    try:
        pats = [p for p in os.environ.get("GAP_KSTEP", "barrier").split(",") if p]
        hit = {n_: [p for p in pats if p in aname(n_)] for n_ in set(kn[sel].tolist())}
        KS = {}
        for st_, n_, du in zip(a_step[sel].tolist(), kn[sel].tolist(), (ke - ks)[sel].tolist()):
            for p in hit[n_]:
                z = KS.setdefault((st_, p), [0, 0]); z[0] += 1; z[1] += du
        ordn = np.zeros(len(st_s0), np.int64)
        for r in set(st_rank.tolist()):
            ix = np.flatnonzero(st_rank == r); ordn[ix[np.argsort(st_s0[ix], kind="stable")]] = np.arange(len(ix))
        with open(os.path.join(out, "gap_kstep.csv"), "w") as f:
            w_ = csv.writer(f); w_.writerow(["step", "rank", "ord", "kind2", "t_ms", "pat", "n", "us"])
            for i in np.flatnonzero(st_in & (st_rank >= 0)).tolist():
                for p in pats:
                    c_, du = KS.get((i, p), (0, 0))
                    w_.writerow([i, int(st_rank[i]), int(ordn[i]), st_k2[i], round((int(st_s0[i]) - lo_ns) / 1e6, 3), p, c_, round(du / 1e3, 3)])
    except Exception as e_:
        log("gap_kstep failed:", repr(e_))
    # gap_sync.csv: sync-type runtime calls on step threads, per kind2: calls, duration, GPU idle overlapped
    srows = []
    idle_cum = {}
    for d in devs:
        m = grk == d
        a_, b_ = gs[m], ge[m]
        o = np.argsort(a_); a_, b_ = a_[o], b_[o]
        idle_cum[d] = (a_, b_, np.r_[0, np.cumsum(b_ - a_)])

    def idle_upto(d, t):
        a_, b_, c_ = idle_cum[d]
        if not len(a_):
            return np.zeros(len(t))
        i = np.searchsorted(a_, t, "right") - 1
        ic = np.maximum(i, 0)
        return np.where(i >= 0, c_[ic] + np.clip(t - a_[ic], 0, (b_ - a_)[ic]), 0)
    SY = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for gt, v in SR.items():
        d = pid_dev.get((gt >> 24) & 0xFFFFFF, -1)
        if d not in idle_cum or gt not in RT:
            continue
        r_s, r_e, r_n = RT[gt][0], RT[gt][1], RT[gt][2]
        sy = np.flatnonzero(np.isin(r_n, tab_ids))
        if not len(sy):
            continue
        s0 = np.array([x[0] for x in v], np.int64); s1 = np.array([x[1] for x in v], np.int64)
        i = np.searchsorted(s0, r_s[sy], "right") - 1
        ok = (i >= 0) & (r_s[sy] <= s1[np.maximum(i, 0)])
        sy, i = sy[ok], i[ok]
        gidx = st_tid_off[gt] + i
        inr = st_in[gidx]
        sy, gidx = sy[inr], gidx[inr]
        ov = idle_upto(d, r_e[sy]) - idle_upto(d, r_s[sy])
        for n_, du, o_, gi in zip(r_n[sy].tolist(), (r_e[sy] - r_s[sy]).tolist(), ov.tolist(), gidx.tolist()):
            z = SY[(st_k2[gi], n_)]; z[0] += 1; z[1] += du; z[2] += o_
    for (k2, n_), (c_, du, o_) in SY.items():
        ps_ = per_step(k2)
        srows.append([k2, rname.get(n_, "?"), round(c_ / ps_, 3), round(du / max(c_, 1) / 1e3, 2), round(du / ps_ / 1e3, 2), round(o_ / ps_ / 1e3, 2)])
    srows.sort(key=lambda r: (r[0], -r[5]))
    with open(os.path.join(out, "gap_sync.csv"), "w") as f:
        w_ = csv.writer(f)
        w_.writerow(["kind2", "api", "calls_per_step", "dur_us_mean", "dur_us_per_step", "gpu_idle_overlap_us_per_step"])
        w_.writerows(srows)
    # gap_big.csv.gz
    bi = np.flatnonzero(gap >= big_ns)
    with gzip.open(os.path.join(out, "gap_big.csv.gz"), "wt") as f:
        w_ = csv.writer(f)
        w_.writerow(["rank", "step", "kind2", "bs", "gs_ns", "gap_us", "cls", "bnd", "prev", "prev_stream", "next", "next_stream", "lag_us",
                     "api_dur_us", "next_tid", "next_api", "ctx", "sync", "sync_ret_us", "sync_dur_us", "prev_api", "host_cpu_us", "osrt", "osrt_ov_us"])
        for i in bi.tolist():
            sp = int(stp[i])
            w_.writerow([int(grk[i]), sp, K2[gk2[i]], int(st_bs[sp]) if sp >= 0 else "", int(gs[i]), round(gap[i] / 1e3, 2), CLS[cls[i]], int(bnd[i]),
                         aname(kn[ap[i]]), int(kstm[ap[i]]), aname(kn[an[i]]), int(kstm[an[i]]),
                         round(lag[i] / 1e3, 2) if lag[i] > np.iinfo(np.int64).min else "",
                         round((a_api_e[an[i]] - a_api_s[an[i]]) / 1e3, 2) if ari[an[i]] >= 0 else "", int(a_tid[an[i]]), rname.get(int(a_apin[an[i]]), ""), ctx[i],
                         rname.get(int(sync_n[i]), "") if sync_n[i] >= 0 else "", round(sync_ret[i] / 1e3, 2) if sync_ret[i] == sync_ret[i] else "",
                         round(sync_dur[i] / 1e3, 2) if sync_dur[i] == sync_dur[i] else "", rname.get(int(papi_n[i]), "") if papi_n[i] >= 0 else "",
                         round(host_cpu[i] / 1e3, 2) if host_cpu[i] == host_cpu[i] else "", S.get(int(osn[i]), "") if osn[i] >= 0 else "",
                         round(osd[i] / 1e3, 2) if osd[i] == osd[i] else ""])
    W.update({"kinds": kst, "n_gaps": int(NG), "n_big": int(len(bi)), "big_ns": big_ns, "ranks": devs,
              "class_us_total": {CLS[c]: float(gap[cls == c].sum() / 1e3) for c in range(len(CLS))}})
    json.dump(W, open(os.path.join(out, "gap_window.json"), "w"), indent=1, default=str)
    log("done", out)


if __name__ == "__main__":
    main()
