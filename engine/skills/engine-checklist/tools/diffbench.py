#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Differential test bench: fixed inputs against one engine (SGLang /generate API), offline comparison of two engines.

  diffbench.py run --out X.json --tokenizer TOK --corpus DIR --context-len 131072 [--groups TF,TF8,FR,MT,LP,SA,SA2]
  diffbench.py cmp REF.json OTHER.json [--noise REF2.json]      REF = a baseline run; REF's TF groups vs REF2's TF8
                                                                groups give the noise floor (REF2 is usually REF itself)

Inputs are token sequences cut from a corpus directory (identical on every engine, no dependence on a recorded run).
Groups:
  TF   teacher-forced: L + 8 tokens at each boundary length L (see bounds()); input top-K logprobs over the last 40 positions
       (prefill / extend numerics, chunk and kernel thresholds). One request at a time, cache flushed before each.
  TF8  the same requests 8 at a time: on the reference engine this is the noise floor from a DIFFERENT BATCHING.
  FR   free-run greedy from the first L tokens, up to 16 new tokens: with output logprobs and without (engines may switch
       paths on logprobs, e.g. SGLang v0.5.23 does not mix such a batch into a prefill step): KL over the common prefix, id agreement.
  MT   max_new_tokens 1 / 2 / 8 / 9 (around one speculative block) on short and medium prompts, with and without logprobs.
  LP   logprob options on one prompt: logprob_start_len x top_logprobs_num, token_ids_logprob.
  SA   sampling options (temperature / top_p / top_k / min_p / penalties / seed / n=2 / logit_bias / regex / json_schema /
       stop_token_ids / min_new_tokens), alone and all at once next to greedy decodes and a long prefill (mixed steps,
       batch-level fallbacks of greedy-only fast paths).
  SA2  8 greedy decodes running while guarded requests join one at a time; per-request INVARIANTS instead of bitwise
       (banned token absent, JSON parses, exact length, stop honoured), plus one hidden-states request.

cmp: per item, status / finish reason, input-logprob KL (coarse tail-bucket KL, a lower bound), output KL over the common
prefix, id agreement, invariants. Flags an item when its max KL exceeds the noise floor's max (or --flag-floor).
An incomparable payload is a difference too: when both sides answered 200, an item whose input-logprob rows are
missing, truncated or empty, or whose output logprobs appear on one side only, is flagged (in_top / out_top)
instead of printing no KL and exiting 0.
For a flagged single position: check the reference's top-2 gap (near-tie) and per-TP-vocab-shard logprob bias before
calling it a bug (reference/lossless-validation.md §3.4).
cmp exit code: 0 = no flagged and no missing items; 1 = something flagged or an item of REF is missing in OTHER (or
OTHER has items REF lacks); 2 = empty / unreadable input. Exit 1 means "look at it", not "bug": near-ties also flag.
"""
import argparse
import asyncio
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kllib  # noqa: E402


def bounds(cap, chunks=(16384, 32768), window=2048, draft=8):
    """Boundary lengths: small sizes, every power of two +-1, chunk and window sizes +-1, and the context limit region where
    a speculative verify of `draft` tokens crosses the cap."""
    s = {1, 2, 7, 8, 9, 15, 16, 17, 100000}
    p = 32
    while p <= cap:
        s |= {p - 1, p, p + 1}
        p *= 2
    for c in (*chunks, window):
        s |= {c - 1, c, c + 1}
    s |= {cap - 22, cap - 12, cap - draft - 1, cap - draft, cap - draft + 1}
    return sorted(x for x in s if 0 < x < cap)


def lps(rows):
    return [[(t[1], round(t[0], 6)) for t in (r or [])] for r in (rows or [])]


async def post(s, url, path, body, timeout=1800):
    import aiohttp

    t0 = time.time()
    try:
        async with s.post(url + path, json=body, timeout=aiohttp.ClientTimeout(total=timeout)) as r:
            txt = await r.text()
            if r.status != 200:
                return None, {"status": r.status, "error": txt[:300], "sec": round(time.time() - t0, 2)}
            return json.loads(txt), {"status": 200, "sec": round(time.time() - t0, 2)}
    except Exception as e:  # noqa: BLE001
        return None, {"status": -1, "error": f"{type(e).__name__}: {e}"[:300], "sec": round(time.time() - t0, 2)}


def unpack(js, meta, start):
    m = js.get("meta_info", {})
    meta.update(out_ids=js.get("output_ids"), finish=m.get("finish_reason"), prompt_tokens=m.get("prompt_tokens"),
                text=(js.get("text") or "")[:300])
    if "output_top_logprobs" in m:
        meta["out_top"] = lps(m.get("output_top_logprobs"))
    if start is not None and start >= 0 and "input_top_logprobs" in m:
        meta["in_top"] = lps(m.get("input_top_logprobs"))
    if "output_token_ids_logprobs" in m:
        meta["out_tid"] = m.get("output_token_ids_logprobs")
    if "input_token_ids_logprobs" in m:
        meta["in_tid"] = (m.get("input_token_ids_logprobs") or [])[-8:]
    return meta


def corpus_ids(tok, root, n, seed, ext):
    import random

    files = []
    for d, _, fs in os.walk(root):
        files += [os.path.join(d, f) for f in fs if f.endswith(ext)]
    files.sort()
    random.Random(seed).shuffle(files)
    ids = []
    for f in files:
        ids += tok.encode(open(f, errors="replace").read(), add_special_tokens=False)
        if len(ids) >= n:
            return ids[:n]
    raise RuntimeError(f"corpus too small: {len(ids)} < {n} tokens")


async def run(a):
    import aiohttp
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    cap = a.context_len
    B = bounds(cap, tuple(int(x) for x in a.chunks.split(",")), a.window, a.draft)
    text = corpus_ids(tok, a.corpus, max(cap + 10000, a.offset + a.long_prefill + 100000), a.seed, a.ext)
    G = set(a.groups.split(","))
    res = {"_meta": {"groups": sorted(G), "bounds": B, "t0": time.time()}}
    url = a.url

    def save():
        tmp = a.out + ".tmp"
        json.dump(res, open(tmp, "w"))
        os.replace(tmp, a.out)

    def put(k, v):
        res[k] = v
        save()
        err = ("ERR " + v["error"][:150]) if v.get("error") else ""
        print(f"[db] {k}: {v.get('status')} {v.get('sec')}s in {v.get('in')} out {len(v.get('out_ids') or [])} {err}", flush=True)

    async with aiohttp.ClientSession() as s:
        async def gen(ids, n, sp=None, lp=True, start=-1, topk=20, extra=None):
            p = {"max_new_tokens": n, "temperature": 0.0, "ignore_eos": True}
            p.update(sp or {})
            body = {"input_ids": ids, "sampling_params": p}
            if lp:
                body.update(return_logprob=True, logprob_start_len=start, top_logprobs_num=topk)
            body.update(extra or {})
            js, meta = await post(s, url, "/generate", body)
            meta["in"] = len(ids)
            if js is None:
                return meta
            if isinstance(js, list):  # n > 1
                return {**meta, "choices": [unpack(j, {}, start) for j in js]}
            return unpack(js, meta, start)

        async def flush():
            async with s.post(url + "/flush_cache") as r:
                await r.text()

        async def health(tag):
            t0 = time.time()
            try:
                async with s.get(url + "/health_generate", timeout=aiohttp.ClientTimeout(total=300)) as r:
                    st = r.status
            except Exception as e:  # noqa: BLE001
                st = type(e).__name__
            res[f"health_{tag}"] = {"status": st, "sec": round(time.time() - t0, 2)}
            print(f"[db] health {tag}: {st}", flush=True)
            save()

        def tf_case(L):
            seq = text[: min(L + 8, cap - 1)]
            return seq, max(0, len(seq) - 40)

        if "TF" in G:
            for L in B:
                await flush()
                seq, st = tf_case(L)
                put(f"TF.{L}", await gen(seq, 1, start=st, topk=a.topk))
            await health("TF")
        if "TF8" in G:
            await flush()
            sem = asyncio.Semaphore(8)

            async def one(L):
                async with sem:
                    seq, st = tf_case(L)
                    return L, await gen(seq, 1, start=st, topk=a.topk)

            for L, v in await asyncio.gather(*(one(L) for L in B if L <= a.tf8_max)):
                put(f"TF8.{L}", v)
            await health("TF8")
        if "FR" in G:
            for L in B:
                await flush()
                n = max(1, min(16, cap - L))
                put(f"FR.{L}", await gen(text[:L], n, topk=a.topk))
                put(f"FR.{L}_nolp", await gen(text[:L], n, lp=False))
            await health("FR")
        o = a.offset  # region of the corpus used by the short groups (disjoint from the TF prefixes is not required)
        if "MT" in G:
            await flush()
            for L in (9, 1000):
                for n in (1, 2, a.draft, a.draft + 1):
                    put(f"MT.L{L}_n{n}", await gen(text[o : o + L], n))
                    put(f"MT.L{L}_n{n}_nolp", await gen(text[o : o + L], n, lp=False))
            await health("MT")
        if "LP" in G:
            await flush()
            ids = text[o + 10000 : o + 13000]
            for st, k in ((0, 20), (1, 5), (1500, 1), (2999, 20), (-1, 20), (0, 0), (1500, 0)):
                put(f"LP.s{st}_k{k}", await gen(ids, 8, start=st, topk=k))
            tids = [ids[-1], 100, 2000, 30000]
            put("LP.tid_s2990", await gen(ids, 8, start=2990, topk=5, extra={"token_ids_logprob": tids}))
            await health("LP")
        if "SA" in G:
            await flush()
            ids = text[o + 20000 : o + 22000]
            t_yes = tok.encode(" yes", add_special_tokens=False)[0]
            t_nl = tok.encode("\n", add_special_tokens=False)[0]
            cfgs = {
                "temp07_seed": {"temperature": 0.7, "sampling_seed": 1},
                "top_p": {"temperature": 1.0, "top_p": 0.9, "sampling_seed": 2},
                "top_k": {"temperature": 1.0, "top_k": 20, "sampling_seed": 3},
                "min_p": {"temperature": 1.0, "min_p": 0.1, "sampling_seed": 4},
                "freq_pen": {"temperature": 0.0, "frequency_penalty": 1.0},
                "pres_pen": {"temperature": 0.0, "presence_penalty": 1.0},
                "rep_pen": {"temperature": 0.0, "repetition_penalty": 1.3},
                "n2": {"temperature": 0.8, "n": 2, "sampling_seed": 5},
                "logit_bias": {"temperature": 0.0, "logit_bias": {str(t_yes): 8.0}},
                "regex": {"temperature": 0.0, "regex": "(yes|no)[.]", "ignore_eos": False},
                "json": {"temperature": 0.0, "json_schema": json.dumps({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}), "ignore_eos": False},
                "stop_tid": {"temperature": 0.0, "stop_token_ids": [t_nl], "ignore_eos": False},
                "min_new": {"temperature": 0.0, "min_new_tokens": 24, "ignore_eos": False},
            }
            for k, sp in cfgs.items():
                put(f"SA.{k}", await gen(ids, 32, sp=sp, topk=5))
            # the same, all at once next to greedy decodes and a long prefill (mixed steps, batch-level fallbacks)
            tasks = {f"SAmix.{k}": asyncio.create_task(gen(ids, 32, sp=sp, topk=5)) for k, sp in cfgs.items()}
            tasks.update({f"SAmix.greedy{i}": asyncio.create_task(gen(text[o + 30000 + 3000 * i : o + 32000 + 3000 * i], 64, lp=False)) for i in range(4)})
            await asyncio.sleep(0.5)
            tasks["SAmix.prefill_long"] = asyncio.create_task(gen(text[o + 45000 : o + 45000 + a.long_prefill], 16))
            for k, t in tasks.items():
                put(k, await t)
            await health("SA")
        if "SA2" in G:
            await flush()
            t_nl = tok.encode("\n", add_special_tokens=False)[0]
            greedy = {f"SA2.greedy{i}": asyncio.create_task(gen(text[o + 60000 + 2500 * i : o + 62000 + 2500 * i], 200, lp=False)) for i in range(8)}
            await asyncio.sleep(1.0)
            ids = text[o + 90000 : o + 91500]
            plan = [("temp08", {"temperature": 0.8, "sampling_seed": 11}, 30), ("freq", {"temperature": 0.0, "frequency_penalty": 0.5}, 30),
                    ("min_new40", {"temperature": 0.0, "min_new_tokens": 40, "ignore_eos": False}, 40),
                    ("ban_nl", {"temperature": 0.0, "logit_bias": {str(t_nl): -100.0}}, 40),
                    ("json", {"temperature": 0.0, "json_schema": json.dumps({"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}), "ignore_eos": False}, 48),
                    ("stop_nl_n3", {"temperature": 0.0, "stop": ["\n"], "ignore_eos": False}, 3), ("stop_tid", {"temperature": 0.0, "stop_token_ids": [t_nl], "ignore_eos": False}, 40),
                    ("max2", {"temperature": 0.0}, 2), ("lp_join", {"temperature": 0.0}, 16)]
            for k, sp, n in plan:
                v = await gen(ids, n, sp=sp, lp=(k == "lp_join"), topk=5)
                o_, t = v.get("out_ids") or [], v.get("text") or ""
                inv = {"status": v.get("status") == 200}
                if k == "min_new40":
                    inv["len_40"] = len(o_) == 40
                if k == "ban_nl":
                    inv["no_nl"] = t_nl not in o_
                if k == "json":
                    try:
                        inv["json_ok"] = isinstance(json.loads(t)["x"], int)
                    except Exception:  # noqa: BLE001
                        inv["json_ok"] = False
                if k in ("max2", "stop_nl_n3"):
                    inv["len_le"] = len(o_) <= n
                if k == "stop_tid":
                    inv["stops_at_nl"] = (o_[-1] == t_nl) if (v.get("finish") or {}).get("type") == "stop" and o_ else len(o_) == n
                v["inv"] = inv
                put(f"SA2.{k}", v)
            hs = await gen(ids, 8, extra={"return_hidden_states": True})
            hs.pop("out_top", None)
            put("SA2.hidden_states", hs)
            for k, t in greedy.items():
                put(k, await t)
            await health("SA2")
    res["_meta"]["t1"] = time.time()
    save()
    print(f"[db] done -> {a.out}", flush=True)


def tf_stats(r, o):
    a, b = (r or {}).get("in_top") or [], (o or {}).get("in_top") or []
    ks = [x for x in (kllib.kl_tail(p, q) for p, q in zip(a, b)) if x is not None]
    d1 = [kllib.top1_dlp(p, q) for p, q in zip(a, b) if p and q]
    t1 = [p[0][0] == q[0][0] for p, q in zip(a, b) if p and q]
    if not ks:
        return None
    exact = [v for v, is_bound in d1 if not is_bound]
    return {"n": len(ks), "mean": sum(ks) / len(ks), "max": max(ks),
            "top1_dlp_max": max(exact) if exact else None, "top1_absent": sum(b_ for _, b_ in d1),
            "top1_agree": sum(t1) / len(t1)}


def _load(path, what):
    """Run file as an object. The docstring promises exit 2 for unreadable input, which a bare json.load(open(...))
    cannot deliver: an OSError or a JSONDecodeError escapes as a traceback and exit 1."""
    try:
        with open(path, encoding="utf-8") as f:
            js = json.load(f)
    except (OSError, ValueError) as exc:
        print(f"[cmp] ERROR unreadable {what} {path}: {type(exc).__name__}: {exc}")
        sys.exit(2)
    if not isinstance(js, dict):
        print(f"[cmp] ERROR {what} {path} is not a run object")
        sys.exit(2)
    return js


def cmp(a):
    R, O = _load(a.ref, "ref"), _load(a.other, "other")
    items = [k for k in R if not k.startswith("_") and not k.startswith("health")]
    if not items:
        print(f"[cmp] ERROR no items in {a.ref}")
        sys.exit(2)
    n_flag = n_missing = 0
    extra = [k for k in O if not k.startswith("_") and not k.startswith("health") and k not in R]
    N = _load(a.noise, "noise") if a.noise else None
    noise = []
    if N:
        for k in R:
            if k.startswith("TF.") and ("TF8." + k[3:]) in N:
                st = tf_stats(R[k], N["TF8." + k[3:]])
                if st:
                    noise.append(st["max"])
        noise.sort()
        if noise:
            print(f"[noise] reference TF (one at a time) vs reference TF8 (8 at a time): {len(noise)} cases, per-case max KL: "
                  f"median {noise[len(noise) // 2]:.3e} max {noise[-1]:.3e}")
    lim = max(noise[-1] if noise else 0.0, a.flag_floor)
    print(f"[cmp] {a.other} vs {a.ref} (flag: per-case max KL > {lim:.3e}, or status / finish / invariant mismatch)")
    for k in R:
        if k.startswith("_") or k.startswith("health"):
            if k.startswith("health"):
                print(f"{k:24s} {R[k].get('status')} | {(O.get(k) or {}).get('status')}")
            continue
        r, o = R[k], O.get(k)
        if o is None:
            print(f"{k:24s} missing in other   <<< missing")
            n_missing += 1
            continue
        flag = []
        if r.get("status") != o.get("status"):
            flag.append(f"status {r.get('status')}/{o.get('status')}")
        fr, fo = (r.get("finish") or {}), (o.get("finish") or {})
        if isinstance(fr, dict) and isinstance(fo, dict) and fr.get("type") != fo.get("type"):
            flag.append(f"finish {fr.get('type')}/{fo.get('type')}")
        line = f"{k:24s} st {r.get('status')}/{o.get('status')}"
        ok200 = r.get("status") == o.get("status") == 200
        ia, ib = r.get("in_top") or [], o.get("in_top") or []
        st = tf_stats(r, o)
        if st:
            d = st["top1_dlp_max"]
            line += (f" inKL[{st['n']}/{len(ia)}] mean {st['mean']:.2e} max {st['max']:.2e} top1 {st['top1_agree']:.2f}"
                     f" |dlp1| {'-' if d is None else f'{d:.2e}'} (top1 absent in other's top-K: {st['top1_absent']})")
            if st["max"] > lim:
                flag.append("inKL")
            if ok200 and (len(ia) != len(ib) or st["n"] < len(ia)):
                flag.append(f"in_top ref {len(ia)} rows / other {len(ib)}, {st['n']} comparable")
        elif ok200 and (ia or ib):
            line += f" inKL none (ref {len(ia)} rows / other {len(ib)})"
            flag.append(f"in_top ref {len(ia)} rows / other {len(ib)}, none comparable")
        ra, oa = r.get("out_top"), o.get("out_top")
        ri, oi = r.get("out_ids") or [], o.get("out_ids") or []
        n = 0
        while n < min(len(ri), len(oi)) and ri[n] == oi[n]:
            n += 1
        if ra and oa:
            ks = [x for x in (kllib.kl_tail(p, q) for p, q in zip(ra[: n + 1], oa[: n + 1])) if x is not None]
            if ks:
                line += f" outKL[{len(ks)}] mean {sum(ks) / len(ks):.2e} max {max(ks):.2e}"
                if max(ks) > max(lim, 0.5):
                    flag.append("outKL")
        elif ok200 and bool(ra) != bool(oa):
            flag.append(f"out_top ref {len(ra or [])} rows / other {len(oa or [])}")
        if ri or oi:
            line += f" ids {n}/{min(len(ri), len(oi))} len {len(ri)}/{len(oi)}"
        if "choices" in r or "choices" in o:
            line += f" choices {len(r.get('choices') or [])}/{len(o.get('choices') or [])}"
        if k.endswith(("regex", "json")):
            line += f" text {r.get('text')!r:.40} | {o.get('text')!r:.40}"
        if "inv" in r or "inv" in o:
            line += f" inv {r.get('inv')} | {o.get('inv')}"
            if o.get("inv") and not all(o["inv"].values()):
                flag.append("invariant")
        if o.get("error"):
            line += f" ERR {o['error'][:100]}"
        print(line + (f"   <<< {', '.join(flag)}" if flag else ""))
        n_flag += bool(flag)
    if extra:
        print(f"[cmp] {len(extra)} items of OTHER not in REF (first {extra[:3]})")
    print(f"[cmp] {len(items)} items, {n_flag} flagged, {n_missing} missing in other, {len(extra)} extra in other")
    sys.exit(1 if (n_flag or n_missing or extra) else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--url", default="http://127.0.0.1:30000")
    r.add_argument("--groups", default="TF,TF8,FR,MT,LP,SA,SA2")
    r.add_argument("--tokenizer", required=True)
    r.add_argument("--corpus", required=True, help="directory of text files (identical on every machine)")
    r.add_argument("--ext", default=".py", help="corpus file suffix")
    r.add_argument("--seed", type=int, default=7171)
    r.add_argument("--context-len", type=int, required=True)
    r.add_argument("--chunks", default="16384,32768", help="chunked-prefill sizes whose +-1 boundaries to test")
    r.add_argument("--window", type=int, default=2048, help="sliding-window size (0: none)")
    r.add_argument("--draft", type=int, default=8, help="speculative tokens per verify")
    r.add_argument("--topk", type=int, default=20)
    r.add_argument("--tf8-max", type=int, default=65536, help="longest TF8 case (8 at a time must fit the KV pool)")
    r.add_argument("--offset", type=int, default=20000, help="corpus offset for the MT / LP / SA groups")
    r.add_argument("--long-prefill", type=int, default=20000)
    c = sub.add_parser("cmp")
    c.add_argument("ref")
    c.add_argument("other")
    c.add_argument("--noise")
    c.add_argument("--flag-floor", type=float, default=0.05)
    a = ap.parse_args()
    asyncio.run(run(a)) if a.cmd == "run" else cmp(a)
