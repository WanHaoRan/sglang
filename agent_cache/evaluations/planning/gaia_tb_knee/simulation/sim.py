#!/usr/bin/env python3
"""Discrete-event simulation of one SGLang server running `unified` (frozen/engine_main1f68_20261201) on one H200, under
the replay client of scripts/replay_programs.py in arrival mode with a slot cap. CPU only; nothing here touches a GPU.

    python3 -B sim.py --model 14B --trace gaia --cap 32 --rate 1.5 --trees 192 --duration 2400 [--window 900-3000]

Client (as replay_programs.py, arrival mode, recipe none):
  - sessions: the trace's trees after load_trees (peak prompt + output over 131,072 dropped, random.Random("0:order")
    shuffle), the first K; every session is one stream.
  - arrivals: random.Random("<seed>:arrivals").expovariate(rate) increments, the first at t = 0; none at or after the
    wall cap. A session takes one of N slots first come first served and holds it from its first request to its last
    reply; a freed slot goes at once to the next waiting session.
  - a request is sent `wait` seconds (x 1, capped at 1,200 s) after the previous reply's last token reached the client
    (the first request at once); nothing is sent at or after the wall cap (the session then ends and frees its slot).
  - prompts: (keep + len(new)) x 16 + tail tokens; output forced to "out" tokens.

Server (the engine's scheduler, modelled):
  - The requests a scheduling pass sees: those sent before the start of the step that just ended (the overlap scheduler
    forms batch j+1 while batch j runs), or at once when the server is idle.
  - Admission, first come first served, prefill first: the queue head is admitted while
        (P - a) + o + 64 < POOL - L - reserve
    (PrefillAdder.add_one_req / PrefillBudget.check_prefill: the request's own cached prefix is pinned during the check,
    so the condition does not depend on where that prefix sits), with P its prompt, a the part of it shared with
    requests holding KV now (cross-session prefixes: radix sharing at page granularity), L the distinct tokens held by
    running, held and chunked requests, and reserve = sum over them of (o - generated) x new_token_ratio plus (o + 64)
    for each request already admitted in this pass. new_token_ratio starts at 0.7, falls 0.001 a decode step to 0.098
    and returns to 0.7 when the server idles (NewTokenRatioTracker). At most 64 requests run. A head that does not fit
    blocks the queue (the adder stops at NO_TOKEN).
  - Prefill: a batch takes up to 8,192 new tokens (chunked prefill); a request whose uncached part exceeds what is left
    is cut at a page boundary and continues in the next batches (each chunk is a batch; decoding waits: mixed chunks
    off). Batch time p0 + sum over its requests of p1 n + p2 n (c + n/2) (+ exposed host-load time), c the context
    before the chunk. A request's first token comes at the end of its last chunk.
  - Cache: perfect, as the client's ideal_cached: a request's cached prefix is its own session's previous prompt
    (keep x 16) or a prefix shared with any request completed earlier or holding KV now (same scope), rounded down to a
    64-token page. Uncached n = P - cached (>= 1).
  - Where the cached prefix sits: on the GPU if it is held by a running request or still in the session's GPU entry,
    else in host memory (write-through: host always has it; the simulation has no host capacity and no SSD). Idle
    sessions' entries are evicted when an allocation needs room: outputs, tails and unmatched leftovers first, then the
    useful prefixes of the sessions whose next request is furthest away (return_chance with next-turn hints).
  - Host loads: a batch loading >= 8,192 tokens while requests decode is held (SGLANG_HICACHE_PREFILL_LOAD_HOLD_STEPS
    16) until the copy (a + b x tokens) lands or 16 more decode steps ran; no other batch forms meanwhile. A smaller
    load stalls the prefill by what the copy outlasts the compute.
  - Decode step: every running request gains one token; time T(B, K) with K = rK x the sum over running requests of
    (P + tokens generated) (the attention reads each request's whole context). A request holds P + (o - 1) tokens of
    KV when its last token comes.
  - Retraction: if a decode step's B new tokens do not fit (free + evictable), the request with the fewest generated
    tokens (then the longest prompt) is retracted to the queue's head; new_token_ratio becomes
    (generated + 20 B) / sum o of those left (retract_decode).
Measurement: as evaluations/scripts/closed_loop.py (full-slot window from the once-a-minute lanes records, + settle, to
the last full record and at most duration - 600 s) or a fixed window; requests counted by send time. A "Decode line"
(B, held tokens, summed KV) is recorded every 40 decode steps, as the server logs it.
"""
from __future__ import annotations

import argparse
import heapq
import json
import os
import pickle
import random
import sys
import time
import types
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
AC = "/home/wanhr/sglang/agent_cache"
TRACES = {
    "swebench": AC + "/data/eval/freeinference_swebench.programs.jsonl.gz",
    "gaia": AC + "/data/eval/openhands_gaia.programs.jsonl.gz",
    "tb": AC + "/data/eval/terminal_bench.programs.jsonl.gz",
}
PAGE = 64
CHUNK = 8192
MAX_RUNNING = 64
HOLD_STEPS = 16
HOLD_MIN_LOAD = 8192
MONITOR_S = 60.0
GAP_CAP = 1200.0
MAX_CONTEXT = 131072
DECODE_LOG_INTERVAL = 40

# ----------------------------------------------------------------------------------------------------------------------
# Calibrated cost models (cal14b/result.json, cal30b/result.json; README.md gives the sources).
MODELS = {
    "14B": dict(
        name="Qwen3-14B", pool=593984, host=976576, kv_bytes=163840,
        # decode: T = d0 + d1 B + d2 K (+ de (1 - q^B)); Huber fit on 11,551 decode-only intervals of 18 runs
        d0=8.403e-3, d1=-0.0374e-3, d2=43.95e-9, de=0.0, q=0.85,
        # prefill (interval excess, unified): per batch p0, per token p1, per token-pair p2
        p0=8.35e-3, p1=42.04e-6, p2=1.420e-9,
        # h2d copy (HICACHE_EVT h2d_done at caps 24/48 and r100: ms = 4.8..6.4 + 3.4e-3 x tokens); exposed time
        # absorbed by the interval-excess prefill fit
        h2d_a=5.5e-3, h2d_b=3.4e-6, h2d_exposed=0.0,
        # K multiplier: 1 with attn_kv "sum_held", whose K (decoding plus admitted requests' summed context) reproduces
        # the Decode-line #token the fit used (check_kvariants.py); 1.027 = #token / decoding KV at saturation
        rK=1.0,
        # client TTFT constant (first token to client), fitted on r025's mean TTFT (calib_overhead.py)
        overhead=0.0113,
    ),
    "30B": dict(
        name="Qwen3-30B-A3B-Instruct-2507", pool=668096, host=1627648, kv_bytes=98304,
        d0=2.977e-3, d1=0.006e-3, d2=25.37e-9, de=4.328e-3, q=0.85,
        p0=16.72e-3, p1=11.87e-6, p2=1.347e-9,
        # h2d copy (h2d_done, 30B: ms = 1.8..2.9 + 2.45e-3 x tokens); exposed GPU time 0.104 us a host-loaded token
        h2d_a=2.5e-3, h2d_b=2.45e-6, h2d_exposed=0.104e-6,
        rK=1.0,
        overhead=0.0075,
    ),
}
DEFAULTS = dict(overlap=True, ratio_init=0.7, ratio_min=0.098, ratio_decay=0.001, retract_steps=20,
                share_pool=True, attn_kv="sum_held", evict="next_use", cross_cache=True, hold=True)


# ----------------------------------------------------------------------------------------------------------------------
# Trace preparation: the replay's own load_trees (seed order), then per request the fields the simulation needs.

def _import_replay():
    sys.modules.setdefault("aiohttp", types.ModuleType("aiohttp"))
    if AC + "/scripts" not in sys.path:
        sys.path.insert(0, AC + "/scripts")
    import replay_programs as rp  # noqa: E402
    from program_trace import materialize_blocks  # noqa: E402
    return rp, materialize_blocks


def prepare_trace(name: str, seed: int = 0) -> dict:
    """Sessions in the client's order for this seed. Per request a tuple (P, o, wait capped, keep tokens (own history,
    0 for the first), head = page ids from the start shared with at least one other session of the trace, new tokens
    (len(new) x 16 + tail))."""
    os.makedirs(os.path.join(HERE, "cache"), exist_ok=True)
    path = os.path.join(HERE, "cache", f"{name}_s{seed}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    rp, materialize_blocks = _import_replay()
    a = argparse.Namespace(trace=TRACES[name], wait_field="wait", split_idle=None, split_compaction=False,
                           max_context=MAX_CONTEXT, sample="shuffle", seed=seed, trees=0)
    header, trees, dropped = rp.load_trees(a)
    bt = header["block_tokens"]
    assert bt == 16 and PAGE % bt == 0
    per_page = PAGE // bt
    scopes = {}
    count = {}                    # page-end block (with scope) -> sessions holding it
    for t in trees:
        if len(t["streams"]) != 1:
            raise SystemExit("STOP: a session with several streams")
        sc = scopes.setdefault(str(t.get("scope") or t["tree"]), len(scopes))
        bl = materialize_blocks(t)
        mine = set()
        for k in range(len(t["streams"][0]["requests"])):
            b = bl[(0, k)]
            mine.update(b[j] * 64 + sc for j in range(per_page - 1, len(b), per_page))
        for x in mine:
            count[x] = count.get(x, 0) + 1
    sessions = []
    for t in trees:
        sc = scopes[str(t.get("scope") or t["tree"])]
        bl = materialize_blocks(t)
        reqs = []
        for k, r in enumerate(t["streams"][0]["requests"]):
            b = bl[(0, k)]
            P = len(b) * bt + int(r.get("tail") or 0)
            pages = [b[j] * 64 + sc for j in range(per_page - 1, len(b), per_page)]
            h = 0
            while h < len(pages) and count[pages[h]] > 1:
                h += 1
            w = 0.0 if k == 0 else min(float(r.get("wait") or 0.0), GAP_CAP)
            reqs.append((P, max(1, int(r["out"])), w, (r["keep"] * bt if k > 0 else 0), tuple(pages[:h]),
                         len(r["new"]) * bt + int(r.get("tail") or 0)))
        sessions.append(dict(tree=t["tree"], reqs=reqs))
    out = dict(name=name, seed=seed, trace=TRACES[name], dropped=dropped, sessions=sessions, scopes=len(scopes))
    with open(path, "wb") as fh:
        pickle.dump(out, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return out


def arrival_times(rate: float, seed: int, duration: float, n_max: int) -> list:
    """The client's arrival times (run_arrivals): first at 0, expovariate increments, none at or after the wall cap."""
    rng = random.Random(f"{seed}:arrivals")
    out, t = [], 0.0
    for _ in range(n_max):
        if t >= duration:
            break
        out.append(t)
        t += rng.expovariate(rate)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# The simulation

class Req:
    __slots__ = ("sid", "k", "P", "o", "w", "keep", "head", "nnew", "t_send", "c", "n", "c_gpu", "c_host", "gen",
                 "t_first", "t_last", "U", "done_pre", "t_adm", "hold_s", "batches", "retracts", "Pc", "first", "o0")

    def __init__(self, sid, k, rec, t_send):
        self.sid, self.k = sid, k
        self.P, self.o, self.w, self.keep, self.head, self.nnew = rec
        self.o0 = self.o
        self.t_send = t_send
        self.c = self.n = self.c_gpu = self.c_host = 0
        self.gen = 0          # tokens generated since the (last) prefill, the first included
        self.t_first = self.t_last = None
        self.U = 0            # tokens held in L beyond the shared head pages
        self.done_pre = 0     # uncached tokens prefilled so far
        self.t_adm = None
        self.hold_s = 0.0
        self.batches = 0
        self.retracts = 0
        self.Pc = self.P      # context at (re)admission
        self.first = k == 0


class Sim:
    def __init__(self, model: str, trace: dict, *, cap: int, rate: float, trees: int, duration: float, seed: int = 0,
                 grace: float = 30.0, **opts):
        self.M = dict(MODELS[model])
        self.opt = dict(DEFAULTS)
        for key, v in opts.items():
            if key in self.M:
                self.M[key] = v
            elif key in self.opt:
                self.opt[key] = v
            else:
                raise KeyError(key)
        self.model, self.cap, self.rate, self.duration, self.seed, self.grace = model, cap, rate, duration, seed, grace
        self.S = trace["sessions"][:trees]
        self.POOL = self.M["pool"]

    def run(self) -> dict:
        M, O = self.M, self.opt
        POOL = self.POOL
        d0, d1, d2, de, q, rK = M["d0"], M["d1"], M["d2"], M["de"], M["q"], M["rK"]
        p0, p1, p2 = M["p0"], M["p1"], M["p2"]
        h2d_a, h2d_b, h2d_x = M["h2d_a"], M["h2d_b"], M["h2d_exposed"]
        delta = M["overhead"]
        share_pool, cross_cache, use_hold = O["share_pool"], O["cross_cache"], O["hold"]
        attn_mode = O["attn_kv"]
        if attn_mode not in ("sum", "sum_held", "distinct"):
            raise ValueError(attn_mode)
        evict_next = O["evict"] == "next_use"
        overlap = O["overlap"]
        duration, cap = self.duration, self.cap
        S = self.S
        t_end = duration + self.grace

        # ----- client
        arrivals = arrival_times(self.rate, self.seed, duration, len(S))
        ev = [(ta, i, 0, i, 0) for i, ta in enumerate(arrivals)]      # (time, seq, kind, sid, k)
        heapq.heapify(ev)
        seq = [len(ev)]
        st = dict(free=cap if cap > 0 else 10 ** 9, live=0, in_flight=0)
        wait_sessions = deque()
        sess_ctx, sess_heads = {}, {}
        started_at, ended_at = {}, {}

        def push(tm, kind, sid, k=0):
            heapq.heappush(ev, (tm, seq[0], kind, sid, k))
            seq[0] += 1

        def start_session(sid, tm):
            if tm >= duration:           # past the deadline when it got its slot: the play returns at once
                st["free"] += 1
                return
            st["live"] += 1
            started_at[sid] = tm
            push(tm + S[sid]["reqs"][0][2], 1, sid, 0)

        def end_session(sid, tm):
            st["live"] -= 1
            ended_at[sid] = tm
            sess_ctx.pop(sid, None)
            sess_heads.pop(sid, None)
            st["free"] += 1
            while st["free"] > 0 and wait_sessions:
                nxt = wait_sessions.popleft()
                st["free"] -= 1
                start_session(nxt, tm)

        # ----- server
        g = dict(L=0, E=0, garbage=0, sumP=0, sum_gen=0, sum_o=0, sum_gen_res=0, Z=0, t=0.0, last_start=0.0,
                 ratio=O["ratio_init"], held_ctx=0)
        pending, waiting = deque(), deque()
        running = []
        finish_at = {}
        entry, entry_heap, entry_ver = {}, [], {}
        rc, seen = {}, set()
        held = None                  # [batch, land_time, steps]
        chunked = [None]
        recs, lanes, series, declog = [], [], [], []
        stats = dict(decode_steps=0, decode_time=0.0, prefill_batches=0, prefill_time=0.0, idle_time=0.0, holds=0,
                     hold_steps=0, retracts=0, host_load_tokens=0, admitted=0)

        def lcp_pages(head, test):
            lo, hi = 0, len(head)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if test(head[mid - 1]):
                    lo = mid
                else:
                    hi = mid - 1
            return lo

        def evict(need):
            if g["garbage"] > 0:
                x = min(g["garbage"], need)
                g["garbage"] -= x
                g["E"] -= x
                need -= x
            while need > 0 and entry_heap:
                _, sid, ver = entry_heap[0]
                if entry_ver.get(sid) != ver or sid not in entry:
                    heapq.heappop(entry_heap)
                    continue
                u = entry[sid]
                x = min(u, need)
                u -= x
                g["E"] -= x
                need -= x
                if u <= 0:
                    del entry[sid]
                    heapq.heappop(entry_heap)
                else:
                    entry[sid] = u
            if need > 0:
                raise RuntimeError(f"evict: {need} tokens short (L {g['L']}, E {g['E']}, garbage {g['garbage']})")

        def alloc(x):
            free = POOL - g["L"] - g["E"]
            if free < x:
                evict(x - free)
            g["L"] += x

        def admit(r, a_tok):
            c = (r.keep // PAGE) * PAGE
            if cross_cache and r.head:
                c = max(c, lcp_pages(r.head, lambda p: p in seen or p in rc) * PAGE)
            if r.retracts:
                c = r.Pc - 1
            c = min(c, r.Pc - 1)
            r.c, r.n = c, r.Pc - c
            u = entry.pop(r.sid, 0)
            own_gpu = min(u, max(0, c - a_tok))
            if u > own_gpu:              # resident tokens this request does not reuse stay as evictable leftovers
                g["garbage"] += u - own_gpu
            g["E"] -= own_gpu
            r.c_gpu = min(c, a_tok + own_gpu)
            r.c_host = c - r.c_gpu
            new_head = 0
            if share_pool and r.head:
                for p in r.head:
                    v = rc.get(p, 0)
                    if v == 0:
                        new_head += 1
                    rc[p] = v + 1
                r.U = r.Pc - len(r.head) * PAGE
            else:
                r.U = r.Pc
            add = r.U + new_head * PAGE
            g["L"] += own_gpu
            alloc(add - own_gpu)
            r.t_adm = g["t"]
            g["held_ctx"] += r.Pc
            g["sum_o"] += r.o
            g["sum_gen_res"] += r.gen
            stats["admitted"] += 1
            stats["host_load_tokens"] += r.c_host

        def release(r, tm, finished):
            freed_head = 0
            if share_pool and r.head:
                for p in r.head:
                    v = rc[p] - 1
                    if v:
                        rc[p] = v
                    else:
                        del rc[p]
                        freed_head += 1
            kv_gen = max(0, r.gen - 1)
            out = r.U + freed_head * PAGE + kv_gen
            g["L"] -= out
            g["sum_o"] -= r.o
            g["sum_gen_res"] -= r.gen
            reqs = S[r.sid]["reqs"]
            useful = 0
            if finished and r.k + 1 < len(reqs):
                nxt = reqs[r.k + 1]
                still_held = (len(r.head) - freed_head) * PAGE if share_pool else 0
                useful = min(out, max(0, min(nxt[3], r.Pc) - still_held))
                if useful > 0:
                    entry[r.sid] = useful
                    v = entry_ver.get(r.sid, 0) + 1
                    entry_ver[r.sid] = v
                    heapq.heappush(entry_heap, (-(tm + delta + nxt[2]) if evict_next else tm, r.sid, v))
            g["E"] += out
            g["garbage"] += out - useful

        def finish(r, tm):
            r.t_last = tm
            release(r, tm, True)
            if cross_cache and r.head:
                seen.update(r.head)
            st["in_flight"] -= 1
            recs.append(r)
            reqs = S[r.sid]["reqs"]
            tc = tm + delta
            if r.k + 1 < len(reqs):
                tn = tc + reqs[r.k + 1][2]
                if tn >= duration:            # sleep_until(min(ready + wait, deadline)), then abandon
                    push(max(duration, tc), 2, r.sid)
                else:
                    push(tn, 1, r.sid, r.k + 1)
            else:
                push(tc, 2, r.sid)

        def retract(r):
            running.remove(r)
            g["sumP"] -= r.Pc
            g["sum_gen"] -= r.gen
            for zz, lst in finish_at.items():
                if r in lst:
                    lst.remove(r)
                    if not lst:
                        del finish_at[zz]
                    break
            release(r, g["t"], False)
            r.retracts += 1
            r.Pc = r.Pc + r.gen
            r.o = r.o - r.gen
            r.gen = 0
            r.done_pre = 0
            waiting.appendleft(r)
            stats["retracts"] += 1
            if running:
                g["ratio"] = min(1.0, (sum(x.gen for x in running) + O["retract_steps"] * len(running)) /
                                 (sum(x.o for x in running) + 1))

        def decode_step():
            while running and POOL - g["L"] < len(running):
                retract(min(running, key=lambda x: (x.gen, -x.Pc)))
            B = len(running)
            if B == 0:
                return
            Ks = g["sumP"] + g["sum_gen"]
            if attn_mode == "sum":
                K = rK * Ks
            elif attn_mode == "sum_held":
                K = rK * (Ks + g["held_ctx"])
            else:
                K = rK * g["L"]
            T = d0 + d1 * B + d2 * K + (de * (1.0 - q ** B) if de else 0.0)
            alloc(B)
            g["last_start"] = g["t"]
            g["t"] += T
            g["Z"] += 1
            Z = g["Z"]
            g["sum_gen"] += B
            g["sum_gen_res"] += B
            for r in running:
                r.gen += 1
            stats["decode_steps"] += 1
            stats["decode_time"] += T
            g["ratio"] = max(g["ratio"] - O["ratio_decay"], O["ratio_min"])
            if Z % DECODE_LOG_INTERVAL == 0:
                declog.append((g["t"], B, g["L"], Ks, len(waiting) + len(pending), g["E"], g["held_ctx"]))
            done = finish_at.pop(Z, None)
            if done:
                ids = set(map(id, done))
                running[:] = [r for r in running if id(r) not in ids]
                for r in done:
                    g["sumP"] -= r.Pc
                    g["sum_gen"] -= r.gen
                    finish(r, g["t"])

        def run_prefill(batch, after_hold):
            dt = p0
            load = 0
            for r, ext in batch:
                ctx = r.c + r.done_pre
                dt += p1 * ext + p2 * ext * (ctx + 0.5 * ext)
                if r.done_pre == 0:
                    load += r.c_host
                r.batches += 1
            dt += h2d_x * load
            if load and not after_hold:
                copy = h2d_a + h2d_b * load
                if copy > dt:
                    dt = copy
            g["last_start"] = g["t"]
            g["t"] += dt
            stats["prefill_batches"] += 1
            stats["prefill_time"] += dt
            for r, ext in batch:
                r.done_pre += ext
                if r.done_pre >= r.n:
                    g["held_ctx"] -= r.Pc
                    if r.t_first is None:
                        r.t_first = g["t"]
                    r.gen = 1
                    g["sum_gen_res"] += 1
                    if r.o <= 1:
                        finish(r, g["t"])
                    else:
                        running.append(r)
                        g["sumP"] += r.Pc
                        g["sum_gen"] += 1
                        finish_at.setdefault(g["Z"] + r.o - 1, []).append(r)

        def form_batch():
            budget = CHUNK
            batch = []
            if chunked[0] is not None:
                r = chunked[0]
                rest = r.n - r.done_pre
                if rest > budget:
                    batch.append((r, budget // PAGE * PAGE))
                    return batch
                batch.append((r, rest))
                budget -= rest
                chunked[0] = None
            if not waiting:
                return batch or None
            reserve = (g["sum_o"] - g["sum_gen_res"]) * g["ratio"]
            extra = 0
            nrun = len(running) + len(batch)
            while waiting and budget > 0 and nrun < MAX_RUNNING:
                r = waiting[0]
                a_tok = lcp_pages(r.head, rc.__contains__) * PAGE if (share_pool and r.head) else 0
                if (r.Pc - a_tok) + r.o + PAGE >= POOL - g["L"] - reserve - extra:
                    break
                if budget < PAGE and r.Pc - ((r.keep // PAGE) * PAGE) > budget:
                    break                                  # no room in this pass for even a page of it
                waiting.popleft()
                admit(r, a_tok)
                extra += r.o + PAGE
                nrun += 1
                if r.n > budget:
                    batch.append((r, budget // PAGE * PAGE))
                    chunked[0] = r
                    break
                batch.append((r, r.n))
                budget -= r.n
            return batch or None

        # ----- main loop
        next_lane = MONITOR_S
        busy = False
        while True:
            t = g["t"]
            while ev and ev[0][0] <= t:
                tm, _, kind, sid, k = heapq.heappop(ev)
                if kind == 0:
                    if st["free"] > 0:
                        st["free"] -= 1
                        start_session(sid, tm)
                    else:
                        wait_sessions.append(sid)
                elif kind == 1:
                    if tm >= duration:
                        end_session(sid, tm)
                        continue
                    rec = S[sid]["reqs"][k]
                    pending.append(Req(sid, k, rec, tm))
                    st["in_flight"] += 1
                    sess_ctx[sid] = rec[0] + rec[1]
                    sess_heads[sid] = rec[4]
                else:
                    end_session(sid, tm)
            while t >= next_lane:
                lanes.append((next_lane, st["live"], st["in_flight"], len(wait_sessions)))
                series.append((next_lane, st["live"], len(wait_sessions), len(running), g["L"],
                               len(waiting) + len(pending), sum(sess_ctx.values()),
                               self._distinct_ctx(sess_ctx, sess_heads)))
                next_lane += MONITOR_S
            if t >= t_end:
                break
            cutoff = g["last_start"] if (busy and overlap) else t
            while pending and pending[0].t_send <= cutoff:
                waiting.append(pending.popleft())
            ran = True
            if held is not None:
                hb, land, steps = held
                if t >= land or steps >= HOLD_STEPS or not running:
                    held = None
                    for r, _ in hb:
                        r.hold_s += t - r.t_adm
                    run_prefill(hb, True)
                else:
                    held[2] += 1
                    stats["hold_steps"] += 1
                    decode_step()
            else:
                batch = form_batch()
                if batch:
                    load = sum(r.c_host for r, _ in batch if r.done_pre == 0)
                    if use_hold and load >= HOLD_MIN_LOAD and running and chunked[0] is None:
                        held = [batch, t + h2d_a + h2d_b * load, 0]
                        stats["holds"] += 1
                        decode_step()
                    else:
                        run_prefill(batch, False)
                elif running:
                    decode_step()
                else:
                    ran = False
            if ran:
                busy = True
                continue
            # idle until the next event (or the next pending request becomes visible)
            busy = False
            g["ratio"] = O["ratio_init"]
            tn = min(ev[0][0] if ev else t_end, pending[0].t_send if pending else t_end, next_lane, t_end)
            if tn <= t:
                tn = t + 1e-9
            stats["idle_time"] += tn - t
            g["t"] = tn
            g["last_start"] = tn

        self.recs, self.lanes, self.series, self.declog, self.stats = recs, lanes, series, declog, stats
        self.arrived = len(arrivals)
        self.started_at, self.ended_at = started_at, ended_at
        return dict(arrived=len(arrivals), started=len(started_at), requests=len(recs), stats=stats)

    @staticmethod
    def _distinct_ctx(sess_ctx, sess_heads):
        """Tokens in service with each shared head page counted once."""
        seen_p = set()
        dup = 0
        for h in sess_heads.values():
            for p in h:
                if p in seen_p:
                    dup += 1
                else:
                    seen_p.add(p)
        return sum(sess_ctx.values()) - dup * PAGE

    # ---------------------------------------------------------------- measurement
    def full_slot_window(self, settle=240.0, margin=600.0):
        full = [tm for tm, lv, _f, _w in self.lanes if lv >= self.cap]
        if not full:
            return None
        lo, hi = min(full) + settle, min(max(full), self.duration - margin)
        return (lo, hi) if hi > lo else None

    def window(self, lo, hi):
        W = [r for r in self.recs if lo <= r.t_send < hi and r.t_first is not None]
        n = len(W)
        if not n:
            return None
        d = self.M["overhead"]
        mean = lambda v: sum(v) / len(v) if len(v) else float("nan")  # noqa: E731
        ttft = sorted(r.t_first + d - r.t_send for r in W)
        dec = [r.t_last - r.t_first for r in W]
        think = [0.0 if r.first else r.w for r in W]
        many = [r for r in W if r.o0 > 1]
        per_tok = sorted(1000 * (r.t_last - r.t_first) / (r.o0 - 1) for r in many)
        ln = [x for x in self.lanes if lo <= x[0] <= hi]
        live = mean([x[1] for x in ln]) if ln else float("nan")
        X = n / (hi - lo)
        o_sum = sum(r.o0 for r in W)
        out = dict(window=[round(lo, 1), round(hi, 1)], requests=n, X=X, ttft=mean(ttft), decode=mean(dec),
                   think=mean(think), cycle=mean(ttft) + mean(dec) + mean(think),
                   little_ttft=(live / X - mean(dec) - mean(think)) if ln else None,
                   tok_ms_p50=per_tok[len(per_tok) // 2] if per_tok else None,
                   tok_ms_sum=1000 * sum(r.t_last - r.t_first for r in many) / max(1, sum(r.o0 - 1 for r in many)),
                   ttft_p50=ttft[n // 2], ttft_p90=ttft[int(0.9 * (n - 1))], ttft_p99=ttft[int(0.99 * (n - 1))],
                   live=live, P=mean([r.P for r in W]), o=mean([r.o0 for r in W]), n=mean([r.n for r in W]),
                   c_host=mean([r.c_host for r in W]), hold_s=mean([r.hold_s for r in W]),
                   batches_per_req=mean([r.batches for r in W]), first_share=sum(r.first for r in W) / n,
                   kappa=sum(r.o0 * (r.P + r.o0 / 2) for r in W) / o_sum, k_mean=mean([r.k for r in W]),
                   retracted=sum(1 for r in W if r.retracts))
        dl = [x for x in self.declog if lo <= x[0] < hi]
        if dl:
            out.update(B_log=mean([x[1] for x in dl]), usage_log=mean([x[2] for x in dl]) / self.POOL,
                       K_log=mean([x[2] for x in dl]), K_sum=mean([x[3] for x in dl]), queue_log=mean([x[4] for x in dl]),
                       evictable=mean([x[5] for x in dl]), K_held=mean([x[6] for x in dl]))
        ser = [x for x in self.series if lo <= x[0] <= hi]
        if ser:
            out.update(in_service_tokens=mean([x[6] for x in ser]), in_service_distinct=mean([x[7] for x in ser]),
                       per_session_tokens=mean([x[6] / x[1] for x in ser if x[1]]))
        return out

    def ttft_bins(self, lo, hi, width=300.0):
        """Mean TTFT in 5-minute bins of send time from lo; a window shorter than a bin is one bin."""
        d = self.M["overhead"]
        out = []
        if hi - lo < width:
            width = hi - lo
        b = lo
        while b + width <= hi + 1e-9:
            W = [r.t_first + d - r.t_send for r in self.recs if b <= r.t_send < b + width and r.t_first is not None]
            if W:
                out.append((b, b + width, len(W), sum(W) / len(W)))
            b += width
        return out

    def fill_info(self):
        full = [tm for tm, lv, _f, _w in self.lanes if lv >= self.cap]
        wait3000 = next((w for tm, lv, f, w in self.lanes if abs(tm - 3000.0) < 1e-6), None)
        live3000 = next((lv for tm, lv, f, w in self.lanes if abs(tm - 3000.0) < 1e-6), None)
        return dict(first_full=min(full) if full else None, last_full=max(full) if full else None,
                    full_records=len(full), waiting_at_3000=wait3000, live_at_3000=live3000,
                    full_in_900_3000=sum(1 for tm in full if 900 <= tm <= 3000))


def run_case(model, trace_name, *, cap, rate, trees, duration, seed=0, window=None, settle=240.0, **opts):
    tr = prepare_trace(trace_name, seed)
    sim = Sim(model, tr, cap=cap, rate=rate, trees=trees, duration=duration, seed=seed, **opts)
    t0 = time.time()
    info = sim.run()
    win = window or sim.full_slot_window(settle=settle)
    res = dict(model=model, trace=trace_name, cap=cap, rate=rate, trees=trees, duration=duration, seed=seed,
               opts=opts, arrived=info["arrived"], started=info["started"], requests_total=info["requests"],
               cpu_s=round(time.time() - t0, 1), stats=info["stats"], fill=sim.fill_info())
    res["window_stats"] = sim.window(*win) if win else None
    res["bins"] = sim.ttft_bins(*win) if win else None
    return res, sim


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--trace", choices=sorted(TRACES), required=True)
    ap.add_argument("--cap", type=int, required=True)
    ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--trees", type=int, required=True)
    ap.add_argument("--duration", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", default=None, help="LO-HI seconds (default: closed_loop.py's full-slot window)")
    ap.add_argument("--opt", action="append", default=[], help="key=value overrides of MODELS/DEFAULTS")
    a = ap.parse_args()
    opts = {}
    for kv in a.opt:
        k, v = kv.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        opts[k] = v
    win = tuple(float(x) for x in a.window.split("-")) if a.window else None
    res, _ = run_case(a.model, a.trace, cap=a.cap, rate=a.rate, trees=a.trees, duration=a.duration, seed=a.seed,
                      window=win, **opts)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
