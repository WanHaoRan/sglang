"""The window mix (step 4's fix): which requests a pilot's window serves, from the trace, the client's seeded schedule
and the calibrated cost model (CPU only).

Client (scripts/replay_programs.py, arrival mode, recipe none): the first K sessions of load_trees' order arrive at
random.Random("<seed>:arrivals").expovariate(rate) increments from t = 0 and take one of N slots first come first
served (asyncio.Semaphore). A session sends request 0 at once and request k + 1 min(wait, 1200) s after reply k; a
request due at or after the wall cap is not sent and its session ends. A "lanes" record every 60 s counts the sessions
holding a slot. The client sees a reply 10 ms after the server makes it (HTTP and detokenize; estimate).
Server (one SGLang engine; overlap scheduling and the radix cache's page rounding are inside the fitted costs):
  - the prefix cache is infinite (n = arrays' n, measured exact on SWE-bench at every cap up to 128: check_uncached);
  - admission FCFS: the queue head joins a prefill batch while the running requests' P + o plus its own stays within
    u pool / rK tokens, fewer than 64 run, and the batch has under 8,192 new tokens;
  - a prefill batch blocks decoding (mixed chunks off) and costs sum [p1 n + p2 (n c + n^2/2)] + p0 per 8,192-token
    chunk, or p0 x beta a request while the queue stays non-empty (batches a request measured at saturation), plus on
    the 30B h fh c of exposed host loads while saturated (as cal30b/sim_server.py);
  - otherwise one decode step of every running request, T(B, rK sum(P + generated)).
The first token comes with the prefill batch, the last after o - 1 decode steps.
Window as closed_loop.py: from the first lanes record with every slot in use + 240 s to the last such record, at most
the wall cap - 600 s; or a fixed window (the sweeps' 900-3000 s)."""
import heapq
import random
from collections import deque

import numpy as np

CLIENT_S = 0.010
CHUNK = 8192


def sessions_of(A, K):
    out = []
    for s in range(min(K, A["ns"])):
        a, c = A["start"][s], A["count"][s]
        P = A["P"][a:a + c].tolist()
        n = A["n"][a:a + c].tolist()
        o = A["o"][a:a + c].tolist()
        w = A["think"][a:a + c].tolist()
        out.append(list(zip(P, n, o, w)))
    return out


def arrivals(rate, K, wall, seed=0):
    rng = random.Random(f"{seed}:arrivals")
    t, out = 0.0, []
    for _ in range(K):
        if t >= wall:
            break
        out.append(t)
        t += rng.expovariate(rate)
    return out


def simulate(S, M, cap, rate, wall, seed=0, u=None, rK=None, beta=None, dscale=1.0, pscale=1.0, grace=30.0, dS=0.0):
    """dS: prefix tokens each running request shares with the others beyond SWE-bench's sharing; the pool budget
    counts them once (budget + dS, each request reserving P + o - dS); decode steps read full contexts."""
    u = M["u"] if u is None else u
    rK = M["rK"] if rK is None else rK
    beta = M["beta"] if beta is None else beta
    budget = u * M["pool"] / rK + dS
    d0, d1, d2, de, q = M["d0"], M["d1"], M["d2"], M["de"], M["q"]
    p0, p1, p2, hfh = M["p0"] * pscale, M["p1"] * pscale, M["p2"] * pscale, M["h"] * M["fh"]
    arr = arrivals(rate, len(S), wall, seed)
    ev, seq = [], 0
    for k, a in enumerate(arr):
        heapq.heappush(ev, (a, seq, 0, k, 0))
        seq += 1
    free, waiting, queue = cap, deque(), deque()
    running = []                 # [sess, idx, P, o, gen, t_send, t_first]
    reserved = kv = 0.0
    recs = []                    # (t_send, ttft, latency, P, n, o, think, first)
    lanes, live, next_lane = [], 0, 60.0
    busy = dict(prefill=0.0, decode=0.0, steps=0, Bsum=0.0, Ksum=0.0, batches=0, admitted=0)
    nb = int((wall + grace) // 10) + 2
    bins = np.zeros((nb, 6))     # per 10 s: prefill s, decode s, B dt, K dt, batches, admitted
    t, end = 0.0, wall + grace
    while True:
        while ev and ev[0][0] <= t:
            te, _, kind, k, i = heapq.heappop(ev)
            if kind == 0:                                   # arrival
                if free > 0 and te < wall:
                    free -= 1
                    live += 1
                    heapq.heappush(ev, (te, seq, 1, k, 0))
                    seq += 1
                else:
                    waiting.append(k)
            elif te < wall:                                 # a request is sent
                queue.append((te, k, i))
            else:                                           # due at or after the wall cap: the session ends
                live -= 1
                free += 1
        while next_lane <= t:
            lanes.append((next_lane, live))
            next_lane += 60.0
        if t >= end:
            break
        batch, toks = [], 0
        while queue and len(running) + len(batch) < M["maxrun"] and (toks < CHUNK or not batch):
            ts, k, i = queue[0]
            P, n, o, w = S[k][i]
            if reserved + P + o - dS > budget and (running or batch):
                break
            queue.popleft()
            batch.append((ts, k, i))
            reserved += P + o - dS
            toks += n
        done = []
        if batch:
            sat = len(queue) > 0
            dt = 0.0
            for ts, k, i in batch:
                P, n, o, w = S[k][i]
                c = P - n
                dt += p1 * n + p2 * (n * c + 0.5 * n * n) + (hfh * c if sat else 0.0)
            dt += p0 * (beta * len(batch) if sat else max(1, -(-toks // CHUNK)))
            t += dt
            busy["prefill"] += dt
            busy["batches"] += 1
            busy["admitted"] += len(batch)
            b_ = min(int(t // 10), nb - 1)
            bins[b_, 0] += dt
            bins[b_, 4] += 1
            bins[b_, 5] += len(batch)
            for ts, k, i in batch:
                P, n, o, w = S[k][i]
                kv += P + 1
                r_ = [k, i, P, o, 1, ts, t]
                running.append(r_)
                if o <= 1:
                    done.append(r_)
        elif running:
            B = len(running)
            K_ = rK * kv
            dt = dscale * (d0 + d1 * B + d2 * K_ + de * (1.0 - q ** B))
            t += dt
            busy["decode"] += dt
            busy["steps"] += 1
            busy["Bsum"] += B * dt
            busy["Ksum"] += K_ * dt
            b_ = min(int(t // 10), nb - 1)
            bins[b_, 1] += dt
            bins[b_, 2] += B * dt
            bins[b_, 3] += K_ * dt
            for r_ in running:
                r_[4] += 1
                if r_[4] >= r_[3]:
                    done.append(r_)
            kv += B
        else:
            if not ev:
                break
            t = max(t, ev[0][0])
            continue
        if done:
            ids = set(map(id, done))
            running = [r_ for r_ in running if id(r_) not in ids]
            for k, i, P, o, gen, ts, tf in done:
                reserved -= P + o - dS
                kv -= P + gen
                P_, n_, o_, w_ = S[k][i]
                tc = t + CLIENT_S
                recs.append((ts, tf + CLIENT_S - ts, tc - ts, P_, n_, o_, w_, i == 0))
                if i + 1 < len(S[k]):
                    heapq.heappush(ev, (tc + S[k][i + 1][3], seq, 1, k, i + 1))
                    seq += 1
                else:
                    live -= 1
                    free += 1
            while free > 0 and waiting:
                k = waiting.popleft()
                free -= 1
                live += 1
                heapq.heappush(ev, (t, seq, 1, k, 0))
                seq += 1
    busy["bins"] = bins
    return np.array(recs, float), lanes, len(arr), busy


def full_slot_window(lanes, cap, wall, settle=240.0, margin=600.0):
    full = [t for t, live in lanes if live >= cap]
    if not full:
        return None
    lo, hi = min(full) + settle, min(max(full), wall - margin)
    return (lo, hi) if hi > lo else None


def mix_of_rows(W):
    """The closed form's inputs from window records (t_send, ttft, latency, P, n, o, wait, first)."""
    P, n, o, w, first = W[:, 3], W[:, 4], W[:, 5], W[:, 6], W[:, 7] > 0
    c = P - n
    think = np.where(first, 0.0, w)
    return dict(requests=int(len(W)), P=float(P.mean()), o=float(o.mean()), n=float(n.mean()),
                pairs=float(np.mean(n * c + 0.5 * n * n)), kappa=float(np.sum(o * (P + o / 2)) / np.sum(o)),
                think=float(think.mean()), cached=float(c.mean()), first_share=float(first.mean()))


def window_stats(R, lanes, lo, hi):
    m = (R[:, 0] >= lo) & (R[:, 0] < hi)
    W = R[m]
    if not len(W):
        return None
    ttft, lat, P, n, o, w, first = W[:, 1], W[:, 2], W[:, 3], W[:, 4], W[:, 5], W[:, 6], W[:, 7] > 0
    dec = lat - ttft
    think = np.where(first, 0.0, w)
    c = P - n
    mm = o > 1
    ln = [x[1] for x in lanes if lo <= x[0] <= hi]
    return dict(requests=int(m.sum()), X=float(m.sum() / (hi - lo)), ttft=float(ttft.mean()), decode=float(dec.mean()),
                think=float(think.mean()), cycle=float(ttft.mean() + dec.mean() + think.mean()),
                t_tok_sum_ms=1e3 * float(dec[mm].sum() / (o[mm] - 1).sum()),
                t_tok_p50_ms=1e3 * float(np.median(dec[mm] / (o[mm] - 1))),
                live=float(np.mean(ln)) if ln else None,
                mix=dict(requests=int(m.sum()), P=float(P.mean()), o=float(o.mean()), n=float(n.mean()),
                         pairs=float(np.mean(n * c + 0.5 * n * n)), kappa=float(np.sum(o * (P + o / 2)) / np.sum(o)),
                         think=float(think.mean()), cached=float(c.mean()), first_share=float(first.mean())),
                # tokens a session holds in service, weighted by the time it spends in each phase of a cycle: the
                # cached prefix it returns to while thinking, its prompt while queued and prefilled, prompt + half
                # the reply while decoding
                held_tokens=float(np.sum(c * think + P * ttft + (P + o / 2) * dec) / np.sum(think + ttft + dec)))


def server_window(busy, lo, hi):
    b = busy["bins"][int(lo // 10): int(hi // 10)]
    dec = b[:, 1].sum()
    return dict(prefill_share=float(b[:, 0].sum() / (hi - lo)), decode_share=float(dec / (hi - lo)),
                B_decode_timemean=float(b[:, 2].sum() / dec) if dec else None,
                K_decode_timemean=float(b[:, 3].sum() / dec) if dec else None,
                batches_per_request=float(b[:, 4].sum() / max(1.0, b[:, 5].sum())))


def run_point(A, M, cap, K, rate, wall, window=None, seed=0, **kw):
    S = sessions_of(A, K)
    R, lanes, n_arr, busy = simulate(S, M, cap, rate, wall, seed, **kw)
    win = window or full_slot_window(lanes, cap, wall)
    st = window_stats(R, lanes, *win) if win else None
    rows = None
    if st:
        st["server"] = server_window(busy, *win)
        rows = R[(R[:, 0] >= win[0]) & (R[:, 0] < win[1])]
    busy = {k: v for k, v in busy.items() if k != "bins"}
    return dict(cap=cap, K=K, rate=rate, wall=wall, window=list(win) if win else None, stats=st, arrived=n_arr,
                requests=int(len(R)), busy=busy, lanes=lanes, rows=rows)
