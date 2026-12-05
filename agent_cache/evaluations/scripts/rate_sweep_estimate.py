"""Planning estimates for an arrival-rate sweep at one cap (EVAL_PLAN.md section 4.15), from a cell's finished runs. CPU
only; it reads the runs and writes nothing.

    python3 -B evaluations/scripts/rate_sweep_estimate.py evaluations/headline/14B_FreeInference
        [--cap 48] [--wall-s 3600] [--rates 0.025,0.05,0.075,0.125] [--seed 0] [--warm-s 900] [--spread 8]
        [--methods unified,continuum_lmcache]

It replays the client's own rules against a small model of one server, once per method:
  - sessions arrive at the client's seeded times (random.Random("<seed>:arrivals"), expovariate(rate)); at most --cap
    are in service, first come first served; each sends its recorded requests (output length, wait before each);
  - the server starts waiting requests in the method's queue order while the running requests' tokens (prompt plus
    output) fit its share of the GPU pool; a decode step gives every running request one token and takes
    t0 + t1 x the running prompts' tokens, fitted on the method's lowest-cap run; a request first prefills its
    uncached tokens.
The methods differ in their queue and in what an idle session costs (METHODS):
  unified            requests in arrival order, and nothing else: a server that keeps its throughput ceiling, as
                     unified does while its sessions fit GPU and host memory (caps 24 and 48 of the 14B FreeInference
                     cell). There is no host memory and no SSD, so it overstates caps 96 and 128.
  continuum_lmcache  the release's queue: jobs pinned after a reply first, then the oldest session first, never
                     preempting. An idle session's context stays in the GPU pool until another request needs the room
                     (least recently idle first, pinned ones never), and a request whose prefix has left reloads it
                     from LMCache, which stalls the engine. It is pessimistic near its own knee (cap 24 in its check).
Sessions are rebuilt from the cell's client records: a session counts once some run finished it, and an unfinished one
is replaced by a finished one (the "stand-ins" column).

Per method, three tables:
  check   the model against the method's closed-loop windows (closed_loop.py's accounting), per finished point;
  sweep   one row per rate over the window [--warm-s, wall - closed_loop.py's margin]; "K" is the sessions that arrive
          before the wall cap, the --sessions to give make_cell.py;
  spread  the range of the sweep's numbers over --spread other arrival seeds with the finished sessions reshuffled.
          Another seed's session order needs the trace, so these stand in for other seeds.
Then the methods side by side: requests answered a second, mean and p99 TTFT at each rate.
"""
import argparse
import bisect
import glob
import heapq
import json
import os
import random
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cell_summary as cs  # noqa: E402
import closed_loop as cl  # noqa: E402

# Per method: its share of the GPU pool, its queue order, its pin after a reply, and the stall a reloaded token costs.
METHODS = {
    # Share chosen so the model's mean TTFT at cap 48 matches unified's (7.5 s); its batch held 94 to 95% of the pool.
    "unified": dict(pool_share=0.976, oldest_first=False, pin_s=0.0, reload_s_per_token=0.0),
    # Nothing fitted: the whole pool; the release's 2 s pin (baselines/continuum/README.md); LMCache's retrieve cost
    # over the tokens it retrieved, from the engine logs at caps 48, 96 and 128 (901 s / 83.3 M, 2,229 s / 210.1 M,
    # 2,564 s / 244.0 M tokens).
    "continuum_lmcache": dict(pool_share=1.0, oldest_first=True, pin_s=2.0, reload_s_per_token=10.7e-6),
}
# The engine's online prefill model at cap 128 of the 14B FreeInference cell (its README, Next): 95.8 us a token.
PREFILL_S_PER_TOKEN = 95.8e-6
# Arbitrary: requests with fewer output tokens or a shorter decode give a noisy time per token.
FIT_MIN_TOKENS, FIT_MIN_DECODE_S = 30, 0.2
LANES_S = 60.0
# closed_loop.py's default --settle, behind the cell's KNEE.md.
SETTLE_S = 240.0


def read_run(path: str) -> tuple:
    """(requests by play id, play records by play id, the client's arguments) of one client.jsonl."""
    reqs, plays, args = {}, {}, {}
    with open(path) as fh:
        for line in fh:
            if '"kind": "req"' in line or '"kind":"req"' in line:
                d = json.loads(line)
                if d.get("phase") == "profile" and d.get("ttft") is not None and not d.get("error"):
                    reqs.setdefault(d["play"], []).append(d)
            elif '"kind": "play"' in line or '"kind":"play"' in line:
                d = json.loads(line)
                plays[d["play"]] = d
            elif '"kind": "run"' in line or '"kind":"run"' in line:
                args = json.loads(line)["args"]
    return reqs, plays, args


def sessions_of(cell: str, seed: int) -> dict:
    """{arrival rank: requests as (wait_s, output tokens, prompt tokens, uncached tokens, the reply's tool)} of the
    sessions some run of this seed finished. A play id is a session's arrival rank (cell_summary.py's fifo column)."""
    out = {}
    for path in sorted(glob.glob(os.path.join(cell, "*", f"n*_s{seed}", "programs_*", "client.jsonl"))):
        reqs, plays, args = read_run(path)
        wall = args.get("duration") or 0.0
        for pid, play in plays.items():
            finished = not wall or play["end"] < wall - 1.0
            if finished and pid in reqs and len(reqs[pid]) > len(out.get(pid, ())):
                rs = sorted(reqs[pid], key=lambda r: r["k"])
                out[pid] = [(r.get("wait_s") or 0.0, r["completion_tokens"], r["prompt_tokens"],
                             r["prompt_tokens"] - (r.get("ideal_cached") or 0), r.get("key") or "other") for r in rs]
    return out


def running_mean(spans: list):
    """mean(a, b) of the summed weights of the spans (start, end, weight) active between a and b."""
    events = sorted([(a, w) for a, _b, w in spans] + [(b, -w) for _a, b, w in spans])
    ts, level, area, v = [], [], [0.0], 0.0
    for t, w in events:
        if ts:
            area.append(area[-1] + v * (t - ts[-1]))
        v += w
        ts.append(t)
        level.append(v)

    def integral(x: float) -> float:
        i = bisect.bisect_right(ts, x) - 1
        return 0.0 if i < 0 else area[i] + level[i] * (x - ts[i])

    return lambda a, b: (integral(b) - integral(a)) / (b - a)


def fit_decode(path: str) -> tuple:
    """(t0, t1, R^2) of a request's decode seconds per token = t0 + t1 x the prompt tokens decoding beside it."""
    reqs, _plays, _args = read_run(path)
    spans = [(r["t_send"] + r["ttft"], r["t_send"] + r["latency"], float(r["prompt_tokens"]))
             for rs in reqs.values() for r in rs if r["latency"] > r["ttft"]]
    context = running_mean(spans)
    xs, ys = [], []
    for rs in reqs.values():
        for r in rs:
            a, b, n = r["t_send"] + r["ttft"], r["t_send"] + r["latency"], r["completion_tokens"]
            if n >= FIT_MIN_TOKENS and b - a >= FIT_MIN_DECODE_S:
                xs.append(context(a, b))
                ys.append((b - a) / (n - 1))
    mx, my = st.mean(xs), st.mean(ys)
    t1 = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    t0 = my - t1 * mx
    r2 = 1 - sum((y - t0 - t1 * x) ** 2 for x, y in zip(xs, ys)) / sum((y - my) ** 2 for y in ys)
    return t0, t1, r2


def arrival_times(seed: int, rate: float, until: float, limit: int) -> list:
    """The client's seeded arrival times before `until`, at most `limit` of them (scripts/replay_programs.py)."""
    rng, t, out = random.Random(f"{seed}:arrivals"), 0.0, []
    while t < until and len(out) < limit:
        out.append(t)
        t += rng.expovariate(rate)
    return out


class Server:
    """The model's server: its waiting queue, its running batch and what each idle session keeps in the GPU pool."""

    def __init__(self, n_sessions: int, model: dict) -> None:
        self.pool, self.oldest_first = model["pool"], model["oldest_first"]
        self.pin_s, self.reload_s_per_token = model["pin_s"], model["reload_s_per_token"]
        self.waiting, self.running = [], []
        self.tokens = 0.0                        # pool tokens held: running requests plus idle sessions' contexts
        self.prompts = 0.0                       # prompt tokens of the running requests; they set the decode step
        self.kept = [0.0] * n_sessions           # an idle session's context tokens still in the pool
        self.idle_since = [0.0] * n_sessions
        self.pinned = [False] * n_sessions
        self.queued = [0] * n_sessions           # the session's waiting requests
        self.holders = set()                     # sessions with kept tokens
        self.tool_time = {}                      # tool -> (seconds, calls), the pin rule's average
        self.last_tool = [None] * n_sessions
        self.reloads = 0

    def _pin_holds(self, i: int, now: float) -> bool:
        """The release keeps a pin for pin_s, and past it while a request of the job is waiting."""
        return self.pinned[i] and (now < self.idle_since[i] + self.pin_s or self.queued[i] > 0)

    def _make_room(self, i: int, extra: float, now: float) -> bool:
        """Free pool tokens for session i's request: the tails of the least recently idle sessions, never a pin."""
        idle = sorted((self.idle_since[j], j) for j in self.holders if j != i and not self._pin_holds(i=j, now=now))
        for _since, j in idle:
            short = self.tokens + extra - self.pool
            if short <= 0:
                break
            take = min(self.kept[j], short)
            self.tokens, self.kept[j] = self.tokens - take, self.kept[j] - take
            if self.kept[j] <= 0:
                self.holders.discard(j)
        return self.tokens + extra <= self.pool

    def add(self, q: dict, now: float) -> None:
        """A request arrives; its session's wait since the last reply is that reply's tool time."""
        i = q["s"]
        if q["k"] > 0 and self.last_tool[i] is not None:
            seconds, calls = self.tool_time.get(self.last_tool[i], (0.0, 0))
            self.tool_time[self.last_tool[i]] = (seconds + now - self.idle_since[i], calls + 1)
        self.waiting.append(q)
        self.queued[i] += 1

    def admit(self, now: float) -> float:
        """Start waiting requests in the queue's order while they fit; the seconds the engine stalls on reloads."""
        stall = 0.0
        while self.waiting:
            if self.oldest_first:
                self.waiting.sort(key=lambda q: (not self._pin_holds(i=q["s"], now=now), q["s"]))
            q = self.waiting[0]
            i = q["s"]
            extra = q["need"] - self.kept[i]
            if self.tokens + extra > self.pool and not self._make_room(i=i, extra=extra, now=now):
                break
            self.waiting.pop(0)
            self.queued[i] -= 1
            cached = q["prompt"] - q["uncached"]
            missing = cached - min(self.kept[i], cached)
            if q["k"] > 0 and missing > 0 and self.reload_s_per_token > 0:
                stall += self.reload_s_per_token * missing
                self.reloads += 1
            self.tokens, self.prompts, self.kept[i] = self.tokens + extra, self.prompts + q["prompt"], 0.0
            self.holders.discard(i)
            self.running.append(q)
        return stall

    def finish(self, q: dict, now: float, tool) -> None:
        """A request's last token: its context stays in the pool for the session's next request; tool None ends it."""
        i = q["s"]
        self.tokens, self.prompts = self.tokens - q["need"], self.prompts - q["prompt"]
        if tool is None:
            return
        self.kept[i], self.idle_since[i], self.last_tool[i] = q["need"], now, tool
        self.tokens += q["need"]
        self.holders.add(i)
        seconds, calls = self.tool_time.get(tool, (0.0, 0))
        self.pinned[i] = self.pin_s > 0 and (seconds / calls if calls else 0.0) <= self.pin_s

    def free_newest_pin(self, now: float) -> bool:
        """The release frees the newest pin when nothing else is running."""
        held = [j for j in self.holders if self._pin_holds(i=j, now=now)]
        if held:
            self.pinned[max(held)] = False
        return bool(held)

    def decode_step(self, now: float, step: float) -> list:
        """One decode step of `step` seconds ending at `now`: the requests that got their last token."""
        still, ended = [], []
        for q in self.running:
            if q["prefill_s"] > 0:
                q["prefill_s"] -= step
                still.append(q)
                continue
            q["left"] -= 1
            if q["first"] is None:
                q["first"] = now
            (ended if q["left"] <= 0 else still).append(q)
        self.running = still
        return ended


def simulate(sessions: list, arrivals: list, cap: int, wall: float, model: dict) -> dict:
    """Replay sessions[i] (its requests) arriving at arrivals[i] until `wall`: the answered requests as (t_send, ttft,
    latency, output tokens), a (t, sessions in service, requests in flight) record a minute, each session's start, the
    sessions still waiting for a slot at the end, and the reloads."""
    events = [(t, 0, i) for i, t in enumerate(arrivals)]   # (time, 0 arrival or 1 send, session)
    heapq.heapify(events)
    server = Server(n_sessions=len(arrivals), model=model)
    slot_queue, done, lanes = [], [], []
    next_k, start_at = [0] * len(arrivals), [None] * len(arrivals)
    t, next_lane, live, in_flight = 0.0, LANES_S, 0, 0
    while t < wall:
        while events and events[0][0] <= t:
            _when, kind, i = heapq.heappop(events)
            if kind == 0 and live >= cap:
                slot_queue.append(i)
                continue
            if kind == 0:
                live, start_at[i] = live + 1, t
            _wait, n_out, prompt, uncached, _tool = sessions[i][next_k[i]]
            server.add(q=dict(s=i, k=next_k[i], t_send=t, need=prompt + n_out, prompt=prompt, uncached=uncached,
                              out=n_out, left=n_out, first=None, prefill_s=PREFILL_S_PER_TOKEN * uncached), now=t)
            in_flight += 1
        t += server.admit(now=t)
        while t >= next_lane:
            lanes.append((next_lane, live, in_flight))
            next_lane += LANES_S
        if not server.running:
            if server.waiting and server.free_newest_pin(now=t):
                continue
            if not events:
                break
            t = min(max(events[0][0], t), wall)
            continue
        step = model["t0"] + model["t1"] * server.prompts
        t += step
        for q in server.decode_step(now=t, step=step):
            i = q["s"]
            in_flight -= 1
            done.append((q["t_send"], q["first"] - q["t_send"], t - q["t_send"], q["out"]))
            next_k[i] += 1
            last = next_k[i] >= len(sessions[i])
            server.finish(q=q, now=t, tool=None if last else sessions[i][q["k"]][4])
            if not last:
                heapq.heappush(events, (t + sessions[i][next_k[i]][0], 1, i))
                continue
            live -= 1
            if slot_queue:
                j = slot_queue.pop(0)
                live, start_at[j] = live + 1, t
                heapq.heappush(events, (t, 1, j))
    return dict(done=done, lanes=lanes, start_at=start_at, waiting_at_end=len(slot_queue), reloads=server.reloads)


def window_stats(res: dict, lo: float, hi: float) -> dict:
    w = [d for d in res["done"] if lo <= d[0] < hi]
    ln = [x for x in res["lanes"] if lo <= x[0] <= hi]
    ttft = sorted(d[1] for d in w)
    return dict(x=len(w) / (hi - lo), out_tok_s=sum(d[3] for d in w) / (hi - lo), ttft=st.mean(ttft),
                p50=cs.q(ttft, 0.5), p99=cs.q(ttft, 0.99), decode=st.mean(d[2] - d[1] for d in w),
                live=st.mean(x[1] for x in ln), in_flight=st.mean(x[2] for x in ln))


def first_full(res: dict, cap: int):
    full = [t for t, live, _f in res["lanes"] if live >= cap]
    return min(full) if full else None


def ordered(finished: dict, count: int) -> tuple:
    """(count sessions in arrival order, how many are stand-ins): an unfinished one reuses a finished one."""
    ranks = sorted(finished)
    out = [finished[i] if i in finished else finished[ranks[i % len(ranks)]] for i in range(count)]
    return out, sum(i not in finished for i in range(count))


def check(cell: str, seed: int, method: str, finished: dict, model: dict) -> None:
    """The model against the method's closed-loop window at each finished point of the cell."""
    print(f"check, {method}: model / measured over its closed-loop windows (closed_loop.py's accounting)")
    print(f"{'cap':>4} {'window s':>11} | {'X /s':>11} | {'mean TTFT s':>13} | {'p50 s':>11} | {'p99 s':>15} | "
          f"{'decode s':>13} | {'in flight':>13} | {'reloads':>7}")
    for cap, pd in cl.complete_points(cell=cell, seed=seed):
        s = cs.settings(pd)
        runs = {f[0]: f for f in (line.split() for line in open(os.path.join(pd, "manifest.txt"))) if len(f) >= 3}
        if method not in runs:
            continue
        reqs, lanes = cl.read_client(os.path.join(cs.RES, runs[method][1], runs[method][2], "client.jsonl"))
        win = cl.full_slot_window(lanes=lanes, cap=cap, settle=SETTLE_S, duration=float(s["DURATION"]))
        if win is None:
            continue
        got = cl.accounting(reqs=reqs, lanes=lanes, lo=win[0], hi=win[1], n_slots=cap)
        ttft = sorted(r[1] for r in reqs if win[0] <= r[0] < win[1])
        k = cs.trees_of(pd)[method]
        sessions, _stand = ordered(finished=finished, count=k)
        arrivals = arrival_times(seed=seed, rate=float(s["RATE"]), until=float(s["DURATION"]), limit=k)
        res = simulate(sessions=sessions, arrivals=arrivals, cap=cap, wall=float(s["DURATION"]), model=model)
        w = window_stats(res=res, lo=win[0], hi=win[1])
        print(f"{cap:4d} {win[0]:5.0f}-{win[1]:<5.0f} | {w['x']:4.2f} / {got['x_per_s']:4.2f} | "
              f"{w['ttft']:5.2f} / {got['ttft_s']:5.2f} | {w['p50']:4.2f} / {cs.q(ttft, 0.5):4.2f} | "
              f"{w['p99']:6.1f} / {cs.q(ttft, 0.99):6.1f} | {w['decode']:5.2f} / {got['decode_s']:5.2f} | "
              f"{w['in_flight']:5.1f} / {got['in_flight']:5.1f} | {res['reloads']:7d}")


def sweep_row(finished: dict, order_seed, seed: int, rate: float, run: dict, model: dict) -> dict:
    """One rate's estimate; order_seed None keeps the cell's session order, else it reshuffles the finished sessions.
    run holds the cap, the wall cap and the window's two ends."""
    arrivals = arrival_times(seed=seed, rate=rate, until=run["wall"], limit=10 ** 9)
    if order_seed is None:
        sessions, stand = ordered(finished=finished, count=len(arrivals))
    else:
        pool = [finished[i] for i in sorted(finished)]
        random.Random(f"{order_seed}:stand-in order").shuffle(pool)
        sessions, stand = [pool[i % len(pool)] for i in range(len(arrivals))], len(arrivals)
    res = simulate(sessions=sessions, arrivals=arrivals, cap=run["cap"], wall=run["wall"], model=model)
    lo, hi = run["lo"], run["hi"]
    inside = [i for i, t in enumerate(arrivals) if lo <= t < hi]
    return dict(rate=rate, k=len(arrivals), arrive=len(inside) / (hi - lo),
                offered=sum(len(sessions[i]) for i in inside) / (hi - lo), full=first_full(res=res, cap=run["cap"]),
                waiting=res["waiting_at_end"], stand=stand, **window_stats(res=res, lo=lo, hi=hi))


def print_sweep(rows: list, method: str, run: dict, seed: int) -> None:
    print(f"\nsweep, {method}: cap {run['cap']}, wall cap {run['wall']:.0f} s, window {run['lo']:.0f}-{run['hi']:.0f} "
          f"s, seed {seed} (K = sessions arriving before the wall cap)")
    print(f"{'rate /s':>7} {'K':>4} {'arrive /s':>9} {'offered req/s':>13} {'answered req/s':>14} {'out tok/s':>9} "
          f"{'in service':>10} {'in flight':>9} {'TTFT mean':>9} {'p50':>6} {'p99':>7} {'slots full from s':>17} "
          f"{'waiting at wall':>15} {'stand-ins':>9}")
    for r in rows:
        full = "never" if r["full"] is None else f"{r['full']:.0f}"
        print(f"{r['rate']:7.3f} {r['k']:4d} {r['arrive']:9.4f} {r['offered']:13.2f} {r['x']:14.2f} "
              f"{r['out_tok_s']:9.0f} {r['live']:10.1f} {r['in_flight']:9.1f} {r['ttft']:9.2f} {r['p50']:6.2f} "
              f"{r['p99']:7.2f} {full:>17} {r['waiting']:15d} {r['stand']:9d}")


def print_spread(finished: dict, method: str, rates: list, seeds: list, run: dict, model: dict) -> None:
    print(f"\nspread, {method}: {len(seeds)} other arrival seeds, the finished sessions reshuffled (stand-ins for "
          f"other seeds)")
    print(f"{'rate /s':>7} {'answered req/s':>16} {'TTFT mean s (median)':>24} {'p99 s (median)':>26} "
          f"{'in service':>11} {'runs with all slots in use':>27}")
    for rate in rates:
        rows = [sweep_row(finished=finished, order_seed=n, seed=n, rate=rate, run=run, model=model) for n in seeds]
        xs, ts, live = [r["x"] for r in rows], [r["ttft"] for r in rows], [r["live"] for r in rows]
        tails = [r["p99"] for r in rows]
        full = sorted(r["full"] for r in rows if r["full"] is not None)
        when = f", first at {full[0]:.0f} to {full[-1]:.0f} s" if full else ""
        print(f"{rate:7.3f} {min(xs):7.2f} to {max(xs):5.2f} {min(ts):7.2f} to {max(ts):5.2f} ({st.median(ts):5.2f}) "
              f"{min(tails):7.1f} to {max(tails):6.1f} ({st.median(tails):6.1f}) {min(live):4.0f} to {max(live):3.0f} "
              f"{len(full):6d} of {len(rows)}{when}")


def print_side_by_side(rows: dict, run: dict, seed: int) -> None:
    """rows: {method: its sweep rows}."""
    print(f"\nside by side: cap {run['cap']}, seed {seed}, window {run['lo']:.0f}-{run['hi']:.0f} s "
          f"(per method: answered req/s, mean TTFT s, p99 TTFT s)")
    print(f"{'rate /s':>7} {'arrive /s':>9} " + " ".join(f"{m:>26}" for m in rows))
    for i, first in enumerate(next(iter(rows.values()))):
        cells = " ".join(f"{r[i]['x']:8.2f} {r[i]['ttft']:8.2f} {r[i]['p99']:8.1f}" for r in rows.values())
        print(f"{first['rate']:7.3f} {first['arrive']:9.4f} {cells}")


def method_run(cell: str, method: str, cap: int, seed: int):
    """The client record of the method's run at this cap, or None."""
    found = sorted(glob.glob(os.path.join(cell, method, f"n{cap}_s{seed}", "programs_*", "client.jsonl")))
    return found[-1] if found else None


def gpu_pool_tokens(point: str) -> float:
    """GPU_KV_TOKENS of the point's model profile, the pool every method is pinned to."""
    profile = os.path.join(cs.AC, cs.settings(point)["MODEL_PROFILE"])
    return float(next(line.split("=", 1)[1] for line in open(profile) if line.startswith("GPU_KV_TOKENS=")))


def model_of(cell: str, method: str, points: list, seed: int) -> dict:
    """The method's model: its METHODS entry, its pool in tokens and its decode step fitted on its lowest-cap run."""
    low = method_run(cell=cell, method=method, cap=points[0][0], seed=seed)
    if low is None:
        sys.exit(f"STOP: {cell} has no {method} run at cap {points[0][0]}")
    t0, t1, r2 = fit_decode(low)
    cfg = METHODS[method]
    pool = cfg["pool_share"] * gpu_pool_tokens(points[0][1])
    order = f"oldest session first, {cfg['pin_s']:g} s pin" if cfg["oldest_first"] else "arrival order"
    print(f"{method}: decode step = {1000 * t0:.1f} ms + {1e6 * t1:.3f} ms per 1,000 prompt tokens running (R^2 "
          f"{r2:.2f}, its cap-{points[0][0]} run); batch limit {pool:,.0f} tokens; queue: {order}; reload "
          f"{1e6 * cfg['reload_s_per_token']:.1f} us a token")
    return dict(pool=pool, t0=t0, t1=t1, oldest_first=cfg["oldest_first"], pin_s=cfg["pin_s"],
                reload_s_per_token=cfg["reload_s_per_token"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cell", help="a cell folder with finished runs, absolute or relative to agent_cache/")
    ap.add_argument("--cap", type=int, default=48)
    ap.add_argument("--wall-s", type=float, default=3600.0, help="the wall cap of a sweep run (DURATION)")
    ap.add_argument("--rates", default="0.025,0.05,0.075,0.125", help="sessions a second, comma-separated")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warm-s", type=float, default=900.0, help="the window starts here")
    ap.add_argument("--spread", type=int, default=8, help="other seeds for the spread table (0 skips it)")
    ap.add_argument("--methods", default=",".join(METHODS), help=f"comma-separated, of {', '.join(METHODS)}")
    a = ap.parse_args()
    cell = a.cell if os.path.isabs(a.cell) else os.path.join(cs.AC, a.cell)
    methods = a.methods.split(",")
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        sys.exit(f"STOP: no model for {unknown} (modelled: {', '.join(METHODS)})")
    points = cl.complete_points(cell=cell, seed=a.seed)
    if not points:
        sys.exit(f"STOP: no finished point of seed {a.seed} in {cell}/points")
    finished = sessions_of(cell=cell, seed=a.seed)
    if not finished:
        sys.exit(f"STOP: {cell} has no finished session")
    print(f"{len(finished)} finished sessions of seed {a.seed} (ranks 0 to {max(finished)})")
    run = dict(cap=a.cap, wall=a.wall_s, lo=a.warm_s, hi=a.wall_s - cl.WALL_MARGIN_S)
    rates = [float(v) for v in a.rates.split(",")]
    seeds = list(range(a.seed + 1, a.seed + 1 + a.spread))
    rows = {}
    for method in methods:
        print()
        model = model_of(cell=cell, method=method, points=points, seed=a.seed)
        check(cell=cell, seed=a.seed, method=method, finished=finished, model=model)
        rows[method] = [sweep_row(finished=finished, order_seed=None, seed=a.seed, rate=r, run=run, model=model)
                        for r in rates]
        print_sweep(rows=rows[method], method=method, run=run, seed=a.seed)
        if seeds:
            print_spread(finished=finished, method=method, rates=rates, seeds=seeds, run=run, model=model)
    print_side_by_side(rows=rows, run=run, seed=a.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
