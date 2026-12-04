"""The closed-loop accounting behind a cell's knee (KNEE.md in the cell): per method and cap, the throughput, TTFT, decode
time and think gap while every slot is in use, with Little's law's check. CPU only.

    python3 -B closed_loop.py <cell folder: absolute or relative to agent_cache/> [--seed 0] [--settle 240] [--csv]
    python3 -B closed_loop.py --client <client.jsonl> --window 1200-1800 [--window LO-HI ...]

Each session in service repeats one cycle: wait for the first token (TTFT), receive the reply (decode: latency - TTFT),
think (the recorded gap the client waits before the session's next request, wait_s), send again. With N sessions in
service, Little's law gives N = X (TTFT + decode + think), X being the requests answered a second, so
TTFT = N / X - (decode + think).

Cell mode: the window is the stretch in which all cap slots are in use, from the first "lanes" record (one a minute)
with live = cap, plus --settle seconds (a run's first requests have shorter prompts and run faster), to the last
such record, and at most to WALL_MARGIN_S before the wall cap (DURATION): a request sent later
may be cut before its reply and leave no record. A point counts once every method of its queue is in its manifest.
--csv also writes <cell>/closed_loop_s<seed>.csv.
Client mode: the same accounting for one client.jsonl over given windows (seconds since the client's start), with N
the mean of the "lanes" records' live in the window (any run, e.g. a campaign's).
Requests count by send time. Columns: the requests answered among those sent in the window, X (their count over the
window's length), the mean TTFT, decode and think over those requests (think is 0 for a session's first request: a
freed slot passes straight to the next session, so Little's law takes the mean over all requests), the cycle (their
sum), N / X - (decode + think) beside the measured TTFT, the median decode time per output token after the first,
and the work a request brought: the mean prompt, its uncached part (prompt - cached tokens, what the server
prefilled) and the request's position in its session (k, 0 for its first). Across caps X counts requests, not work:
a run whose sessions are further along sends longer prompts (the SWE-bench prompts grow with k).
"""
import argparse
import csv
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cell_summary as cs  # noqa: E402

ORDER = ("unified", "sglang_hicache", "vllm_lmcache", "continuum_lmcache", "tokencake")
# Arbitrary margin, longer than nearly every TTFT + decode at cap 128 (mean 80 to 180 s there).
WALL_MARGIN_S = 600.0


def complete_points(cell: str, seed: int) -> list:
    """(cap, point folder) of every point of this seed whose manifest holds every method of its queue, by cap."""
    out = []
    for name in sorted(os.listdir(os.path.join(cell, "points"))):
        m = re.fullmatch(rf"n(\d+)_s{seed}", name)
        pd = os.path.join(cell, "points", name)
        if not m or not os.path.exists(os.path.join(pd, "manifest.txt")):
            continue
        done = {line.split()[0] for line in open(os.path.join(pd, "manifest.txt")) if line.split()}
        if set(cs.trees_of(pd)) <= done:
            out.append((int(m[1]), pd))
    return sorted(out)


def read_client(path: str) -> tuple:
    """(answered requests as (t_send, ttft, decode, wait_s, is a session's first, output tokens, prompt tokens,
    cached tokens, k), lanes as (t, live, in_flight, timers))."""
    reqs, lanes = [], []
    with open(path) as fh:
        for line in fh:
            is_req = '"kind":"req"' in line or '"kind": "req"' in line
            if not is_req and '"kind":"lanes"' not in line and '"kind": "lanes"' not in line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # a running client's partial last line
            if not is_req:
                lanes.append((r["t"], r["live"], r["in_flight"], r["timers"]))
            elif r.get("phase") == "profile" and r.get("ttft") is not None and not r.get("error"):
                reqs.append((r["t_send"], r["ttft"], (r.get("latency") or r["ttft"]) - r["ttft"], r.get("wait_s") or 0.0,
                             r.get("stream", 0) == 0 and r.get("k", 0) == 0, r.get("completion_tokens") or 0,
                             r.get("prompt_tokens") or 0, r.get("cached_tokens") or 0, r.get("k", 0)))
    return reqs, lanes


def accounting(reqs: list, lanes: list, lo: float, hi: float, n_slots) -> dict:
    """The window's accounting; n_slots None takes N as the mean live of the window's lanes records."""
    w = [r for r in reqs if lo <= r[0] < hi]
    ln = [x for x in lanes if lo <= x[0] <= hi]
    n = len(w)
    x = n / (hi - lo)
    live = sum(v[1] for v in ln) / len(ln)
    ttft, dec = sum(r[1] for r in w) / n, sum(r[2] for r in w) / n
    think = sum(0.0 if r[4] else r[3] for r in w) / n
    per_tok = sorted(1000 * r[2] / (r[5] - 1) for r in w if r[5] > 1)
    big_n = live if n_slots is None else n_slots
    return dict(window_from_s=round(lo, 1), window_to_s=round(hi, 1), requests=n, x_per_s=round(x, 3),
                ttft_s=round(ttft, 2), decode_s=round(dec, 2), think_s=round(think, 2),
                cycle_s=round(ttft + dec + think, 2), little_ttft_s=round(big_n / x - (dec + think), 2),
                decode_ms_per_token_p50=round(per_tok[len(per_tok) // 2], 1) if per_tok else None,
                live=round(live, 1), in_flight=round(sum(v[2] for v in ln) / len(ln), 1),
                timers=round(sum(v[3] for v in ln) / len(ln), 1), prompt_tok=round(sum(r[6] for r in w) / n),
                uncached_tok=round(sum(r[6] - r[7] for r in w) / n), k_mean=round(sum(r[8] for r in w) / n, 1))


def full_slot_window(lanes: list, cap: int, settle: float, duration: float):
    full = [t for t, live, _f, _t in lanes if live >= cap]
    if not full:
        return None
    lo, hi = min(full) + settle, min(max(full), duration - WALL_MARGIN_S)
    return (lo, hi) if hi > lo else None


def print_rows(rows: list) -> None:
    print(f"{'method':18s} {'N':>5s} {'window s':>12s} {'requests':>8s} {'X /s':>6s} {'TTFT':>7s} {'decode':>7s} "
          f"{'think':>6s} {'cycle':>7s} {'N/X-(d+t)':>9s} {'ms/tok':>6s} {'live':>5s} {'in fl':>5s} {'timers':>6s} "
          f"{'prompt':>7s} {'uncach':>6s} {'k':>5s}")
    for r in rows:
        print(f"{r['method']:18s} {r['cap']:>5} {r['window_from_s']:5.0f}-{r['window_to_s']:<6.0f} {r['requests']:8d} "
              f"{r['x_per_s']:6.3f} {r['ttft_s']:7.2f} {r['decode_s']:7.2f} {r['think_s']:6.2f} {r['cycle_s']:7.2f} "
              f"{r['little_ttft_s']:9.2f} {r['decode_ms_per_token_p50'] or 0:6.1f} {r['live']:5.1f} {r['in_flight']:5.1f} "
              f"{r['timers']:6.1f} {r['prompt_tok']:7d} {r['uncached_tok']:6d} {r['k_mean']:5.1f}")


def cell_rows(cell: str, seed: int, settle: float) -> list:
    points = complete_points(cell, seed)
    if not points:
        sys.exit(f"STOP: no point of seed {seed} in {cell}/points has every method done")
    rows = []
    for cap, pd in points:
        duration = float(cs.settings(pd)["DURATION"])
        for line in open(os.path.join(pd, "manifest.txt")):
            f = line.split()
            if len(f) < 3:
                continue
            reqs, lanes = read_client(os.path.join(cs.RES, f[1], f[2], "client.jsonl"))
            win = full_slot_window(lanes, cap, settle, duration)
            if win is None:
                print(f"{f[0]} at cap {cap}: the slots never all filled for {settle:.0f} s; left out", file=sys.stderr)
                continue
            rows.append(dict(method=f[0], cap=cap, **accounting(reqs, lanes, *win, n_slots=cap)))
    rows.sort(key=lambda r: (ORDER.index(r["method"]) if r["method"] in ORDER else len(ORDER), r["method"], r["cap"]))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cell", nargs="?", help="the cell folder holding points/, absolute or relative to agent_cache/")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--settle", type=float, default=240.0, help="seconds skipped after the slots first fill")
    ap.add_argument("--csv", action="store_true")
    ap.add_argument("--client", help="client mode: one client.jsonl")
    ap.add_argument("--window", action="append", default=[], help="client mode: LO-HI seconds, repeatable")
    a = ap.parse_args()
    if a.client:
        if not a.window:
            sys.exit("STOP: client mode needs at least one --window LO-HI")
        reqs, lanes = read_client(a.client)
        rows = []
        for spec in a.window:
            lo, hi = (float(v) for v in spec.split("-"))
            got = accounting(reqs, lanes, lo, hi, n_slots=None)
            rows.append(dict(method="client", cap=f"{got['live']:.0f}", **got))
        print_rows(rows)
        return 0
    if not a.cell:
        sys.exit("STOP: give a cell folder, or --client with --window")
    cell = a.cell if os.path.isabs(a.cell) else os.path.join(cs.AC, a.cell)
    rows = cell_rows(cell, a.seed, a.settle)
    print_rows(rows)
    if a.csv:
        out = os.path.join(cell, f"closed_loop_s{a.seed}.csv")
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
