"""Sessions, not requests: how long each of a point's K sessions waited from its arrival. CPU only, host or container.

    python3 -B session_summary.py <point folder: absolute or relative to agent_cache/> [--csv]

Per-request TTFT leaves out a session's wait for a slot under the cap, and a system that admits new sessions late
(Continuum's job-level FCFS) moves that wait into its first request's TTFT instead. Timing every session from its
arrival puts both waits in one number. Arrival times are the client's own (random.Random("<seed>:arrivals"),
expovariate(RATE)); session i is the i-th to arrive (play ids follow arrival order, cell_summary.py's fifo column). A
session with no reply, or not finished, when the client stopped counts as waiting past the stop (censored), so medians
over all K stay defined while fewer than half are censored. Per method:
  first reply   time from arrival to the first token of the session's first request
  finished      time from arrival to the session's last reply, for sessions whose every request was answered
  later TTFT    median TTFT of the requests after the first (the wait within a session)
--csv also writes <point>/session_summary.csv (one row a method and session group).
"""
import argparse
import csv
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cell_summary as cs  # noqa: E402

GROUPS = (("all", lambda i, n: True), ("first N", lambda i, n: i < n), ("after the first N", lambda i, n: i >= n))


def arrivals(seed: int, rate: float, k: int) -> list:
    rng, t, out = random.Random(f"{seed}:arrivals"), 0.0, []
    for _ in range(k):
        out.append(t)
        t += rng.expovariate(rate)
    return out


def sessions(path: str, k: int) -> tuple:
    """Per play id: first reply time and finish time (seconds since the client started, None if none), and the
    client's stop time; also the later requests' TTFTs."""
    first, end, later, header, plays, stop = {}, {}, [], {}, [], None
    for line in open(path):
        d = json.loads(line)
        kind = d.get("kind")
        if kind == "req" and d.get("phase") == "profile" and d.get("ttft") is not None and not d.get("error"):
            if d["stream"] == 0 and d["k"] == 0:
                first[d["play"]] = d["t_send"] + d["ttft"]
            else:
                later.append(d["ttft"])
        elif kind == "first_token" and d["rid"].endswith("-t0"):   # a first request still decoding at the stop
            play = int(d["rid"].rsplit("-c", 1)[1].split("-t")[0])
            first.setdefault(play, d["t_send"] + d["ttft"])
        elif kind == "play":
            plays.append(d)
        elif kind == "run":
            header = d
        elif kind == "summary":
            stop = d["elapsed_s"]
    times = cs.request_times(header)
    sent = {}
    for line in open(path):
        d = json.loads(line)
        if d.get("kind") == "req" and d.get("phase") == "profile":
            sent[d["play"]] = sent.get(d["play"], 0) + 1
    for p in plays:
        if sent.get(p["play"], 0) == cs.to_send(times[p["tree"]], p.get("cut", 0.0)):
            end[p["play"]] = p["end"]
    return first, end, later, stop


def quantile(xs: list, p: float):
    """cs.q over all sessions, with censored ones (None) above every observed value; None when the quantile is one."""
    xs = sorted(xs, key=lambda x: (x is None, x or 0.0))
    v = xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None
    return v


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("point")
    ap.add_argument("--csv", action="store_true")
    a = ap.parse_args()
    pd = a.point if os.path.isabs(a.point) else os.path.join(cs.AC, a.point)
    s = cs.settings(pd)
    n, trees = int(s["CAP"]), cs.trees_of(pd)
    rows = []
    for line in open(os.path.join(pd, "manifest.txt")):
        f = line.split()
        if len(f) < 3:
            continue
        label, k = f[0], trees.get(f[0])
        arr = arrivals(int(s["SEED"]), float(s["RATE"]), k)
        first, end, later, stop = sessions(os.path.join(cs.RES, f[1], f[2], "client.jsonl"), k)
        for g, keep in GROUPS:
            ids = [i for i in range(k) if keep(i, n)]
            fr = [first[i] - arr[i] if i in first else None for i in ids]
            fin = [end[i] - arr[i] if i in end else None for i in ids]
            rows.append({"method": label, "group": g, "sessions": len(ids),
                         "replied": sum(x is not None for x in fr), "first_reply_p50_s": quantile(fr, 0.5),
                         "first_reply_p90_s": quantile(fr, 0.9), "finished": sum(x is not None for x in fin),
                         "finished_p50_s": quantile(fin, 0.5),
                         "finished_by_1h": sum(x is not None and x <= 3600 for x in fin),
                         "finished_by_2h": sum(x is not None and x <= 7200 for x in fin),
                         "later_ttft_p50_s": cs.q(later, 0.5) if g == "all" else None, "stop_s": stop})
    f = lambda x: "past stop" if x is None else f"{x:,.0f}" if x >= 100 else f"{x:.1f}"
    print(f"point {a.point}: K sessions from arrival, censored at the client's stop; N = {n}")
    print(f"{'method':>18} {'group':>18} | {'replied':>7} {'1st reply p50':>13} {'p90':>9} | {'finished':>8} "
          f"{'p50':>9} {'by 1 h':>6} {'by 2 h':>6} | later TTFT p50")
    for r in rows:
        print(f"{r['method']:>18} {r['group']:>18} | {r['replied']:>3}/{r['sessions']:<3} {f(r['first_reply_p50_s']):>13} "
              f"{f(r['first_reply_p90_s']):>9} | {r['finished']:>8} {f(r['finished_p50_s']):>9} "
              f"{r['finished_by_1h']:>6} {r['finished_by_2h']:>6} | "
              f"{'' if r['later_ttft_p50_s'] is None else f(r['later_ttft_p50_s'])}")
    if a.csv:
        with open(os.path.join(pd, "session_summary.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
