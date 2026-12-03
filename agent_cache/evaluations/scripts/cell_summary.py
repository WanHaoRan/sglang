"""One table per evaluation cell: what each system served and how fast (EVAL_PLAN.md sections 3.1 and 3.5). CPU only.

    python3 -B cell_summary.py <point folder: absolute, relative to agent_cache/, or a name under results/> [--csv]

Reads the cell's settings.env (CAP), queue.txt (each arm's --trees K) and manifest.txt (finished arms), then each
arm's client.jsonl. Per arm:
  sessions  finished sessions (play records) against K, and sessions started; "wall" when the wall cap (DURATION)
            ended the run first
  requests  requests answered, errors, requests the client abandoned at the wall cap (skipped; sessions over
            --max-context are dropped before the run, client.log)
  TTFT      mean, p50, p90 and p99 over every request of the run, and the mean over the steady third (the sessions
            that arrived N to 2N - 1: they arrive once the cap is full, the same sessions in every system; their
            requests count whether or not the wall cap cut the session)
  cached    cached prompt tokens over prompt tokens, as the server reported them
  slot wait mean and largest wait of a session for a free slot under the cap (start - arrival)
--csv also writes <cell>/cell_summary.csv.
"""
import argparse
import csv
import json
import os
import statistics as st
import sys

AC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RES = os.path.join(AC, "results")


def settings(cd: str) -> dict:
    out = {}
    for line in open(os.path.join(cd, "settings.env")):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k] = v
    return out


def trees_of(cd: str) -> dict:
    out = {}
    for line in open(os.path.join(cd, "queue.txt")):
        f = line.split()
        if len(f) >= 4 and not f[0].startswith("#"):
            cf = f[3].split(",")
            out[f[0]] = int(cf[cf.index("--trees") + 1]) if "--trees" in cf else None
    return out


def q(xs: list, p: float):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


def arm(path: str, n: int) -> dict:
    reqs, plays, summary = [], [], {}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            k = d.get("kind")
            if k == "req" and d.get("phase") == "profile":
                reqs.append(d)
            elif k == "play":
                plays.append(d)
            elif k == "summary":
                summary = d
    # A play id is given when a session starts, and the cap admits sessions first come first served, so it is the
    # session's arrival rank; unlike the play records, it also covers sessions the wall cap cut.
    arrived = [p["play"] for p in sorted(plays, key=lambda p: (p.get("arrival_s", p.get("start", 0.0)), p["play"]))]
    ok = [r for r in reqs if r.get("ttft") is not None and not r.get("error")]
    ttft = [r["ttft"] for r in ok]
    steady = [r["ttft"] for r in ok if n <= r["play"] < 2 * n]
    prompt = sum(r.get("prompt_tokens") or 0 for r in ok)
    cached = sum(r.get("cached_tokens") or 0 for r in ok)
    waits = [p["start"] - p["arrival_s"] for p in plays if "arrival_s" in p]
    return {"sessions": len(plays), "started": summary.get("plays"), "fifo": arrived == sorted(arrived),
            "requests": summary.get("profile", len(reqs)), "errors": summary.get("errors"),
            "skipped": summary.get("skipped"), "elapsed_s": summary.get("elapsed_s"),
            "ttft_mean": round(st.mean(ttft), 3) if ttft else None, "ttft_p50": q(ttft, 0.5),
            "ttft_p90": q(ttft, 0.9), "ttft_p99": q(ttft, 0.99),
            "steady_n": len(steady), "steady_mean": round(st.mean(steady), 3) if steady else None,
            "cached_share": round(cached / prompt, 4) if prompt else None,
            "slot_wait_mean": round(st.mean(waits), 1) if waits else None,
            "slot_wait_max": round(max(waits), 1) if waits else None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cell")
    ap.add_argument("--csv", action="store_true")
    a = ap.parse_args()
    cd = a.cell if os.path.isabs(a.cell) else next(
        (p for p in (os.path.join(AC, a.cell), os.path.join(RES, a.cell)) if os.path.isdir(p)), os.path.join(RES, a.cell))
    s = settings(cd)
    n, wall = int(s["CAP"]), float(s.get("DURATION") or 0)
    trees = trees_of(cd)
    rows = []
    for line in open(os.path.join(cd, "manifest.txt")):
        f = line.split()
        if len(f) < 3:
            continue
        label, run, prog = f[:3]
        r = arm(os.path.join(RES, run, prog, "client.jsonl"), n)
        k = trees.get(label)
        r.update(label=label, run=f"{run}/{prog}", K=k,
                 ended="wall" if wall and (r["elapsed_s"] or 0) >= wall - 1 else "done")
        rows.append(r)
    print(f"cell {a.cell}: cap N = {n}, wall cap {wall:.0f} s, steady third = sessions {n} to {2 * n - 1}")
    print(f"{'arm':>18} | {'sessions':>9} {'start':>5} {'ended':>5} | {'requests':>8} {'err':>4} {'skip':>5} | "
          f"{'TTFT mean':>9} {'p50':>7} {'p90':>7} {'p99':>7} | {'steady':>13} | {'cached':>6} | slot wait")
    for r in rows:
        f = lambda x, d=3: "-" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))
        print(f"{r['label']:>18} | {r['sessions']:>4}/{f(r['K']):<4} {f(r['started']):>5} {r['ended']:>5} | {r['requests']:>8} "
              f"{f(r['errors']):>4} {f(r['skipped']):>5} | {f(r['ttft_mean']):>9} {f(r['ttft_p50']):>7} "
              f"{f(r['ttft_p90']):>7} {f(r['ttft_p99']):>7} | {f(r['steady_mean']):>6} ({r['steady_n']:>4}) | "
              f"{f(r['cached_share'], 3):>6} | {f(r['slot_wait_mean'], 1)} / {f(r['slot_wait_max'], 1)} s")
    if a.csv and rows:
        with open(os.path.join(cd, "cell_summary.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    short = [r for r in rows if r["K"] and r["sessions"] < r["K"]]
    walled = [r["label"] for r in short if r["ended"] == "wall"]
    bad = [r["label"] for r in rows if r["errors"]] + [r["label"] for r in short if r["ended"] != "wall"]
    unordered = [r["label"] for r in rows if not r["fifo"]]
    if walled:
        print(f"WALL CAP: {walled} finished fewer than K sessions before the wall cap (load, not an error)")
    if unordered:
        print(f"CHECK: {unordered} started sessions out of arrival order, so play ids do not give the steady third")
    if bad:
        print(f"NOT CLEAN: {bad} (errors, or fewer sessions than K before the wall cap)")
    return 1 if bad or unordered else 0


if __name__ == "__main__":
    sys.exit(main())
