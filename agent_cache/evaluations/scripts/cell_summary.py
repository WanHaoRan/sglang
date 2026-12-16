"""One table per evaluation cell: what each system served and how fast (EVAL_PLAN.md sections 3.1 and 3.5). CPU only.

    python3 -B cell_summary.py <point folder: absolute, relative to agent_cache/, or a name under results/> [--csv]

Reads the cell's settings.env (CAP), queue.txt (each arm's --trees K) and manifest.txt (finished arms), then each
arm's client.jsonl, and the trace through the client's own load_trees (each session's request count). Per arm:
  sessions  sessions with every request answered (or failed), against K; "cut", sessions the wall cap ended with
            requests unsent (they have a play record too); and sessions started (the rest were waiting on a reply when
            the client stopped); "wall" when the wall cap (DURATION) ended the run first
  requests  requests answered, errors, requests the client abandoned at the wall cap (skipped; sessions over
            --max-context are dropped before the run, client.log)
  TTFT      mean, p50, p90 and p99 over every request of the run, and the mean over the steady third (the sessions
            that arrived N to 2N - 1: they arrive once the cap is full, the same sessions in every system; their
            requests count whether or not the wall cap cut the session)
  cached    cached prompt tokens over prompt tokens, as the server reported them
  slot wait mean and largest wait of a session for a free slot under the cap (start - arrival), over the sessions
            with a play record (all of them unless the wall cap ended the run)
--csv also writes <cell>/cell_summary.csv.
"""
import argparse
import csv
import functools
import hashlib
import json
import os
import statistics as st
import sys
import types

AC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RES = os.path.join(AC, "results")
CONTAINER_AC = "/sgl-workspace/sglang/agent_cache"


# The run arguments scripts/replay_programs.py's load_trees reads; runs that agree on them replayed the same programs.
LOAD_TREES_ARGS = ("trace", "wait_field", "split_idle", "split_compaction", "max_context", "sample", "seed", "trees")
# The files that decide each session's requests, checked against a point's inputs.sha256 (run_baselines.sh's pins).
COUNT_INPUTS = ("scripts/replay_programs.py", "scripts/program_trace.py")


@functools.lru_cache(maxsize=None)
def _request_times(key: tuple) -> dict:
    """{program tree id: each stream's request times}, from replay_programs.load_trees on the run's own arguments, so a
    split or filtered program counts as the client replayed it."""
    try:
        import aiohttp  # noqa: F401
    except ImportError:   # the host has no aiohttp; load_trees never uses it, only the module's HTTP side does
        sys.modules["aiohttp"] = types.ModuleType("aiohttp")
    sys.path.insert(0, os.path.join(AC, "scripts"))
    import replay_programs

    a = argparse.Namespace(**dict(key))
    _, trees, _ = replay_programs.load_trees(a)
    out = {t["tree"]: [[r["t"] for r in s["requests"]] for s in t["streams"]] for t in trees}
    if len(out) != len(trees):
        sys.exit(f"STOP: {a.trace} has repeated program ids, so sessions cannot be matched to their requests")
    return out


def host_trace(path: str) -> str:
    return AC + path[len(CONTAINER_AC):] if not os.path.exists(path) and path.startswith(CONTAINER_AC) else path


def request_times(header: dict) -> dict:
    args = dict(header["args"], trace=host_trace(header["args"]["trace"]))
    return _request_times(tuple((k, args.get(k)) for k in LOAD_TREES_ARGS))


def to_send(times: list, cut: float) -> int:
    """Requests a session sends when it starts at recorded time cut: in each stream, from its first request at or
    after the cut (Play.start_k in replay_programs.py); 0 for an arrival-mode session."""
    return sum(len(ts) - next((k for k, t in enumerate(ts) if t >= cut), len(ts)) for ts in times)


def check_pins(cd: str, trace: str) -> None:
    """Stop when the trace or the client code changed since the point's launch: the request counts would not match."""
    pins = os.path.join(cd, "inputs.sha256")
    if not os.path.exists(pins):
        return
    tail = "/" + os.path.relpath(trace, AC)   # run_baselines.sh pins the trace by the launching host's absolute path
    for line in open(pins):
        want, name = line.split(maxsplit=1)
        path = trace if ("/" + name.strip()).endswith(tail) else os.path.normpath(os.path.join(AC, name.strip()))
        if name.strip() in COUNT_INPUTS or path == trace:
            with open(path, "rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != want:
                    sys.exit(f"STOP: {path} changed since {cd} was launched ({pins}); its session counts would not match")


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
    reqs, plays, summary, header = [], [], {}, {}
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
            elif k == "run":
                header = d
    # A session the wall cap ends between requests writes a play record with its later requests unsent.
    times = request_times(header)
    sent = {}
    for r in reqs:
        sent[r["play"]] = sent.get(r["play"], 0) + 1
    finished = sum(sent.get(p["play"], 0) == to_send(times[p["tree"]], p.get("cut", 0.0)) for p in plays)
    # A play id is given when a session starts, and the cap admits sessions first come first served, so it is the
    # session's arrival rank; unlike the play records, it also covers sessions the wall cap cut.
    arrived = [p["play"] for p in sorted(plays, key=lambda p: (p.get("arrival_s", p.get("start", 0.0)), p["play"]))]
    ok = [r for r in reqs if r.get("ttft") is not None and not r.get("error")]
    ttft = [r["ttft"] for r in ok]
    steady = [r["ttft"] for r in ok if n <= r["play"] < 2 * n]
    prompt = sum(r.get("prompt_tokens") or 0 for r in ok)
    cached = sum(r.get("cached_tokens") or 0 for r in ok)
    waits = [p["start"] - p["arrival_s"] for p in plays if "arrival_s" in p]
    return {"sessions": finished, "cut": len(plays) - finished, "started": summary.get("plays"),
            "fifo": arrived == sorted(arrived),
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
    check_pins(cd, os.path.normpath(host_trace(s["TRACE"])))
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
    print(f"{'arm':>18} | {'sessions':>9} {'cut':>4} {'start':>5} {'ended':>5} | {'requests':>8} {'err':>4} {'skip':>5} | "
          f"{'TTFT mean':>9} {'p50':>7} {'p90':>7} {'p99':>7} | {'steady':>13} | {'cached':>6} | slot wait")
    for r in rows:
        f = lambda x, d=3: "-" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))
        print(f"{r['label']:>18} | {r['sessions']:>4}/{f(r['K']):<4} {r['cut']:>4} {f(r['started']):>5} {r['ended']:>5} | {r['requests']:>8} "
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
