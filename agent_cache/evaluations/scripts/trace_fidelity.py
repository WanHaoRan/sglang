"""Check that replays followed their trace strictly (the author's rule of 2026-12-04): each session plays at most once,
and each of its recorded requests is sent once, in recorded order, with the recorded prompt and output lengths. Nothing
is added. A session ends short only where the run's wall cap (--duration) stopped it. CPU only.

    python3 -B trace_fidelity.py <cell folder: absolute or relative to agent_cache/> [--seed 0] [--csv]
    python3 -B trace_fidelity.py --client <client.jsonl> [--client ...]

A cell's runs are the finished methods its points' manifests list. Each run is checked from its client.jsonl, whose
"run" record holds the replay's resolved arguments, against the trace as scripts/replay_programs.py's load_trees reads
it with those arguments:
  options    Arrival mode, with nothing that adds, recycles, splits or starts a session mid-way: recipe none, lanes 0,
             start_window none, warmup none, split_idle none, split_compaction off, cache_bust none, plays 0.
  selection  Every played session is one of the first --trees of the replay's order, and plays at most once.
  requests   In each session and stream, k = 0, 1, ... in send order, each once.
             prompt_sent = the trace's prompt length = the server's prompt_tokens.
             out_target = the trace's out = the server's completion_tokens.
             wait_rec = the trace's wait.
             No warmup request and no error.
  ends       The sessions that started (the summary's plays) are the first of the replay's order. Each sends all its
             requests, or fewer only in a run that reached its wall cap. There, at most max_active sessions end short:
             those in service at the deadline, including any whose first request was still in flight and so left no
             record.
  server     Where the run folder has the vLLM server's end metrics, the server's finished requests = the client's
             recorded requests, up to the requests the client cancelled at the wall cap. So a retried request did not
             reach the server twice.
A run whose client.jsonl has no summary record is still running: its ends are not checked. Exits 1 when a finished run
fails a check. --csv writes <cell>/trace_fidelity_s<seed>.csv.
"""
import argparse
import csv
import functools
import json
import os
import re
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cell_summary as cs  # noqa: E402

# Resolved replay arguments that must hold, or the replay may add, recycle, split or cut sessions (replay_programs.py).
STRICT = {"recipe": "none", "lanes": 0, "start_window": None, "warmup": "none", "split_idle": None,
          "split_compaction": False, "cache_bust": "none", "plays": 0}
MAX_LISTED = 5   # failures printed per run


@functools.lru_cache(maxsize=None)
def trees_for(key: tuple) -> tuple:
    """(content, block tokens, the trees in the replay's order) from replay_programs.load_trees on the run's arguments."""
    try:
        import aiohttp  # noqa: F401
    except ImportError:   # the host has no aiohttp; load_trees never uses it
        sys.modules["aiohttp"] = types.ModuleType("aiohttp")
    sys.path.insert(0, os.path.join(cs.AC, "scripts"))
    import replay_programs

    header, trees, _ = replay_programs.load_trees(argparse.Namespace(**dict(key)))
    return header["content"], header.get("block_tokens") or 0, trees


def prompt_len(r: dict, content: str, block_tokens: int) -> int:
    """The prompt's token count as the replay builds it (program_trace.py: BlockPrompts or LengthPrompts)."""
    if content == "blocks":
        return (r["keep"] + len(r["new"])) * block_tokens + int(r.get("tail") or 0)
    return int(r["prefix"]) + int(r["append"])


def server_finished(run_dir: str):
    """Requests the vLLM server finished, from its end metrics; None when the run folder has none."""
    path = os.path.join(run_dir, "metrics_end_vllm.txt")
    if not os.path.exists(path):
        return None
    total = 0.0
    for line in open(path):
        if line.startswith("vllm:request_success_total{"):
            total += float(line.rsplit(None, 1)[1])
    return int(total)


def check_run(client: str, method: str = "", cap="") -> dict:
    run, reqs, plays, summary, cancelled = None, [], set(), None, 0
    with open(client) as fh:
        for line in fh:
            if '"kind":"req"' in line:
                try:
                    reqs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass   # a running client's partial last line
            elif '"kind":"play"' in line:
                plays.add(json.loads(line)["play"])
            elif '"kind":"run"' in line:
                run = json.loads(line)
            elif '"kind":"summary"' in line:
                summary = json.loads(line)
            elif '"kind":"cancelled"' in line:
                cancelled += json.loads(line)["tasks"]
    fails = []
    a = run["args"]
    for k, want in STRICT.items():
        if a.get(k) != want:
            fails.append(f"option {k} = {a.get(k)!r}, not {want!r}")
    if not a.get("arrival_rate"):
        fails.append("not arrival mode")
    args = dict(a, trace=cs.host_trace(a["trace"]))
    content, B, trees = trees_for(tuple((k, args.get(k)) for k in cs.LOAD_TREES_ARGS))
    order = {t["tree"]: i for i, t in enumerate(trees)}
    by_id = {t["tree"]: t for t in trees}

    # requests: grouped by play and stream, in send order
    seen_play_tree, streams, warm, errors, retried = {}, {}, 0, 0, 0
    for r in reqs:
        if r.get("phase") != "profile":
            warm += 1
            continue
        if r.get("error"):
            errors += 1
        if r.get("retried"):
            retried += 1
        tree = r["tree"]
        if tree not in by_id:
            fails.append(f"play {r['play']}: tree {tree} is not among the first {len(trees)} of the replay's order")
            continue
        prev = seen_play_tree.setdefault(tree, r["play"])
        if prev != r["play"]:
            fails.append(f"tree {tree} played twice (plays {prev} and {r['play']})")
        streams.setdefault((tree, r["stream"]), []).append(r)
    if warm:
        fails.append(f"{warm} warmup requests")
    if errors:
        fails.append(f"{errors} requests with an error")

    sent_by_tree, bad = {}, []
    for (tree, s), rs in streams.items():
        rs.sort(key=lambda x: x["t_send"])
        ks = [x["k"] for x in rs]
        if ks != list(range(len(ks))):
            bad.append(f"tree {tree} stream {s}: k sent in the order {ks[:8]}...")
        recorded = by_id[tree]["streams"][s]["requests"]
        for x in rs:
            if x["k"] >= len(recorded):
                bad.append(f"tree {tree} stream {s}: k {x['k']} past the trace's {len(recorded)} requests")
                continue
            t = recorded[x["k"]]
            want_p = prompt_len(t, content, B)
            if x["prompt_sent"] != want_p:
                bad.append(f"{x['rid']}: prompt {x['prompt_sent']} sent, {want_p} in the trace")
            if x.get("prompt_tokens") is not None and x["prompt_tokens"] != x["prompt_sent"]:
                bad.append(f"{x['rid']}: server counted {x['prompt_tokens']} prompt tokens, {x['prompt_sent']} sent")
            if x["out_target"] != t["out"]:
                bad.append(f"{x['rid']}: out_target {x['out_target']}, {t['out']} in the trace")
            if x.get("completion_tokens") is not None and x["completion_tokens"] != x["out_target"]:
                bad.append(f"{x['rid']}: server generated {x['completion_tokens']} tokens, {x['out_target']} asked")
            if x["wait_rec"] != t["wait"]:
                bad.append(f"{x['rid']}: wait_rec {x['wait_rec']}, {t['wait']} in the trace")
        sent_by_tree[tree] = sent_by_tree.get(tree, 0) + len(rs)
    fails += bad

    # ends: whole sessions, or cut at the wall cap only. Slots go to sessions in the replay's order (arrivals in
    # order, FIFO semaphore), so the sessions that started are the first `plays`. A session can start and still
    # record no request: its first request was in flight when the wall cap cancelled it.
    n_req = {t["tree"]: sum(len(s["requests"]) for s in t["streams"]) for t in trees}
    finished_run = summary is not None
    n_plays = summary["plays"] if finished_run else len(sent_by_tree)
    first = {t["tree"] for t in trees[:n_plays]}
    beyond = [t for t in sent_by_tree if t not in first]
    if finished_run and beyond:
        fails.append(f"{len(beyond)} sessions sent requests although they are past the first {n_plays} (the plays)")
    full = sum(1 for t in sent_by_tree if sent_by_tree[t] == n_req[t])
    short = [t for t in sent_by_tree if sent_by_tree[t] < n_req[t]]
    unanswered = [t for t in first if t not in sent_by_tree] if finished_run else []
    never = len(trees) - n_plays
    hit_cap = finished_run and a.get("duration") and summary["elapsed_s"] >= a["duration"]
    if finished_run:
        if (short or unanswered or never) and not hit_cap:
            fails.append(f"{len(short) + len(unanswered)} sessions short and {never} never started, yet the run ended "
                         f"before its wall cap ({summary['elapsed_s']} s of {a.get('duration')})")
        if hit_cap and len(short) + len(unanswered) > (a.get("max_active") or len(trees)):
            fails.append(f"{len(short) + len(unanswered)} sessions short at the wall cap, more than max_active "
                         f"{a.get('max_active')}")

    # server: no request reached it twice
    n_client = sum(sent_by_tree.values())
    srv = server_finished(os.path.dirname(os.path.dirname(client)))
    if srv is not None and finished_run and not n_client <= srv <= n_client + cancelled:
        fails.append(f"server finished {srv} requests, the client recorded {n_client} (+{cancelled} cancelled)")

    status = "FAIL" if fails else ("PASS" if finished_run else "RUNNING")
    return dict(method=method, cap=cap, run=os.path.basename(os.path.dirname(client)), status=status,
                sessions_listed=len(trees), started=n_plays, full=full, short=len(short) + len(unanswered), never=never,
                requests=n_client, retried=retried, server_finished=srv if srv is not None else "",
                wall_cap_hit=bool(hit_cap), failures=len(fails), first_failures=" | ".join(fails[:MAX_LISTED]))


def cell_runs(cell: str, seed: int) -> list:
    out = []
    for name in sorted(os.listdir(os.path.join(cell, "points"))):
        m = re.fullmatch(rf"n(\d+)_s{seed}", name)
        man = os.path.join(cell, "points", name, "manifest.txt")
        if not m or not os.path.exists(man):
            continue
        for line in open(man):
            f = line.split()
            if len(f) >= 3:
                out.append((f[0], int(m[1]), os.path.join(cs.RES, f[1], f[2], "client.jsonl")))
    return sorted(out, key=lambda x: (x[1], x[0]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cell", nargs="?", help="the cell folder holding points/, absolute or relative to agent_cache/")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--client", action="append", default=[], help="check this client.jsonl (repeatable)")
    ap.add_argument("--csv", action="store_true")
    a = ap.parse_args()
    if a.client:
        runs = [("", "", c) for c in a.client]
    elif a.cell:
        cell = a.cell if os.path.isabs(a.cell) else os.path.join(cs.AC, a.cell)
        runs = cell_runs(cell, a.seed)
        if not runs:
            sys.exit(f"STOP: no finished run of seed {a.seed} in {cell}/points")
    else:
        sys.exit("STOP: give a cell folder or --client")
    rows = [check_run(c, m, n) for m, n, c in runs]
    print(f"{'method':18s} {'cap':>4s} {'status':7s} {'listed':>6s} {'started':>7s} {'full':>5s} {'short':>5s} "
          f"{'never':>5s} {'requests':>8s} {'retried':>7s} {'server':>7s}  failures")
    for r in rows:
        print(f"{r['method']:18s} {r['cap']!s:>4s} {r['status']:7s} {r['sessions_listed']:6d} {r['started']:7d} "
              f"{r['full']:5d} {r['short']:5d} {r['never']:5d} {r['requests']:8d} {r['retried']:7d} "
              f"{r['server_finished']!s:>7s}  {r['first_failures'] or '-'}")
    if a.csv and a.cell:
        out = os.path.join(cell, f"trace_fidelity_s{a.seed}.csv")
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {out}")
    return 1 if any(r["status"] == "FAIL" for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
