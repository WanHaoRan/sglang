"""Check this folder's rebuild of the client's rules against the SWE-bench runs' own client records (read-only):
the seed-0 session order, the arrival times, K, and each replayed request's prompt length, output and think.

For every client.jsonl given: the run record's settings; the play records (tree, arrival_s) sorted by arrival against
seed0_order() and arrival_times(rate); the req records (tree, k, prompt_sent, out_target, wait_s) against the trace.
"""
import glob
import json
import os
import sys

from common import AC, arrival_times, load, seed0_order, think

PATTERNS = ["evaluations/rate/r*/*/unified/n*_s0/programs_*/client.jsonl",
            "results/eval_qwen3_30b_knee/30B_FreeInference/unified/n*_s0/programs_*/client.jsonl",
            "evaluations/headline/14B_FreeInference/unified/n*_s0/programs_*/client.jsonl"]


def main():
    order = seed0_order(load("swebench"))
    by_id = {s["id"]: s for s in order}
    rows = []
    for pat in PATTERNS:
        for path in sorted(glob.glob(os.path.join(AC, pat))):
            run, plays, n_req, bad_req, bad_fields = None, [], 0, 0, []
            with open(path) as f:
                for line in f:
                    if '"kind":"run"' in line[:40]:
                        run = json.loads(line)
                    elif '"kind":"play"' in line[:40]:
                        plays.append(json.loads(line))
                    elif '"kind":"req"' in line[:40]:
                        r = json.loads(line)
                        if r.get("phase") != "profile":
                            continue
                        s = by_id.get(r["tree"])
                        n_req += 1
                        exp = (s["P"][r["k"]], s["out"][r["k"]], round(think(s, r["k"]), 3)) if s else None
                        got = (r["prompt_sent"], r["out_target"], round(r["wait_s"] if r["k"] else 0.0, 3))
                        if exp != got:
                            bad_req += 1
                            if len(bad_fields) < 3:
                                bad_fields.append((r["tree"], r["k"], exp, got, r["wait_s"]))
            a = run["args"]
            K = run["trees"]
            plays.sort(key=lambda p: p["arrival_s"])
            tarr = arrival_times(a["arrival_rate"], duration=a["duration"] or 1e18, n_max=K)
            # a play's position in the arrival order: its arrival time's index among the seeded times
            pos_ok = order_ok = 0
            for p in plays:
                i = min(range(len(tarr)), key=lambda j: abs(tarr[j] - p["arrival_s"]))
                pos_ok += abs(tarr[i] - p["arrival_s"]) < 0.0015
                order_ok += order[i]["id"] == p["tree"]
            rel = os.path.relpath(path, AC)
            row = {"client": rel, "rate": a["arrival_rate"], "cap": a["max_active"], "duration": a["duration"],
                   "seed": a["seed"], "K_run": K, "K_rule": len(arrival_times(a["arrival_rate"], duration=a["duration"]))
                   if a["duration"] else None, "plays": len(plays), "arrival_match": pos_ok, "tree_match": order_ok,
                   "req_checked": n_req, "req_mismatch": bad_req, "examples": bad_fields}
            rows.append(row)
            print(json.dumps(row), flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "validate_order.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
