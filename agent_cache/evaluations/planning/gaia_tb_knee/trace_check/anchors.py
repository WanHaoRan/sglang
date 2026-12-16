"""The SWE-bench knee pilots' windows (closed_loop_s0.csv, read-only) against the trace: per unified window the mean
output, think and prompt of the requests sent in it, next to the means over the whole run's requests and over the
seed-0 subset (first 3N sessions) from the trace. Shows how a window's requests differ from a subset's mean.
Writes anchors.json and the "anchors" entry of result.json."""
import csv
import glob
import json
import os

from common import AC, HERE, load, seed0_order, think, update_result

CELLS = {"14B": "evaluations/headline/14B_FreeInference", "30B": "results/eval_qwen3_30b_knee/30B_FreeInference"}


def main():
    order = seed0_order(load("swebench"))
    out = []
    for model, cell in CELLS.items():
        for row in csv.DictReader(open(os.path.join(AC, cell, "closed_loop_s0.csv"))):
            if row["method"] != "unified":
                continue
            cap = int(row["cap"])
            path = glob.glob(os.path.join(AC, cell, "unified", f"n{cap}_s0", "programs_*", "client.jsonl"))[0]
            reqs = [json.loads(line) for line in open(path) if '"kind":"req"' in line[:40]]
            reqs = [r for r in reqs if r.get("phase") == "profile" and r.get("ttft") is not None]
            lo, hi = float(row["window_from_s"]), float(row["window_to_s"])
            w = [r for r in reqs if lo <= r["t_send"] < hi]
            sub = order[: 3 * cap]
            R = sum(len(s["P"]) for s in sub)
            entry = {
                "model": model, "cap": cap, "window_s": [lo, hi], "x_per_s": float(row["x_per_s"]),
                "decode_s": float(row["decode_s"]), "decode_ms_per_token_p50": float(row["decode_ms_per_token_p50"]),
                "window_requests": len(w),
                "window_out_mean": round(sum(r["out_target"] for r in w) / len(w), 1),
                "window_think_mean": round(sum(r["wait_s"] if r["k"] else 0.0 for r in w) / len(w), 3),
                "window_prompt_mean": round(sum(r["prompt_sent"] for r in w) / len(w)),
                "window_first_share": round(sum(r["k"] == 0 for r in w) / len(w), 4),
                "run_requests_sent": len(reqs),
                "run_out_mean": round(sum(r["out_target"] for r in reqs) / len(reqs), 1),
                "run_think_mean": round(sum(r["wait_s"] if r["k"] else 0.0 for r in reqs) / len(reqs), 3),
                "subset_K": 3 * cap, "subset_requests": R,
                "subset_out_mean": round(sum(sum(s["out"]) for s in sub) / R, 1),
                "subset_think_mean": round(sum(think(s, k) for s in sub for k in range(len(s["P"]))) / R, 3),
                "subset_P_mean": round(sum(sum(s["P"]) for s in sub) / R),
            }
            entry["decode_ms_per_out_token_window"] = round(1000 * entry["decode_s"] / entry["window_out_mean"], 1)
            entry["decode_ms_per_token_plan_rule_195"] = round(1000 * entry["decode_s"] / 195, 1)
            entry["output_tok_per_s_window"] = round(entry["x_per_s"] * entry["window_out_mean"])
            out.append(entry)
            print(json.dumps(entry), flush=True)
    with open(os.path.join(HERE, "anchors.json"), "w") as f:
        json.dump(out, f, indent=1)
    update_result("anchors_swebench_windows", out)


if __name__ == "__main__":
    main()
