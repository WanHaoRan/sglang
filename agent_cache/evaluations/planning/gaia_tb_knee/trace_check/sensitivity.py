"""Support for item 3 (no knee is estimated here).
1. The SWE-bench anchors' windows (client records, read-only): requests decoding at once by Little's law
   (X x mean decode), the output-weighted KV of the window's own requests, and their product against the GPU pool:
   is the ceiling's decode batch bound by the pool?
2. Per column and pilot subset: the shares of TTFT, decode (o t_tok) and think in a request's replayed cycle at
   t_tok 25 / 30 / 37 ms and TTFT 0.5 s, i.e. the elasticities of a cycle to each trace input.
Writes sensitivity.json and the "sensitivity" entry of result.json."""
import csv
import glob
import json
import os

from common import AC, CAPS, HERE, KN, update_result

POOL = {"14B": 593984, "30B": 668096}
CELLS = {"14B": "evaluations/headline/14B_FreeInference", "30B": "results/eval_qwen3_30b_knee/30B_FreeInference"}


def anchors():
    out = []
    for model, cell in CELLS.items():
        for row in csv.DictReader(open(os.path.join(AC, cell, "closed_loop_s0.csv"))):
            if row["method"] != "unified":
                continue
            cap = int(row["cap"])
            path = glob.glob(os.path.join(AC, cell, "unified", f"n{cap}_s0", "programs_*", "client.jsonl"))[0]
            lo, hi = float(row["window_from_s"]), float(row["window_to_s"])
            w = [json.loads(line) for line in open(path) if '"kind":"req"' in line[:40]]
            w = [r for r in w if r.get("phase") == "profile" and r.get("ttft") is not None and lo <= r["t_send"] < hi]
            so = sum(r["out_target"] for r in w)
            kv = sum(r["out_target"] * (r["prompt_sent"] + r["out_target"] / 2) for r in w) / so
            x, dec, ttft = float(row["x_per_s"]), float(row["decode_s"]), float(row["ttft_s"])
            n_dec = x * dec
            out.append({"model": model, "cap": cap, "x_per_s": x, "decoding_at_once": round(n_dec, 1),
                        "prefill_or_queued_at_once": round(x * ttft, 1), "in_flight_measured": float(row["in_flight"]),
                        "window_kv_decode": round(kv), "decoding_kv_over_pool": round(n_dec * kv / POOL[model], 3)})
            print(json.dumps(out[-1]), flush=True)
    return out


def cycle_shares():
    ki = json.load(open(os.path.join(HERE, "knee_inputs.json")))
    out = {}
    for c, res in ki.items():
        sets = {"whole_trace": res["whole_trace"]}
        sets.update({k: v for k, v in res.items() if k.startswith("first_") and "N=" in k})
        out[c] = {}
        for name, s in sets.items():
            row = {}
            for t in (0.025, 0.030, 0.037):
                dec = s["o_mean"] * t
                cyc = 0.5 + dec + s["think_mean_per_request"]
                row[f"{round(t * 1000)}ms"] = {"ttft_share": round(0.5 / cyc, 3), "decode_share": round(dec / cyc, 3),
                                              "think_share": round(s["think_mean_per_request"] / cyc, 3)}
            out[c][name] = row
    return out


def main():
    res = {"anchors_decode_batch": anchors(), "cycle_shares_ttft_0.5s": cycle_shares(),
           "note": "decoding_at_once = X x mean decode (Little's law over the window); decoding_kv_over_pool = that "
                   "x the window's output-weighted KV / the GPU pool. Shares are each term over TTFT + o t_tok + "
                   "think (request means), so they are the elasticities of the cycle to TTFT, o (or t_tok) and think"}
    with open(os.path.join(HERE, "sensitivity.json"), "w") as f:
        json.dump(res, f, indent=1)
    update_result("sensitivity", res)
    for c, rows in res["cycle_shares_ttft_0.5s"].items():
        for name, row in rows.items():
            print(c, name, json.dumps(row["30ms"]))


if __name__ == "__main__":
    main()
