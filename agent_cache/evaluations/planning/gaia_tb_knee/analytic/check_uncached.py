"""Check of the per-request arrays against measured client records: prompt tokens (exact) and uncached tokens
(prompt - cached_tokens, what the server prefilled) against the infinite-cache n_page / n_inf / n_blk, for the
requests sent in the knee windows (unified)."""
import glob
import json

import numpy as np

_z = np.load("arrays_swebench.npz")
A = {k: _z[k] for k in _z.files}
A["n_page"] = A["P"] - 64 * ((16 * A["lcp"]) // 64)
A["n_inf"] = A["P"] - 16 * A["lcp"]
ids = list(A["ids"])
idx = {t: i for i, t in enumerate(ids)}
first = {}
for j in np.flatnonzero(A["k"] == 0):
    first[int(A["sess"][j])] = int(j)
RUNS = [("14B cap 24", "/home/wanhr/sglang/agent_cache/evaluations/headline/14B_FreeInference/unified/n24_s0", 300, 1080),
        ("14B cap 48", "/home/wanhr/sglang/agent_cache/evaluations/headline/14B_FreeInference/unified/n48_s0", 360, 1860),
        ("14B r125", "/home/wanhr/sglang/agent_cache/evaluations/rate/r125/14B_FreeInference/unified/n48_s0", 900, 3000),
        ("30B cap 32", "/home/wanhr/sglang/agent_cache/results/eval_qwen3_30b_knee/30B_FreeInference/unified/n32_s0", 300, 900),
        ("30B cap 96", "/home/wanhr/sglang/agent_cache/results/eval_qwen3_30b_knee/30B_FreeInference/unified/n96_s0", 420, 1800),
        ("30B cap 128", "/home/wanhr/sglang/agent_cache/results/eval_qwen3_30b_knee/30B_FreeInference/unified/n128_s0", 480, 1800)]
out = {}
for label, d, lo, hi in RUNS:
    f = glob.glob(d + "/programs_*/client.jsonl")[0]
    rows = []
    for line in open(f):
        if '"kind":"req"' not in line:
            continue
        r = json.loads(line)
        if r.get("phase") != "profile" or r.get("ttft") is None or r.get("error") or not (lo <= r["t_send"] < hi):
            continue
        j = first[idx[r["tree"]]] + r["k"]
        rows.append((r["prompt_tokens"], r["cached_tokens"] or 0, A["P"][j], A["n_page"][j], A["n_inf"][j],
                     A["n_blk"][j], r["k"]))
    R = np.array(rows, float)
    meas_n = R[:, 0] - R[:, 1]
    res = dict(requests=len(R), prompt_equal_share=float(np.mean(R[:, 0] == R[:, 2])), P_meas=float(R[:, 0].mean()),
               P_arrays=float(R[:, 2].mean()), n_meas=float(meas_n.mean()), n_page=float(R[:, 3].mean()),
               n_inf=float(R[:, 4].mean()), n_blk=float(R[:, 5].mean()),
               n_meas_first=float(meas_n[R[:, 6] == 0].mean()), n_page_first=float(R[R[:, 6] == 0, 3].mean()),
               n_meas_later=float(meas_n[R[:, 6] > 0].mean()), n_page_later=float(R[R[:, 6] > 0, 3].mean()),
               share_meas_gt_page=float(np.mean(meas_n > R[:, 3] + 64)))
    out[label] = res
    print(f"{label:12s} {res['requests']:5d} req: prompt equal {res['prompt_equal_share']:.3f}; n measured {res['n_meas']:.0f} "
          f"vs n_page {res['n_page']:.0f} n_inf {res['n_inf']:.0f} n_blk {res['n_blk']:.0f}; first reqs {res['n_meas_first']:.0f} "
          f"vs {res['n_page_first']:.0f}; later {res['n_meas_later']:.0f} vs {res['n_page_later']:.0f}; "
          f"share measured > page+64: {res['share_meas_gt_page']:.3f}", flush=True)
json.dump(out, open("check_uncached.json", "w"), indent=1)
