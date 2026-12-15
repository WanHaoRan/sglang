"""Does a decode step read the KV a running request holds in full (its whole context, shared pages included), or only
the pool's unique tokens? On SWE-bench the two are within 1-2% (little sharing across sessions); on GAIA every running
request carries a ~5.5K-token system prompt that the pool holds once (shared_prefix.json). Read-only on a run:
decode-only 40-step intervals of server.log (no Prefill line inside) give the measured step dt / 40; the client
records give, at each interval's midpoint, the requests decoding and their full contexts (prompt + tokens made so far,
linear in time between first and last token). Compared with T(B, K) of the calibration at K = #token (unique) and at
K = rK_swe x the full contexts.

    python3 -B flight_decode.py <run dir> <model 14B|30B> <lo> <hi>"""
import datetime as dt
import glob
import json
import re
import sys

import numpy as np

from common import MODELS, T_step, r

run, mk, lo, hi = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
M = MODELS[mk]
cl = glob.glob(run + "/programs_*/client.jsonl")[0]
t0 = json.loads(open(cl).readline())["t_start"]
dec_pat = re.compile(r"^\[(.{23})\] Decode batch, #running-req: (\d+), #token: (\d+), token usage: ([\d.]+), .*gen throughput "
                     r"\(token/s\): ([\d.]+), #queue-req: (\d+)")
pre_pat = re.compile(r"^\[(.{23})\] Prefill batch")
D, Pt = [], []
for line in open(run + "/server.log", errors="replace"):
    m = dec_pat.match(line)
    if m:
        t = dt.datetime.fromisoformat(m[1]).replace(tzinfo=dt.timezone.utc).timestamp() - t0
        D.append((t, int(m[2]), int(m[3]), float(m[5])))
        continue
    m = pre_pat.match(line)
    if m:
        Pt.append(dt.datetime.fromisoformat(m[1]).replace(tzinfo=dt.timezone.utc).timestamp() - t0)
D, Pt = np.array(D), np.array(Pt)
reqs = []
for line in open(cl):
    try:
        x = json.loads(line)
    except json.JSONDecodeError:
        continue
    if x.get("kind") == "req" and x.get("ttft") is not None and not x.get("error") and x.get("latency"):
        reqs.append((x["t_send"] + x["ttft"], x["t_send"] + x["latency"], x["prompt_tokens"], x["completion_tokens"]))
R = np.array(reqs, float)
rows = []
for j in range(1, len(D)):
    a, b = D[j - 1, 0], D[j, 0]
    if a < lo or b > hi:
        continue
    if np.any((Pt > a) & (Pt <= b)):
        continue                                   # a prefill batch inside: not a pure decode interval
    tm = 0.5 * (a + b)
    act = (R[:, 0] <= tm) & (R[:, 1] > tm)
    frac = (tm - R[act, 0]) / np.maximum(1e-6, R[act, 1] - R[act, 0])
    full = float(np.sum(R[act, 2] + frac * R[act, 3]))
    Bc = int(act.sum())
    B = D[j, 3] * (b - a) / 40.0
    K = 0.5 * (D[j - 1, 2] + D[j, 2])
    rows.append((b - a, B, K, full, Bc))
X = np.array(rows)
step = X[:, 0] / 40
T_unique = np.array([T_step(M, b, k) for b, k in X[:, 1:3]])
T_full = np.array([T_step(M, b, M["rK"] * f * b / max(bc, 1)) for b, f, bc in zip(X[:, 1], X[:, 3], X[:, 4])])
out = dict(run=run, window=[lo, hi], intervals=len(X), step_ms_measured=1e3 * float(step.mean()),
           T_ms_model_unique_K=1e3 * float(T_unique.mean()), T_ms_model_full_contexts=1e3 * float(T_full.mean()),
           ratio_measured_over_unique=float(step.mean() / T_unique.mean()),
           ratio_measured_over_full=float(step.mean() / T_full.mean()),
           B_server_mean=float(X[:, 1].mean()), B_client_mean=float(X[:, 4].mean()), K_unique_mean=float(X[:, 2].mean()),
           K_full_per_B_client=float(np.sum(X[:, 3]) / np.sum(X[:, 4])), K_unique_per_B=float(np.sum(X[:, 2]) / np.sum(X[:, 1])))
print(json.dumps(r(out, 4), indent=1))
json.dump(r(out, 4), open(f"flight_decode_{run.rstrip('/').split('/')[-1]}_{mk}_{int(lo)}_{int(hi)}.json", "w"), indent=1)
