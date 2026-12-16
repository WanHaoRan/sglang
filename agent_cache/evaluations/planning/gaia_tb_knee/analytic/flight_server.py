"""Server side of a test flight (read-only: server.log and client.jsonl of a run): in the window, the decoding batch B
(time mean of gen throughput x interval / 40 steps, as cal14b), the KV held K (#token), the pool usage u = K / pool,
rK = (K / B) / kappa_client, and the identity 1/X = prefill + o T(B, K) / B with the measured B and K.

    python3 -B flight_server.py <run dir> <model 14B|30B> <lo> <hi>"""
import datetime as dt
import glob
import json
import re
import sys

import numpy as np

from common import MODELS, T_step, ceiling, r, s_pre, h2d

run, mk, lo, hi = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
M = MODELS[mk]
cl = glob.glob(run + "/programs_*/client.jsonl")[0]
t0 = json.loads(open(cl).readline())["t_start"]
pat = re.compile(r"^\[(.{23})\] Decode batch, #running-req: (\d+), #token: (\d+), token usage: ([\d.]+), .*gen throughput "
                 r"\(token/s\): ([\d.]+), #queue-req: (\d+)")
rows = []
for line in open(run + "/server.log", errors="replace"):
    m = pat.match(line)
    if m:
        t = dt.datetime.fromisoformat(m[1]).replace(tzinfo=dt.timezone.utc).timestamp() - t0
        rows.append((t, int(m[2]), int(m[3]), float(m[4]), float(m[5]), int(m[6])))
D = np.array(rows)
dtv = np.diff(D[:, 0])
tok = D[1:, 4] * dtv
B = tok / 40.0
K = 0.5 * (D[1:, 2] + D[:-1, 2])
mask = (D[:-1, 0] >= lo) & (D[1:, 0] <= hi)
w = dtv[mask]
B_tw = float(np.sum(B[mask] * w) / w.sum())
K_tw = float(np.sum(K[mask] * w) / w.sum())
q_tw = float(np.sum(D[1:, 5][mask] * w) / w.sum())
# client mix in the window
P, O, C, TH, F = [], [], [], [], []
for line in open(cl):
    try:
        x = json.loads(line)
    except json.JSONDecodeError:
        continue
    if x.get("kind") == "req" and x.get("phase") == "profile" and x.get("ttft") is not None and not x.get("error") \
            and lo <= x["t_send"] < hi:
        P.append(x["prompt_tokens"]); O.append(x["completion_tokens"]); C.append(x["cached_tokens"] or 0)
        F.append(x.get("k", 0) == 0); TH.append(0.0 if x.get("k", 0) == 0 else (x.get("wait_s") or 0.0))
P, O, C = (np.array(a, float) for a in (P, O, C))
n = P - C
x = dict(P=P.mean(), o=O.mean(), n=n.mean(), pairs=float(np.mean(n * (P - n) + n * n / 2)),
         kappa=float(np.sum(O * (P + O / 2)) / O.sum()), think=float(np.mean(TH)))
X_meas = len(P) / (hi - lo)
T = T_step(M, B_tw, K_tw)
X_id = 1.0 / (s_pre(M, x, M["beta"]) + h2d(M, x) + x["o"] * T / B_tw)
cf = ceiling(M, x, u=K_tw / M["pool"] if False else None)
out = dict(run=run, window=[lo, hi], B_timemean=B_tw, K_timemean=K_tw, u=K_tw / M["pool"], K_over_B=K_tw / B_tw,
           kappa_client=x["kappa"], rK=K_tw / B_tw / x["kappa"], queue_timemean=q_tw, X_measured=X_meas,
           T_ms_model=1e3 * T, X_identity_measured_B_K=X_id, X_closed_form=cf["X_max"], B_sat_closed_form=cf["B_sat"],
           mix=x, requests=len(P))
print(f"{run.split('/results/')[1]} {lo:.0f}-{hi:.0f}: B {B_tw:.2f} K {K_tw:.0f} u {K_tw/M['pool']:.3f} K/B {K_tw/B_tw:.0f} "
      f"kappa {x['kappa']:.0f} rK {K_tw/B_tw/x['kappa']:.3f} queue {q_tw:.1f} | X measured {X_meas:.3f}, identity with "
      f"measured B,K {X_id:.3f}, closed form (u {M['u']}, rK {M['rK']}) {cf['X_max']:.3f} with B_sat {cf['B_sat']:.2f}")
json.dump(r(out, 4), open(f"flight_server_{run.rstrip('/').split('/')[-1]}_{mk}_{int(lo)}_{int(hi)}.json", "w"), indent=1)
