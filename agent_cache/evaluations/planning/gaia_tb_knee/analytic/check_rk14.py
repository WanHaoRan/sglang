"""Check of the 14B calibration against its logs: K/B at saturation (server Decode lines) against the client's
output-weighted KV per decoding request (kappa) in the same window. The 30B calibration found K/B = 1.0195 kappa
(rK); the 14B recipe takes K = B x kappa (rK = 1). Measured here from the parsed logs of cal14b/npz (Decode lines:
t, #running-req, #token, usage, gen throughput, #queue-req) and the runs' client.jsonl."""
import glob
import json
import sys

import numpy as np

sys.path.insert(0, "/home/wanhr/agent_cache_dev/gaia_tb_knee/cal14b")
from common import load, intervals  # noqa: E402

RUNDIR = {l.split()[1][4:-4]: l.split()[0] for l in open("/home/wanhr/agent_cache_dev/gaia_tb_knee/cal14b/runlist.txt")}
WIN = {"cap_unified_n24": (300, 1080), "cap_unified_n48": (360, 1860), "rate_unified_r075": (900, 3000),
       "rate_unified_r100": (900, 3000), "rate_unified_r125": (900, 3000), "rate_unified_r050": (900, 3000)}
out = {}
for name, (lo, hi) in WIN.items():
    d = load(name)
    iv = intervals(d)
    m = (iv["t_lo"] >= lo) & (iv["t_hi"] <= hi)
    # time-weighted B and K over decode intervals (B from generated tokens / 40 steps; K mean of the two ends)
    w = iv["dt"][m]
    B_tw = float(np.sum(iv["Bbar"][m] * w) / w.sum())
    # step-weighted: K per decoding request, weighting each interval by its 40 steps x B (one per generated token)
    K_per_B = float(np.sum(iv["Kbar"][m] * iv["tok"][m] / np.maximum(iv["Bbar"][m], 1e-9)) / np.sum(iv["tok"][m]))
    K_tw = float(np.sum(iv["Kbar"][m] * w) / w.sum())
    f = glob.glob(RUNDIR[name] + "/programs_*/client.jsonl")[0]
    P, O, C = [], [], []
    for line in open(f):
        if '"kind":"req"' not in line:
            continue
        r = json.loads(line)
        if r.get("phase") != "profile" or r.get("ttft") is None or r.get("error"):
            continue
        if lo <= r["t_send"] < hi:
            P.append(r["prompt_tokens"] or 0); O.append(r["completion_tokens"] or 0); C.append(r["cached_tokens"] or 0)
    P, O, C = map(lambda a: np.array(a, float), (P, O, C))
    kappa = float(np.sum(O * (P + O / 2)) / O.sum())
    out[name] = dict(window=[lo, hi], B_timemean=B_tw, K_timemean=K_tw, K_over_B=K_tw / B_tw, kappa_client=kappa,
                     rK=K_tw / B_tw / kappa, usage=K_tw / 593984, P=float(P.mean()), o=float(O.mean()),
                     n=float((P - C).mean()), requests=len(P))
    print(f"{name:20s} {lo}-{hi}: B {B_tw:5.2f} K {K_tw:7.0f} (usage {K_tw/593984:.3f}) K/B {K_tw/B_tw:7.0f} "
          f"kappa_client {kappa:7.0f} rK {K_tw/B_tw/kappa:.4f} | P {P.mean():.0f} o {O.mean():.1f} n {(P-C).mean():.0f}")
json.dump(out, open("check_rk14.json", "w"), indent=1)
