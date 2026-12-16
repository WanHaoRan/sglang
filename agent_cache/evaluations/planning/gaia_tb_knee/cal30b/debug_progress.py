"""Debug: real vs simulated session progress at one knee cap (requests sent by time, per session; starts)."""
import json, sys
import numpy as np
import intervals as iv
import window_mix as wm
tag, N = sys.argv[1], int(sys.argv[2])
ttft, t_tok = float(sys.argv[3]), float(sys.argv[4])
d = iv.load(tag)
args = json.loads(open(d["client"]).readline())["args"]
S, multi = wm.load_sessions(args)
# real: per play (session order), send times and k
plays = {}
starts = {}
for line in open(d["client"]):
    if '"kind":"play"' in line or '"kind": "play"' in line:
        r = json.loads(line); starts[r["play"]] = (r["arrival_s"], r["start"], r["end"])
for r in d["reqs"]:
    plays.setdefault(r[10], []).append((r[0], r[6], r[3], r[4], r[1], r[2]))
# simulated
import random, heapq
rng = random.Random(f"{args['seed']}:arrivals"); t = 0.0; arr = []
for _ in S:
    if t >= args["duration"]: break
    arr.append(t); t += rng.expovariate(args["arrival_rate"])
free = [0.0] * N; sim = {}
for k, a in enumerate(arr):
    st = max(a, heapq.heappop(free)); R = S[k]; tt = st; sends = []
    for i in range(len(R)):
        if i: tt += R[i, 3]
        if tt >= args["duration"]: break
        sends.append(tt); tt += ttft + max(R[i, 2] - 1, 0) * t_tok
    sim[k] = (st, sends); heapq.heappush(free, tt)
print("play: real start, sim start | requests by 1800 s real/sim | real mean (latency+wait) per request vs sim | trace len")
rr, ss = [], []
for k in range(0, min(len(arr), 3 * N), max(1, N // 8)):
    real = sorted(plays.get(k, []))
    nr = sum(1 for x in real if x[0] < 1800); ns = sum(1 for x in sim[k][1] if x < 1800)
    rs = starts.get(k, (None, None, None))
    print(f"  {k:4d}: {rs[1] if rs[1] is not None else float('nan'):8.1f} {sim[k][0]:8.1f} | {nr:4d} {ns:4d} | len {len(S[k])}")
tot_r = sum(1 for k in plays for x in plays[k] if 480 <= x[0] < 1800); tot_s = sum(1 for k in sim for x in sim[k][1] if 480 <= x < 1800)
print("window requests real", tot_r, "sim", tot_s)
# per-request real cycle components for first-generation sessions
lat = np.array([x[5] for k in plays for x in plays[k] if 480 <= x[0] < 1800]); tt_ = np.array([x[4] for k in plays for x in plays[k] if 480 <= x[0] < 1800])
print(f"real window: mean TTFT {tt_.mean():.2f} latency {lat.mean():.2f}")
# real k=0 sends in window vs sim
print("first requests in window: real", sum(1 for k in plays for x in plays[k] if x[1] == 0 and 480 <= x[0] < 1800), "sim", sum(1 for k in sim if sim[k][1] and 480 <= sim[k][1][0] < 1800))
# check the real gap between reply and next send vs the trace wait
gaps = []
for k, real in plays.items():
    real = sorted(real)
    for (a1, k1, *_r1), (a2, k2, *_r2) in zip(real, real[1:]):
        if k2 == k1 + 1:
            reply = a1 + _r1[3]
            gaps.append((a2 - reply, S[k][k2, 3] if k < len(S) and k2 < len(S[k]) else np.nan))
g = np.array(gaps)
print(f"real send - previous reply: mean {np.nanmean(g[:,0]):.3f} s; trace wait for those requests: mean {np.nanmean(g[:,1]):.3f} s; median diff {np.nanmedian(g[:,0]-g[:,1]):.3f}")
