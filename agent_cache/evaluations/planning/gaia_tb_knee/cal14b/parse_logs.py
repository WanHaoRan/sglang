"""Parse SGLang server.log Decode/Prefill lines and client.jsonl records into compact .npz files (CPU only).

usage: python3 -B parse_logs.py <run_dir> <out.npz>
Decode rows: t (epoch s, UTC), B (#running-req), K (#token), usage, gen_thr, queue
Prefill rows: t, new_seq, new_tok, cached_tok, usage, running, queue, pending
Other events: retract times, load_hold rows (t, steps, landed), h2d_done (t, tokens, ms), d2h_done (t, tokens, ms),
evict_device (t, tokens, ms), srs_dispatch (t, launched)
Client: t_start, per req: t_send(rel), ttft, latency, prompt, completion, cached, k, wait_s, first
"""
import calendar
import glob
import json
import os
import re
import sys

import numpy as np

TS = re.compile(r"^\[(\d{4})-(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)\.(\d{3})\] (.*)$")
DEC = re.compile(r"Decode batch, #running-req: (\d+), #token: (\d+), token usage: ([\d.]+), cuda graph: (\w+), "
                 r"gen throughput \(token/s\): ([\d.]+), #queue-req: (\d+)")
PRE = re.compile(r"Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), token usage: ([\d.]+), "
                 r"#running-req: (\d+), #queue-req: (\d+), #pending-token: (\d+)")
HOLD = re.compile(r"HICACHE_EVT load_hold steps=(\d+) landed=(\d+)")
H2D = re.compile(r"HICACHE_EVT h2d_done nodes=\d+ tokens=(\d+) bytes=\d+ ms=([\d.]+)")
D2H = re.compile(r"HICACHE_EVT d2h_done nodes=\d+ tokens=(\d+) bytes=\d+ ms=([\d.]+)")
EVD = re.compile(r"HICACHE_EVT evict_device tokens=(\d+) requested=\d+ ms=([\d.]+)")
SRS = re.compile(r"HICACHE_EVT srs_dispatch .*launched=(\d+)")


def epoch(m):
    y, mo, d, h, mi, s, ms = (int(x) for x in m.groups()[:7])
    return calendar.timegm((y, mo, d, h, mi, s)) + ms / 1000.0


def parse_server(path):
    dec, pre, ret, hold, h2d, d2h, evd, srs = [], [], [], [], [], [], [], []
    with open(path, errors="replace") as fh:
        for line in fh:
            if not line.startswith("["):
                continue
            if "batch," not in line and "HICACHE_EVT" not in line and "Retract" not in line:
                continue
            m = TS.match(line)
            if not m:
                continue
            t = epoch(m)
            body = m.group(8)
            if body.startswith("Decode batch"):
                d = DEC.search(body)
                if d:
                    dec.append((t, int(d[1]), int(d[2]), float(d[3]), float(d[5]), int(d[6]), d[4] == "True"))
            elif body.startswith("Prefill batch"):
                p = PRE.search(body)
                if p:
                    pre.append((t, int(p[1]), int(p[2]), int(p[3]), float(p[4]), int(p[5]), int(p[6]), int(p[7])))
            elif "Retract requests" in body:
                ret.append(t)
            elif "HICACHE_EVT" in body:
                for rx, dst in ((HOLD, hold), (H2D, h2d), (D2H, d2h), (EVD, evd)):
                    x = rx.search(body)
                    if x:
                        dst.append((t, float(x[1]), float(x[2])))
                        break
                else:
                    x = SRS.search(body)
                    if x:
                        srs.append((t, int(x[1])))
    return dict(dec=np.array(dec, dtype=float).reshape(-1, 7), pre=np.array(pre, dtype=float).reshape(-1, 8),
                retract=np.array(ret, dtype=float), hold=np.array(hold, dtype=float).reshape(-1, 3),
                h2d=np.array(h2d, dtype=float).reshape(-1, 3), d2h=np.array(d2h, dtype=float).reshape(-1, 3),
                evd=np.array(evd, dtype=float).reshape(-1, 3), srs=np.array(srs, dtype=float).reshape(-1, 2))


def parse_client(path):
    t_start, reqs, lanes = None, [], []
    with open(path) as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = r.get("kind")
            if k == "run":
                t_start = r["t_start"]
            elif k == "lanes":
                lanes.append((r["t"], r["live"], r["in_flight"], r["timers"]))
            elif k == "req":
                if r.get("phase") != "profile" or r.get("ttft") is None or r.get("error"):
                    continue
                reqs.append((r["t_send"], r["ttft"], r.get("latency") or r["ttft"], r.get("prompt_tokens") or 0,
                             r.get("completion_tokens") or 0, r.get("cached_tokens") or 0, r.get("k", 0),
                             r.get("wait_s") or 0.0, 1.0 if (r.get("stream", 0) == 0 and r.get("k", 0) == 0) else 0.0,
                             r.get("play", -1)))
    return dict(t_start=np.array([t_start]), req=np.array(reqs, dtype=float).reshape(-1, 10),
                lanes=np.array(lanes, dtype=float).reshape(-1, 4))


def main():
    run, out = sys.argv[1], sys.argv[2]
    s = parse_server(os.path.join(run, "server.log"))
    cl = sorted(glob.glob(os.path.join(run, "programs_*", "client.jsonl")))
    c = parse_client(cl[0])
    np.savez_compressed(out, **s, **{"c_" + k: v for k, v in c.items()})
    print(out, "decode", len(s["dec"]), "prefill", len(s["pre"]), "retract", len(s["retract"]), "reqs",
          len(c["req"]), "t_start", c["t_start"][0])


if __name__ == "__main__":
    main()
