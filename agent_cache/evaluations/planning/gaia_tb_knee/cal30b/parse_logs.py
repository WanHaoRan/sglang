"""Parse the 30B SWE-bench runs' server logs and client records into compact JSON (scratch only).

For each run: header facts, every Decode/Prefill batch line (epoch seconds), and the client's answered requests
(absolute epoch times). Read-only on the run folders.
"""
import datetime as dt
import glob
import json
import os
import re
import sys

AC = "/home/wanhr/sglang/agent_cache"
OUT = "/home/wanhr/agent_cache_dev/gaia_tb_knee/cal30b/parsed"
RUNS = []
for n in (24, 32, 48, 64, 96, 128):
    RUNS.append((f"knee_n{n}", "unified", f"{AC}/results/eval_qwen3_30b_knee/30B_FreeInference/unified/n{n}_s0"))
for r in ("025", "050", "075", "100", "125"):
    for m in ("unified", "sglang_hicache"):
        RUNS.append((f"r{r}_{m}", m, f"{AC}/evaluations/rate/r{r}/30B_FreeInference/{m}/n64_s0"))

TS = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3})\] ")
DEC = re.compile(r"Decode batch, #running-req: (\d+), #token: (\d+), token usage: ([\d.]+), cuda graph: (\w+), "
                 r"gen throughput \(token/s\): ([\d.]+), #queue-req: (\d+)")
PRE = re.compile(r"Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), token usage: ([\d.]+), "
                 r"#running-req: (\d+), #queue-req: (\d+), #pending-token: (\d+), (?:#replay-token: (\d+), )?"
                 r"cuda graph: (\w+), input throughput \(token/s\): ([\d.]+)")
H2D = re.compile(r"HICACHE_EVT h2d_done nodes=\d+ tokens=(\d+) bytes=(\d+) ms=([\d.]+)")
D2H = re.compile(r"HICACHE_EVT d2h_done nodes=\d+ tokens=(\d+) bytes=(\d+) ms=([\d.]+)")
RTS = re.compile(r"ReqTimeStats\(rid=([^,]+), input_len=(\d+), cached_input_len=(\d+), output_len=(\d+), "
                 r"attempts=(\d+), type=\w+\): queue_duration=([\d.]+)ms, forward_duration=([\d.]+)ms")
FACTS = {
    "load_weight_end": re.compile(r"Load weight end\. elapsed=([\d.]+) s, type=(\w+), avail mem=([\d.]+) GB, mem usage=([\d.]+) GB"),
    "kv_alloc": re.compile(r"KV Cache is allocated\. dtype: ([\w.]+), #tokens: (\d+), K size: ([\d.]+) GB, V size: ([\d.]+) GB"),
    "max_total": re.compile(r"max_total_num_tokens=(\d+), chunked_prefill_size=(\d+), max_prefill_tokens=(\d+), "
                            r"max_running_requests=(\d+), context_len=(\d+), available_gpu_mem=([\d.]+) GB"),
    "host_pool": re.compile(r"Allocating kv hierarchical KV host pool: (\d+) tokens, ([\d.]+) GB host memory"),
    "decode_graph": re.compile(r"Capture target decode CUDA graph begin\. backend=(\w+), num_tokens_per_req=\d+, bs=(\[[^\]]*\])"),
    "moe_cfg": re.compile(r"(Config file not found at \S+)"),
    "retract": re.compile(r"(KV cache pool is full\. Retract requests\..*)"),
    "device": re.compile(r"device_name=(NVIDIA_\w+?)(?:_down)?\.json"),
}


def epoch(s):
    return dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=dt.timezone.utc).timestamp()


def parse_run(tag, method, folder):
    log = os.path.join(folder, "server.log")
    dec, pre, h2d, d2h, rts = [], [], [], [], []
    facts = {}
    retracts = 0
    with open(log, errors="replace") as fh:
        for line in fh:
            m = TS.match(line)
            if not m:
                continue
            body = line[m.end():]
            if body.startswith("Decode batch"):
                d = DEC.search(body)
                if not d:
                    raise SystemExit(f"{log}: unread decode line {body[:200]}")
                dec.append((epoch(m.group(1)), int(d.group(1)), int(d.group(2)), float(d.group(3)), d.group(4) == "True",
                            float(d.group(5)), int(d.group(6))))
            elif body.startswith("Prefill batch"):
                p = PRE.search(body)
                if not p:
                    raise SystemExit(f"{log}: unread prefill line {body[:200]}")
                pre.append((epoch(m.group(1)), int(p.group(1)), int(p.group(2)), int(p.group(3)), float(p.group(4)),
                            int(p.group(5)), int(p.group(6)), int(p.group(7)), int(p.group(8) or 0), p.group(9) == "True",
                            float(p.group(10))))
            elif body.startswith("HICACHE_EVT h2d_done"):
                h = H2D.search(body)
                if h:
                    h2d.append((epoch(m.group(1)), int(h.group(1)), int(h.group(2)), float(h.group(3))))
            elif body.startswith("HICACHE_EVT d2h_done"):
                h = D2H.search(body)
                if h:
                    d2h.append((epoch(m.group(1)), int(h.group(1)), int(h.group(2)), float(h.group(3))))
            elif body.startswith("ReqTimeStats"):
                r = RTS.search(body)
                if r:
                    rts.append((epoch(m.group(1)), r.group(1), int(r.group(2)), int(r.group(3)), int(r.group(4)),
                                int(r.group(5)), float(r.group(6)), float(r.group(7))))
            else:
                for k, rx in FACTS.items():
                    f = rx.search(body)
                    if f:
                        if k == "retract":
                            retracts += 1
                        elif k not in facts:
                            facts[k] = f.groups()
    # client
    cj = glob.glob(os.path.join(folder, "programs_*", "client.jsonl"))
    if len(cj) != 1:
        raise SystemExit(f"{folder}: client.jsonl count {len(cj)}")
    t0, reqs, lanes, args = None, [], [], None
    with open(cj[0]) as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = r.get("kind")
            if k == "run":
                t0 = r["t_start"]
                args = r.get("args")
            elif k == "req" and r.get("phase") == "profile" and r.get("ttft") is not None and not r.get("error"):
                reqs.append((r["t_send"], r["ttft"], r.get("latency") or r["ttft"], r.get("prompt_tokens") or 0,
                             r.get("completion_tokens") or 0, r.get("cached_tokens") or 0, r.get("k", 0),
                             r.get("wait_s") or 0.0, r.get("stream", 0), r["rid"], r.get("play"),
                             (r.get("cached_details") or {}).get("device"), (r.get("cached_details") or {}).get("host"),
                             (r.get("cached_details") or {}).get("storage")))
            elif k == "lanes":
                lanes.append((r["t"], r["live"], r["in_flight"], r["timers"]))
    out = dict(tag=tag, method=method, folder=folder, client=cj[0], t0=t0, facts=facts, retracts=retracts,
               decode=dec, prefill=pre, h2d=h2d, d2h=d2h, rts=rts, reqs=reqs, lanes=lanes,
               args={k: args.get(k) for k in ("arrival_rate", "max_active", "duration", "trees", "seed")} if args else None)
    with open(os.path.join(OUT, tag + ".json"), "w") as fh:
        json.dump(out, fh)
    print(f"{tag:22s} decode {len(dec):6d} prefill {len(pre):6d} h2d {len(h2d):6d} rts {len(rts):6d} reqs {len(reqs):6d} "
          f"retracts {retracts} facts {sorted(facts)}", flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    sel = sys.argv[1:]
    for tag, method, folder in RUNS:
        if sel and tag not in sel:
            continue
        parse_run(tag, method, folder)


if __name__ == "__main__":
    main()
