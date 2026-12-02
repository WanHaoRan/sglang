"""Measured knees on the current model (Qwen3-30B-A3B, the FreeInference mix, 0.1 users a second, cap 128): for each arm
of campaigns 30, 34 and 40, the first 5-minute bin (by send time) whose mean TTFT exceeds a threshold, and the users in
session then (the client's per-minute lanes record, field "live"). Client records only, so Continuum's unanswered
requests are left out (they only make its knee earlier). No GPU.

  python3 -B knees_c30.py [threshold_s ...]   (default 1 2 5)
"""
import collections
import json
import os
import sys

RES = "/home/wanhr/sglang/agent_cache/results"
ARMS = [(34, "ec_full"), (40, "unified_load"), (34, "hicache"), (30, "vllm_lmcache"), (30, "continuum_lmcache"),
        (30, "tokencake"), (30, "continuum"), (30, "sglang_vanilla"), (30, "vllm_vanilla")]


def manifest(c):
    return {l.split()[0]: l.split()[1:3] for l in open(os.path.join(RES, f"campaign{c}", "manifest.txt")) if l.strip()}


def main():
    th = [float(x) for x in sys.argv[1:]] or [1.0, 2.0, 5.0]
    print(f"{'arm':18s} " + "  ".join(f"TTFT>{t:g}s: minute, live" for t in th) + "   live at m30-110 (mean)")
    for c, arm in ARMS:
        run, prog = manifest(c)[arm]
        bins = collections.defaultdict(list)
        live = {}
        for line in open(os.path.join(RES, run, prog, "client.jsonl")):
            r = json.loads(line)
            if r.get("kind") == "req" and r.get("phase") == "profile" and r.get("ttft") is not None:
                bins[int(r["t_send"] // 300)].append(r["ttft"])
            elif r.get("kind") == "lanes":
                live[int(r["t"] // 60)] = r["live"]
        cells = []
        for t in th:
            hit = next((b for b in sorted(bins) if b < 22 and sum(bins[b]) / len(bins[b]) > t), None)
            if hit is None:
                cells.append("never              ")
            else:
                lv = [live[m] for m in range(hit * 5, hit * 5 + 5) if m in live]
                cells.append(f"min {hit * 5:3d}, live {sum(lv) / max(1, len(lv)):5.1f}")
        mid = [live[m] for m in range(30, 110) if m in live]
        print(f"{arm:18s} " + "  ".join(cells) + f"   {sum(mid) / max(1, len(mid)):6.1f}")


if __name__ == "__main__":
    main()
