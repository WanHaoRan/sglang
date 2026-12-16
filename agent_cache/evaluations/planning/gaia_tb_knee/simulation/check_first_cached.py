"""Measured cached tokens of first requests vs the client's ideal_cached (SWE-bench runs). CPU only."""
import json, sys, glob
runs = {
 "14B n24": "/home/wanhr/sglang/agent_cache/evaluations/headline/14B_FreeInference/unified/n24_s0/programs_*/client.jsonl",
 "14B n48": "/home/wanhr/sglang/agent_cache/evaluations/headline/14B_FreeInference/unified/n48_s0/programs_*/client.jsonl",
 "30B n32": "/home/wanhr/sglang/agent_cache/results/eval_qwen3_30b_knee/30B_FreeInference/unified/n32_s0/programs_*/client.jsonl",
 "30B n96": "/home/wanhr/sglang/agent_cache/results/eval_qwen3_30b_knee/30B_FreeInference/unified/n96_s0/programs_*/client.jsonl",
}
for tag, pat in runs.items():
    path = glob.glob(pat)[0]
    acc = {True: [0, 0, 0, 0, 0], False: [0, 0, 0, 0, 0]}
    for line in open(path):
        if '"kind":"req"' not in line:
            continue
        r = json.loads(line)
        if r.get("phase") != "profile" or r.get("error") or r.get("ttft") is None:
            continue
        first = r.get("k", 0) == 0
        a = acc[first]
        a[0] += 1; a[1] += r.get("prompt_tokens") or 0; a[2] += r.get("cached_tokens") or 0; a[3] += r.get("ideal_cached") or 0
        a[4] += r.get("prompt_sent") or 0
    for first in (True, False):
        n, p, c, i, ps = acc[first]
        print(f"{tag} {'first' if first else 'later'}: n {n} prompt {p/n:.0f} (sent {ps/n:.0f}) cached {c/n:.0f} ideal {i/n:.0f} -> uncached meas {(p-c)/n:.0f} ideal {(ps-i)/n:.0f}")
