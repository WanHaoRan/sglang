"""Streams a session in each eval trace (the step simulation runs one stream a session) and its header's wait field."""
import sys
sys.path.insert(0, "/home/wanhr/sglang/agent_cache/scripts")
from program_trace import iter_trees, read_header
for name in ("freeinference_swebench", "openhands_gaia", "terminal_bench"):
    p = f"/home/wanhr/sglang/agent_cache/data/eval/{name}.programs.jsonl.gz"
    try:
        h = read_header(p)
    except Exception as e:
        print(name, "unreadable:", e); continue
    n = multi = reqs = 0; keys = set()
    for t in iter_trees(p):
        n += 1; multi += len(t["streams"]) > 1
        for s in t["streams"]:
            for r in s["requests"]:
                reqs += 1
                if reqs < 50: keys |= set(r.keys())
    print(f"{name}: source {h.get('source')} content {h.get('content')} block {h.get('block_tokens')} | sessions {n} multi-stream {multi} requests {reqs} | request keys {sorted(keys)}")
