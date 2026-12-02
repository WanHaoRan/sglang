"""TokenCake's run facts as campaign 30's record states them: tier use, the benefit test's decisions, the stall events.
Reads the run named by a manifest line (default: campaign30/manifest.txt's tokencake line).
  python3 -I -B tokencake_facts.py [<run folder> <programs folder>] > tokencake_facts.out"""
import collections
import json
import os
import re
import sys

RES = "/home/wanhr/sglang/agent_cache/results"
TIER_BYTES = 120 * 2**30  # the CPU tier TokenCake gets (--kv-offloading-size 120.00, GiB)

if len(sys.argv) == 3:
    run, prog = sys.argv[1:]
else:
    line = [l.split() for l in open(os.path.join(RES, "campaign30", "manifest.txt")) if l.startswith("tokencake ")][0]
    run, prog = line[1], line[2]
R = os.path.join(RES, run)
print(f"run {run}/{prog}")
print(open(os.path.join(R, "run.txt")).read().strip().replace("\n", "; "))

metrics = collections.defaultdict(float)
for l in open(os.path.join(R, "metrics_end_vllm.txt")):
    if l.startswith("#") or "_created" in l:
        continue
    m = re.match(r'(\S+?)\{([^}]*)\}\s+(\S+)', l)
    if not m:
        continue
    name, labels, val = m.groups()
    key = dict(re.findall(r'(\w+)="([^"]*)"', labels))
    key.pop("engine", None); key.pop("model_name", None)
    metrics[(name, tuple(sorted(key.items())))] += float(val)

def get(name, **kw):
    return metrics.get((name, tuple(sorted(kw.items()))), 0.0)

src = {s: get("vllm:prompt_tokens_by_source_total", source=s) for s in ("local_compute", "local_cache_hit", "external_kv_transfer")}
tot = sum(src.values())
print(f"prompt tokens {tot / 1e6:.1f} M: " + ", ".join(f"{s} {v / 1e6:.1f} M ({v / tot:.1%})" for s, v in src.items()))
g2c = get("vllm:kv_offload_total_bytes_total", transfer_type="GPU_to_CPU")
c2g = get("vllm:kv_offload_total_bytes_total", transfer_type="CPU_to_GPU")
print(f"written to the CPU tier {g2c / 1e12:.2f} TB ({g2c / TIER_BYTES:.1f} times its 120 GiB), read back {c2g / 1e12:.2f} TB")
for counter in ("vllm:tokencake_decision_total", "vllm:tokencake_lifecycle_total"):
    rows = sorted(((dict(k).get("outcome"), v) for (n, k), v in metrics.items() if n == counter), key=lambda x: -x[1])
    print(counter.split(":")[1] + ": " + ", ".join(f"{o} {int(v):,}" for o, v in rows))
saved = [(dict(k), v) for (n, k), v in metrics.items() if n.startswith("vllm:tokencake_saved")]
for k, v in saved:
    print(f"saved {k}: {int(v):,}")

codes = collections.Counter()
for l in open(os.path.join(R, "server.log"), errors="replace"):
    m = re.search(r'"POST /v1/tokencake/events HTTP/1.1" (\d+)', l)
    if m:
        codes[m.group(1)] += 1
print("server: POST /v1/tokencake/events by status: " + ", ".join(f"{c} {n:,}" for c, n in sorted(codes.items())))
kinds = collections.Counter()
errs = collections.Counter()
for l in open(os.path.join(R, prog, "client.jsonl")):
    if not l.strip():
        continue
    r = json.loads(l)
    kinds[r.get("kind")] += 1
    if r.get("kind") == "notify_error":
        errs[r.get("error")] += 1
print(f"client: notify_error lines {kinds['notify_error']:,}: " + ", ".join(f"{e} {n:,}" for e, n in errs.items()))
