"""Deliverable 1: engine facts from each run's server.log start-up lines (measured), checked across the 18 runs."""
import ast
import glob
import json
import os
import re

from common import save_result

RUNLIST = [l.split() for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runlist.txt"))]
KEYS = ("attention_backend", "decode_log_interval", "page_size", "chunked_prefill_size", "max_prefill_tokens",
        "max_running_requests", "max_total_tokens", "mem_fraction_static", "disable_overlap_schedule",
        "enable_mixed_chunk", "kv_cache_dtype", "context_length", "hicache_ratio", "hicache_size",
        "hicache_write_policy", "schedule_policy", "cuda_graph_max_bs", "enable_hierarchical_cache",
        "num_continuous_decode_steps", "schedule_conservativeness", "radix_eviction_policy")
RX = {
    "weights": re.compile(r"Load weight end\..*?avail mem=([\d.]+) GB, mem usage=([\d.]+) GB"),
    "kv": re.compile(r"KV Cache is allocated\. dtype: (\S+), #tokens: (\d+), K size: ([\d.]+) GB, V size: ([\d.]+) GB"),
    "pool": re.compile(r"max_total_num_tokens=(\d+), chunked_prefill_size=(\d+), max_prefill_tokens=(\d+), "
                       r"max_running_requests=(\d+), context_len=(\d+), available_gpu_mem=([\d.]+) GB"),
    "host": re.compile(r"Allocating kv hierarchical KV host pool: (\d+) tokens, ([\d.]+) GB host memory"),
    "decode_graph": re.compile(r"Capture target decode CUDA graph begin\..*?bs=(\[[\d, ]+\])"),
    "baseline": re.compile(r"Load weight begin\. avail mem=([\d.]+) GB"),
}
rows = {}
for run, out in RUNLIST:
    name = os.path.basename(out)[:-4]
    r = {"run_dir": run}
    with open(os.path.join(run, "server.log"), errors="replace") as fh:
        for i, line in enumerate(fh):
            if i > 400:
                break
            if "server_args=" in line and "args" not in r:
                d = ast.literal_eval(line.split("server_args=", 1)[1].strip())
                r["args"] = {k: d.get(k) for k in KEYS}
            for k, rx in RX.items():
                if k not in r:
                    m = rx.search(line)
                    if m:
                        r[k] = m.groups()
    rt = open(os.path.join(run, "run.txt")).read()
    r["engine"] = re.search(r"engine=(\S+)", rt).group(1).split("/frozen/")[1].split("/")[0]
    r["started_utc"] = re.search(r"started_utc=(\S+)", rt).group(1)
    rows[name] = r

# one line per run, then the values that every run shares
for name, r in rows.items():
    a = r["args"]
    print(f"{name:26s} {r['engine']:24s} weights {r['weights'][1]} GB | KV {r['kv'][0]} {r['kv'][1]} tok K {r['kv'][2]} V {r['kv'][3]} | "
          f"pool {r['pool'][0]} chunk {r['pool'][1]} maxpre {r['pool'][2]} maxrun {r['pool'][3]} ctx {r['pool'][4]} | host {r['host'][0]} tok {r['host'][1]} GB | "
          f"attn {a['attention_backend']} dli {a['decode_log_interval']} page {a['page_size']} overlap_off {a['disable_overlap_schedule']} "
          f"mixed {a['enable_mixed_chunk']} kvdt {a['kv_cache_dtype']} memfrac {a['mem_fraction_static']} sched {a['schedule_policy']} evict {a['radix_eviction_policy']}")
first = next(iter(rows.values()))
same = {}
for key in ("weights", "kv", "pool", "host", "decode_graph"):
    vals = {tuple(r[key]) for r in rows.values()}
    same[key] = (len(vals) == 1, sorted(vals))
for key in KEYS:
    vals = {json.dumps(r["args"][key]) for r in rows.values()}
    same["arg:" + key] = (len(vals) == 1, sorted(vals))
print()
for k, (ok, vals) in same.items():
    print(f"{k:32s} {'same in all 18' if ok else 'DIFFERS'}: {vals if len(vals) < 4 else vals[:4]}")

kv_tok = int(first["kv"][1])
k_gib = float(first["kv"][2])
host_tok, host_gb = int(first["host"][0]), float(first["host"][1])
kv_bytes_from_gpu = 2 * k_gib * 2 ** 30 / kv_tok
kv_bytes_from_host = host_gb * 1e9 / host_tok
cfg = glob.glob("/home/wanhr/.cache/huggingface/hub/models--Qwen--Qwen3-14B/snapshots/*/config.json")
c = json.load(open(cfg[0])) if cfg else {}
layers, kvh, hd = c.get("num_hidden_layers"), c.get("num_key_value_heads"), c.get("head_dim")
print(f"\nconfig.json: layers {layers}, kv heads {kvh}, head_dim {hd}, q heads {c.get('num_attention_heads')}, hidden "
      f"{c.get('hidden_size')}, intermediate {c.get('intermediate_size')}, vocab {c.get('vocab_size')}, tie {c.get('tie_word_embeddings')}")
print(f"KV bytes a token: config {layers * kvh * hd * 2 * 2} B; from GPU K size (GiB) {kv_bytes_from_gpu:.0f} B; "
      f"from host pool (decimal GB) {kv_bytes_from_host:.1f} B")
facts = {
    "source": "server.log start-up lines and server_args of all 18 runs (cap sweep unified/sglang_hicache n24/48/96/128; "
              "rate sweep r025..r125 at cap 48); measured",
    "gpu_kv_pool_tokens": kv_tok,
    "gpu_kv_pool_GiB": round(2 * k_gib, 2),
    "gpu_kv_pool_note": "'KV Cache is allocated ... K size 45.32 GB, V size 45.32 GB': these GB are GiB (593,984 x 81,920 B = 45.32 GiB)",
    "host_pool_tokens": host_tok, "host_pool_GB_decimal": host_gb,
    "host_pool_note": "'host pool: 976576 tokens, 160.00 GB': decimal GB (976,576 x 163,840 B = 160.0e9 B = 149.0 GiB)",
    "weights_GiB": float(first["weights"][1]),
    "weights_note": "'Load weight end ... mem usage=27.57 GB' (GiB, = 29.6e9 B; 14.8B params x 2 B)",
    "kv_bytes_per_token": layers * kvh * hd * 2 * 2 if layers else None,
    "kv_bytes_per_token_checks": {"from_gpu_K_size": round(kv_bytes_from_gpu), "from_host_pool": round(kv_bytes_from_host, 1)},
    "model_config": {k: c.get(k) for k in ("num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
                                            "hidden_size", "intermediate_size", "vocab_size", "tie_word_embeddings")},
    "max_total_num_tokens": int(first["pool"][0]), "chunked_prefill_size": int(first["pool"][1]),
    "max_prefill_tokens": int(first["pool"][2]), "max_running_requests": int(first["pool"][3]),
    "context_len": int(first["pool"][4]),
    "decode_log_interval": first["args"]["decode_log_interval"], "page_size": first["args"]["page_size"],
    "attention_backend": first["args"]["attention_backend"],
    "overlap_scheduler_on": not first["args"]["disable_overlap_schedule"],
    "mixed_chunk": first["args"]["enable_mixed_chunk"], "kv_cache_dtype": first["args"]["kv_cache_dtype"],
    "mem_fraction_static": first["args"]["mem_fraction_static"], "max_total_tokens_flag": first["args"]["max_total_tokens"],
    "decode_cuda_graph_bs": first["decode_graph"][0],
    "engines": sorted({r["engine"] for r in rows.values()}),
    "engine_by_method": {"unified": sorted({r["engine"] for n, r in rows.items() if "unified" in n}),
                         "sglang_hicache": sorted({r["engine"] for n, r in rows.items() if "sglang" in n})},
    "radix_eviction_policy_by_method": {"unified": sorted({str(r["args"]["radix_eviction_policy"]) for n, r in rows.items() if "unified" in n}),
                                        "sglang_hicache": sorted({str(r["args"]["radix_eviction_policy"]) for n, r in rows.items() if "sglang" in n})},
    "identical_in_all_18_runs": {k: ok for k, (ok, _) in same.items()},
    "gpu": "one H200, GPU-dfe98332-eaaa-89ef-7c02-f98ece56f758 per evaluations/rate/README.md and EVAL_PLAN 4.16 (not in the server logs)",
}
save_result("facts", facts)
