"""Deliverable 1: the facts each run's server log and server_args.txt state, checked equal across the 16 runs.
Writes facts.json."""
import ast
import json
import os

import intervals as iv

AC = "/home/wanhr/sglang/agent_cache"
KEYS = ["attention_backend", "page_size", "max_running_requests", "chunked_prefill_size", "max_prefill_tokens",
        "mem_fraction_static", "max_total_tokens", "decode_log_interval", "enable_mixed_chunk",
        "disable_overlap_schedule", "hicache_ratio", "hicache_size", "hicache_io_backend", "hicache_mem_layout",
        "hicache_storage_backend", "enable_hierarchical_cache", "hicache_write_policy", "kv_cache_dtype",
        "context_length", "schedule_policy", "num_continuous_decode_steps", "moe_runner_backend", "tp_size",
        "radix_eviction_policy", "hicache_storage_next_turn_prefetch"]


def server_args(folder):
    s = open(os.path.join(folder, "server_args.txt")).read()
    i = s.index("server_args=")
    return ast.literal_eval(s[i + len("server_args="):].strip().split("\n")[0])


def run_txt(folder):
    out = {}
    for line in open(os.path.join(folder, "run.txt")):
        if "=" in line:
            k, v = line.rstrip("\n").split("=", 1)
            out[k] = v
    return out


if __name__ == "__main__":
    rows = {}
    for tag in iv.TAGS:
        d = iv.load(tag)
        f = d["facts"]
        sa = server_args(d["folder"])
        rt = run_txt(d["folder"])
        rows[tag] = dict(
            folder=d["folder"], engine=rt.get("engine", "").split("/frozen/")[-1].split("/")[0], arm=rt.get("arm"),
            weights_gb=float(f["load_weight_end"][3]), avail_after_weights_gb=float(f["load_weight_end"][2]),
            kv_dtype=f["kv_alloc"][0], gpu_pool_tokens=int(f["kv_alloc"][1]), k_gb=float(f["kv_alloc"][2]),
            v_gb=float(f["kv_alloc"][3]), max_total_num_tokens=int(f["max_total"][0]),
            chunked_prefill_size=int(f["max_total"][1]), max_prefill_tokens=int(f["max_total"][2]),
            max_running_requests=int(f["max_total"][3]), context_len=int(f["max_total"][4]),
            avail_gpu_mem_after_graphs_gb=float(f["max_total"][5]), host_pool_tokens=int(f["host_pool"][0]),
            host_pool_gb=float(f["host_pool"][1]), decode_graph_bs=f["decode_graph"][1], device=f["device"][0],
            retract_lines=d["retracts"], args={k: sa.get(k, "<absent>") for k in KEYS}, client=d["args"])
        r = rows[tag]
        # bytes a token: K + V sizes are GiB (2^30), the host pool's GB is 10^9 (check both)
        r["kv_bytes_per_token_gpu"] = (r["k_gb"] + r["v_gb"]) * 2 ** 30 / r["gpu_pool_tokens"]
        r["kv_bytes_per_token_host"] = r["host_pool_gb"] * 1e9 / r["host_pool_tokens"]
    ref = rows["knee_n64"]
    print("reference run knee_n64:")
    for k, v in ref.items():
        if k not in ("args", "client", "folder"):
            print(f"   {k:32s} {v}")
    print("   server args:", json.dumps(ref["args"]))
    # differences across runs
    print("differences from knee_n64 (fields that differ):")
    for tag, r in rows.items():
        diff = {k: r[k] for k in r if k not in ("folder", "client", "args", "weights_gb", "avail_after_weights_gb",
                                                 "kv_bytes_per_token_gpu", "kv_bytes_per_token_host") and r[k] != ref[k]}
        adiff = {k: r["args"][k] for k in KEYS if r["args"][k] != ref["args"][k]}
        print(f"   {tag:20s} engine {r['engine']:26s} weights {r['weights_gb']:.2f} GB | {diff} | args {adiff} | "
              f"client {r['client']}")
    json.dump(rows, open("/home/wanhr/agent_cache_dev/gaia_tb_knee/cal30b/facts.json", "w"), indent=1)
