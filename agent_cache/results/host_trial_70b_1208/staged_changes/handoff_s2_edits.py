"""RTX_70B_HANDOFF.md section 2 at install time: the host tier H (the author, 2026-12-08), the TokenCake patch, the
NUMA bind, the GPU-node guard. Exact replacements; stops if any old text is not found once.
  host: python3 -B handoff_s2_edits.py /home/wanhr/sglang/agent_cache/evaluations/RTX_70B_HANDOFF.md <H>
"""
import sys

path, h = sys.argv[1], int(sys.argv[2])
r = h // 4
s = open(path).read()

EDITS = [
    (
        "- The host tier: 160 GB / 327,680 B = 488,281 tokens (derived).",
        "- The host tier as planned: 160 GB / 327,680 B = 488,281 tokens (derived), fewer than the GPU pool. Not kept: the\n"
        "  author's decision of 2026-12-08 gives every method the same host tier H over the four ranks, 600 or 800 GB,\n"
        f"  chosen by a trial of our arm; H = {h} GB (§5.1, finding 14).",
    ),
    (
        "| `--hicache-size 40` on the two SGLang lines (§5.1, §5.2) |",
        f"| `--hicache-size` H / 4 ({r} at H = {h}) on the two SGLang lines (§5.1, §5.2) |",
    ),
    (
        "| `HOST_GB=40 SSD_CAP_GB=450` on its line (§5.2) |",
        f"| `HOST_GB=` H / 4 ({r}) `SSD_CAP_GB=450` on its line (§5.2) |",
    ),
    (
        "| 13 | `plot_rate_sweep.py` is wired to the 14B cell and cap 48 | its line 60 | `plot_rate_ttft.py` now takes `--cell` and `--cap` (§5.4) |\n",
        "| 13 | `plot_rate_sweep.py` is wired to the 14B cell and cap 48 | its line 60 | `plot_rate_ttft.py` now takes `--cell` and `--cap` (§5.4) |\n"
        "| 14 | 160 GB holds fewer tokens than the GPU pool: at caps 24 and 48 our arm refused 56 and 76 % of its SSD reads host room, and no cap kept its ceiling (measured 2026-12-06, `results/rate_calib_70b_host160_1206/README.md`) | that README | The author, 2026-12-08: H = 600 or 800 GB over the ranks for every method, the better for our arm by a trial (`results/host_trial_70b_1208/README.md`); each tier inside NUMA node 0, the node of GPUs 0 to 3; no SSD read cap |\n"
        "| 15 | Without a bind the host-side baselines' tiers land on any node: vLLM + LMCache's L1 sat on node 1 in all five recorded boots; Continuum's and TokenCake's follow their threads | `results/host_trial_70b_1208/staged_changes/host_tier_review.txt` | `BL_NUMA_NODE=0` in the profile: `lib.sh` runs each baseline server, and LMCache's cache server, under `numactl --cpunodebind=0 --membind=0`; `run_baselines.sh` waits before each boot until node 0 holds at most 40 GB outside its page cache. Our arms are bound by SGLang itself (`numa_utils.py`, strict) |\n"
        "| 16 | torch's pinned allocator rounds a request up to a power of two: TokenCake's tier of 139.70 or 186.26 GiB a rank would pin 256 GiB a rank, 1,099.5 GB in all, more than node 0 holds (it is why the H200 capped it at 120 GiB) | `include/ATen/core/CachingHostAllocator.h` in its venv's torch; TokenCake `vllm/v1/kv_offload/cpu/gpu_worker.py` | `baselines/tokencake/patches/0001-pin-the-cpu-tier-at-its-exact-size.patch`: pageable memory registered with CUDA at its exact size; the start script refuses an unpatched fork; `CPU_GIB_MAX=` H on its line |\n"
        "| 17 | The hypervisor powers the box off now and then (2026-12-06; 2026-12-08 three times), and in one boot a GPU of 0 to 3 did not start, so index 3 was a GPU of node 1 | `evaluations/rtx70b/LOG.md` | The chain and sweep scripts refuse to launch unless GPUs 0 to 3 are four GPUs of node 0; §5.3 says how to resume after a power-off |\n",
    ),
    (
        "**Who sizes what at TP 4** (the reason for findings 2 to 4):",
        "**Who sizes what at TP 4** (the reason for findings 2 to 4; the host tier since the author's decision of 2026-12-08,\n"
        "finding 14):",
    ),
    (
        "| System | GPU pool | Host tier, 160 GB in total | SSD tier |",
        f"| System | GPU pool | Host tier, H in total (H = {h} GB) | SSD tier |",
    ),
    (
        "| per rank: `--hicache-size 40` |",
        f"| per rank: `--hicache-size {r}` (GB) |",
    ),
    (
        "| one LMCache server for all workers: `HOST_GB=160` as written |",
        f"| one LMCache server for all workers: `HOST_GB={h}` (its L1 evicts at 0.8 of it) |",
    ),
    (
        "| per worker: `HOST_GB=40` |",
        f"| per worker: `HOST_GB={r}` |",
    ),
    (
        "| a total over ranks: `HOST_GB=160`, capped at 120 GiB as frozen |",
        f"| a total over ranks: `HOST_GB={h} CPU_GIB_MAX={h}`, pinned at its exact size (finding 16) |",
    ),
]

for old, new in EDITS:
    n = s.count(old)
    if n != 1:
        raise SystemExit(f"STOP: found {n} times, want once: {old[:80]!r}")
    s = s.replace(old, new)
open(path, "w").write(s)
print(f"applied {len(EDITS)} edits for H = {h}")
