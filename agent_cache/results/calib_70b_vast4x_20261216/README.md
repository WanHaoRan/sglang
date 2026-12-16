# Llama-3.3-70B at TP 4 on the 4x RTX PRO 6000 box: the check at H and `unified`'s calibration (2026-12-16)

Checks and the calibration, not the sweep (trials and checks stay in `results/`, the author's rule of 2026-12-08).
The box and every decision behind these settings: `evaluations/rtx70b/LOG.md`, section "2026-12-16: the 4x RTX PRO
6000 Vast.ai box".

## Settings, the same for the five methods

- `meta-llama/Llama-3.3-70B-Instruct` at `6f6073b4`, bf16, TP 4 on GPUs 0 to 3 (one NUMA node), FlashInfer for the
  SGLang servers and the vLLM 0.33 / 0.22 ones, FlashAttention 2 for Continuum (the author's decision of 2026-12-08).
- **GPU pool:** `GPU_KV_TOKENS=720000` tokens a rank (`evaluations/models/llama3_3_70b.env`; 81,920 B a token a rank):
  the SGLang lines' `--max-total-tokens`, with `--mem-fraction-static 0.94` so SGLang's own pool is at least that; the
  vLLM-based ones' `--kv-cache-memory-bytes`. The author: "use up the GPU memory" (LOG.md, the pool's measurement).
- **Host tier:** H = 400 GB over the four ranks: `--hicache-size 100` (SGLang, a rank), `HOST_GB=100` (Continuum,
  a worker), `HOST_GB=400` (vLLM + LMCache, the total). TokenCake `HOST_GB=400 CPU_GIB_MAX=256`: 256 GiB (274.9 GB),
  the closest size its single pinned tensor a rank takes (the author: "the closest available size"; LOG.md).
- **SSD tier:** 1,600 GiB for each: `L3_BUDGET_GIB=1600` (settings.env; both SGLang arms' cleaner marks),
  `SSD_CAP_GB=1600` (vLLM + LMCache), `SSD_CAP_GB=400` a worker (Continuum); TokenCake has none.
- **NCCL:** `NCCL_P2P_LEVEL=SYS` for all (the container's environment and the launching shell; LOG.md, NCCL).
- **The drive:** the box's only disk (a consumer 4 TB NVMe, also the root filesystem) takes about 5 GB/s into a fast
  cache of 50 GB or more, then about 0.08 GB/s until it drains (about 10 min idle; LOG.md, "The disk"). Each cap
  boots after the drive rests: `DISK_SETTLE_S=600` from the arm's start, then a 2.1 GB burst must write at 3 GB/s or
  more (`DISK_SETTLE_PROBE`, run_baselines.sh; the driver log records it). The checks boot without the rest.
- FreeInference SWE-bench at 131,072 tokens, seed 0, 0.125 sessions a second so every slot stays in use.

## Files

- `chain.sh`: the check at H (each method 600 s at cap 48, K = 72), then `unified`'s caps (1 h each, K = 461).
  Samplers: the cgroup's memory every 5 s (checks) or 60 s (caps); each GPU's memory every 5 s in the checks only.
- `check_gate.sh`: the check's verdict (DONE with errors 0, the tiers allocated, no OOM kill, GPU headroom).
- `calib_rule.py`: the calibration's table and main's rule (X_max, N*, CAP, c).
- `check_h400/<method>/70B_FreeInference/{points,<method>}/n48_s0/`, `h400/70B_FreeInference/{points,unified}/n<cap>_s0/`.

## Runs

| Step | Launched (UTC) | Status |
|---|---|---|
| check `tokencake` | 19:14:16Z | DONE 19:29:36Z, 1,060 requests, errors 0; tier 256 GiB on 4 of 4 ranks; held +287.4 GB, least headroom 163.3 GB, no OOM kill; GPUs at most 93,992 MiB of 97,887 |
| check `vllm_lmcache` | 19:30:58Z | DONE 19:46:34Z, 713 requests, errors 0; L2 170 GB; held at most 416.7 GB, least headroom 37.4 GB, no OOM kill; GPUs at most 94,917 MiB. Stalls on LMCache (TTFT 27 s over 300-600 s): diagnostic below |
| check `continuum_lmcache` | 19:46:39Z | DONE 20:04:28Z, 898 requests, errors 0; L2 165 GB; held at most 416.6 GB, least headroom 37.6 GB, no OOM kill; GPUs at most 93,896 MiB |
| checks `sglang_hicache`, `unified` | 20:04:35Z, 20:08:45Z | STOP at boot: the engines' host-pool check counted the cached weights as used (70.1 GB a rank free against 100); run folders moved to `n48_s0.attempt1_hostpool_check` |
| check `sglang_hicache` again | 20:15:05Z | after run_baselines.sh's weight-cache drop: DONE 20:31:58Z, 1,012 requests, errors 0; 4 of 4 pools of 100 GB; held at most 420.9 GB, least headroom 33.2 GB, no OOM kill; GPUs at most 95,324 MiB |
| check `unified` again | 20:32Z | DONE 20:48:58Z, 1,020 requests, errors 0; 4 of 4 pools of 100 GB; held at most 420.9 GB, least headroom 33.2 GB, no OOM kill; GPUs at most 95,324 MiB |
| gate | 20:49:02Z | **check: PASS** (all five) |
| diagnostic: `vllm_lmcache` with no L2 (`diag_nol2/`) | 20:49:03Z | DONE 21:04:18Z, 1,089 requests, errors 0; window 300-600 s: 2.12 requests a second, TTFT 1.26 s (1.14 and 27.0 s with L2); no stall (0 of 45 ten-second lines with at most 1 running and some waiting; 10 of 48 with L2). The drive causes the stalls |
| calibration `chain.sh 24 12 48` (`METHODS=none`) | 21:06:19Z | gate PASS again; cap 24's `unified` arm stopped at 21:09:56Z during its 600 s rest, before any boot: the author moves the evaluation to a box with a better drive (LOG.md, 21:0xZ). Caps 12 and 48 never launched |
