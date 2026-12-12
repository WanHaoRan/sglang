# Llama-3.3-70B at TP 4: `unified` with a 600 GB against an 800 GB host tier (2026-12-08)

A trial, not the sweep. The author, 2026-12-08: "let's try 600GB or 800GB and see which one is better for our method",
and "the check, the verifications and trials should stay in results/". So everything of this trial is in this folder;
the sweep's results will go to `evaluations/rate/`.

## Settings

The 160 GB calibration's settings (`results/rate_calib_70b_host160_1206/README.md`) with a larger host tier:
`meta-llama/Llama-3.3-70B-Instruct`, bf16, TP 4 on GPUs 0 to 3 (`evaluations/models/llama3_3_70b.env`, a GPU pool of
615,808 tokens a rank), our arm on `frozen/engine_tp_20261206`, FreeInference SWE-bench at a 131,072-token context
limit, seed 0, a 1 h wall cap, sessions offered at 0.125 a second (K = 461) so every slot stays in use.

| Total host tier | `--hicache-size` a rank | Tokens a rank (derived: GB / 81,920 B) | Against the GPU pool |
|---|---|---|---|
| 160 GB (12-06) | 40 | 488,281 | 0.79 x |
| 600 GB | 150 | 1,831,055 | 2.97 x |
| 800 GB | 200 | 2,441,406 | 3.96 x |

Caps 48 and 24, where 40 GB a rank refused 76 % and 56 % of the SSD reads host room. Order ABBA, so a drift over the
4 h 40 min favours neither size: cap 48 at 800, 48 at 600, 24 at 600, 24 at 800. `settings.env`'s `HOST_GB` names the
per-rank size here (our start script takes it as `--hicache-size` and records it in `run.txt`); the queue line ends with
the same `--hicache-size`. Against the 160 GB points each point differs only in `--hicache-size`, `HOST_GB` and `RUNS`
(diff of 2026-12-08, before the launch).

NUMA: GPUs 0 to 3 are on node 0 (921.5 GB). On 2026-12-08 05:33 UTC node 0 had 795.6 GB free and 120.8 GB of page
cache. `numa_memory.tsv` samples each node's used and free memory once a minute through the trial. Where the pool
lands is decided by SGLang's own strict bind (below), so neither size spills to node 1.

## Launch

`chain_after_decode.sh` waits for the decode chain of `results/baselines_70b_tp4_tests_1206/` (pid 124632, started
05:31 UTC) and then runs `chain_host_trial.sh`, which writes the four points (if missing), checks them, starts the
NUMA sampler and runs `baselines/common/run_baselines.sh` on the four points in the order above.

```bash
# host: as launched 2026-12-08 05:34 UTC (the trial starts when the decode chain ends, about 06:20 UTC; GPUs busy
# about 4 h 40 min from then)
setsid nohup bash /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/chain_after_decode.sh 124632 \
  > /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/chain.log 2>&1 < /dev/null &
```

Watch: `tail -f /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/chain.log`.

The box was powered off at 06:40:55 UTC (the hypervisor's ACPI power key, as on 12-06) with run 1 at 1,980 s of its
replay, and came back at 14:51:11 UTC. Run 1's folder, its driver log, the launcher's log, `numa_memory.tsv` and the
first `chain.log` are kept in `interrupted_20261208_0640/`; the four points are unchanged (`sha256sum -c` of each
`inputs.sha256` passed), and the chain was launched again directly:

```bash
# host: as relaunched 2026-12-08 14:55 UTC and 2026-12-11 17:46 UTC (after `sudo mount /dev/vdc /mnt/ssd` and
# `docker start sglang_hicache`; GPUs busy about 4 h 40 min)
setsid nohup bash /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/chain_host_trial.sh \
  > /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/chain.log 2>&1 < /dev/null &
```

The box was powered off again at 15:07:31 UTC (the power key again) with run 1's second attempt at 180 s of its
replay; it came back on 2026-12-11 at 17:42:14 UTC, after a six-minute boot on 12-08 in which one of GPUs 0 to 3 did not
start (`evaluations/rtx70b/LOG.md`). That attempt is kept in `interrupted_20261208_1507/` (its run folder, driver log,
the launcher's log, `chain.log`, `numa_memory.tsv`); the four points' `inputs.sha256` passed again, and the chain was
launched a third time, unchanged, at 17:46:33 UTC.

Before any further relaunch (a review of 2026-12-11, LB-2 and LB-5): check that GPUs 0 to 3 are four GPUs of node 0,
as the staged scripts do (`chain_host_trial.sh` does not, and with a node-0 GPU dead the container's `--gpus all`
would give TP 4 a node-1 GPU and put one rank's pool on node 1); and do not run `stop_server.sh` by hand before the
interrupted run's folder is moved aside: `results/.current_run` still names that run, whose `server.pid` holds a pid of
the old boot, which the stop script would signal.

```bash
# host: the NUMA node of each of GPUs 0 to 3 (read-only)
echo "GPU nodes: $(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -4 | tr 'A-Z' 'a-z' | sed 's/^0000//' | while read -r b; do cat "/sys/bus/pci/devices/$b/numa_node"; done | tr '\n' ' ')"
```
-> prints `GPU nodes: 0 0 0 0 `; any 1 means a GPU of node 0 is missing: do not relaunch (`evaluations/rtx70b/LOG.md`,
the boot of 2026-12-08 21:30 UTC).

```bash
# host: stop the trial. setsid made the chain (pid 6939 since 2026-12-11; 7165 and 127372 before) a group leader, so
# this signals it, run_baselines.sh, the NUMA sampler and the host side of the client; the server has its own session
kill -- -6939
docker exec sglang_hicache pkill -f "[r]eplay_"
docker exec sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh | tail -1
```
-> the stop script prints `stopped: ...; port 30000 free`, or that nothing was running. Then delete the interrupted
run's folder before a relaunch (the launcher refuses a run dir an earlier attempt left).
While it runs, no file `run_baselines.sh` pins may change (its `PINNED` list, lines 47-51: every start script, the
client scripts, `lib.sh`, the switch files, the trace): the launcher hashes them for all four points at its start and
stops a point whose files changed.

## The rule, written before the results

1. For each run: the window 900-3000 s (`evaluations/scripts/closed_loop.py --window 900-3000 --window 1800-2400
   --window 2400-3000`): requests answered a second (`X`), mean TTFT, `live`; the SSD read dispatches and those refused
   host room (`grep -a srs_dispatch server.log`, `launched=0`); node 1's growth in `numa_memory.tsv` during the run.
2. 800 GB is better when its window `X` is at least 5 % above 600 GB's at both caps. Two runs of one setting have
   differed by up to 6 % on the 14B (`evaluations/rate/README.md`: cap 48 at 0.125, 2.68 against the pilot's 2.85), so a
   smaller gap at one cap is not a difference.
3. Otherwise 600 GB, unless 600 GB refuses at least 5 % of the read dispatches host room at a cap where 800 GB refuses
   under 5 % (then the smaller tier limits our method, and 800 GB is taken). At equal throughput the smaller tier fits
   node 0 with its page cache and gives the baselines less to pin (TokenCake pins one tensor a rank; each of
   Continuum's four workers pins its own quarter).
4. The two runs at the chosen size are the calibration's caps 24 and 48 (`evaluations/RTX_70B_HANDOFF.md` §5.1);
   cap 12 is then run at that size, here, and §5.1's rule picks the sweep's cap and rates.

How item 1's node-1 figure is taken (decided 2026-12-11, before any run finished; it is a record, not part of the
choice): over the replay, from `client.jsonl`'s `t_start` to the launcher's `DONE`. The launcher reads the 141 GB of
weights after `LAUNCH`, and their page cache lands on node 1 (the second attempt's samples: node 1 from 37.8 to
151.8 GB before READY), so a count from `LAUNCH` would be the weights, not the tier. `staged_changes/trial_rule.py`
prints the table and applies items 2 and 3.

## Where the pool lands (run 1, measured)

SGLang places each scheduler itself: its NUMA auto-bind (on by default, `SGLANG_NUMA_BIND_V2` and
`SGLANG_AUTO_NUMA_BIND`, `frozen/engine_tp_20261206/python/sglang/srt/utils/numa_utils.py:27-77`) runs every TP
scheduler under `numactl --cpunodebind=<the GPU's node> --membind=<that node>`, strict. Run 1 (cap 48, 800 GB) shows it,
read at 06:08 UTC, after READY:
- the four schedulers' `Cpus_allowed_list` is `0-95` (node 0's CPUs), and TP0's mappings carry `bind:0`
  (`/proc/<pid>/numa_maps`);
- each rank logged `Allocating kv hierarchical KV host pool: 2441408 tokens, 200.00 GB host memory.` at 06:05:18 UTC;
  the decision clock agreed at 06:07:29 (about 2 min 11 s for 800 GB, populated and registered) and READY came at
  06:07:32;
- node 0 then held 796.9 GB of shared memory (the pools are shared anonymous mappings) and 31.7 GB free; node 1 held
  4.9 GB of shared memory and 800.0 GB free. Node 0 gave up about 37 GB of page cache for the tier: under a strict
  bind the kernel reclaims node 0 rather than spill.
- Not all of it stayed: per-node samples every 5 s (a review's, 2026-12-08; the samples were lost with the session's
  scratch folder in the restart) show the population going wholly to node 0, then, during the registration
  (06:06:57-06:07:07 UTC), node 0's shared memory falling and node 1's rising by the same amounts, 4.93 GB in all, which
  stayed there. So 99.4 % of the 800 GB tier is on node 0 and 0.6 % on node 1, moved by a mechanism the review could not
  name (no CMA, no movable zone, no demotion, no numad). At 600 GB node 0 keeps about 200 GB free, so the tier should
  stay whole there.
- Corrected 2026-12-11 (a review of the staged changes, finding numa-2; the kernel's part is read from upstream
  source, so inference): the mechanism has a name, and "no CMA" was wrong. `CmaTotal` reads 0, but node 0 has 29.9 GB
  of pageblocks typed CMA (`/proc/zoneinfo`: Normal 29.6 GB, DMA32 0.3 GB; node 1 88.1 GB), probably the kernel's
  handover scratch (`CONFIG_KEXEC_HANDOVER=y`), which only movable pages may use. SGLang prefaults its pool with
  movable pages (`frozen/engine_tp_20261206/python/sglang/srt/mem_cache/storage/mmap/mmap_allocator.py:70-88`), so a tight node 0 puts some in those blocks; `cudaHostRegister`'s
  long-term pin then migrates every such page out, to a target allocated on the page's node without the task's bind,
  which falls back to node 1 when node 0's other memory is at its watermark. 31.7 GB free after the registration is
  the 29.9 GB a pin cannot use plus the 1.87 GB watermark. It depends on node 0's page cache at the boot (about 95 GB
  then): up to 29.9 GB of an 800 GB tier of either SGLang arm (ours and `sglang_hicache`, whose engine prefaults the
  same way), none of the baselines' (their pages fault inside the pin, or come from the driver). So node 0 can pin about 891.6 GB, not 921.5. The third launch's run 1 kept its tier whole: node 1's
  shared memory 0.0 GB at 18:15 and 18:50 UTC (no pin migration: `pgmigrate_success` = `numa_pages_migrated`); from
  18:50 `numa_shmem.tsv` records each node's shared memory every 60 s for the remaining runs. The staged launcher
  reads the weights onto node 1 before each boot, so node 0's page cache stays small.

## Runs

| # | Cap | Host | Status |
|---|---|---|---|
| 1 | 48 | 800 GB | interrupted: launched 06:01:50 UTC, READY 06:07:32; at 1,980 s (live 48, errors 0) the box was powered off (06:40:55 UTC); kept in `interrupted_20261208_0640/` |
| 1 | 48 | 800 GB | interrupted again: launched 14:55:25 UTC, replay from 15:04:14; at 180 s (live 18, errors 0) the box was powered off (15:07:31 UTC); kept in `interrupted_20261208_1507/` |
| 1 | 48 | 800 GB | done (third attempt): launched 2026-12-11 17:46:33 UTC, DONE 18:56:02; 4,835 requests, 0 errors (`chain.log`) |
| 2 | 48 | 600 GB | done: launched 18:56:02 UTC, DONE 20:00:49; 4,826 requests, 0 errors (`chain.log`) |
| 3 | 24 | 600 GB | cut: launched 20:00:49 UTC, client from 20:04:43; the author stopped the box at 20:22:55 UTC, 1,080 s into the replay (1,498 requests, 0 errors); no `DONE`, the run folder left in place; not a result |
| 4 | 24 | 800 GB | never started |

The trial ends here: on 2026-12-12 the evaluation moves to another host with four RTX PRO 6000
(`evaluations/rtx70b/HANDOFF.md`, which gives the two finished runs' window numbers).

## Files

- `chain_after_decode.sh`, `chain_host_trial.sh`, `chain.log` (the chain's and the launcher's output, since the
  relaunch).
- `interrupted_20261208_0640/`: run 1's first attempt (`unified_h800_n48_s0/`, its driver log, the launcher's log),
  the first `chain.log` and the first `numa_memory.tsv`.
- `interrupted_20261208_1507/`: run 1's second attempt, laid out the same way.
- `h<host>/70B_FreeInference/points/n<cap>_s0/`: `settings.env`, `queue.txt`, `launcher.log`, `manifest.txt`,
  `inputs.sha256`, the driver log.
- `h<host>/70B_FreeInference/unified/n<cap>_s0/`: `server.log`, `run.txt`, `server_args.txt`, `programs_<time>_unified/`.
- `numa_memory.tsv`: UTC, each node's used and free memory in GB, once a minute.
