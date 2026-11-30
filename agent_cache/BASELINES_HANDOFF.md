# Hand-off: the baseline systems and campaign 30

Written 2026-11-30 for whoever picks up the comparison with other serving systems; reviewed the same day against the
records, the scripts and the box.

Six baseline arms run under our trace replay: stock vLLM, vLLM + LMCache, TokenCake and Continuum (GPU only and
with LMCache) from their official code, and stock SGLang on this fork's engine (§1, caveats). Campaign 30 ran them for
2 h at campaign 34's setting, on the same users and requests as our arms. The comparison is done, recorded, verified and drawn. What is
left:
- two open questions (why vLLM + LMCache trails; why TokenCake's 219 stall notifications were answered 404) and one
  decision for the author (the scripts behind §1 into git), all in §5;
- a TraceLab campaign, prepared but not run;
- a few caveats;
- uncommitted files for the author to commit (§3).

Paths are under `/home/wanhr/sglang/agent_cache/` unless they start with `/`. In the container that tree is
`/sgl-workspace/sglang/agent_cache/`.

## 0. The short version

| # | What | § | Takes | GPU |
|---|---|---|---|---|
| 1 | Read the results and where they live | §1, §2 | 10 min | no |
| 2 | Bring the box back (container, GPU, SSD) | §4.1 | 2 min | no |
| 3 | Redraw the comparison figures | §4.2 | 1 min | no |
| 4 | Check the paired numbers against the record | §4.3 | under 1 min | no |
| 5 | Re-run one baseline arm (only to test a change) | §4.4 | about 2 h 5 min an arm (measured) | yes |
| 6 | Campaign 31, TraceLab: update its queue, then run it | §4.5 | about 12.5 h (derived: 6 arms x 2 h 5 min) | yes |
| 7 | The open question: why vLLM + LMCache trails | §5 | none yet | none yet |

## 1. Where things stand

This section holds the numbers someone will ask for first. They come from the records and do not need to be
recomputed, except vLLM + LMCache's gap by send time, derived for this note and held in no file (its bullet says how).
All are measured:
- campaign 30 ran 2026-11-24;
- our four rules and SGLang + HiCache ran in campaign 34 on 2026-11-23;
- the unified design ran in campaign 40 on 2026-11-27.

**Setting:** FreeInference sessions replayed as users.
- Users arrive at 0.1 a second, at most 128 are in session, the recorded waits are kept (x1), and each arm runs 2 h.
- The model is Qwen3-30B-A3B on one H200.
- Every server has the same 668,096-token GPU pool (65.7 GB) and 64 running requests. The vLLM-based servers batch
  8,192 tokens a step, prefill and decode together. SGLang prefills in chunks of 8,192 tokens and decodes in separate
  steps.
- Host-memory tiers are 160 GB, except TokenCake's 120 GiB. Disk tiers are on `/mnt/ssd`.

**Metric:** mean time to first token (TTFT) over each arm's requests sent before minute 110, the cut 600 s before the
end. "Paired" is B - A on the requests both arms sent, matched by user, stream and request, with a 95 % interval from
resampling users.

| System | Requests | Mean TTFT | Minus the four rules, paired |
|---|---|---|---|
| Ours: the unified design (campaign 40) | 16,107 | 9.52 s | -1.79 s [-1.99, -1.60] |
| Ours: the four rules, `ec_full` (campaign 34) | 15,562 | 10.96 s | |
| vLLM 0.33.0 + LMCache 0.5.7.post1 | 11,103 | 31.37 s | +25.24 s [+22.55, +27.99] |
| SGLang + HiCache (campaign 34 `hicache`; this fork's engine, see caveats) | 9,967 | 31.88 s | +26.71 s [+23.52, +30.28] |
| Continuum + LMCache 0.3.6 | 10,082 | 37.90 s | +32.95 s [+28.53, +37.98] |
| TokenCake (CPU tier 120 GiB, no disk) | 7,501 | 57.94 s | +54.80 s [+49.18, +60.40] |
| Continuum, GPU only | 5,278 | 65.84 s (a lower bound) | +64.21 s [+53.00, +78.12] |
| SGLang, GPU only (`hbm_lru`, FA3) | 6,762 | 68.61 s | +65.56 s [+60.30, +70.87] |
| vLLM 0.33.0, GPU only | 6,775 | 68.73 s | +65.68 s [+60.49, +70.63] |

Sources:
- campaign 30's rows: `results/campaign30/DECISIONS.md` and its `checks/vs_c34/compare_arms.out`;
- the unified design's row: `results/compare_unified/A_128u_160g/compare_arms.out`, pair `ec_full_c34 unified_load`.

The unified design's 9.52 s is its own mean over 16,107 requests. `UNIFIED_DESIGN_HANDOFF.md` §2 gives 9.18 s for the
same arm: that is its mean on the 15,560 requests it shares with campaign 35's `ec_full`. Both are right.

Paired directly with the unified design, the best baselines are slower by:
- +26.29 s (vLLM + LMCache);
- +27.61 s (SGLang + HiCache);
- +33.86 s (Continuum + LMCache).

These are measured. They are only in `results/compare_c30_baselines/README.txt`, computed once on 2026-11-30 with
compare_arms.py's `load_arm` and `paired`, each pair drawn from a new `random.Random(0)`, so their intervals are not
compare_arms.py's
(§4.2). `scripts/c30_baseline_figures.py` pairs every arm with the four rules only, so §4.2's redraw does not
recompute them.

What the numbers say:

- **The baselines group by tier.**
  - Of campaign 30's six systems, the two with a disk tier deliver 99.5 % and 99.7 % of the history. Ours deliver
    99.6 % (the four rules) and 99.8 % (the unified design).
  - TokenCake, with a CPU tier only, delivers 55 %.
  - The three GPU-only systems deliver 20 to 38 %.
  - SGLang + HiCache has a disk tier too but delivers 71 %: its 8-lookup prefetch budget loses history (campaign 34's
    record).
  - "Delivered" is the share of the history an infinite cache would have held that the server served from cache.
- **Delivering the history is not enough.** vLLM + LMCache delivers as much history as we do. It is close to the four
  rules until minute 30 (paired, +0.20 s over minutes 0 to 30, +0.36 s in minutes 20 to 30), then falls behind, and
  the gap grows. Paired by its own send time:
  - +25 s on its requests of minutes 30 to 60;
  - +54 s in minutes 60 to 110;
  - +40 s over minutes 30 to 110;
  - +25.24 s over the whole run.
  These are derived from the client records with compare_arms.py's rules. §5 has a lead on why.
- **Continuum is fast for returning requests and starves new ones.** Its median is the lowest of all, 1.4 s, while
  users' first requests wait about 1,480 s on average (GPU only) and about 740 s with LMCache. Its means are lower
  bounds: 67 requests (21 with LMCache) were still running at the end and left no record.
- **Stock SGLang and stock vLLM tie on the GPU alone:** +0.04 s [-0.20, +0.25], paired.
  - GPU-only Continuum delivers more of the history (38 % against 20 %), yet it is 17 s slower than either on the
    requests both sent: +17.02 s [+6.22, +30.83] against SGLang, +16.74 s [+5.63, +29.75] against vLLM.
  - The engines differ (this fork's SGLang, vLLM 0.33.0 and Continuum's vLLM 0.10.2 fork), so tiers alone do not set
    the order.

Caveats that every reader of these numbers must hear:

- **One run per arm.**
- **TTFT leaves out the wait for a session slot.** At most 128 users are in session.
  - Users of the baselines waited 255 to 792 s for a slot on average, against 63 s for the four rules and 46 s for the
    unified design (measured). For the baselines this counts every user let in before the cut, as the record's
    Results table does; for ours, `results/compare_unified/A_128u_160g/compare_arms.out`. Campaign 30's
    `compare_arms.out` prints less for the two Continuum arms, 200.1 and 381.7 s, because it counts only users whose
    first request was answered.
  - Slower arms keep sessions open longer, so fewer users get in and fewer requests are sent before the cut. The
    request counts are not dropped requests.
- **The arms ran on four H200 units.**
  - Campaign 34's `ec_full` ran on GPU-0f61782e.
  - SGLang + HiCache and stock SGLang ran on GPU-36746535.
  - The five vLLM-based arms ran on GPU-42ffbe53.
  - The unified design ran on GPU-b1c6de25.
  The checks behind comparing across units:
  - SGLang's median cold prefill and decode time per token agree within 0.7 % between the first two units
    (`results/campaign34/checks/gpu_unit.out`).
  - Among the three vLLM units they agree within 0.8 % and 1.4 %, but GPU-42ffbe53's mean cold prefill was 13 to 16 %
    higher (`results/campaign30/checks/gpu_unit_vllm.out`).
  - On GPU-b1c6de25, campaign 35's `ec_full` repeats campaign 34's within 0.01 s (+0.01 s [-0.09, +0.11],
    `results/campaign35/DECISIONS.md`).
- **TokenCake's CPU tier is 120 GiB, not 160 GB, and it has no disk tier.**
  - This is the author's decision ("no need to fix it").
  - vLLM 0.22 pins the tier as one tensor, and torch rounds a pinned request up to a power of two, which would ask for
    256 GiB of the host's 196 GiB.
- **SGLang + HiCache and stock SGLang are this fork's engine** (`frozen/engine_fa3fix_20261122`), not upstream code.
  - HiCache ran with campaign 34's four engine-fix switches on: two on SSD writes, a read hold on the write backlog and
    a read retry (`results/campaign34/DECISIONS.md`). They are off by default. On HiCache they act on the write path,
    and they gained it 3.06 s
    over campaign 32's run.
  - It keeps the 8-lookup prefetch budget that came with upstream #39283.
  - The author decided on 2026-11-24 that these baselines run this engine as it is.

## 2. Where everything is

This section is the map.
- "In git" means tracked on `main`. Only the files git holds survive a fresh clone.
- "Not yet" means a file in this working tree that the author has still to commit (§3).

| Path | What | In git |
|---|---|---|
| `baselines/README.md` | The baseline systems: versions and why, what each is given, the 20-minute and FA3 results, traps. Its "The full comparison" command and its `sglang_vanilla` row (`engine_ec_20261111d`, Triton) predate campaign 30: that command would run campaign 31's old queue and log into campaign 30's folder, so use §4.4 and §4.5 instead | yes |
| `baselines/<system>/` | `start_server.sh` and a README with the system's checks. The four vLLM-based systems also have `setup.sh`, `client.env` and `after_run.sh`. `src/` and `.venv/` are not in git | partly |
| `baselines/common/` | `replay_baseline.py` and `backends.py` (the client), `run_baselines.sh` (the launcher), `check_server.py`, `check_session.py`, `update_compare.sh`, `run_official.sh` | yes |
| `results/campaign30/DECISIONS.md` | The record: setting, run log, results, reading, open items; checked by three independent readers (`checks/verify/`) | yes; 5 lines added 2026-11-30 not yet (§3) |
| `results/campaign30/` | `settings.env`, `queue.txt`, `inputs.sha256`, `manifest.txt`, `launcher.log`, `runner.log`, `chain.log`, the drivers' logs | yes |
| `results/campaign30/checks/vs_c34/compare_arms.out` | The paired tables: campaign 34's five arms and campaign 30's six | no: `*.out` is ignored |
| `results/compare_unified/A_128u_160g/compare_arms.out` | The unified design's row of §1 and its slot wait (pair `ec_full_c34 unified_load`) | no: `*.out` is ignored; `results/compare_unified/update.sh` rewrites it (`UNIFIED_DESIGN_HANDOFF.md` §5.3) |
| `results/campaign30/checks/*.out`, `checks/verify/**/*.out`, `checks/report_review/**/*.out` | The check outputs the record cites, for example §1's `gpu_unit_vllm.out`. Git holds most of the scripts that write them, not the outputs. `gpu_unit_vllm.out` cannot be redone, because a run it reads was removed | no: `*.out` is ignored |
| `results/compare_c30_baselines/` | Figures in the campaign style, with both our designs; README there | not yet: untracked (§3); once committed, all but `*.pdf` |
| `scripts/c30_baseline_figures.py` | Draws that folder | not yet: untracked (§3) |
| `results/campaign30/figs/` | The two figures of the report doc | yes, except `*.pdf` |
| Doc "KV Cache Tiering vs Baselines" | The report for others, written 2026-11-25 before the unified design ran: campaign 30 against campaign 34, so its "ours" is the four rules and it has no unified-design row: https://claude.ai/artifact/9NEdRRREvmJ1bmXKdPPc1L | claude.ai |
| `results/campaign31/` | TraceLab: `settings.env`, `queue.txt` and the harness cache `checks/tree_systems.json`; not launched (§4.5) | yes |
| `results/<run>/` | One folder per arm: `server.log`, `programs_*/client.jsonl`, the systems' metric dumps | yes; some files as `.xz` (§7) |
| `data/converted/freeinference_16w.programs.jsonl.gz` (662 MB), `data/converted/tracelab_v0.0.2.programs.jsonl.gz` (19 MB) | The traces of campaigns 30 and 31. `run_baselines.sh` stops without them | no: `data/` is ignored |
| `frozen/oracle_scripts_staging/c28_users/compare_arms.py` | The pairing script every number above comes from | no: `frozen/` is excluded in `.git/info/exclude` |
| `frozen/oracle_scripts_staging/c27_programs/adapt_runs.py`, `c26_ec/plot_pricing_vs_jit.py` | The figure script imports them | no |
| `frozen/engine_fa3fix_20261122/` | The SGLang engine copy that `hicache` and stock SGLang ran on | no |

## 3. Box state

What this host looked like when this was written, so a reader can tell what has changed. Checked 2026-11-30.

- **GPU:** one H200, `GPU-e68a287a`, 0 MiB used. That is a fifth unit: §1's arms ran on GPU-0f61782e, GPU-36746535,
  GPU-42ffbe53 and GPU-b1c6de25. Every host restart can move the box to another unit.
- **Container:** `sglang_hicache` is stopped. It exited with code 137 at 22:55 UTC on 2026-11-27, when the host went
  down; the host came back at 17:16 UTC on 2026-11-30. The launchers run the replay client, and
  our SGLang servers, in it, so §4.1 starts it.
- **SSD:** `/mnt/ssd` (`/dev/vdc`, ext4, 2.3 T) is 87 % used.
  - `/mnt/ssd/hicache_l3` still holds 1.9 TiB (2.1 TB) from the last arm of the unified campaigns.
  - `/mnt/ssd/baselines` is empty.
  - `run_baselines.sh` wipes both stores at each arm's boot. `run_campaigns.sh`, our launcher, wipes only
    `/mnt/ssd/hicache_l3`. So a baseline arm's LMCache store, 1.4 to 1.7 TiB in campaign 30, stays through an SGLang
    campaign unless it is emptied (§6).
- **Venvs:** each vLLM-based system has its `.venv` built (`baselines/<system>/.venv`, not in git). TokenCake's
  FlashInfer kernels are built and cached.
- **Git:** `main` is at `1f68567e93`, equal to `origin/main`. Not committed, for the author to commit:
  - `results/campaign30/DECISIONS.md`: 5 added lines, the pointer to `../compare_c30_baselines/` and the vLLM-stats
    lead of §5;
  - untracked: `results/compare_c30_baselines/`, `scripts/c30_baseline_figures.py`, this file and
    `UNIFIED_DESIGN_HANDOFF.md`;
  - for the unified design, the deck's results and plan slides
    (`results/design_unified_1126/deck/project/slides/results.html` and `plan.html`), corrected
    (`UNIFIED_DESIGN_HANDOFF.md` §6).

## 4. Steps

These are the steps a successor may need, in the order they would run. Nothing here has to run to use the results; §1
and §2 are enough for that.

### 4.1 Bring the box back

**Status:** redo after every host restart
**Goal:** a running container, a free GPU, a free port and the SSD known, so §4.4 and §4.5 can launch.
**Runs on:** host, as `wanhr`
**Touches:** starts the container `sglang_hicache`; the last block empties `results/.current_run`, which git tracks,
so `git status` shows it changed
**Takes:** 2 min (estimate); GPU idle

```bash
# host: start the container the launchers use for the replay client and our SGLang servers
docker start sglang_hicache && docker ps --filter name=sglang_hicache --format 'container: {{.Status}}'
```
-> prints `sglang_hicache` (from `docker start`), then `container: Up ...`. Anything else: `docker ps -a` shows why it
stopped.

```bash
# host: the GPU, the server port, any launcher and the SSD, each on its own labelled line (works in bash and zsh)
echo "gpu memory used: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
ss -Hltn 'sport = :30000' | grep -q . && echo "port 30000: in use" || echo "port 30000: free"
echo "launchers running: $(pgrep -fc '[r]un_(baselines|campaigns)\.sh')"
echo "ssd used: $(df --output=pcent /mnt/ssd | tail -1)"
```
-> prints `gpu memory used: 0 MiB`, `port 30000: free`, `launchers running: 0`, and an SSD share. 87 % is expected
(measured 2026-11-30); the launchers wipe their stores before each arm.

**If the GPU, the port or a launcher is busy:** stop it before the next block. Both stop scripts find their server
through `results/.current_run`, and a running launcher reads that file when its arm ends.
- Find what holds it:
  `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader` and
  `ps -eo pid,args | grep "[r]un_baselines\|[r]un_campaigns\|[v]llm serve\|[s]glang.launch_server\|[l]mcache server"`.
- A baseline launcher runs on the host. Stop it with its header's `Stop:` line:
  `pkill -f "[r]un_baselines.sh"; docker exec sglang_hicache pkill -f "[r]eplay_"; bash /home/wanhr/sglang/agent_cache/baselines/common/stop_server.sh; docker exec sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh`.
- Our launcher (`run_campaigns.sh`) and our SGLang server run as root in the container. Stop them there:
  `docker exec sglang_hicache bash -c 'pkill -f "[r]un_campaigns.sh"; pkill -f "[r]eplay_programs.py"; pkill -f "[i]ostat -dxt vdc"; bash /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh'`.

```bash
# host: forget the last run, but only when the GPU, the port and the launchers are free
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ] && ! ss -Hltn 'sport = :30000' | grep -q . && ! pgrep -f '[r]un_(baselines|campaigns)\.sh' > /dev/null && : > /home/wanhr/sglang/agent_cache/results/.current_run && echo "current run cleared" || echo "not cleared: the GPU, port 30000 or a launcher is busy"
```
-> prints `current run cleared`.

**Expected result:** container up, GPU empty, port free, no launcher, current run cleared.
**If it differs:** `not cleared`: go back to the stop lines above. `port 30000: in use` with nothing on the GPU: a
server is still booting or stopping; check again after a minute.
**Expected lessons:** the box is preemptible and may come back on another H200 unit. Note the unit
(`nvidia-smi --query-gpu=uuid --format=csv,noheader`) in any new record, since units differ by up to 16 % in mean cold
prefill (§1).

### 4.2 Redraw the comparison figures

**Status:** done 2026-11-30; redo after a change to an arm or to the figure script
**Goal:** `results/compare_c30_baselines/` drawn from the run records, with means, pair counts and paired differences
equal to the record's.
**Runs on:** host, from `agent_cache/scripts/`, with TokenCake's venv, which has matplotlib; the host's `python3` does
not
**Touches:** rewrites the files in `results/compare_c30_baselines/`, including `runs/` (adapted client records)
**Takes:** 35 s (measured 2026-11-30); no GPU

```bash
# host: redraw the nine-system figure set (both our designs, SGLang + HiCache, the six baselines)
cd /home/wanhr/sglang/agent_cache/scripts && ../baselines/tokencake/.venv/bin/python -B c30_baseline_figures.py 2>&1 | grep -v findfont | tail -2
```
-> the last line is `wrote /home/wanhr/sglang/agent_cache/results/compare_c30_baselines`.

```bash
# host: check one row against the record (vLLM + LMCache minus the four rules)
grep '^vllm_lmcache,' /home/wanhr/sglang/agent_cache/results/compare_c30_baselines/paired_with_ours.csv
```
-> prints `vllm_lmcache,11103,31.373,11103,25.2422,22.6466,28.0922`: 25.24 s on 11,103 pairs, as in §1.
- The interval, [+22.65, +28.09], is not the record's [+22.55, +27.99]. This script restarts a seed-0 generator for
  each pair. compare_arms.py resamples all the pairs of a folder from one stream, so a pair's interval depends on the other
  pairs in the folder.
- Counts, means and differences agree; intervals differ by up to 0.41 s (measured 2026-11-30).

**Expected result:** `compare.png`, `ttft_over_time_60s.png`, `baselines_vs_ours.png` and nine `timeline_<arm>.png`,
each a few hundred KB. The folder's README says what each shows.
**If it differs:**
- `no such file or directory` for `../baselines/tokencake/.venv/bin/python`: the venv is not in git. Any Python 3 with
  matplotlib does.
- `can't open file ... c30_baseline_figures.py`: the script is not yet in git (§3).
- `ModuleNotFoundError: No module named 'adapt_runs'` (or `'compare_arms'`): `frozen/oracle_scripts_staging/` is
  missing (§2).
- `FileNotFoundError` on a `server.log`: a fresh clone holds it as `.xz` (§7). Run
  `bash agent_cache/scripts/restore_large_files.sh` from the repo root first.
**Expected lessons:** the vLLM-based servers report how many prompt tokens were cached, not from which tier.
- The figures mark the cache hits of vLLM + LMCache, Continuum + LMCache and TokenCake "cached, tier not reported". On
  the two GPU-only vLLM-based servers every hit is a GPU hit.
- The vLLM-based timelines come from the stats line vLLM logs every 10 s, not from SGLang's cache events.

### 4.3 Check the paired numbers against the record

**Status:** done 2026-11-25 (the record's tables); checked again 2026-11-30 on a copy: identical
**Goal:** confirm that the paired tables of §1 still follow from the run records, without touching the recorded
output. `results/campaign30/checks/vs_c34/compare_arms.out` is the only copy of the full tables, since `*.out` is not
in git.
**Runs on:** host
**Touches:** a temporary copy of the comparison folder (made by `mktemp -d`); the record is read only
**Takes:** under 10 s (measured 2026-11-30: 7 s); no GPU

```bash
# host: re-pair campaign 30's and campaign 34's arms in a temporary copy of the comparison folder, then compare with the record
D=$(mktemp -d) && cp -r /home/wanhr/sglang/agent_cache/results/campaign30/checks/vs_c34 "$D/" && cd /home/wanhr/sglang/agent_cache && python3 -I -B frozen/oracle_scripts_staging/c28_users/compare_arms.py "$D/vs_c34" --cut 6600 > "$D/vs_c34/compare_arms.out" 2>&1; cmp -s "$D/vs_c34/compare_arms.out" results/campaign30/checks/vs_c34/compare_arms.out && echo "same as the record" || echo "differs from the record: diff $D/vs_c34/compare_arms.out results/campaign30/checks/vs_c34/compare_arms.out"
```
-> prints `same as the record`.

```bash
# host: the vLLM + LMCache pair in the record
grep '^ec_full  *vllm_lmcache ' /home/wanhr/sglang/agent_cache/results/campaign30/checks/vs_c34/compare_arms.out
```
-> prints one line reading `ec_full vllm_lmcache | 11103 481 | 6.13 31.37 | +25.24 [+22.55, +27.99] | 14.7%`
(column spacing aside).

**Expected result:** the copy's output equals the record's.
**If it differs:**
- A different count, mean or difference means an arm's records changed, or a label in the manifest names another
  run.
- If only intervals differ, the list of arms differs. compare_arms.py resamples every pair from one seed-0 stream in
  manifest order, so one more arm moves most intervals: a twelfth arm moved 43 to 45 of the 55 intervals, by up to 0.90 to 1.62 s depending on the arm (five arms tried)
  (measured 2026-11-30 on a copy).
- Across comparison folders, compare differences, not intervals.
**Expected lessons:** "A mean" in a pair is A over the shared requests only. 6.13 s is the four rules on the requests
vLLM + LMCache also sent, which are mostly early. Compare arms by the paired difference, not by their own means.
Campaigns 30 and 34 are finished: a new arm is paired in a folder of its own (§4.4), never added to these.

### 4.4 Re-run one baseline arm

**Status:** not needed for the results; do it only to test a change, for example for §5
**Goal:** a new run of one system on campaign 30's users, in its own folder, so campaign 30 stays as recorded.
**Runs on:** host, after §4.1
**Touches:**
- creates `results/<NEW>/` and one run folder `results/<date>_<time>_<system>/` (for example
  `20261124_162727_vllm_lmcache`);
- wipes `/mnt/ssd/baselines` and `/mnt/ssd/hicache_l3` at the arm's boot, which destroys the previous arm's stores;
- rewrites `results/.current_run` and `results/.run_baselines.pid`, which git tracks;
- occupies the GPU and port 30000.
**Takes:** about 2 h 5 min an arm (measured 2026-11-24: 2 h 3.6 to 2 h 5.3 min from `LAUNCH` to `DONE`); GPU busy

`<NEW>` is the new folder's name under `results/`. The next free campaign number is 46, so `campaign46` unless one has
been taken since (`ls -d /home/wanhr/sglang/agent_cache/results/campaign4*`). The rerun gets a new label: the pairing
below keeps the first run it meets under a label, so a rerun labelled `vllm_lmcache` would be dropped without a word.
Use lowercase letters and underscores only, since the pairing's summary prints only labels matching `[a-z_]+`.

```bash
# host: a folder with campaign 30's setting, its input pin and its vLLM + LMCache line under the label vllm_lmcache_b; replace <NEW>
cd /home/wanhr/sglang/agent_cache/results && mkdir <NEW> && cp campaign30/settings.env campaign30/inputs.sha256 <NEW>/ && grep '^vllm_lmcache ' campaign30/queue.txt | sed 's/^vllm_lmcache /vllm_lmcache_b /' > <NEW>/queue.txt && echo "queue: $(cat <NEW>/queue.txt)"
```
-> prints `queue: vllm_lmcache_b vllm_lmcache - - SERVER_EXTRA=--host=127.0.0.1`.
- Change the line's `KEY=VALUE` knobs for the change under test; each system's `start_server.sh` lists its knobs.
  Keep `SERVER_EXTRA=--host=127.0.0.1` (§6).
- A knob's value cannot contain a space: the launcher splits the line on spaces, so `SERVER_EXTRA` carries only the
  one flag `--host=127.0.0.1`. A second flag after a space becomes an environment variable if it has an `=` (the
  server boots without it) or stops the boot if it has none; the `LAUNCH` line lists it either way. To pass another
  server flag, add a knob for it to that system's `start_server.sh`, which is not pinned.
- The copied `inputs.sha256` makes the launcher refuse to start if the trace or a pinned script differs from what
  campaign 30 ran. All 12 files matched on 2026-11-30. If the change under test is in a pinned file, do not copy the
  pin, and say in the folder's README that it pins new inputs.

```bash
# host: run the folder's queue; one launcher at a time; the log names each arm's LAUNCH and DONE
cd /home/wanhr/sglang/agent_cache && setsid nohup bash baselines/common/run_baselines.sh <NEW> >> results/<NEW>/runner.log 2>&1 < /dev/null &
```
- Watch it with `tail -F /home/wanhr/sglang/agent_cache/results/<NEW>/launcher.log`. `-F` waits for the file, which
  appears with the first `LAUNCH` line, or with a `STOP` line if the trace or a pinned script differs from
  `inputs.sha256` (checked before each arm). A start-up check that fails (settings, trace, queue lines, the container,
  another launcher or client running) writes its `STOP` line to `runner.log` only.
- Stop it early only for an error (a traceback that is a fault, client errors, a dead server) or the wrong bind below,
  with §4.1's line for a baseline launcher. A slow arm is a result to report, not a reason to stop (the author's
  rule).

```bash
# host: once the arm's LAUNCH line is in launcher.log and the server is up: the server must listen on 127.0.0.1 only
ss -Hltn 'sport = :30000'
```
-> one line with `127.0.0.1:30000`. Nothing printed: the server is still booting; run it again once the driver log
named on the `LAUNCH` line shows its `READY` line (2 to 4 min after `LAUNCH` in campaign 30). A `0.0.0.0:30000` or
`*:30000` means the queue line lost its `--host`: stop the arm
(§4.1) and fix the line.

**Expected result:** `launcher.log` ends with `vllm_lmcache_b DONE ... requests ~11,700 errors 0`, then
`ALL DONE <time>` (11,688 requests in campaign 30, measured). `<NEW>/manifest.txt` has one line.

**Pairing it** goes in a comparison folder of its own, never the launcher's folder, whose manifest marks arms done:

```bash
# host: a comparison folder with campaign 30's setting and harness cache, then campaigns 34, 30 and <NEW> paired at 6,600 s
cd /home/wanhr/sglang/agent_cache && mkdir -p results/<NEW>/checks/vs_c34/checks && cp results/campaign30/checks/vs_c34/settings.env results/<NEW>/checks/vs_c34/ && cp results/campaign30/checks/vs_c34/checks/tree_systems.json results/<NEW>/checks/vs_c34/checks/ && bash baselines/common/update_compare.sh <NEW>/checks/vs_c34 6600 campaign34 campaign30 <NEW>
```
-> prints a harmless `grep: ...manifest.txt: No such file or directory`, then
`arms: jit_p50 ec_full jit_exact hicache ec_exact sglang_vanilla vllm_vanilla vllm_lmcache tokencake continuum continuum_lmcache vllm_lmcache_b`
and the arms' rows. The rows leave out labels that are not all lowercase letters and underscores (`jit_p50`); every
arm is in `compare_arms.out`.

**If it differs:** the launcher stops an arm with errors on more than 1 % of its requests.
- Read first the driver log the `STOP` line names (`results/<NEW>/driver_<label>_<time>.log`). It holds the start
  script's checks and `READY` line, any `STAGE FAILED`, the end of `server.log` if the server died while booting, and
  the client's output. A start-script `STOP:` about a busy port or a missing venv comes before the run folder exists.
  Then read the run folder's `server.log`.
- Not every traceback there is a fault. TokenCake logs one at boot: its `start_server.sh` probes
  `/v1/tokencake/events` and expects a 400. In campaign 30, stock vLLM logged one at its stop (`EngineDeadError`,
  after the client's summary).
- A vLLM boot that aborts during memory profiling means another process used the GPU (§6).
**Expected lessons:** a rerun on another GPU unit moves the mean by itself (§1).
- Pair against a recorded run on the same unit.
- Otherwise ask the author whether to rerun the unchanged arm there. The author's standing instruction is to pair with
  the recorded run, not to queue repeats.
- Otherwise read only a difference well above what the unit alone can do.
- After a baseline arm, `/mnt/ssd/baselines` holds its store (§3, §6).

### 4.5 Campaign 31: TraceLab

**Status:** prepared 2026-11-21, not launched; its queue predates campaign 30's fixes
**Goal:** the same comparison on the TraceLab trace, paired with our TraceLab arms on FA3 (campaign 33).
**Runs on:** host, from `agent_cache/`, after §4.1
**Touches:**
- `results/campaign31/queue.txt`, keeping the prepared one as `queue.prepared_1121.txt`;
- `results/campaign31/` (manifest, logs, `inputs.sha256`) and six run folders;
- the GPU, port 30000, the SSD stores and the git-tracked `results/.current_run` and `results/.run_baselines.pid`, as
  §4.4;
- with the watcher below, `campaign31/chain_baselines.sh` and `campaign31/chain.log`.
**Takes:** about 12.5 h for six arms (derived: 6 x 2 h 5 min; campaign 30's six took 12 h 29 min, measured); GPU busy

Its queue, written before campaign 30, lacks three things campaign 30 has:
- every server bound to 127.0.0.1;
- stock SGLang on the FA3 engine copy;
- Continuum both with and without LMCache.

```bash
# host: give campaign 31 campaign 30's six arm lines; its own settings.env (TraceLab) stays
cd /home/wanhr/sglang/agent_cache/results && cp campaign31/queue.txt campaign31/queue.prepared_1121.txt && grep -v '^#' campaign30/queue.txt | grep -v '^$' > campaign31/queue.txt && echo "arms: $(awk '{print $1}' campaign31/queue.txt | tr '\n' ' ')"
```
-> prints `arms: sglang_vanilla vllm_vanilla vllm_lmcache tokencake continuum continuum_lmcache`.

Campaign 31 has no `inputs.sha256`, so the launcher pins whatever files exist at its first launch. Check first that
they are the ones campaign 33's arms and campaign 30's baselines ran:

```bash
# host: today's TraceLab trace and client scripts against campaign 33's pin (container paths) and campaign 30's (baseline client)
cd /home/wanhr/sglang/agent_cache/scripts && sed 's#/sgl-workspace/sglang/agent_cache#/home/wanhr/sglang/agent_cache#' ../results/campaign33/inputs.sha256 | sha256sum -c --quiet && cd .. && grep -v '\.jsonl\.gz$' results/campaign30/inputs.sha256 | sha256sum -c --quiet && echo "inputs match campaigns 33 and 30"
```
-> prints `inputs match campaigns 33 and 30` (measured 2026-11-30). A `FAILED` line names a file changed since then;
the baselines would then not pair like for like with campaign 33's arms.

```bash
# host: run the six arms (about 12.5 h); watch with tail -F /home/wanhr/sglang/agent_cache/results/campaign31/launcher.log
cd /home/wanhr/sglang/agent_cache && setsid nohup bash baselines/common/run_baselines.sh campaign31 >> results/campaign31/runner.log 2>&1 < /dev/null &
```

```bash
# host: after the six arms: pair them with campaign 33's arms in a comparison folder with TraceLab's setting and harness cache
cd /home/wanhr/sglang/agent_cache && mkdir -p results/campaign31/checks/vs_c33/checks && cp results/campaign31/settings.env results/campaign31/checks/vs_c33/ && cp results/campaign31/checks/tree_systems.json results/campaign31/checks/vs_c33/checks/ && bash baselines/common/update_compare.sh campaign31/checks/vs_c33 6600 campaign33 campaign31
```
-> prints a harmless `grep: ...manifest.txt: No such file or directory`, then
`arms: hicache ec_full ec_exact jit_p50 jit_exact oracle_v2 sglang_vanilla vllm_vanilla vllm_lmcache tokencake continuum continuum_lmcache`.
Campaign 31's `settings.env` equals campaign 33's (checked 2026-11-30).

**Expected result:** six `DONE` lines and `ALL DONE` in `results/campaign31/launcher.log`, each arm with errors on under
1 % of requests, and every server on 127.0.0.1 only. Nothing checks the bind for you over the 12.5 h:
- run §4.4's `ss` line a few minutes after each arm's `LAUNCH` line;
- or, in place of the launch block above, start campaign 30's watcher for campaign 31, copied to
  `campaign31/chain_baselines.sh` (untracked; its first log lines still name campaign 34, because it waits for any
  launcher to exit). It starts the launcher itself
  and logs each arm's bound address in `campaign31/chain.log`, as campaign 30's did:
  `sed 's/campaign30/campaign31/g' /home/wanhr/sglang/agent_cache/results/campaign30/chain_baselines.sh > /home/wanhr/sglang/agent_cache/results/campaign31/chain_baselines.sh && setsid nohup bash /home/wanhr/sglang/agent_cache/results/campaign31/chain_baselines.sh >> /home/wanhr/sglang/agent_cache/results/campaign31/chain.log 2>&1 < /dev/null &`.
**If it differs:** as §4.4. After a preemption, see §6.
**Expected lessons:** on FA3, TraceLab never saturated our engine.
- Campaign 33 ran six arms. The five other than the old oracle tie within 0.03 s. The old oracle (`oracle_v2`)
  trails by 0.13 s, mostly from a 44 s stall: an outside call reached its server, which listened on 0.0.0.0.
- Those arms ran on GPU-0f61782e, on `engine_queuedfix_20261122`, without campaign 34's engine fixes.
- If the baselines also keep up, the comparison measures engine speed and not tiering. Decide before spending
  12.5 GPU hours whether that answers a question the paper asks.

## 5. Open items

Each item gives what is known and what would settle it. None has been worked on beyond what is written here.

- **Why vLLM + LMCache trails although it delivers 99.5 % of the history.** It is level with us until minute 30, then
  25 s and later 54 s behind (§1).
  - **A lead from its vLLM stats**, measured but not checked further (`results/compare_c30_baselines/stats_*.csv`):
    over minutes 35 to 110 it runs 9.7 requests on average with 74 waiting, with 45 % of its GPU pool in use. Every
    other vLLM-based arm runs 21 to 23 with 74 to 90 waiting and 95 to 97 % of the pool in use.
  - **What the lead suggests:** vLLM counts a request waiting for its KV from the connector as waiting, so the
    requests may be held by LMCache's loads (disk reads) rather than by the GPU.
  - **To settle it:**
    - time LMCache's disk loads: the `Prefetch request completed (L1+L2) ... in N ms` lines of
      `results/20261124_162727_vllm_lmcache/lmcache_server.log`, where its server process logged (7,657 lines). Its
      `Retrieved N tokens in N seconds` lines time only the copy from CPU memory to the GPU;
    - read the connector's counters in `metrics_end_lmcache.txt` and `metrics_end_vllm.txt` in that run folder;
    - rerun the arm (§4.4) without the disk tier (knob `SSD_CAP_GB=0`), or with a larger CPU tier (knob `HOST_GB`;
      its L1 already takes 149 GiB of the host's 196 GiB, so it can grow only a little), to see whether the running
      count rises.
  - **The other candidate:** the GPU unit (§1, caveats).
- **TokenCake's 219 stall notifications answered 404** (of 15,163; 219 lifecycles marked "unknown"). Not looked into.
- **TokenCake's tier size.** 120 GiB by the author's decision. Its benefit test never declined for CPU room
  (0 `cpu_capacity`), so the run does not say whether 160 GB would help.
- **Continuum's means are lower bounds.** Requests running at the end leave no record, and five first requests hit the
  client's 3,600 s read timeout. Counted, the mean rises by at least 10.1 s (GPU only) and 1.2 s (LMCache), derived in
  the record.
- **The scripts behind the numbers are not in git** (§2). `compare_arms.py`, `adapt_runs.py`,
  `plot_pricing_vs_jit.py` and the SGLang launcher live only in `frozen/oracle_scripts_staging/`. The traces live only
  in `data/`. Copying the scripts into `scripts/` would let a fresh clone reproduce §1 after two edits:
  `compare_arms.py` takes `agent_cache` to be three folders above its own file, and `update_compare.sh` calls it by
  its `frozen/` path. That is the author's call.
- **Campaign 31** (§4.5) is not run.

## 6. Traps

- **One server on the GPU at a time.** vLLM's memory profiling aborts if another process allocates during a boot
  (§4.4). `baselines/common/run_official.sh` refuses a busy GPU.
- **Bind every server to 127.0.0.1.** The start scripts bind 0.0.0.0 with no key, and an outside weight-update call
  once drained two of our arms.
  - Campaign 30's queue lines pass it: `SERVER_EXTRA=--host=127.0.0.1`, and `--host 127.0.0.1` on the SGLang line. A
    later `--host` wins over the start scripts' 0.0.0.0, so keep it when changing a line's knobs.
  - `run_baselines.sh` does not check the bind. §4.4's `ss` line does; campaign 30's `chain.log` logged it for each
    arm.
- **`run_baselines.sh` pins its inputs** (`inputs.sha256`, including `common/backends.py`). An edit there while a
  folder runs stops its next arm (§4.4).
- **A single pinned allocation over 128 GiB fails on this host.** Torch rounds it up to a power of two, 256 GiB, more
  than the host's 196 GiB. This is why TokenCake gets 120 GiB (§1).
- **TokenCake's first boot builds FlashInfer kernels for about 35 min** (measured 2026-11-21). They are cached after
  that.
- **LMCache's server listens on ports 6555 and 6580**, because port 5555 was once taken on this box.
- **The host is preemptible.** Campaign 30 was preempted twice. After a restart:
  1. Do §4.1 and record the new GPU unit.
  2. Give the same launch command again (under §4.5's watcher, the watcher's command, which starts the launcher). The
     launcher skips the arms in its manifest and reruns the interrupted arm
     from its start.
  3. Delete the interrupted attempt's run folder, its driver log, and its lines in `launcher.log`, `runner.log` and,
     under §4.5's watcher, `chain.log`; after editing `launcher.log`, and once `chain.log` has the rerun arm's line, restart the watcher: it counts the
     `LAUNCH` lines in `launcher.log`, so without a restart it misses the next arm's bind.
     Rewrite those files in place, not with `sed -i`.
  4. Note it in the folder's README, as campaign 30's `README.txt` does. This is the author's instruction.
- **A baseline arm leaves its store in `/mnt/ssd/baselines`** (1.4 to 1.7 TiB after an LMCache arm). Our launcher
  does not wipe it, and our SSD cleaner's marks are shares of the whole volume, so the next SGLang campaign's cleaner
  would start early. Empty it before an SGLang campaign:
  `docker exec sglang_hicache bash -c 'find /mnt/ssd/baselines -mindepth 1 -delete'`. That destroys the baseline
  store; `results/campaign35/chain.sh` does the same.
- **Only some large files are `.xz` in a fresh clone:** the 72 files over 25 MB that commit `1f68567e93` added. Older
  large files are plain, for example campaign 34's `ec_full` `server.log` (49 MB). Restore the `.xz` ones with
  `scripts/restore_large_files.sh` (§7).

## 7. Layout and hygiene

- Results go under `results/`: one folder per comparison (`campaign<nn>/`) and one per arm (`<date>_<time>_<name>/`, for example
  `20261124_162727_vllm_lmcache`).
  Nothing in a finished campaign folder is edited, apart from its README and DECISIONS.
- Git ignores `*.out` and `*.pdf` (root `.gitignore`), `data/` (`agent_cache/.gitignore`) and `frozen/`
  (`.git/info/exclude`). The paired tables, the check outputs the record cites, the traces and the scripts in `frozen/`
  are therefore on this host only (§2).
- Files over 25 MB that commit `1f68567e93` added are stored as `<file>.xz`.
  - There are 72, listed in `large_files.sha256`. One already compressed file is tracked as it is:
    `results/design_unified_1126/agents/ev_fetch/extracts/trace_compact.jsonl.gz`.
  - Each original stays on disk, ignored through `agent_cache/.gitignore`.
  - In a fresh clone, `bash agent_cache/scripts/restore_large_files.sh`, run from the repo root, restores the
    originals and checks them against `agent_cache/large_files.sha256`.
  - A new result file over 25 MB needs the same treatment before a push (GitHub refuses files over 100 MiB): `xz -k`
    the file, add `/<path under agent_cache>` to `agent_cache/.gitignore`, and from the repo root append
    `sha256sum agent_cache/<path>` to `agent_cache/large_files.sha256`, the form `restore_large_files.sh` reads. The
    author commits the `.xz`.
- Each baseline launch rewrites `results/.current_run` and `results/.run_baselines.pid`; each SGLang launch
  (`run_campaigns.sh`) rewrites `results/.current_run` and `results/.run_campaigns.pid`. Git tracks all three, so
  `git status` shows
  them changed after any run.
- The author commits. Leave changes in the working tree and list them (§3 lists today's).
- Report times and ETAs to the author in ET; records keep UTC.
