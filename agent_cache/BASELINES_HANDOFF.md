# Hand-off: the baseline systems and campaign 30

Written 2026-11-30 for whoever picks up the comparison with other serving systems; reviewed the same day against the
records, the scripts and the box. Corrected the same day for the requests Continuum had not answered when the client
stopped (§0 to §6). The author's plan for a fixed-workload rerun was added on 2026-12-01 (the header, §0, §1's
caveats, §2, §3, §4.2 and §5). The same day, an audit of the baselines settled why vLLM + LMCache trails. It also made
TokenCake's tier size a TODO, beside one for TokenCake's MoE kernel; both TODOs are in `baselines/TODOS.md`. This
file's header, §0, §1, §2 and §5 were updated for it. Later on 2026-12-01 the author froze the baselines: every
system runs our arms' kernels (FlashAttention 3, Triton fused MoE) in one default configuration, untuned
(`baselines/FROZEN.md`). Only TokenCake's kernel changed, so its campaign 30 arm needs a rerun at the frozen
configuration; TODOS.md's timing check and larger tier are dropped. That rerun ran the same evening (2026-12-01,
GPU-dfe98332) and replaced campaign 30's TokenCake arm in the record, the figures and this file (§1, §5).

Six baseline arms run under our trace replay: stock vLLM, vLLM + LMCache, TokenCake and Continuum (GPU only and
with LMCache) from their official code, and stock SGLang on this fork's engine (§1, caveats). Campaign 30 ran them for
2 h at campaign 34's setting, on the same users and requests as our arms. The comparison is done, recorded, verified and drawn. What is
left:
- one open question in §5 (TokenCake's 404s were explained on 2026-12-01: its own lifecycle expiry): how long
  Continuum's unanswered requests really waited;
- one decision for the author, also in §5: whether to put compare_arms.py into git (the report doc, its figures and
  the deck's standings slide were brought up to date on 2026-12-01, §5);
- a TraceLab campaign, prepared but not run;
- a rerun the author plans, in which every system finishes the same 768 users (§5). The 4,945 requests every arm sent
  come mostly from the start of our runs, while most of our arms' prefixes were still on the GPU;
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
| 7 | The open question: how long Continuum's unanswered requests waited (the client now logs first tokens; TokenCake's 404s are explained) | §5 | none yet | none yet |
| 8 | A fixed-workload rerun: every system finishes the same 768 users (the author's plan; needs a client change first) | §5 | more than 50 h for the nine systems (estimate) | yes |
| 9 | TokenCake at the frozen configuration (Triton MoE): one rerun | `baselines/FROZEN.md`, `baselines/TODOS.md` §3.1 | done 2026-12-01 (2 h 4 min); it replaced campaign 30's TokenCake arm | yes |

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
resampling users. A request a system had not answered when the client stopped counts with a lower bound, its wait
until the stop or until its first admission (one the client gave up on at its 3,600 s read timeout counts at 3,600 s);
before the cut only the two Continuum arms have such requests (§5).

| System | Requests | Mean TTFT | Minus the four rules, paired |
|---|---|---|---|
| Ours: the unified design (campaign 40) | 16,107 | 9.52 s | -1.79 s [-1.99, -1.60] |
| Ours: the four rules, `ec_full` (campaign 34) | 15,562 | 10.96 s | |
| vLLM 0.33.0 + LMCache 0.5.7.post1 | 11,103 | 31.37 s | +25.24 s [+22.55, +27.99] |
| SGLang + HiCache (campaign 34 `hicache`; this fork's engine, see caveats) | 9,967 | 31.88 s | +26.71 s [+23.52, +30.28] |
| Continuum + LMCache 0.3.6 | 10,103 sent, 10,082 recorded | at least 39.99 s (records: 37.90 s) | at least +35.01 s [+30.34, +40.56] (records: +32.95 s [+28.53, +37.98]) |
| TokenCake (CPU tier 120 GiB, no disk; Triton MoE, rerun 2026-12-01) | 8,233 | 50.10 s | +46.57 s [+41.88, +51.27] |
| SGLang, GPU only (`hbm_lru`, FA3) | 6,762 | 68.61 s | +65.56 s [+60.30, +70.87] |
| vLLM 0.33.0, GPU only | 6,775 | 68.73 s | +65.68 s [+60.49, +70.63] |
| Continuum, GPU only | 5,350 sent, 5,278 recorded | at least 92.81 s (records: 65.84 s) | at least +91.07 s [+75.76, +111.10] (records: +64.21 s [+53.00, +78.12]) |

Sources:
- campaign 30's rows: `results/campaign30/DECISIONS.md` and its `checks/vs_c34/compare_arms.out`, which reads the
  client's records only;
- the Continuum rows over every request sent: `results/campaign30/checks/all_sent.py` (§4.2 has the same numbers in
  `results/compare_c30_baselines/paired_with_ours.csv`, columns `*_all_sent*`). Their intervals come from a new
  `random.Random(0)` per pair, not from compare_arms.py's one stream (§4.3);
- the unified design's row: `results/compare_unified/A_128u_160g/compare_arms.out`, pair `ec_full_c34 unified_load`.

The unified design's 9.52 s is its own mean over 16,107 requests. `UNIFIED_DESIGN_HANDOFF.md` §2 gives 9.18 s for the
same arm: that is its mean on the 15,560 requests it shares with campaign 35's `ec_full`. Both are right.

Paired directly with the unified design, the best baselines are slower by:
- +26.29 s (vLLM + LMCache);
- +27.61 s (SGLang + HiCache);
- at least +35.93 s (Continuum + LMCache; +33.86 s on its records).

These are measured, with compare_arms.py's `load_arm` and `paired` rules, each pair drawn from a new
`random.Random(0)`, so their intervals are not compare_arms.py's (§4.2). They are in
`results/compare_c30_baselines/README.txt`, and `results/campaign30/checks/all_sent.py` prints them again (all but the
+33.86 s). `scripts/c30_baseline_figures.py` pairs every arm with the four rules only, so §4.2's redraw does not
recompute them.

What the numbers say:

- **The baselines group by tier.**
  - Of campaign 30's six systems, the two with a disk tier deliver 99.5 % and 99.7 % of the history. Ours deliver
    99.6 % (the four rules) and 99.8 % (the unified design).
  - TokenCake, with a CPU tier only, delivers 56 %.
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
  These are derived from the client records with compare_arms.py's rules. §5 says why: from minute 35 its requests
  wait in LMCache's SSD prefetch queue.
- **Continuum serves started streams first and starves new ones.** On its own requests its median is the lowest of
  all, 1.4 s, while users' first requests wait at least 1,643 s on average (GPU only) and 751 s with LMCache. It is
  not faster than ours on returning requests: on the 4,945 requests every arm sent before the cut, their mean is
  3.82 s (GPU only) and 3.66 s (LMCache) against 1.38 s for the four rules, their median 1.25 and 0.62 s against
  0.10 s (`results/compare_c30_baselines/common_requests.csv`).
  - Its means count every request sent. 68 requests sent before the cut (21 with LMCache) had no answer when the
    client stopped: 67 of them (all 21 with LMCache) left no client record and Continuum's scheduler log places them,
    and one first request timed out after the deadline with only an error record. Each counts with a lower bound
    (§5). Four more first requests, recorded at their re-send after the read timeout, count from their first send.
    On the client's records alone its means read 65.84 s and 37.90 s.
- **Stock SGLang and stock vLLM tie on the GPU alone:** +0.04 s [-0.20, +0.25], paired.
  - GPU-only Continuum delivers more of the history (38 % against 20 %), yet it is at least 45 s slower than either
    on the requests both sent: at least +45.17 s [+30.33, +64.30] against SGLang and +44.95 s [+30.20, +64.02]
    against vLLM (`results/campaign30/checks/all_sent.py`; on its records +17.02 s and +16.74 s).
  - The engines differ (this fork's SGLang, vLLM 0.33.0 and Continuum's vLLM 0.10.2 fork), so tiers alone do not set
    the order.

Caveats that every reader of these numbers must hear:

- **One run per arm.**
- **Continuum's numbers are lower bounds** (§5): its unanswered requests count with their wait until the client
  stopped, or until Continuum first admitted them, and the one first request the client gave up on at its 3,600 s read
  timeout counts at 3,600 s.
- **The 4,945 requests every arm sent come mostly from the start of our runs** (§5).
  - They are the early part of the first 288 users' sessions: 4,945 of the 7,987 requests the four rules answered for
    those users.
  - Our arms sent half of them by minute 19, GPU-only Continuum by minute 41
    (`results/compare_c30_baselines/common_requests.csv`).
  - On them, 61 % of the four rules' returning requests still found their prefix on the GPU, against 2 % over the
    rest of its run.
  - §1's pairs with a single baseline reach further into the run.
- **TTFT leaves out the wait for a session slot.** At most 128 users are in session.
  - Users of the baselines waited 255 to 792 s for a slot on average, against 63 s for the four rules and 46 s for the
    unified design (measured). For the baselines this counts every user let in before the cut, as the record's
    Results table does; for ours, `results/compare_unified/A_128u_160g/compare_arms.out`. Campaign 30's
    `compare_arms.out` prints less for the two Continuum arms, 200.1 and 381.7 s, because it counts only users whose
    first request was answered.
  - Slower arms keep sessions open longer, so fewer users get in and fewer requests are sent before the cut. The
    request counts are not dropped requests.
- **The arms ran on five H200 units.**
  - Campaign 34's `ec_full` ran on GPU-0f61782e.
  - SGLang + HiCache and stock SGLang ran on GPU-36746535.
  - Four vLLM-based arms ran on GPU-42ffbe53, and TokenCake's rerun on GPU-dfe98332, not compared with the others.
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
  - A 128 GiB tier should take the same pinned allocation and hold 6.7 % more (derived, untested). The frozen
    configuration keeps 120 GiB: the baselines are not tuned (`baselines/FROZEN.md`).
- **Campaign 30's TokenCake ran vLLM 0.22's FlashInfer CUTLASS MoE**; every other system ran Triton fused MoE.
  Since 2026-12-01 its start script pins Triton (`baselines/FROZEN.md`), so its campaign 30 arm is not the frozen
  configuration until it is rerun. Every system ran FlashAttention 3.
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
| `baselines/TODOS.md` | TokenCake's two TODOs from the 2026-12-01 audit (its MoE kernel and its CPU tier: checks, then one rerun), and the audit's other findings, which the author kept as deployed | yes (`e2bc78385b`) |
| `baselines/<system>/` | `start_server.sh` and a README with the system's checks. The four vLLM-based systems also have `setup.sh`, `client.env` and `after_run.sh`. `src/` and `.venv/` are not in git | partly |
| `baselines/common/` | `replay_baseline.py` and `backends.py` (the client), `run_baselines.sh` (the launcher), `check_server.py`, `check_session.py`, `update_compare.sh`, `run_official.sh` | yes |
| `results/campaign30/DECISIONS.md` | The record: setting, run log, results, reading, open items; checked by three independent readers (`checks/verify/`) up to 2026-11-25, then corrected on 2026-11-30 for Continuum's unanswered requests | yes; the correction not yet (§3) |
| `results/campaign30/checks/all_sent.py` | Prints the every-request-sent numbers of that correction, in the record and in §1 (§1's returning-request means and medians are in `results/compare_c30_baselines/common_requests.csv`): `cd /home/wanhr/sglang/agent_cache/results/campaign30/checks && python3 -B all_sent.py > all_sent.out`, no GPU, 7 s (measured 2026-11-30) | not yet: untracked (§3); its `.out` is ignored |
| `results/campaign30/` | `settings.env`, `queue.txt`, `inputs.sha256`, `manifest.txt`, `launcher.log`, `runner.log`, `chain.log`, the drivers' logs | yes |
| `results/campaign30/checks/vs_c34/compare_arms.out` | The paired tables: campaign 34's five arms and campaign 30's six | no: `*.out` is ignored |
| `results/compare_unified/A_128u_160g/compare_arms.out` | The unified design's row of §1 and its slot wait (pair `ec_full_c34 unified_load`) | no: `*.out` is ignored; `results/compare_unified/update.sh` rewrites it (`UNIFIED_DESIGN_HANDOFF.md` §5.3) |
| `results/campaign30/checks/*.out`, `checks/verify/**/*.out`, `checks/report_review/**/*.out` | The check outputs the record cites, for example §1's `gpu_unit_vllm.out`. Git holds most of the scripts that write them, not the outputs. `gpu_unit_vllm.out` cannot be redone, because a run it reads was removed | no: `*.out` is ignored |
| `results/compare_c30_baselines/` | Figures in the campaign style, with both our designs; `common_requests.png` puts every arm on the same requests; README there | yes, all but `*.pdf`; the 2026-11-30 redraw not yet (§3) |
| `scripts/c30_baseline_figures.py` | Draws that folder | yes; the 2026-11-30 rewrite not yet (§3) |
| `scripts/c30_records.py` | What the figure script and `all_sent.py` read: every request each client sent, with Continuum's unanswered ones placed from its scheduler log; stands in for the three `frozen/` scripts below | not yet: untracked (§3) |
| `scripts/c30_tiers_and_load.py` | Prints §5's numbers for the fixed-workload rerun: where the SGLang-based arms' returning requests found their prefix (on the 4,945 requests every arm sent, and on the rest of each run); how far each arm's pairs with the four rules reach; the seeded arrival schedule; each arm's users in session and sessions finished; the hours to finish 768 users. `cd /home/wanhr/sglang/agent_cache/scripts && ../baselines/tokencake/.venv/bin/python -B c30_tiers_and_load.py` (ignore any `findfont` lines); any Python with matplotlib and numpy does, as for §4.2. No GPU; 16 s on the author's laptop (measured 2026-12-01) | not yet: untracked (§3) |
| `results/campaign30/figs/` | Static copies of the report doc's two charts (`report_figures.py`, a port of the doc's widgets), redrawn 2026-12-01 with TokenCake's rerun and Continuum's lower bounds over every request sent (§5) | yes, except `*.pdf` |
| Doc "KV Cache Tiering vs Baselines" | The report for others, written 2026-11-25 before the unified design ran: campaign 30 against campaign 34, so its "ours" is the four rules and it has no unified-design row; updated 2026-12-01 to TokenCake's rerun and to Continuum's lower bounds over every request sent (§5): https://claude.ai/artifact/9NEdRRREvmJ1bmXKdPPc1L | claude.ai |
| `results/campaign31/` | TraceLab: `settings.env`, `queue.txt` and the harness cache `checks/tree_systems.json`; not launched (§4.5) | yes |
| `results/<run>/` | One folder per arm: `server.log`, `programs_*/client.jsonl`, the systems' metric dumps | yes; some files as `.xz` (§7) |
| `data/converted/freeinference_16w.programs.jsonl.gz` (662 MB), `data/converted/tracelab_v0.0.2.programs.jsonl.gz` (19 MB) | The traces of campaigns 30 and 31. `run_baselines.sh` stops without them | no: `data/` is ignored |
| `frozen/oracle_scripts_staging/c28_users/compare_arms.py` | The pairing script behind the record's tables and §1's other rows; it reads the client's records only | no: `frozen/` is excluded in `.git/info/exclude` |
| `frozen/oracle_scripts_staging/c28_users/run_campaigns.sh` | Our SGLang launcher, run in the container: it ran our arms and SGLang + HiCache (campaigns 34 and 40). Its queue lines are `<label> <server arm> <hints> <client flags joined by commas, or -> <engine folder in frozen/> [server flags]` (`results/campaign34/queue.txt:1`): the label, hints and client flags are as in `run_baselines.sh`, but there is no system column. The only copy is on the box | no |
| `frozen/oracle_scripts_staging/c27_programs/adapt_runs.py`, `c26_ec/plot_pricing_vs_jit.py` | The figure script used them until 2026-11-30; `scripts/c30_records.py` now reproduces what it took from them (the adapted records byte for byte, the pairs and the bins equal, checked 2026-11-30) | no |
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
- **Git** (checked 2026-11-30, and the uncommitted list again on 2026-12-01, in the author's other checkout,
  `/home/wanhr/Documents/codes/sglang`, where the Continuum correction was made; the box was not checked again):
  `main` is at `3648e1c6e6`, equal to `origin/main`.
  Its two "handoff docs" commits hold campaign 35's corrected `DECISIONS.md` (`161cf2b39a`) and (`3648e1c6e6`) this
  file, `UNIFIED_DESIGN_HANDOFF.md`, the record's 5 lines of that morning,
  the box's first drawing of `results/compare_c30_baselines/` with its `scripts/c30_baseline_figures.py`, and the
  deck's corrected slides.
  Not committed, for the author to commit, and to pull on the box before §4.2:
  - `scripts/c30_records.py` (new) and `scripts/c30_baseline_figures.py` (rewritten);
  - `scripts/c30_tiers_and_load.py` (new, 2026-12-01; §5);
  - `results/compare_c30_baselines/`: the redrawn figures and CSVs, the new `common_requests.png` and `.csv`, and its
    README;
  - `results/campaign30/DECISIONS.md` and the new `results/campaign30/checks/all_sent.py`;
  - this file, and `UNIFIED_DESIGN_HANDOFF.md` (its §3 row for `results/compare_c30_baselines/` and its §8 git
    lines).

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

**Status:** done 2026-11-30, redrawn the same day over every request sent; redo after a change to an arm or to the
figure script
**Goal:** `results/compare_c30_baselines/` drawn from the run records, counting every request each client sent, with
the recorded-only means, pair counts and paired differences equal to the record's.
**Runs on:** host, from `agent_cache/scripts/`, with TokenCake's venv, which has matplotlib; the host's `python3` does
not. The script needs only the standard library and matplotlib; `frozen/` is no longer used.
**Touches:** rewrites the files in `results/compare_c30_baselines/`, including `runs/` (adapted client records). On
another matplotlib version the PNGs change by a few pixels even when no number does: compare the CSVs, not the PNGs.
Decompresses any `server.log.xz` it needs into a temporary folder that it deletes.
**Takes:** about 30 s (measured 2026-11-30: 28 s on the author's laptop; the version before the rewrite took 35 s on
the box); no GPU

```bash
# host: redraw the nine-system figure set (both our designs, SGLang + HiCache, the six baselines)
cd /home/wanhr/sglang/agent_cache/scripts && ../baselines/tokencake/.venv/bin/python -B c30_baseline_figures.py 2>&1 | grep -v findfont | tail -2
```
-> the last line is `wrote /home/wanhr/sglang/agent_cache/results/compare_c30_baselines`.

```bash
# host: check two rows against the record (vLLM + LMCache and GPU-only Continuum, each minus the four rules)
echo "vllm_lmcache row: $(grep '^vllm_lmcache,' /home/wanhr/sglang/agent_cache/results/compare_c30_baselines/paired_with_ours.csv)"
echo "continuum row: $(grep '^continuum,' /home/wanhr/sglang/agent_cache/results/compare_c30_baselines/paired_with_ours.csv)"
```
-> prints `vllm_lmcache row: vllm_lmcache,11103,31.373,11103,25.2422,22.6466,28.0922,11103,0,31.373,11103,25.2422,22.6466,28.0922`
and `continuum row: continuum,5278,65.8415,5278,64.2105,52.5932,77.9073,5350,68,92.806,5350,91.069,75.7612,111.103`.
- The first seven fields are the client's records, as the record: 25.24 s on 11,103 pairs and 64.21 s on 5,278, as
  in §1. The last seven count every request sent: requests sent before the cut, how many are lower bounds, the mean,
  then the pair count, the difference and its interval (92.81 s and at least +91.07 s for GPU-only Continuum).
- The intervals, for example [+22.65, +28.09], are not the record's [+22.55, +27.99]. This script restarts a seed-0
  generator for each pair. compare_arms.py resamples all the pairs of a folder from one stream, so a pair's interval
  depends on the other pairs in the folder.
- Counts, means and differences agree; intervals differ by up to 0.41 s (measured 2026-11-30).

**Expected result:** `compare.png`, `ttft_over_time_60s.png`, `baselines_vs_ours.png`, `common_requests.png` and nine
`timeline_<arm>.png`, each a few hundred KB (measured 2026-11-30: 0.31 to 0.86 MB). The folder's README says what each
shows.
**If it differs:**
- `no such file or directory` for `../baselines/tokencake/.venv/bin/python`: the venv is not in git. Any Python 3 with
  matplotlib does.
- `ModuleNotFoundError: No module named 'c30_records'`: the box's checkout lacks the commit that adds
  `scripts/c30_records.py` (§3). Pull it.
- `ModuleNotFoundError: No module named 'adapt_runs'` (or `'compare_arms'`): the script is the version before
  2026-11-30 and `frozen/oracle_scripts_staging/` is missing. Pull the rewrite (§3).
- `ValueError` naming a `client.jsonl`: its records disagree with the in-flight count the client logged every 60 s,
  beyond what millisecond ties allow, or its last lanes record comes before the deadline. A changed or truncated
  `client.jsonl` is the likely cause. The same for a Continuum run folder: the client's in-flight count and the
  scheduler log disagree on how many requests the stop cancelled. None of the twelve arms the figures and
  `all_sent.py` read raises either (checked 2026-11-30).
**Expected lessons:** the vLLM-based servers report how many prompt tokens were cached, not from which tier.
- The figures mark the cache hits of vLLM + LMCache, Continuum + LMCache and TokenCake "cached, tier not reported". On
  the two GPU-only vLLM-based servers every hit is a GPU hit.
- The vLLM-based timelines come from the stats line vLLM logs every 10 s, not from SGLang's cache events.
- A client writes a request's record only when the request ends (§6). The record-only columns leave out what a system
  had not answered at the stop: 72 of GPU-only Continuum's requests sent before the cut (68 unanswered, and 4 first
  requests recorded only at their re-send, after the cut) and 21 of Continuum + LMCache's, so their record-only means
  read 27 s and 2 s lower than counting every request sent. On the same requests in every arm
  (`common_requests.png`), ours have the lowest mean TTFT on first and on returning requests. Those requests come
  mostly from the start of the run (§5).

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
-> prints one line reading `ec_full vllm_lmcache | 11103 481 | 6.13 31.37 | +25.24 [+22.52, +28.11] | 14.7%`
(column spacing aside). Since TokenCake's rerun (2026-12-01) the interval differs from the record's [+22.55, +27.99]:
the record keeps the 2026-11-25 draws for the pairs without TokenCake (`compare_arms.superseded_1125.out` beside it),
and the re-pair moved 38 of those 45 intervals by up to 1.04 s, with the same counts and means.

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
compare_arms.py reads the client's records only, so its Continuum pairs leave out the requests Continuum had not
answered at the stop; §1's Continuum rows over every request sent come from `results/campaign30/checks/all_sent.py`.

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

- **The 4,945 requests every arm sent come mostly from the start of our runs, so the author plans a fixed-workload
  rerun** (2026-12-01; not prepared).
  - **What is known**, measured 2026-12-01 by `scripts/c30_tiers_and_load.py`:
    - The script reads the client records, plus both Continuum arms' scheduler logs for their unanswered requests,
      as §1 does. It uses `timeline.py`'s tier rule; its whole-run shares equal `compare.csv`'s.
    - The 4,945 requests every arm sent before the cut (§1's Continuum bullet, `common_requests.png`) are the early
      part of the first 288 users' sessions; the four rules answered 7,987 requests for those users.
    - Our arms sent half of them by minute 19, GPU-only Continuum by minute 41 (`common_requests.csv`).
    - Of the four rules' 4,652 returning requests among them:
      - 61 % found their prefix on the GPU, 32 % in host memory and 5 % on the SSD, and 2 % were recomputed (under
        half of the prompt cached);
      - over the rest of its run, the shares are 2 %, 79 %, 18 % and 2 %;
      - the unified design's shares are within 3 points of these.
    - SGLang + HiCache found 63 % on the GPU on those requests, but recomputed 54 % of its other returning requests:
      63 to 70 % of them in each 20-minute window from minute 40.
    - §1's pairs with a single baseline reach further into the run. The share of the four rules' pairs sent after
      minute 40 is:
      - 42 to 48 % with SGLang + HiCache, vLLM + LMCache and Continuum + LMCache;
      - 32 % with TokenCake;
      - 6 to 20 % with the GPU-only systems.
    - The vLLM-based servers do not report the tier.
  - **The plan:** every system replays the first 768 users of campaign 30's seeded order on the same arrival
    schedule, and runs until all have finished.
    - Every request then has a record, so none needs a lower bound and all of them pair.
    - 768 is the author's example size, counted in users, not requests. It is at least about 22,000 requests
      (estimate: our arms' users held 28.8 and 29.1 requests each, counting those the 2-hour deadline skipped).
    - The arrival times are seeded (`scripts/replay_programs.py:617-628`), so every system gets the same ones.
      Campaign 30 itself drew only 729 of these users before its deadline. The 768th arrives at 7,608 s, minute 127
      (derived from the seeded schedule).
    - Both clients take `--trees 768 --duration 0` (0 = until done). `scripts/replay_programs.py` keeps the first 768
      trees of its seeded order (`scripts/replay_programs.py:165-168`), and `baselines/common/replay_baseline.py`
      hands it the flags.
    - In a campaign folder, set `DURATION=0` in `settings.env`, and give each queue line the flag in its fourth
      column (the client flags, joined by commas):
      - where the column is `-` (the six baselines and SGLang + HiCache), replace the `-` with `--trees,768`;
      - where it holds flags, append `,--trees,768`; ours become `--hint-no-call,--trees,768`;
      - never write `-,--trees,768`. `run_baselines.sh` clears only an exact `-`
        (`baselines/common/run_baselines.sh:86`), so the client would get a bare `-` and the arm would stop after
        its server has booted.
  - **Before it can run:**
    - Raise the client's 3,600 s read timeout, hard-coded at `scripts/replay_programs.py:710` and
      `baselines/common/replay_baseline.py:130`, rather than removing it.
      - Otherwise GPU-only Continuum's starved first requests can still time out after an hour and be re-sent once
        (§6).
      - Keep some timeout, because with `--duration 0` nothing else ends an arm whose server stops answering.
    - Campaigns 30's, 34's and 40's `inputs.sha256` all pin the client, so none of the new folders may copy any of
      them (§4.4).
    - Our two arms and SGLang + HiCache run under our SGLang launcher,
      `frozen/oracle_scripts_staging/c28_users/run_campaigns.sh` (in the container, on the box only), with campaign
      34's and 40's `settings.env` and their engine switches.
      - Its queue lines have no system column (§2); only the fourth column, the client flags, is the same.
      - In campaign 34 it passed `DURATION` as `--duration`, and the fourth column as trailing client flags
        (`results/campaign34/driver_ec_full_1123_093552.log:22`).
      - Not tried under it: any comma in the fourth column (even SGLang + HiCache's `--trees,768`), `DURATION=0`,
        and, for the closed loop below, `RATE=0`. Read it on the box before queueing.
    - A run to completion needs its own analysis, which can drop the lower bounds. Four things in the scripts assume a
      2-hour run:
      - `c30_baseline_figures.py` reads campaign 30's `settings.env` and cuts at its `DURATION` - 600 s;
      - `c30_records.py` takes the deadline plus grace as the stop when nothing was cancelled, which is 30 s under
        `--duration 0`, and it refuses lanes runs;
      - its `arrival_times` stops at the deadline (`scripts/c30_records.py:162`), so under `--duration 0` it returns no
        arrivals and every slot wait built on it is wrong;
      - its `SOCK_READ_S = 3600` (`scripts/c30_records.py:31`), which places requests re-sent after a timeout, must
        follow the raised read timeout.
  - **What to record and report**, decided before the runs:
    - paired TTFT over every request;
    - beside it, each user's wait for a session slot (or arrival to the end of the session), and the time to finish
      all 768. With the same arrivals, a slow system serves the same requests under its own backlog, and a user
      waiting for a slot waits outside TTFT. Every arm reached the 128-user cap: ours at minutes 75 and 87, the
      baselines at minutes 27 to 54 (measured by the script);
    - a subset where the lower tiers matter: the users who arrive from minute 40 on, the 248th user onward (derived
      from the seeded schedule). They are the same users in every arm. From minute 40, at most 6.2 % of the
      SGLang-based arms' returning requests found their prefix on the GPU (measured by the script);
    - each arm's GPU unit (§4.1). The units differ (§1, caveats), so either run all nine on one unit or report the
      unit of each arm;
    - each arm's SSD fill and evictions. At 768 users the SSD tiers fill further:
      - SGLang + HiCache's cleaner never ran in campaign 34 (80 % of the volume used against its 90 % mark;
        `results/campaign34/launcher.log`);
      - the two LMCache stores ended at 1.4 and 1.7 TiB (`du -h`, `results/campaign30/launcher.log`) of their caps of
        1,800 GiB, which is 1.76 TiB (`results/campaign30/DECISIONS.md`). Continuum + LMCache's was nearly full.
  - **The alternative**, a closed loop (`--lanes 128 --plays 768`), keeps 128 users in session from the start, so
    every system runs at the same concurrency. To run it:
    - set `RATE=0` and `DURATION=0` in `settings.env` (with `DURATION=7200`, no lane starts a play after 2 h);
    - in the fourth column, replace a `-` with `--lanes,128,--plays,768`, or append it to ours:
      `--hint-no-call,--lanes,128,--plays,768`. Dropping `--hint-no-call` would change our arms' hints.

    `run_baselines.sh` always passes `--arrival-rate`, and the client refuses it beside `--lanes` unless it is 0
    (`scripts/replay_programs.py:135`). This was read from the code and has not been tried on the GPU.
  - **Takes more than 50 h of GPU time for all nine systems** (estimate). The formula gives about 49 h. Each arm's
    hours are 2 + (768 - the sessions finished within its 2-hour run) / the sessions finished in that run's second
    hour (campaign 30, 34 or 40):
    - about 2.7 to 2.8 h for each of our arms;
    - 4.3 h (Continuum + LMCache) to about 9.5 h (GPU-only Continuum) for each baseline;
    - about 43 h for the seven baselines, 22 h of it on the three GPU-only ones;
    - plus about 5 min an arm to boot (§4.4).

    The formula is low because it ignores how long the last users' sessions run.
    - Of our sessions that finished within the 2 h, the median was 11 min, the 90th percentile 35 to 37 min and the
      longest 72 to 74 min. The deadline cut longer ones: 3 users let in before minute 20 were still in session when
      it came, after 103 to 107 min.
    - In our arms, 92 and 75 of the 768 users had not started by 2 h.
    - Of the first 288 users, 14 and 13 stayed in session over an hour: 10 and 9 finished after more than 60 min, and
      4 were still in session at the deadline.
    - So each of our arms likely needs 3 h or more.
- **Why vLLM + LMCache trails although it delivers 99.5 % of the history: settled 2026-12-01, kept as deployed.** It
  is level with us until minute 30, then 25 s and later 54 s behind (§1). From minute 35 its requests wait for LMCache,
  not for the GPU. Measured 2026-12-01 from `results/20261124_162727_vllm_lmcache/` unless another source is named.
  - **What vLLM's stats lines show** (`server.log`, all 450 lines of minutes 35 to 110; the same values as
    `results/compare_c30_baselines/stats_vllm_lmcache.csv`):
    - Over minutes 35 to 110 it ran 9.7 requests on average, with 74.0 waiting and 45 % of its GPU pool in use.
    - Almost every waiting request was "Deferred": 33,284 of 33,291 waiting samples. In vLLM 0.33 that is a waiting
      request held back because its LMCache lookup or load has not come back.
    - Over minutes 0 to 30 it ran 13.4 with 1.1 waiting.
    - Every other vLLM-based arm ran 21 to 23 requests at 95 to 97 % of the pool
      (`results/compare_c30_baselines/stats_*.csv`).
  - **What LMCache's log shows** (`lmcache_server.log`, its 7,657 `Prefetch request completed (L1+L2) ... in N ms`
    lines):

    | minutes | prefetches that read the SSD, median | prefetches from CPU memory only, median |
    |---|---|---|
    | 35 to 60 | 29.6 s | 11.5 s |
    | 60 to 85 | 47.5 s | 29.4 s |
    | 85 to 110 | 54.4 s | 34.9 s |

    The CPU-only prefetches wait behind the SSD reads in the same queue.
  - **Why the queue forms:** the arm runs LMCache 0.5.7.post1 at its defaults, with the SSD tier this setup added.
    - Its default prefetch policy keeps nothing it loads from the SSD in CPU memory (`DefaultPrefetchPolicy` in
      `lmcache/v1/distributed/storage_controllers/prefetch_policy.py`; the server set no `--l2-prefetch-policy`). So a
      session's next turn reads its history from the SSD again. Over the run LMCache loaded 427,904 chunks from the
      SSD and wrote 72,862 to it (`metrics_end_lmcache.txt`).
    - The audit put the SSD reads at 1.8 to 2.0 GB/s from minute 35, near the volume's limit. Its SSD backend ran at
      its defaults: 4 general workers and 256 read threads with up to 1.5 GiB in flight (`lmcache_server.log:33`).
      LMCache's own O_DIRECT example uses 32 general workers; whether more would have shortened the queue is
      untested.
  - **Decision, by the author on 2026-12-01:** keep the arm as deployed, at LMCache's defaults. There is no rerun
    without the disk tier (`baselines/TODOS.md` §4).
  - **The GPU unit, the other candidate, does not explain the gap.**
    - From minute 35 the arm used 45 % of its pool while its waiting requests were deferred on LMCache.
    - The four other vLLM-based arms filled 95 to 97 % of the pool, three of them on the same unit (TokenCake's rerun
      ran on another; `results/compare_c30_baselines/stats_*.csv`).
    - The unit's 13 to 16 % higher mean cold prefill (§1, caveats) still applies to its absolute numbers.
  - **Stale copies:** the record's open item (`results/campaign30/DECISIONS.md`, "Open after campaign 30") and
    `results/compare_c30_baselines/README.txt` still give the old lead. Updating them is the author's call.
- **TokenCake's 235 stall notifications answered 404** (of 16,577): explained 2026-12-01. TokenCake expires a stalled
  lifecycle at max(60 s, 4 x its predicted stall) and deletes it 60 s later; a `stall_finished` after a longer human wait
  finds no record. Its own rule, not a client fault (`evaluations/EVAL_PLAN.md` §2.1).
- **TokenCake's tier size: settled 2026-12-01, kept at 120 GiB** (`baselines/FROZEN.md`; `baselines/TODOS.md` §2).
  - **Why 120 GiB:** vLLM 0.22 pins the tier as one tensor, and torch rounds a pinned request up to a power of two
    (§1, caveats; §6). On 2026-11-21 a 122 GiB allocation worked and a 130 GiB one failed; 128 GiB was not tried.
  - **Not taken:** a 128 GiB tier should take the same 2^37-byte allocation and hold 6.7 % more (derived,
    untested), but the frozen configuration does not tune the baselines. TokenCake's rerun (`baselines/TODOS.md`
    §3.1) changes only its MoE kernel, to Triton.
  - **160 GB** would need a change to vLLM's allocator, which would no longer be the released code.
  - **The tier was likely a real limit.** TokenCake delivered only 56 % of the history (§1).
    - In the run it was written 33.9 times over: 4.369e12 B from GPU to CPU, against 120 GiB
      (`results/20261124_183305_tokencake_offload-agent/metrics_end_vllm.txt`, measured 2026-12-01).
    - Its benefit test's 0 `cpu_capacity` counts only retained blocks, so it never showed that the tier sufficed.
    - The audit's model puts 128 GiB at about 1 to 3 s off TokenCake's mean (estimate).
- **How long Continuum's unanswered requests really waited.** 68 of GPU-only Continuum's requests sent before the
  cut (21 with LMCache) had no answer when the client stopped, so §1 counts them with lower bounds.
  - Why only bounds: the client writes a request's record when the request ends, and Continuum's scheduler log
    (`<run>/scheduler_timestamps`) records arrivals, admissions, preemptions and departures, not first tokens.
  - What is known (`results/campaign30/checks/all_sent.py`): of GPU-only Continuum's 68, 55 were never admitted, 12
    had been admitted (two of them 0.8 and 8.1 s after their send, so their first token may have come quickly), and
    one first request timed out after 3,600 s; all 21 with LMCache had been admitted, 679 to 1,620 s after their
    send. With them, and GPU-only Continuum's four first requests re-sent after the read timeout placed at their
    first send, the means rise from 65.84 s to at least 92.81 s and from 37.90 s to at least 39.99 s. The record's
    first estimate, at least +10.1 s and +1.2 s, took each request unanswered at the stop at 630 s and the five
    timed-out first requests at 3,600 s.
  - To settle it: a client that logs the first token when it arrives, in a new run (§4.4).
- **compare_arms.py and the SGLang launcher are not in git** (§2). They live only in
  `frozen/oracle_scripts_staging/`; the figures no longer need it, nor `adapt_runs.py` or `plot_pricing_vs_jit.py`,
  because `scripts/c30_records.py` stands in for them. The traces live only in `data/`. Copying compare_arms.py into
  `scripts/` would let a fresh clone reproduce the record's tables after two edits: it takes `agent_cache` to be three
  folders above its own file, and `update_compare.sh` calls it by its `frozen/` path. That is the author's call.
- **Copies of the old numbers: updated 2026-12-01** at the author's request, with TokenCake's rerun and Continuum's
  lower bounds over every request sent (`results/campaign30/checks/all_sent.out`):
  - the report doc (§2), doc rev 25: TokenCake's row (8,233 requests, 50.1 s, 44 % recomputed) and its prose (151 s,
    about 36 refills); Continuum's rows over every request sent (10,103 and 5,350 requests, 40.0 and 92.8 s or
    more), "25 s to at least 91 s", "at least 35 to 91 s above ours", first requests "at least 27 minutes (12.5 with
    LMCache)", the caveat's +27 s and +2.1 s, four GPU cards, and both widgets (the paired gaps on a 0 to 120 s axis;
    the over-time panels with TokenCake's rerun and Continuum's bins as lower bounds, dotted);
  - its static copies, `results/campaign30/figs/` (`report_figures.py`, `rows_chart2.txt`);
  - the unified deck's standings slide, `results/design_unified_1126/deck/project/slides/stands.html`, republished as
    version 58: +35.0 s or more, +46.6 s (TokenCake), +91.1 s or more, bars rescaled, and the notes' ranges.
- **Campaign 31** (§4.5) is not run.

## 6. Traps

- **A client record is written only when its request ends.** A request still unanswered when the client stops (the
  deadline plus 30 s) leaves none, one the client gave up on leaves only an error, and one re-sent after the 3,600 s
  read timeout is recorded at its re-send. So an average over `client.jsonl` alone leaves out exactly the requests a
  system starved. In campaign 30 that left out 72 of GPU-only Continuum's requests sent before the cut (68 unanswered,
  4 recorded at a re-send after the cut) and 21 of Continuum + LMCache's, and their means read 27 s and 2 s low (§1). Count every request sent with `scripts/c30_records.py` (`complete_requests`); it places
  Continuum's from its scheduler log, while the other systems here have no per-request server log, so their requests
  in flight at the stop count as sent with an unknown TTFT (all sent after minute 111 in campaigns 30, 34 and 40's
  `unified_load`).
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
- **TokenCake's first boot builds FlashInfer kernels for about 35 min** (measured 2026-11-21) when it runs vLLM 0.22's
  own MoE pick (`MOE_BACKEND=auto`). They are cached after that.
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
