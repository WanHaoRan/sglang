# What a reproduction of `evaluations/` needs: keep these files

Every file that re-running this folder's runs, or deriving its tables and figures again, needs from outside the
folder. Everything under `evaluations/` stays. A cleanup of unused files must keep each path below: the launcher
refuses to start when a pinned file is missing, and the figure scripts stop at import when a file they read is gone.
Paths are relative to `agent_cache/`. Written 2026-12-14 from the reproducibility audit of that day, checked against
the scripts (the import closure of `evaluations/scripts/*.py` and the files each one opens).

## 1. Pinned run inputs

`baselines/common/run_baselines.sh` hashes these into each point's `inputs.sha256` at its first launch and stops a
run when one differs or is missing (its `PINNED` list), so deleting any of them stops every point, even a file that
no point runs (`vllm_vanilla`, `sglang_vanilla`, `sglang_hicache`):
- `scripts/start_server.sh`, `stop_server.sh`, `start_programs.sh`, `replay_programs.py`, `program_trace.py`,
  `gap_hints.py`, `program_summary.py`;
- `baselines/common/replay_baseline.py`, `backends.py`, `start_client.sh`, `lib.sh`, `stop_server.sh`;
- `baselines/continuum/patches/0001-keep-the-requests-tool-when-the-reply-names-none.patch`;
- `baselines/{vllm_vanilla,vllm_lmcache,tokencake,continuum}/start_server.sh` and `client.env`;
- `baselines/sglang_vanilla/start_server.sh`, `baselines/sglang_hicache/start_server.sh`.

The model profiles and our switches are pinned the same way; they are inside this folder
(`evaluations/models/*.env`, `evaluations/systems/unified.env`).

## 2. The launcher and the baselines' configuration

- All of `baselines/common/`: beyond §1's files, `run_baselines.sh` (the launcher, pinned in
  `baselines/frozen.sha256`), `save_metrics.sh`, `check_server.py`, and the baselines' other check and run scripts
  with their tests.
- `baselines/{continuum,tokencake,vllm_lmcache,vllm_vanilla}/after_run.sh`: run after each vLLM-based run, they call
  `baselines/common/save_metrics.sh`, which writes the `metrics_end_vllm.txt` that
  `evaluations/scripts/plot_queue_vs_cap.py` and `trace_fidelity.py` read.
- `baselines/{continuum,tokencake,vllm_lmcache,vllm_vanilla}/setup.sh` and `requirements.lock`: each baseline's
  environment.
- `baselines/frozen_queue.txt`, the baselines' queue lines, which `evaluations/scripts/make_cell.py` copies into
  every point; `baselines/frozen.sha256`, `baselines/FROZEN.md` and the baselines' `README.md` files.
- `baselines/common/check_server.py`: the check boots' correctness check (`evaluations/scripts/check_model.sh` runs
  it, `check_rope.py` imports it); `baselines/frozen_checks/kernel_checks.sh` is the source of its stages.

## 3. Earlier campaigns' files that scripts read

- `results/campaign46/queue.txt`: our method's line (`unified_load`), read by `evaluations/scripts/make_cell.py`
  (and through it by `append_methods.py`) and by `check_model.sh`.
- `results/campaign46/settings.env`: no script reads it, but its 16 switches are `evaluations/systems/unified.env`'s;
  keep it as their source.
- `results/campaign30/settings.env`: `scripts/c30_baseline_figures.py` reads it at import, so
  `evaluations/scripts/timeline_point.py` and `compare_point.py` stop without it.
- `results/campaign28/` and `results/campaign29/`: where the 30B's GPU pool in `evaluations/models/qwen3_30b_a3b.env`
  (668,096 tokens) was measured.
- `results/campaign30/manifest.txt`, `results/campaign34/manifest.txt`, `results/campaign40/manifest.txt` and the nine
  run folders they name, whose `client.jsonl` `evaluations/scripts/knees_c30.py` reads:
  `20261123_093604_three_tier_wc_oracle_v2_nu_owned_custom_L1nat_H160`,
  `20261127_044257_three_tier_wc_oracle_v2_nu_owned_custom_L1nat_H160` (also read by `KNEE.md` §7),
  `20261123_211144_three_tier_wc_custom_L1nat_H160`, `20261124_162727_vllm_lmcache`,
  `20261124_224027_continuum_continuum_lmcache`, `20261201_222109_tokencake_offload-agent`,
  `20261124_203658_continuum_continuum`, `20261124_034517_hbm_lru_custom_L1nat_H160` and
  `20261124_142440_vllm_vanilla`, all under `results/`.

## 4. Scripts outside this folder

- Imported by the table and figure scripts: `scripts/replay_programs.py`, `program_trace.py`, `gap_hints.py`
  (pinned, §1), `scripts/jit_vs_hicache.py`, `timeline.py`, `vs_baseline.py`, `c30_baseline_figures.py`,
  `c30_records.py`, and `baselines/common/backends.py`, `check_server.py`.
- `scripts/srs_summary.py`: the only tracked count of SSD reads refused host room (`evaluations/README.md` §2.6).
- `scripts/restore_large_files.sh` and `large_files.sha256`: restore the server logs stored xz-compressed in git, such as
  campaign 40's `server.log`, which `srs_summary.py` reads for the headline README's count of refused reads.
- The trace converters and what they import: `scripts/convert_freeinference.py` (the FreeInference source that
  `evaluations/scripts/cut_trace.py` cuts), `scripts/convert_openhands_index.py` (GAIA),
  `scripts/convert_terminal_bench.py` (Terminal-Bench), and `scripts/chat_calls.py` and
  `scripts/convert_lmcache_programs.py`, which both of those import (the LMCache column is unused, its converter is
  not); with their tests `scripts/test_convert_lmcache_programs.py`, `test_convert_openhands_index.py` and
  `test_convert_terminal_bench.py`.

## 5. Engines

`frozen/engine_main1f68_20261201` (our design) and `frozen/engine_fa3fix_20261122` (SGLang + HiCache) are not in git
(`.git/info/exclude`); each is the `python/` folder of one commit (`evaluations/ENGINES.txt`). Keep both commits
reachable in git, and keep the two folders on the box until a copy rebuilt from git has been checked against them.
- `evaluations/ENGINES.txt`, `evaluations/models/REVISIONS.txt`, `evaluations/scripts/tree_id.py` and `test_tree_id.py`:
  `baselines/common/run_baselines.sh` reads the first three before every boot.

## 6. Records the evaluation documents cite

Evidence; no script reads them:
- `results/20261202_055704_three_tier_wc_custom_L1nat_H160`: the 14B's GPU pool (`evaluations/README.md` §2.1);
- `results/eval_qwen3_14b_smoke_swebench`, `results/eval_qwen3_14b_smoke_copilot`: the smoke cells
  (`evaluations/README.md` §2.5);
- `results/eval_qwen3_30b_knee`: the 30B's knee and cap;
- `results/eval_knee_14B_GAIA`, `eval_knee_14B_TerminalBench`, `eval_knee_30B_GAIA`, `eval_knee_30B_TerminalBench`:
  the GAIA and Terminal-Bench test flights;
- `results/eval_cap32_14B_GAIA`, `results/eval_r125_check`, `results/eval_r150_14B_TerminalBench`: runs moved out of
  the rate sweep (`evaluations/rate/README.md`); `eval_r125_check` holds the only repeat of a configuration
  (`evaluations/README.md` §3);
- `results/compare_c30_baselines` and the rest of `results/campaign30` and `results/campaign46`: the sources of the
  baselines' and our method's lines, and of the figures' style.
- `results/eval_tb_v1_20261214/`: the 50 Terminal-Bench runs on the v1 trace, which `rate/README.md` and
  `host_activity/gpu_units.csv` cite; `results/eval_tb_v2_smoke/`: the rerun's smoke test, cited in `rate/README.md`.

## 7. Outside git

The evaluated traces are in git since 2026-12-14, under `data/eval/` with their `.stats.json` (line 1 of each point's
`inputs.sha256` pins its trace): keep `freeinference_swebench`, `openhands_gaia`, `terminal_bench_v2` and the v1
`terminal_bench` trace, which the archived runs below pin. Not in git, and covered by `REPRODUCE.md`: the sources the
traces were cut or converted from, the engines of §5 (rebuilt from git) and the converters' environment
(`env/converters.lock`).
