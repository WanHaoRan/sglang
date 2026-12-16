# Launch wrappers of the GAIA and Terminal-Bench cells (records)

The ten "chains" that started the runs of `evaluations/rate/r*/{14B,30B}_GAIA/` and of the 50 Terminal-Bench runs on
the v1 trace (now in `results/eval_tb_v1_20261214/rate/`), and the test flights and checks before them, copied byte for
byte on 2026-12-14 from `/home/wanhr/agent_cache_dev/gaia_tb_knee/`, where they ran. `evaluations/rate/README.md` cites
them by that path. `chain_tb_v2.sh`, written here, runs the Terminal-Bench rerun on the v2 trace (2026-12-14).

They are records, not tools. Each one names the dev folder or this box's absolute paths, and some wait for runner pids
of 2026-12-09 (8091, 61749, 63723), so none runs from a clone as it is. A reproduction needs none of them: write its
own points the same way (`make_cell.py`, as §4.15.1's and §4.16.4's blocks did, then `RATE=...`) and run
`baselines/common/run_baselines.sh` on those. On the committed points it runs nothing, since their `manifest.txt`
lists every method.

A chain only waits for a pid or a runner, checks that the last point's `launcher.log` ends with `ALL DONE`, and runs
`baselines/common/run_baselines.sh` on points. `chain_14b_gaia.sh` and the two `chain_rest_all*.sh` also append the
three methods a 0.125/0.025 pair left. `chain_14b_gaia.sh` does it with
`/home/wanhr/agent_cache_dev/gaia_tb_knee/append_rest.py`, which was identical to the tracked
`evaluations/scripts/append_methods.py` (checked with `diff` on 2026-12-14) until `append_methods.py` gained its
`--points`, `--add` and `--after` options that day, whose defaults keep its behaviour; the other two call
`append_methods.py`. The cells' runner logs record what the chains did: `evaluations/rate/runner_<cell>.log` for the
GAIA cells, `results/eval_tb_v1_20261214/rate/runner_<cell>.log` for the Terminal-Bench v1 runs, and
`evaluations/rate/runner_TerminalBench_v2.log` for the rerun. Their lines start with
`14B_GAIA chain:`, `r125 pairs:`, `rest chain`, `rest chain (resume)` or `r150 chain`, and each gives the GPU unit at
launch.

| File | Started (UTC) | What it ran | Where its runs are |
|---|---|---|---|
| `chain_14b.sh` | 2026-12-09 00:04 | test flights of `14B_GAIA` at caps 16 and 32 (`unified` alone, 40 min wall cap); stopped at 01:20 before its Terminal-Bench part | `results/eval_knee_14B_GAIA/` |
| `chain_rest.sh` | 2026-12-09, about 01:20 | queued the other test flights; the author stopped it at 01:20, before any of them started | none |
| `chain_r125.sh` | 2026-12-09, after 01:20 | the check of `unified` alone at 0.125 with the SWE-bench caps, once the cap-32 test flight ended; only `14B_GAIA` ran (from 01:30:55), and the author stopped it after 22 min | `results/eval_r125_check/` |
| `chain_14b_gaia.sh` | 2026-12-09 01:54:48 | `14B_GAIA` at cap 32: the 0.125 pair ran; the chain was stopped at 04:06 during the 0.025 pair's first run, whose attempt was deleted | `results/eval_cap32_14B_GAIA/` |
| `chain_14b_gaia_cap48.sh` | 2026-12-09 04:07:15 | `14B_GAIA` at cap 48, rate 0.125: `unified`, then `continuum_lmcache` | `evaluations/rate/r125/14B_GAIA/` |
| `chain_r125_pairs.sh` | 2026-12-09 04:15 | after that runner, the 0.125 pairs of `14B_TerminalBench`, `30B_TerminalBench` and `30B_GAIA` | `evaluations/rate/r125/<cell>/` |
| `chain_rest_all.sh` | 2026-12-09 06:22 | after the pairs: each cell's 0.025 pair, the append, then the cell's other runs, cells in the order `14B_GAIA`, `30B_GAIA`, `14B_TerminalBench`, `30B_TerminalBench`; it ran until the preemption of 2026-12-10 07:54 | `evaluations/rate/r*/14B_GAIA/` |
| `chain_rest_all_resume.sh` | 2026-12-10 13:15:03, 2026-12-11 13:36:40, 2026-12-12 06:44:31 | the same steps, resumable: it skips finished cells and methods, and runs a cell's pair and append only while its 0.125 queue holds two methods | `evaluations/rate/r*/<cell>/` |
| `chain_r150.sh` | 2026-12-12 04:26 | `14B_TerminalBench` at 0.150 (`unified`, `vllm_lmcache`), from 04:31:14; the chain was stopped at 04:39, its runner left running, and replaced by `chain_r150b.sh` | `results/eval_r150_14B_TerminalBench/` |
| `chain_r150b.sh` | 2026-12-12 04:40 | after that runner, `30B_TerminalBench` at 0.150 from 06:36:35; stopped at 06:42 when the author dropped 0.150, and that point was deleted | none |
| `chain_tb_v2.sh` | 2026-12-14 05:17:31 | the Terminal-Bench rerun on the v2 trace: 0.125 for `unified`, `continuum_lmcache` and `vllm_lmcache` on the 14B, then the 30B; then `append_methods.py` adds `tokencake` and `sglang_hicache` at 0.125 and the other four rates follow, the 14B first | `evaluations/rate/r*/{14B,30B}_TerminalBench/` |

Sources: `evaluations/rate/README.md` (the GAIA and Terminal-Bench sections), the runner logs above,
`results/eval_knee_14B_GAIA/README.md` and `results/eval_r125_check/runner_14B_GAIA.log`.
