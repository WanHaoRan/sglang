# The 50 Terminal-Bench runs on the v1 trace (superseded, archived 2026-12-14)

These are the Terminal-Bench cells of the arrival-rate sweep (`evaluations/EVAL_PLAN.md` §4.16), run 2026-12-11 to
2026-12-14: Qwen3-14B at cap 48 and Qwen3-30B-A3B at cap 64, five methods at rates 0.025 to 0.125. They replayed
`data/eval/terminal_bench.programs.jsonl.gz`, the v1 trace, which played each command's run time one request early.
In the replay, each pause followed the reply before the one whose command caused it, so the three methods that learn a
gap per tool (unified, Continuum, TokenCake) learned each tool with the next command's run time. The fixed v2 trace and
the rerun are in `evaluations/rate/` (`evaluations/rate/README.md`, "The Terminal-Bench trace fix and rerun").

**Layout.** As the runs ran, under `rate/`: `r<rate>/{14B,30B}_TerminalBench/` (points, method run folders and the
per-rate figures), `figures/{14B,30B}_TerminalBench/` (each cell's figures across the rates) and the two runner logs.
Moved from `evaluations/rate/` on 2026-12-14; nothing else changed except the paths in each point's `manifest.txt`,
which now name the run folders here (relative to `agent_cache/results/`, as the 0.150 archive does). Each
`settings.env` keeps the `RUNS=evaluations/rate/...` the runs were made with, and the logs keep the paths they printed.
`evaluations/rate/README.md` keeps the runs' records (every run, every rate and both cells' results) under their
original paths.

**Large files.** Three Continuum server logs over 25 MB are stored xz-compressed, as in the rest of `results/`
(`agent_cache/large_files.sha256`); `bash agent_cache/scripts/restore_large_files.sh` restores and checks them.

**Checks** (2026-12-14, after the move): `evaluations/scripts/trace_fidelity.py` on
`rate/r100/30B_TerminalBench` gives PASS for all five methods with the same counts as before the move.

```bash
# host: every archived point's methods against the v1 trace (read-only; about 1 min)
cd /home/wanhr/sglang/agent_cache && for r in r025 r050 r075 r100 r125; do for c in 14B_TerminalBench 30B_TerminalBench; do
  python3 -B evaluations/scripts/trace_fidelity.py results/eval_tb_v1_20261214/rate/$r/$c --csv | grep -c ' PASS '
done; done | sort | uniq -c
```
-> `10 5`: each of the ten points has five methods that pass.
