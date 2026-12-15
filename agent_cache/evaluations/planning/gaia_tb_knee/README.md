# The knee calculation of the GAIA and Terminal-Bench cells (records)

The working files behind `EVAL_PLAN.md` §4.16.3: each GAIA and Terminal-Bench cell's knee and the cap it suggested,
computed on the host's CPU on 2026-12-08 and 2026-12-09. Copied on 2026-12-14 from
`/home/wanhr/agent_cache_dev/gaia_tb_knee/`, where they ran; `EVAL_PLAN.md` and `evaluations/rate/README.md` cite
them by that path. Every file is byte-identical to its original (checked with `cmp`: 277 files, 4.5 MB).

They are records, not tools. The scripts keep their dev paths (66 files name `/home/wanhr/...`, for example
`cal14b/run.sh` and `simulation/sim.py`), and many read caches that were not copied, so they do not run from a clone.
Re-running the evaluation needs none of them: the caps the cells ran at, 48 on the 14B and 64 on the 30B, were the
author's choice, not this calculation's (`EVAL_PLAN.md` §4.16).

| Folder | What it holds |
|---|---|
| `cal14b/`, `cal30b/` | The H200's cost model, fitted on the SWE-bench runs' server logs: decode step and prefill batch times (`result.json`, `fit_final.json`) |
| `analytic/` | The closed form: each cell's knee from those costs and the requests a pilot's window serves (`cells.json`) |
| `simulation/` | The server simulator `sim.py`, its validation on the SWE-bench runs (`validation_final.json`) and the cells' cap sweeps (`sweep_<cell>.json`) |
| `trace_check/` | The checks of the plan's trace numbers and the knee inputs of each trace (`result.json`, `knee_inputs.json`) |
| `mine/` | Each trace's inputs to the knee (`trace_inputs.json`) |
| `setup_check/` | Simulated `unified` runs at the SWE-bench caps and rate 0.125, 30 min and 1 h long (`sim_<model>_<trace>_c<cap>_d<s>.txt`), and the two GAIA cells at the five rates (`sweeps/`) |

What was copied: every `*.py`, `*.sh`, `*.json`, `*.txt` and `*.log` of these folders. What was not: the binary caches
and fitted arrays (`*.npz`, `*.npy`, `*.pkl`: `cal14b/npz/`, `analytic/arrays_*.npz`, `simulation/cache/`,
`trace_check/cache_*.pkl`, `cal30b/*.pkl`), `cal30b/parsed/` (52 MB of parsed server logs), and the dev folder's other
files: the launch chains (copied to `evaluations/rate/launchers/`), plan drafts, reviews and watchers.
