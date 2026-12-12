"""RTX_70B_HANDOFF.md at install time, after handoff_s2_edits.py: section 0's Part 2 rows, checkpoint C, all of
section 5 and the stale trap and layout rows, for the sweep laid out as main's cells (the author, 2026-12-11) at the
host size H. Exact replacements; stops if any old text is not found once.
  host: python3 -B handoff_s5_edits.py /home/wanhr/sglang/agent_cache/evaluations/RTX_70B_HANDOFF.md <H>
"""
import sys

path, h = sys.argv[1], int(sys.argv[2])
r = h // 4
s = open(path).read()
AC = "/home/wanhr/sglang/agent_cache"
TR = f"{AC}/results/host_trial_70b_1208"


def between(start: str, end: str) -> str:
    i, j = s.find(start), s.find(end)
    if s.count(start) != 1 or s.count(end) != 1 or not 0 <= i < j:
        raise SystemExit(f"STOP: section markers not found once, in order: {start!r} {end!r}")
    return s[i:j]


SECTION_5 = f"""## 5. Part 2: calibration and the sweep

This part repeats `EVAL_PLAN.md` §4.15 and §4.16 on the 70B, as main ran its cells. The author, 2026-12-11: "refer to
the main and make the evaluation similar to it, such as time and numbers, with configuration changes due to hardware
differences"; "after all the numbers confirmed, run the SWE-Bench evaluation first". Main's settings stay: seed 0, the
1 h wall cap, the window 900-3000 s, K the arrivals before 3,600 s, the trace and its 131,072-token limit, one cap for
the cell by §4.16.3's rule, five rates from 0.5 c to 2.5 c, the five methods at each in §4.16.5's order, the ten
figures of `rate/README.md` ("The figures, a folder a cell"). What differs is the hardware's: TP 4 on GPUs 0 to 3
(§2), one host tier H = {h} GB over the four ranks for every method (the host trial, §5.1), the baselines bound to
NUMA node 0, the kernels (§2, finding 5), and so the cap, c, the rates and their K, which are measured here. At the
part's end: 25 runs, their window rows in `evaluations/rate/README_70B.md`, and the cell's ten figures.

### 5.1 The host tier and the calibration

**Status:** caps 48 and 24 at 600 and 800 GB ran as the host trial (`results/host_trial_70b_1208/`, launched the third
time 2026-12-11 17:46 UTC; H = {h} GB by its rule); the 160 GB calibration of 2026-12-06
(`results/rate_calib_70b_host160_1206/`) is not used (the author, 2026-12-06). The check and cap 12 follow the install
(`results/host_trial_70b_1208/staged_changes/README.md`, "After the trial").
**Goal:** `unified`'s ceiling and knee at H: X_max, the cycle below the knee, CAP and c, and from them the five rates
and their K; and a boot of each baseline at H with its tier where the sweep needs it.
**Runs on:** host; GPUs 0 to 3
**Touches:** `results/host_trial_70b_1208/` (`check_h{h}/`, `h{h}/70B_FreeInference/points/n12_s0`, their run
folders, `chain_after_trial.log`); `/mnt/ssd` (wiped before each run)
**Takes:** the check about 1 h 40 min (four boots, 600 s of arrivals each; estimate), cap 12 about 1 h 10 min
(estimate: the trial's runs took 1 h 10 min); GPUs busy

The trial's runs and cap 12 offer sessions at 0.125 a second, far above the 70B's capacity, so the slots fill within
minutes and each run is the closed loop at its cap. The check comes first: each of the four other methods booted with
the sweep's settings at H, cap 48, 600 s of arrivals (K = 72), each in its own point and launcher call, TokenCake
first; `check_gate.sh` gives its verdict, which the sweep requires.

```bash
# host: the check, its verdict, then cap 12 (about 2 h 50 min; GPUs busy); appends to the chain's log
setsid nohup bash {TR}/chain_after_trial.sh {h} \\
  >> {TR}/chain_after_trial.log 2>&1 < /dev/null &
```
-> prints nothing. Watch: `tail -f {TR}/chain_after_trial.log`: five point lines, then
`check <method>: ...` and `check <method> end (run_baselines rc 0)` four times, the gate's four lines and
`check: PASS`, then `cap 12 start: ...` and `cap 12 end (run_baselines rc 0)`. A relaunch after an interruption is the
same command (finished points are skipped; move the interrupted method's run folder and driver log aside first).

```bash
# host: the check's verdict again (read-only)
bash {TR}/check_gate.sh {h}
```
-> four lines, one a method: its `DONE` with `errors 0`; its tier (TokenCake `pinned True: 4 of 4, pinned False: 0`;
LMCache's `allocation or pinning failures: 0`; `sglang_hicache`'s `host pools of {r} GB: 4 of 4`); where it landed
(node 0's held memory up by at least 0.95 x {h} GB for the tiers allocated at boot, TokenCake's, Continuum's and
`sglang_hicache`'s; vLLM + LMCache's L1 grows as it fills, so its growth is printed only; node 1's up by under 10 GB;
node 0's foreign pages up by at most 262,144, 1 GiB; no OOM kill); then `check: PASS`. It shows boots, placement and
first offloads; no tier fills in 600 s.

```bash
# host: the calibration's table and main's rule over caps 12, 24 and 48 at H (read-only; about a minute)
cd {AC} && nice -n 19 ionice -c3 python3 -B results/host_trial_70b_1208/staged_changes/calib_rule.py {h}
```
-> per cap three window rows (X, TTFT, cycle, live, prompt tokens), the late test and the 5-minute TTFTs; then the
rule: X_max and its cap, the cycle and its cap, N*, CAP, c; beside them main's other two forms (the knee with X_max's
cap's decode and think, KNEE.md's; the 1 s rule's bracket, the 30B's); the five rates with their tag, K, arrivals in
the window and fill time; the launch order and the sweep's command line, which carries X_max.

**The rule** (`EVAL_PLAN.md` §4.16.3, how main set its cells' caps):
1. X_max: the highest window X (900-3000 s, requests answered a second) among the three caps.
2. The cycle below the knee: TTFT + decode + think at the largest cap whose window TTFT is under a second.
3. N* = X_max x cycle; CAP = 1.85 N* (the 14B's 48 / 26) to the nearest multiple of 8; 1.77 N* (the 30B's) is
   printed beside it.
4. c = X_max / 57.5 sessions a second (57.5 the trace's requests a session, seed 0's first 288 sessions, as on the
   14B); the rates 0.5 c, c, 1.5 c, 2 c and 2.5 c to three decimals; a rate's tag is its thousandths in three digits;
   K the arrivals before 3,600 s (`replay_programs.py:626-638`).

**Expected result:** cap 12's `DONE` with `errors 0`; `check: PASS`; the rule's numbers, checked before the sweep
(each window against `closed_loop.py`, the cycle and the rounding by hand, K against the seeded arrivals) and written
into `evaluations/rate/README_70B.md` with the three runs' rows. Measured 2026-12-11: 800 GB at cap 48, window X
1.143 a second, mean TTFT 21.0 s, `live` 48, 0 of 5 read dispatches refused host room; so the knee lies below 48
(estimate: CAP 32 to 40, c about 0.020).
**If it differs:**
- No cap's window TTFT is under a second: the knee lies below cap 12; measure cap 8 at H before choosing.
- X at the highest cap measured is 5 % or more above the next lower cap's (`calib_rule.py` prints `still rising`
  and no sweep line): main takes the ceiling where the throughput stopped rising (the 30B's pilot added caps 96 and
  128); measure the next cap at H, `chain_after_trial.sh {h} 64` (then 96, 128), and run the rule again. Written
  2026-12-11 before any cap-24 result at 600 or 800 GB; 5 % is the trial's run-to-run threshold.
- CAP comes out above 64: the servers run at most 64 requests (`scripts/start_server.sh:93`, the vLLM baselines'
  `MAX_SEQS`); the rule takes 64, as the author set the 30B's, and prints both.
- The lowest rate has fewer than 25 arrivals in the window: keep it (main's time and numbers, the author's
  instruction; the five methods meet the same sessions); say so beside its rows.
- `STOP: the ceiling does not hold to CAP`: a measured cap from X_max's up to CAP served under 0.9 X_max, or refused
  host room to 5 % or more of 25 or more read events; main's action (`EVAL_PLAN.md` §4.16.5): take the next lower
  multiple of 8, or measure it first (a point as the chain writes them), and run the rule again.
- `the two forms give different caps`: CAP stands (main's rule); write in `README_70B.md` beside CAP that the knee
  is placed only within the 1 s rule's bracket.
- `check: FAIL`: the gate's line names the method and what failed, and the sweep refuses to start. Read that
  method's driver log, fix, move its folder `check_h{h}/<method>/` aside (the chain writes it again; the gate reads
  only the samples of its new run, from its `LAUNCH` to its `DONE`), and rerun the chain.
**Expected lessons:** the cap rests on `unified`'s closed loop alone, as on the H200's cells; whether the baselines have
lost throughput at CAP shows only in the sweep.

### 5.2 Write the five points

**Status:** not started; `sweep_70B.sh` writes and checks them before it launches anything (§5.3)
**Goal:** one point a rate: the five methods' frozen lines, CAP, seed 0, the 1 h wall cap, exactly the sessions that
arrive before it, the TP engine and the host tier H.
**Runs on:** host, CPU only
**Touches:** new folders `evaluations/rate/r<tag>/70B_FreeInference/` (five); nothing existing changes
**Takes:** seconds; GPU idle

For each rate `sweep_70B.sh` runs `make_cell.py`, sets `RATE`, adds each line's host tier (§2's table:
`--hicache-size {r}` on the two SGLang lines, `HOST_GB={r} SSD_CAP_GB=450` on Continuum's, `HOST_GB={h}` on vLLM +
LMCache's, `HOST_GB={h} CPU_GIB_MAX={h}` on TokenCake's, `HOST_GB={r}` in `settings.env`) and the TP engine, then
checks the point: the settings, K, each method once with its tier. At the two end rates it keeps the pair in
`queue.txt` and puts the other three methods, in the point's seeded order, in `queue_append.txt` (§5.3; main's
`append_methods.py` hard-codes the 14B's points). It prints one line a point:
-> `evaluations/rate/r<tag>/70B_FreeInference/points/n<CAP>_s0: RATE=0.<tag> CAP=<CAP> HOST_GB={r} DURATION=3600
SEED=0 RUNS=... --trees,<K> (K <K>)`, and stops (`STOP: ... is not as intended`) before any launch when a check fails.

**Expected result:** five such lines.
**If it differs:** a `NOT` line names the method and the value that differ: read that `queue.txt`; never edit a
launched point.
**Expected lessons:** the nominal rate is a label; the analysis counts the arrivals in the window. The `sed` edits are
this row's only departures from the frozen lines, and each point's `launcher.log` records the lines as run.

### 5.3 The sweep

**Status:** not started; needs §5.1's numbers checked (no wait for the author: their instruction of 2026-12-11)
**Goal:** the five methods at each of the five rates on the same sessions at the same times, in main's order.
**Runs on:** host (the launcher boots SGLang in the container and the baselines on the host); GPUs 0 to 3
**Touches:** the five points (`launcher.log`, `manifest.txt`, `inputs.sha256`, `queue.txt` at the end rates, driver
logs); 25 run folders `evaluations/rate/r<tag>/70B_FreeInference/<method>/n<CAP>_s0/`;
`evaluations/rate/runner_70B.log`, `numa_memory_70B.tsv`, `README_70B.md`; `/mnt/ssd` (wiped before each method)
**Takes:** 25 runs, about 29 to 30 h (estimate: the trial's 1 h 10 min a run; main's runs averaged 62.7 min on the 14B
and 65.3 on the 30B, measured); GPUs busy

Main's chain (`EVAL_PLAN.md` §4.16.5 and §4.16.6), one launch: the pair at the top rate (`unified`, then
`continuum_lmcache`) and at the bottom rate (`continuum_lmcache`, then `unified`); then the other three methods at
both, in each point's seeded order (appended once to `queue.txt`); then the middle rates ascending, five methods each
in the seeded order. Between the pair and the append, `stage1_70B.py` (beside the script) prints main's stage-1 rows
into `runner_70B.log` and stops the chain before the rest on main's one stop: `unified` slows through its plateau
(window X under 0.9 X_max, or minutes 40-50 more than 10 % under minutes 30-40) with 5 % or more of 25 or more read
events refused host room. Main's author read those rows by hand; nobody is sure to be reading here. The script refuses
to start without `check: PASS`, while another driver runs, with a GPU in use, unless GPUs 0 to 3 are four GPUs of node
0, or without the SSD, the container, the profile's bind and TokenCake's patch. It logs the four GPUs' units at each
launch and each node's memory every 60 s.

```bash
# host: copy the script and its stage-1 check beside the sweep's folders and launch it (about 29 to 30 h; GPUs busy);
# <CAP>, <X_MAX> and the five tags <T1> to <T5>, ascending, as calib_rule.py's sweep line prints them
cp {TR}/staged_changes/sweep_70B.sh {TR}/staged_changes/stage1_70B.py {AC}/evaluations/rate/
setsid nohup bash {AC}/evaluations/rate/sweep_70B.sh <CAP> {h} <X_MAX> <T1> <T2> <T3> <T4> <T5> \\
  >> {AC}/evaluations/rate/runner_70B.log 2>&1 < /dev/null &
```
-> prints nothing. Within a minute `runner_70B.log` holds the gate's lines, five point lines and `... the pair
launched, GPUs ...`; a `STOP` line there names what was refused. A relaunch after an interruption is the same command
(finished methods are skipped; move the interrupted method's run folder and driver log aside first).

Create `evaluations/rate/README_70B.md` beside it with the sweep's settings (model, H, CAP, c, the rates and their K,
the GPU units, the engine folder, the check's verdict) and a status table, as `evaluations/rate/README.md` has.

```bash
# host: progress: each point's LAUNCH and DONE (or STOP) lines, and the running client's last minute
R={AC}/evaluations/rate
for f in $R/r*/70B_FreeInference/points/n*_s0/launcher.log; do echo "== $f"; cut -c1-90 "$f"; done
echo "last minute: $(grep -h '^\\[' "$(ls -t $R/r*/70B_FreeInference/points/n*_s0/driver_*.log | head -1)" | tail -1)"
```
-> pass: each method's `DONE` line ends `errors 0` (the launcher's `DONE` allows up to 1 %: record any). The last
minute reads `[1800 s] live <n>, in flight <m>, requests ...` (empty while a server boots).

**Stage 1's check** (main's §4.16.5): read `unified`'s top-rate run as soon as its `DONE` line appears (the pair's
first run, about 1 h 10 min in), then the four `stage 1, ...` lines the script writes into `runner_70B.log` after the
pair:
- `unified` at the top rate with all CAP slots in use: its window X within 10 % of X_max;
- minutes 40-50 no more than 10 % under minutes 30-40 (`closed_loop.py --window 1800-2400 --window 2400-3000`),
  read beside the two windows' prompt tokens;
- under 5 % of its SSD read dispatches refused host room (with their count of events);
- at the bottom rate, both methods answer what arrives (never all slots in use), and their mean TTFTs are within a few
  tenths of a second;
- beside the means, each run's first-request TTFT and p99 (Continuum's waits hide in the means).
If `unified` slows with refused reads, the cap is past what the host tier holds: the script stops before the rest
(`stage 1 stops the chain before the rest`); take the next lower multiple of 8, write the five points at it, launch the
sweep with it, and record it. Seen before the pair ends, as main: `pkill -f '[s]weep_70B.sh'` alone lets the pair
finish and launches nothing after it (it also ends the memory sampler). If its slots never fill at the top rate, or a
method's fill at the bottom, record it with the rows (main's options: a higher or a lower rate after the sweep).

```bash
# host: stop the sweep (the chain is a group leader: this signals it, run_baselines.sh and the sampler); then the
# servers; then move the interrupted method's run folder and driver log aside before a relaunch
export PATH={AC}/evaluations/rtx70b/setup/docker_shim:$PATH
kill -- -"$(pgrep -f '[s]weep_70B.sh' | head -1)"; docker exec sglang_hicache pkill -f "[r]eplay_"
bash {AC}/baselines/common/stop_server.sh | tail -1
docker exec sglang_hicache bash /sgl-workspace/sglang/agent_cache/scripts/stop_server.sh | tail -1
```
-> the stop scripts print `stopped: ...; port 30000 free`, or that nothing was running.

**Expected result:** `stage 1: go on` after the pair; 25 `DONE` lines with `errors 0`, `ALL DONE`, and `... sweep end
(run_baselines rc 0)`. From the
H200's cells (measured, `rate/README.md`): at the lowest rate no method fills its slots and the five tie; at and above
c `unified`'s `live` reaches CAP; the baselines fill their slots at lower rates.
**If it differs:**
- A `STOP` line: the driver log it names says why. Move that method's run folder and driver log aside, note it in
  `README_70B.md`, and launch the same command again; the launcher skips the methods in `manifest.txt`.
- `... the pair ended without ALL DONE`: one of the pair's four runs stopped and the rest were not launched; read its
  `STOP` line, then relaunch.
- `stage 1 not computed (rc N)`: the chain went on; read the rows by hand (§5.4's window block on the pair's runs).
- `STOP ... changed since this folder's first launch`: a pinned file was edited after the launch. Undo the edit;
  never re-pin a launched point.
- A baseline's boot fails only here: read its driver log; a node-0 wait that gives up prints what holds node 0.
**Expected lessons:** where each system's line bends on a model whose recompute is several times dearer than the
14B's, at TP 4, with a host tier larger than the GPU pool.

### 5.4 Summaries, the table and the figures

**Status:** not started; needs §5.3 (the figures can be drawn with `--partial` while it runs)
**Goal:** per run, what it served in the window; per rate, the paired comparison; across rates, main's ten figures.
**Runs on:** host, CPU only (keep `nice` and `ionice` while a run is going); figures in the container as the host user
**Touches:** each point's `cell_summary.csv` and `session_summary.csv`; each rate folder's `trace_fidelity_s0.csv`;
`evaluations/rate/figures/70B_FreeInference/` (29 files)
**Takes:** about a minute a point, and a minute for the figures (measured for the H200's cells); GPU idle

```bash
# host: each rate's tables: sessions and requests per method, then every session timed from its arrival
cd {AC} && for d in evaluations/rate/r*/70B_FreeInference/points/n*_s0; do
  echo "== $d"
  nice -n 19 ionice -c3 python3 -B evaluations/scripts/cell_summary.py "$d" --csv
  nice -n 19 ionice -c3 python3 -B evaluations/scripts/session_summary.py "$d" --csv
done
```
-> `cell_summary.py` prints one row a method and a `WALL CAP: [...]` line. Pass: 0 errors, and no `NOT CLEAN` or
`CHECK` line. The `WALL CAP` line is expected: every run of the sweep ends at its wall cap.

```bash
# host: every run's window (requests sent from 900 to 3,000 s): requests answered a second, TTFT, sessions in service
cd {AC} && for d in evaluations/rate/r*/70B_FreeInference/points/n*_s0; do
  while read -r label run prog; do
    echo "== $(grep '^RATE=' "$d/settings.env") $label"
    nice -n 19 ionice -c3 python3 -B evaluations/scripts/closed_loop.py --client "results/$run/$prog/client.jsonl" --window 900-3000
  done < "$d/manifest.txt"
done
```
-> per run a header and one row. Record the 25 rows in `README_70B.md`.

```bash
# host: every run checked against its trace (writes <rate folder>/trace_fidelity_s0.csv)
cd {AC} && for c in evaluations/rate/r*/70B_FreeInference; do
  echo "== $c"; nice -n 19 ionice -c3 python3 -B evaluations/scripts/trace_fidelity.py "$c" --csv
done
```
-> one row a run. Pass: `PASS` on every row (only the wall cap ended sessions short).

```bash
# host: the cell's ten figures into evaluations/rate/figures/70B_FreeInference/, drawn in the container as the host
# user (about a minute; main's block, rate/README.md "The figures, a folder a cell"); add --partial to X while the
# sweep runs; <CAP> as in §5.3
export PATH={AC}/evaluations/rtx70b/setup/docker_shim:$PATH
CELL=70B_FreeInference; CAP=<CAP>
docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl -e CELL=$CELL -e CAP=$CAP -w /sgl-workspace/sglang/agent_cache sglang_hicache bash -c 'ulimit -v 4000000; X="--cell $CELL --cap $CAP"; nice -n 19 ionice -c3 python3 -B evaluations/scripts/plot_rate_sweep.py $X; for a in "" "--stat p95" "--stat p99" "--x throughput" "--tail p95" "--tail p95 --panels"; do nice -n 19 ionice -c3 python3 -B evaluations/scripts/plot_rate_ttft.py $a $X; done; nice -n 19 ionice -c3 python3 -B evaluations/scripts/plot_rate_session_time.py $X; nice -n 19 ionice -c3 python3 -B evaluations/scripts/plot_rate_prefill_decode.py $X'
```
-> nine `rates ...; wrote .../figures/70B_FreeInference/70B_FreeInference_<name>...` lines, each after its table;
without `--partial`, no `partial:` or `CHECK:` line.

**Expected result:** 25 clean rows, 25 `PASS` rows, the ten figures (29 files).
**If it differs:** a window row disagrees with its `cell_summary.py` row: they cover different requests (the window
against the whole run). `trace_fidelity.py` fails a run: read its first failure before using that run. A figure prints
`left out: ...`: a point lacks a method; `--partial` draws what is there. `plot_rate_prefill_decode.py` checks each
server log's token counts against the client's: at TP 4 read its ratio lines before trusting the panel.
**Expected lessons:** TTFT leaves out a session's wait for a slot, so the CSV's `waiting_at_window_end` goes beside
every TTFT number, as in the H200's figures.

### 5.5 Hand back

**Status:** not started
**Goal:** the author can read the result and decide what enters the paper and the repo.
**Runs on:** host
**Touches:** `evaluations/rtx70b/LOG.md`, `evaluations/rate/README_70B.md`
**Takes:** 15 min (estimate); GPU idle

```bash
# host: what changed in the checkout, for the author's commit
cd /home/wanhr/sglang && git status --short | cut -c1-120 | head -60
echo "tracked files changed: $(git status --short | grep -c '^ M'); new paths: $(git status --short | grep -c '^??')"
```
-> prints the patched launcher files, the profile, Continuum's lock, and the new folders. Do not commit.

Report to the author, with file paths:
- Part 1: §3's records in `LOG.md`.
- Part 2: the host trial's table and H; the check's verdict; §5.1's table, CAP, c and the rates; the sweep's 25
  window rows, its stage-1 check, and the ten figures.
- Every deviation in `LOG.md`: anything a step's "If it differs" was used for, any rerun.
- What the author still owes the record: change entries in `baselines/FROZEN.md` §4 and §5 for this row (the launcher
  patch, TokenCake's pinning patch, the knobs' defaults, the per-row values), with `baselines/frozen.sha256`
  regenerated when the patch is merged.

**Expected result:** the report above, and nothing committed.
**If it differs:** none.
**Expected lessons:** the 70B's row runs another kernel family, another SSD, tensor parallelism and a larger host
tier; the paper states all of them beside its numbers (`EVAL_PLAN.md` §3.7).

"""

EDITS = [
    (
        "Part 1 (§3) needs no decision from the author except checkpoint A. Part 2 (§5) cannot start until gate B (§4) is\n"
        "open. As of 2026-12-05 gate B is closed: our engine refuses TP 4.",
        "Part 1 (§3) needs no decision from the author except checkpoint A. Part 2 (§5) needed gate B (§4), open since\n"
        "2026-12-06 (`results/tp4_decision_clock_1206/`). Since 2026-12-11 Part 2 follows main's cells (§5): five rates,\n"
        "main's cap rule and order; checkpoint C is a report, not a wait.",
    ),
    (
        "| 10 | Calibration: `unified` at caps 12, 24, 48 | §5.1 | host | about 3.5 h (estimate) | busy | **C**: the cap and the four rates |\n"
        "| 11 | Write the four points | §5.2 | host | seconds | idle | no |\n"
        "| 12 | The sweep: 20 runs | §5.3 | host | about 23.5 h (estimate: 1 h 10 min a run) | busy | a `STOP` line |\n"
        "| 13 | Summaries, table, figures | §5.4 | host, container | 15 min (estimate) | idle | no |",
        "| 10 | The host trial, the check, cap 12, the rule | §5.1 | host | trial 4 runs, 4 h 40 min; then about 2 h 50 min (estimate) | busy | `check: FAIL`; **C** is a report |\n"
        "| 11 | Write the five points | §5.2 | host | seconds | idle | no |\n"
        "| 12 | The sweep: 25 runs | §5.3 | host | about 29 to 30 h (estimate: 1 h 10 min a run) | busy | a `STOP` line |\n"
        "| 13 | Summaries, table, ten figures | §5.4 | host, container | 15 min (estimate) | idle | no |",
    ),
    (
        "  - **C** (§5.1): the cap and the four rates, which the author chose for the 14B as well.",
        "  - **C** (§5.1): the cap and the rates. Since 2026-12-11 a report: the author set the design (main's rule, five\n"
        "    rates from 0.5 c to 2.5 c) and asked for the sweep once the numbers are checked.",
    ),
    (
        "- `plot_rate_sweep.py` and `rate_sweep_estimate.py` are wired to the 14B cell; use `plot_rate_ttft.py --cell --cap`\n"
        "  (§5.4). `plot_ttft_over_time.py --footnote` says \"one H200\": do not pass `--footnote` here.",
        "- The four figure scripts take `--cell` and `--cap` (main, 2026-12-06); `rate_sweep_estimate.py` is still fitted to\n"
        "  the 14B cell (§5.4). `plot_ttft_over_time.py --footnote` says \"one H200\": do not pass `--footnote` here.\n"
        "- On this box the account is not in the docker group: put `evaluations/rtx70b/setup/docker_shim` first on `PATH`\n"
        "  (it runs `sudo -n docker`) before the launchers or a `docker` line (§5.3, §5.4).\n"
        "- Node 0 can pin about 891.6 GB, not its 921.5: 29.9 GB are pageblocks typed CMA, which a pinned page cannot use;\n"
        "  an SGLang pool prefaulted into them moves to node 1 when it is pinned (`results/host_trial_70b_1208/README.md`,\n"
        "  \"Corrected 2026-12-11\"). No host tier above 800 GB in all (§5.1).",
    ),
    (
        "| `evaluations/rate_calib/70B_FreeInference/` | the calibration cell (§5.1) | as the rate folders |",
        "| `results/host_trial_70b_1208/` | the host trial, the check and cap 12 (§5.1), the staged changes | the author's call |",
    ),
    (
        "| `evaluations/rate/README_70B.md`, `runner_70B.log`, `figures/70B_FreeInference/` | the sweep's record, log and figures | as the 14B's |",
        "| `evaluations/rate/README_70B.md`, `runner_70B.log`, `numa_memory_70B.tsv`, `sweep_70B.sh`, `figures/70B_FreeInference/` | the sweep's record, log, memory samples, chain and ten figures | as the 14B's |",
    ),
]

old5 = between("## 5. Part 2: calibration and the sweep\n", "## 6. Traps\n")
s = s.replace(old5, SECTION_5)
for old, new in EDITS:
    n = s.count(old)
    if n != 1:
        raise SystemExit(f"STOP: found {n} times, want once: {old[:80]!r}")
    s = s.replace(old, new)
open(path, "w").write(s)
print(f"section 5 replaced ({old5.count(chr(10))} lines -> {SECTION_5.count(chr(10))}), {len(EDITS)} edits, H = {h}")
