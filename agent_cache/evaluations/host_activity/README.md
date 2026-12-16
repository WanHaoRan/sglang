# Host activity during the evaluation runs

These are the H200 host's own records of CPU, load, memory and disk activity for the days the evaluation ran. Use them
to compare a reproduction's conditions with the original runs': concurrent CPU work, SSD queueing, free memory and
reboots. The host's sysstat keeps only 7 days (`HISTORY=7` in `/etc/sysstat/sysstat`), so these copies were exported
on 2026-12-14 at 03:30 UTC, before the oldest day was deleted; the 2026-12-14 files were exported again and the
2026-12-15 and 2026-12-16 files added on 2026-12-16 after the Terminal-Bench rerun (`evaluations/rate/README.md`, "The
Terminal-Bench trace fix and rerun"), the same way.

**What is here.** sysstat samples every 10 minutes, from 2026-12-06 00:10 UTC to the rerun's end on 2026-12-16. Days before
2026-12-06 were already gone, which leaves out the headline cell and the 14B SWE-bench sweep. Each file is
semicolon-separated, with a header line; times are UTC.
- `cpu_2026-12-DD.csv`: all CPUs. %user, %nice, %system, %iowait, %steal, %idle.
- `load_2026-12-DD.csv`: run queue, process count, load averages, blocked tasks.
- `memory_2026-12-DD.csv`: free, available, buffered, cached and dirty memory, in kB.
- `disks_2026-12-DD.csv`: per block device, reads and writes a second, queue size, await, %util. `vdc` is the SSD
  mounted at `/mnt/ssd`.
- `boots.txt`: `last -x reboot shutdown -F`, the boots and shutdowns (preemptions) since the wtmp file began.
  Times are UTC.

The instance's hostname is replaced by `host` in every file.

**How it was made** (host, read-only):

```bash
# host: export sysstat days DD into CSV (the hostname is replaced afterwards)
for dd in 06 07 08 09 10 11 12 13 14; do f=/var/log/sysstat/sa$dd
  LC_ALL=C sadf -d $f -- -u > cpu_2026-12-$dd.csv; LC_ALL=C sadf -d $f -- -q > load_2026-12-$dd.csv
  LC_ALL=C sadf -d $f -- -r > memory_2026-12-$dd.csv; LC_ALL=C sadf -d $f -- -d -p > disks_2026-12-$dd.csv
done
last -x reboot shutdown -F | head -40 > boots.txt
sed -i "s/$(hostname)/host/g" *.csv boots.txt
```

**What they show about CPU priority.** The three baselines that start on the host (vLLM + LMCache, TokenCake and
Continuum + LMCache) ran at nice 5, a lower CPU priority than both SGLang methods, which ran at nice 0. The runner was
launched from zsh with `&`, and zsh runs background jobs at nice 5 (its `BG_NICE` option), which host-started servers
inherit. The SGLang servers and every client start through `docker exec`, at nice 0. In these files, the baselines'
CPU time is counted under %nice and SGLang's under %user. The CPU was about 90 % idle in the median run window, so the
effect is probably small, but it was not measured.

**`gpu_units.csv`** (written 2026-12-14; the rerun's 50 runs appended 2026-12-16): one row per evaluation run, 220 in
all, in launch order (the 170 earlier runs, then the rerun's 50). Its columns are the
point (relative to `evaluations/`; the 50 Terminal-Bench runs on the v1 trace, archived 2026-12-14, under
`../results/eval_tb_v1_20261214/`), the method, the run's `LAUNCH` time (from the point's `launcher.log`), the boot it
ran in (the `reboot` line of `boots.txt` whose span holds that time), the GPU unit, whether the unit is inferred, and
where the unit comes from. A unit changes only across a preemption: every GPU line the runner logs print within one
boot names the same unit.
- The 100 GAIA and Terminal-Bench runs: the unit their cell's runner log printed when the chain or relaunch that
  started them began, in the same boot (`uuid_source` names the line); `inferred` is `no`.
- The 70 runs of the headline cell and the two SWE-bench sweeps: their logs name no unit. They all ran in the boot of
  2026-12-01 19:59 to 2026-12-07 14:51 UTC, in which `baselines/FROZEN.md` (2026-12-01) and
  `evaluations/rate/README.md` (2026-12-04) record `GPU-dfe98332-eaaa-89ef-7c02-f98ece56f758`; `inferred` is `yes`.

Runs a unit: `GPU-dfe98332` 70 (boot 2026-12-01 19:59), `GPU-2eb1bb10` 26 (2026-12-08 23:26), `GPU-225725de` 20
(2026-12-10 13:08), `GPU-6c5e15e6` 104 (2026-12-11 13:35; 54 before the rerun). Runs launched since 2026-12-14 carry their unit in their
`LAUNCH` line (`gpu=`). The rerun's 50 runs (2026-12-14 05:17 to 2026-12-16 10:33 UTC) all ran in the boot of
2026-12-11 13:35 on `GPU-6c5e15e6`, the unit their `LAUNCH` lines name (`uuid_source` gives the line).
