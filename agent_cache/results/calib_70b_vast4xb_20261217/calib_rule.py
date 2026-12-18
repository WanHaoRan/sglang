"""The calibration's table and rule over caps 12, 24 and 48 at H = 400 GB on the 4x RTX PRO 6000 box (2026-12-16; a
copy of results/host_trial_70b_1208/staged_changes/calib_rule.py with this box's folder, H fixed at 400 and no sweep
line: the five rates come after the baselines' pilots). This box's copy (vast4xb_20261217) prints the ceiling's check
to CAP again, which the Vast copy dropped with the sweep line. Its original header follows.

The calibration's table and rule over caps 12, 24 and 48 at the host size H (evaluations/RTX_70B_HANDOFF.md 5.1).

Since 2026-12-11 the rule is main's (EVAL_PLAN.md 4.16.3, how the H200 cells' caps and capacities are set; the author:
"make the evaluation similar to [main] ... with configuration changes due to hardware differences"):
  1. ceiling X_max: the highest window X (900-3000 s) among the three caps;
  2. cycle below the knee: TTFT + decode + think at the largest cap whose window TTFT is under a second;
  3. knee N* = X_max x cycle; CAP = 1.85 N* (the 14B's 48 / 26), rounded to the nearest multiple of 8;
  4. capacity c = X_max / 57.5 sessions a second; the five rates 0.5 c, c, 1.5 c, 2 c and 2.5 c (the H200's 0.025 to
     0.125 over the 14B's c of 0.0495; 2.5 c the author's of 2026-12-11), to three decimals.
Printed beside it, not part of the choice: 1.77 N* (the 30B's ratio); each cap's late test (live at the cap in both
late parts, X 2400-3000 at least 0.9 of 1800-2400, under 5 % of the read dispatches refused host room) with both
parts' prompt tokens, since a seed's prompt mix alone moves it (EVAL_PLAN.md 6, "one seed's prompt mix"); the former
rule's cap (the largest passing it with a window X of at least 0.9 X_max). Per rate: its tag, K (arrivals before
3,600 s), the arrivals in the window and how long the slots take to fill if no session ends; then the sweep's line.
Caps 24 and 48 are the host trial's runs at H, cap 12 is chain_after_trial.sh's (results/host_trial_70b_1208/h<H>/).
Main takes the ceiling where the throughput stopped rising (the 30B's pilot added caps 96 and 128 when it still rose
at 64; EVAL_PLAN.md 4.16.3, results/eval_qwen3_30b_knee/README.md). Here, written 2026-12-11 before any cap-24 result
at 600 or 800 GB: when the highest measured cap's window X is 5 % or more above the next lower cap's (the trial's
run-to-run threshold, its README's rule 2), the ceiling is not known and the next cap (64, then 96, 128) is measured
at H first (chain_after_trial.sh H <cap>); the rule prints a provisional result. Any further cap measured under h<H>/
joins the table. CAP above 64, the servers' running-request limit, becomes 64, as the author set the 30B's. Two more
checks before the sweep line (a review, 2026-12-11): the ceiling must hold from X_max's cap up to CAP (every measured cap
there within 10 % of X_max and under 5 % of 25 or more read events refused; else main's action, EVAL_PLAN.md 4.16.5:
the next lower multiple of 8, or measure it first); and beside N*, main's other two forms, the knee with X_max's cap's
decode and think (KNEE.md 3) and the 1 s rule's bracket from 5-minute TTFTs (the 30B's, its README 3).
  host: nice -n 19 ionice -c3 python3 -B results/calib_70b_vast4xb_20261217/calib_rule.py 400
"""
import glob
import math
import os
import random
import re
import subprocess
import sys

AC = "/home/wanhr/sglang/agent_cache"
D = f"{AC}/results/calib_70b_vast4xb_20261217"
CAPS = (12, 24, 48)  # required; a further cap measured at H (64, 96, 128) joins them
NEXT_CAP = {48: 64, 64: 96, 96: 128}
RISE = 1.05  # the ceiling is not known while the highest cap's X is this much above the next lower cap's
SERVER_LIMIT = 64  # --max-running-requests 64 (scripts/start_server.sh), the vLLM baselines' MAX_SEQS
WINDOWS = ["900-3000", "1800-2400", "2400-3000"]
FIVE_MIN = [f"{lo}-{lo + 300}" for lo in range(900, 3000, 300)]  # the 1 s rule's 5-minute TTFTs
MIN_EVENTS = 25  # a refused share over fewer read events is too small to act on (trial_rule.py's flag)
REQUESTS_A_SESSION = 57.5  # seed 0's first 288 sessions (EVAL_PLAN.md 4.15), as the 14B's rule
MULTIPLES = [0.5, 1.0, 1.5, 2.0, 2.5]
KNEE_RATIO = 1.85  # the 14B's 48 / 26 (EVAL_PLAN.md 4.16.3); the 30B's 64 / 36.1 = 1.77 is printed beside it


def windows(client: str) -> dict:
    cmd = [sys.executable, "-B", f"{AC}/evaluations/scripts/closed_loop.py", "--client", client]
    for w in WINDOWS + FIVE_MIN:
        cmd += ["--window", w]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    rows = {}
    for line in out.splitlines():
        cols = line.split()
        if len(cols) == 17 and cols[2] in WINDOWS + FIVE_MIN:
            # method N window requests X TTFT decode think cycle N/X-(d+t) ms/tok live in-flight timers prompt uncached k
            rows[cols[2]] = {"X": float(cols[4]), "TTFT": float(cols[5]), "decode": float(cols[6]),
                             "think": float(cols[7]), "cycle": float(cols[8]), "live": float(cols[11]),
                             "prompt": float(cols[14]), "uncached": float(cols[15])}
    if len(rows) != len(WINDOWS + FIVE_MIN):
        raise SystemExit(f"STOP: closed_loop.py gave no full table for {client}:\n{out}")
    return rows


def refused_share(server_log: str) -> tuple:
    n = refused = 0
    with open(server_log, errors="replace") as f:
        for line in f:
            if "srs_dispatch" in line:
                n += 1
                refused += "launched=0" in line
    return n, refused


def arrivals(rate: float) -> tuple:
    # replay_programs.py's run_arrivals: seeded exponential gaps; K counts the arrivals before 3,600 s
    rng, t, k, w = random.Random("0:arrivals"), 0.0, 0, 0
    while t < 3600:
        k += 1
        w += 900 <= t < 3000
        t += rng.expovariate(rate)
    return k, w


def nearest8(v: float) -> int:
    return max(8, 8 * math.floor(v / 8 + 0.5))


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] != "400":
        raise SystemExit("usage: calib_rule.py 400")
    h = sys.argv[1]
    res = {}
    extra = sorted(int(m.group(1)) for m in (re.search(r"/n(\d+)_s0$", p) for p in
                   glob.glob(f"{D}/h{h}/70B_FreeInference/points/n*_s0")) if m and int(m.group(1)) not in CAPS)
    caps = sorted(CAPS + tuple(extra))
    for cap in caps:
        pt = f"{D}/h{h}/70B_FreeInference/points/n{cap}_s0"
        run = f"{D}/h{h}/70B_FreeInference/unified/n{cap}_s0"
        launcher = f"{pt}/launcher.log"
        text = open(launcher).read() if os.path.exists(launcher) else ""
        done = re.search(r"unified DONE \S+ requests (\d+) errors (\d+)", text)
        clients = glob.glob(f"{run}/programs_*/client.jsonl")
        if not done or len(clients) != 1:
            print(f"== cap {cap}: not finished (a DONE line: {bool(done)}, clients {len(clients)})")
            continue
        w = windows(clients[0])
        n, refused = refused_share(f"{run}/server.log")
        share = refused / n if n else 0.0
        late, last = w["1800-2400"], w["2400-3000"]
        ratio = last["X"] / late["X"] if late["X"] else 0.0
        full = round(late["live"], 1) == cap and round(last["live"], 1) == cap
        passes = full and ratio >= 0.9 and share < 0.05
        res[cap] = {**w["900-3000"], "passes": passes, "events": n / 4, "share": share,
                    "ttft5": [w[name]["TTFT"] for name in FIVE_MIN]}
        errors = f" ({done.group(2)} client errors, the launcher accepts up to 1 %)" if done.group(2) != "0" else ""
        print(f"== cap {cap}: {done.group(1)} requests{errors}")
        for name in WINDOWS:
            r = w[name]
            print(f"   {name:>9} s: X {r['X']:.3f} /s, TTFT {r['TTFT']:.2f} s, cycle {r['cycle']:.2f} s, live {r['live']:.1f}, "
                  f"prompt {r['prompt']:.0f}, uncached {r['uncached']:.0f} tokens a request")
        print(f"   late test: live at the cap in both parts {full}; X 2400-3000 over 1800-2400 {ratio:.2f} (prompt "
              f"{last['prompt'] / late['prompt']:.2f} x); read dispatches {n} lines = {n / 4:.0f} events, refused "
              f"host room {refused} ({100 * share:.1f} %) -> passes: {passes}")
        print(f"   5-minute mean TTFTs over 900-3000 s: {', '.join(f'{v:.2f}' for v in res[cap]['ttft5'])} s")
    if len(res) != len(caps):
        print(f"\nrule: {len(res)} of {len(caps)} runs finished; not applied")
        return
    xmax = max(r["X"] for r in res.values())
    top = max(res, key=lambda cap: res[cap]["X"])
    hi, lo = caps[-1], caps[-2]
    rising = res[hi]["X"] >= RISE * res[lo]["X"]
    print(f"\nX at the highest cap ({hi}) over the next lower ({lo}): {res[hi]['X'] / res[lo]['X']:.3f} -> "
          + (f"still rising: the ceiling is not known; measure cap {NEXT_CAP.get(hi, 2 * hi)} at H first "
             f"(chain.sh {NEXT_CAP.get(hi, 2 * hi)}); the numbers below are provisional"
             if rising else "stopped rising (under 5 %): the ceiling is known"))
    below = [cap for cap in caps if res[cap]["TTFT"] < 1.0]
    if not below:
        print("\nrule: no cap's window TTFT is under a second, so the knee lies below cap 12; measure cap 8 first")
        return
    cb = max(below)
    nstar = xmax * res[cb]["cycle"]
    cap = nearest8(KNEE_RATIO * nstar)
    by_rule = cap
    cap = min(cap, SERVER_LIMIT)
    c = xmax / REQUESTS_A_SESSION
    life = cap * REQUESTS_A_SESSION / xmax
    print(f"\nrule (EVAL_PLAN.md 4.16.3){' PROVISIONAL' if rising else ''}: X_max {xmax:.3f} /s (cap {top}); cycle below "
          f"the knee {res[cb]['cycle']:.2f} s (cap {cb}, TTFT {res[cb]['TTFT']:.2f} s); N* = {nstar:.1f}; "
          f"1.85 N* = {KNEE_RATIO * nstar:.1f} -> CAP {by_rule} (1.77 N* = {1.77 * nstar:.1f} -> {nearest8(1.77 * nstar)})"
          + (f"; above the servers' limit: CAP {cap}, as the 30B's" if by_rule > cap else ""))
    print(f"   c = {xmax:.3f} / {REQUESTS_A_SESSION} = {c:.5f} sessions a second; a session at the cap lives about "
          f"{life / 60:.0f} min (derived: CAP x 57.5 / X_max; the H200's SWE-bench cells about 16 to 18 min)")
    alt = res[cb]["TTFT"] + res[top]["decode"] + res[top]["think"]
    print(f"   beside it, KNEE.md 3's second form: cap {cb}'s TTFT with cap {top}'s decode and think, "
          f"{res[cb]['TTFT']:.2f} + {res[top]['decode']:.2f} + {res[top]['think']:.2f} = {alt:.2f} s; N* = "
          f"{xmax * alt:.1f}; 1.85 N* -> {nearest8(KNEE_RATIO * xmax * alt)}, 1.77 N* -> {nearest8(1.77 * xmax * alt)}")
    under = [k for k in caps if max(res[k]["ttft5"]) < 1.0]
    over = [k for k in caps if min(res[k]["ttft5"]) >= 1.0 and (not under or k > max(under))]
    print(f"   the 1 s rule (the 30B's): the knee lies above cap {max(under) if under else 'none measured'} (every "
          f"5-minute TTFT under 1 s) and at or below cap {min(over) if over else 'none measured'} (every one over)")
    if nearest8(KNEE_RATIO * xmax * alt) != by_rule:
        print("   the two forms give different caps: the knee is placed only within the 1 s rule's bracket; say so "
              "beside CAP in README_70B.md")
    former = [k for k in sorted(caps, reverse=True) if res[k]["passes"] and res[k]["X"] >= 0.9 * xmax]
    print(f"   the former rule (the largest cap passing the late test with X at least 0.9 X_max): "
          f"{former[0] if former else 'none'}")
    # main's stage-1 row (EVAL_PLAN.md 4.16.5) on the caps measured here: the ceiling must hold from X_max's cap to CAP
    broken = [k for k in caps if top <= k <= cap and (res[k]["X"] < 0.9 * xmax or (
        res[k]["events"] >= MIN_EVENTS and res[k]["share"] >= 0.05))]
    if broken:
        print(f"   STOP: the ceiling does not hold to CAP {cap}: at cap {', '.join(map(str, broken))} X is under 0.9 X_max "
              f"or 5 % or more of {MIN_EVENTS} or more read events were refused host room; main's action (EVAL_PLAN.md "
              f"4.16.5): take {cap - 8}, the next lower multiple of 8, or measure it first")
    else:
        print(f"   the ceiling holds from cap {top} to CAP {cap} on the caps measured there (X within 10 % of X_max; "
              f"under 5 % refused where a cap had {MIN_EVENTS} or more read events)")
    if cap not in caps:
        print(f"   note: CAP {cap} was not measured; the sweep's first run, unified at 2.5 c, is its check (EVAL_PLAN.md "
              f"4.16.5: within 10 % of {xmax:.3f} /s with all slots in use): stage1_70B.py reads it after the pair and "
              f"stops the chain before the rest on main's stop")
    tags = []
    for m in MULTIPLES:
        rate = round(m * c, 3)
        k, in_window = arrivals(rate)
        fill = cap / rate if rate else float("inf")
        tags.append(f"{round(rate * 1000):03d}")
        flag = "  <- fewer than 25 arrivals in the window" if in_window < 25 else ""
        print(f"   {m} c = {rate:.3f}: tag {tags[-1]}, K {k}, arrivals in 900-3000 s {in_window}, the {cap} slots "
              f"fill after about {fill / 60:.0f} min if no session ends{flag}")
    if len(set(tags)) != len(tags) or "000" in tags:
        print("STOP: two rates share a tag, or a rate rounds to 0: c is too small for three decimals")
        return
    print("main's five rates above, for reference only: this box's rates follow the baselines' pilots (LOG.md)")


if __name__ == "__main__":
    main()
