"""The calibration's table and rule (evaluations/RTX_70B_HANDOFF.md 5.1) over caps 12, 24 and 48 at the host size H.

Caps 24 and 48 are the host trial's runs at H, cap 12 is chain_after_trial.sh's (results/host_trial_70b_1208/h<H>/).
For each run: closed_loop.py's window 900-3000 s and its two late parts, and the SSD read dispatches refused host room.
Then the rule:
  1. a cap keeps its ceiling when live is the cap in both late parts, the 2400-3000 s X is at least 0.9 of the
     1800-2400 s X, and under 5 % of the read dispatches were refused host room;
  2. CAP is the largest cap that keeps its ceiling and whose window X is at least 0.9 of the best window X;
  3. c = CAP's window X / 57.5 sessions a second; the rates are 0.5 c, c, 1.5 c and 2.4 c to three decimals.
It also prints, for each rate, K (arrivals before 3,600 s), the arrivals in the window, and how long the CAP slots take
to fill at that rate (CAP / rate, while no session has ended) against a session's life at the cap (CAP x 57.5 / X).
  host: nice -n 19 ionice -c3 python3 -B results/host_trial_70b_1208/staged_changes/calib_rule.py <600|800>
"""
import glob
import os
import random
import re
import subprocess
import sys

AC = "/home/wanhr/sglang/agent_cache"
D = f"{AC}/results/host_trial_70b_1208"
WINDOWS = ["900-3000", "1800-2400", "2400-3000"]
REQUESTS_A_SESSION = 57.5  # seed 0's first 288 sessions (EVAL_PLAN.md 4.15)
MULTIPLES = [0.5, 1.0, 1.5, 2.4]


def windows(client: str) -> dict:
    cmd = [sys.executable, "-B", f"{AC}/evaluations/scripts/closed_loop.py", "--client", client]
    for w in WINDOWS:
        cmd += ["--window", w]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    rows = {}
    for line in out.splitlines():
        cols = line.split()
        if len(cols) > 11 and cols[2] in WINDOWS:
            # method N window requests X TTFT decode think cycle N/X-(d+t) ms/tok live ...
            rows[cols[2]] = {"X": float(cols[4]), "TTFT": float(cols[5]), "live": float(cols[11])}
    if len(rows) != len(WINDOWS):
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


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in ("600", "800"):
        raise SystemExit("usage: calib_rule.py <600|800>")
    h = sys.argv[1]
    res = {}
    for cap in (12, 24, 48):
        pt = f"{D}/h{h}/70B_FreeInference/points/n{cap}_s0"
        run = f"{D}/h{h}/70B_FreeInference/unified/n{cap}_s0"
        launcher = f"{pt}/launcher.log"
        text = open(launcher).read() if os.path.exists(launcher) else ""
        done = re.search(r"unified DONE .* errors 0", text)
        clients = glob.glob(f"{run}/programs_*/client.jsonl")
        if not done or len(clients) != 1:
            print(f"== cap {cap}: not finished (DONE with errors 0: {bool(done)}, clients {len(clients)})")
            continue
        w = windows(clients[0])
        n, refused = refused_share(f"{run}/server.log")
        share = refused / n if n else 0.0
        late, last = w["1800-2400"], w["2400-3000"]
        ratio = last["X"] / late["X"] if late["X"] else 0.0
        full = round(late["live"], 1) == cap and round(last["live"], 1) == cap
        keeps = full and ratio >= 0.9 and share < 0.05
        res[cap] = {"X": w["900-3000"]["X"], "keeps": keeps}
        print(f"== cap {cap}: {done.group(0)[:80]}")
        for name in WINDOWS:
            r = w[name]
            print(f"   {name:>9} s: X {r['X']:.3f} /s, TTFT {r['TTFT']:.2f} s, live {r['live']:.1f}")
        print(f"   late parts: live at the cap in both {full}; X 2400-3000 over 1800-2400 {ratio:.2f}; read dispatches "
              f"{n}, refused host room {refused} ({100 * share:.1f} %) -> keeps its ceiling: {keeps}")
    if len(res) != 3:
        print(f"\nrule: {len(res)} of 3 runs finished; not applied")
        return
    best = max(r["X"] for r in res.values())
    chosen = [cap for cap in (48, 24, 12) if res[cap]["keeps"] and res[cap]["X"] >= 0.9 * best]
    if not chosen:
        print("\nrule: no cap keeps its ceiling with a window X of at least 0.9 of the best "
              f"({best:.3f}): report the table (5.1, 'If it differs')")
        return
    cap = chosen[0]
    x = res[cap]["X"]
    c = x / REQUESTS_A_SESSION
    life = cap * REQUESTS_A_SESSION / x
    print(f"\nrule: CAP {cap} (window X {x:.3f}, best {best:.3f}); c = {x:.3f} / {REQUESTS_A_SESSION} = {c:.5f} "
          f"sessions a second; a session at the cap lives about {life / 60:.0f} min (derived: CAP x 57.5 / X)")
    if cap == 48 and all(r["keeps"] for r in res.values()) and res[48]["X"] > res[24]["X"]:
        print("note: all three caps keep their ceiling and X still rises at 48: 5.1 proposes a fourth point at cap 96")
    tags = []
    for m in MULTIPLES:
        rate = round(m * c, 3)
        k, in_window = arrivals(rate)
        fill = cap / rate if rate else float("inf")
        tags.append(f"{round(rate * 1000):03d}")
        flag = "  <- fewer than 25 arrivals in the window" if in_window < 25 else ""
        print(f"   {m} c = {rate:.3f}: tag {tags[-1]}, K {k}, arrivals in 900-3000 s {in_window}, "
              f"{cap} slots fill after about {fill / 60:.0f} min if no session ends{flag}")
    print(f"launch order (5.3: the two middle rates, then the highest, then the lowest): "
          f"{tags[1]} {tags[2]} {tags[3]} {tags[0]}")


if __name__ == "__main__":
    main()
