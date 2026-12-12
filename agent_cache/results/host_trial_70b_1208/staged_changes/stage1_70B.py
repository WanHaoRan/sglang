"""Stage 1 of the 70B sweep (EVAL_PLAN.md 4.16.5), from the pair's four runs, before sweep_70B.sh appends the other
methods. Main's rows, printed for the record:
  - unified at the top rate keeps its ceiling: with all slots in use, its window X (900-3000 s) within 10 % of X_max,
    X 2400-3000 no more than 10 % under X 1800-2400, under 5 % of its SSD read dispatches refused host room;
  - the low end: both methods answer what arrives (never all slots in use) and their mean TTFTs are within a few tenths
    of a second;
  - continuum_lmcache at the top rate: its X and mean TTFT against unified's (no pass or fail).
Beside each mean TTFT, the mean over the sessions' first requests and the p99. Exit 3 is main's one stop, "unified slows
through its plateau with reads refused host room": its window X under 0.9 X_max or its late ratio under 0.9, and at
least 5 % of its read events refused over 25 or more events (an event is 4 srs_dispatch lines, one a rank; the trial's
800 GB cap-48 run had 5 in an hour, where one refusal would read 20 %). Exit 0 otherwise, 2 when a run's data is
missing. CPU only.
  host: python3 -B stage1_70B.py <top point> <bottom point> <CAP> <X_max>
"""
import math
import os
import sys

AC = "/home/wanhr/sglang/agent_cache"
sys.path.insert(0, f"{AC}/evaluations/scripts")
import closed_loop  # noqa: E402

WINDOW, EARLY, LATE = (900.0, 3000.0), (1800.0, 2400.0), (2400.0, 3000.0)
RANKS = 4
MIN_EVENTS = 25
PAIR = ("unified", "continuum_lmcache")


def cannot(msg: str) -> None:
    print(f"stage 1: not computed: {msg}")
    sys.exit(2)


def run_of(point: str, method: str) -> tuple:
    for line in open(os.path.join(point, "manifest.txt")):
        f = line.split()
        if len(f) >= 3 and f[0] == method:
            # the launcher records a run relative to results/
            return os.path.normpath(os.path.join(AC, "results", f[1])), f[2]
    cannot(f"{method} is not in {point}/manifest.txt")


def rate_of(point: str) -> str:
    for line in open(os.path.join(point, "settings.env")):
        if line.startswith("RATE="):
            return line.strip().split("=", 1)[1]
    cannot(f"no RATE in {point}/settings.env")


def window(reqs: list, lanes: list, lo: float, hi: float, where: str) -> dict:
    w = [r for r in reqs if lo <= r[0] < hi]
    ln = [x[1] for x in lanes if lo <= x[0] <= hi]
    if not w or not ln:
        cannot(f"no request or lanes record in {lo:.0f}-{hi:.0f} s of {where}")
    ttft = sorted(r[1] for r in w)
    first = [r[1] for r in w if r[4]]
    return {"X": len(w) / (hi - lo), "ttft": sum(ttft) / len(ttft), "p99": ttft[math.ceil(0.99 * len(ttft)) - 1],
            "first": sum(first) / len(first) if first else float("nan"), "live": sum(ln) / len(ln), "live_max": max(ln)}


def dispatches(server_log: str) -> tuple:
    n = refused = 0
    with open(server_log, errors="replace") as f:
        for line in f:
            if "srs_dispatch" in line:
                n += 1
                refused += "launched=0" in line
    return n, refused


def measure(point: str, method: str) -> dict:
    run, prog = run_of(point, method)
    client = os.path.join(run, prog, "client.jsonl")
    if not os.path.exists(client):
        cannot(f"no {client}")
    log = os.path.join(run, "server.log")
    if not os.path.exists(log):
        cannot(f"no {log}")
    reqs, lanes = closed_loop.read_client(client)
    out = {name: window(reqs, lanes, lo, hi, client) for name, (lo, hi) in
           (("window", WINDOW), ("early", EARLY), ("late", LATE))}
    out["n"], out["refused"] = dispatches(log)
    return out


def ttfts(w: dict) -> str:
    return f"mean TTFT {w['ttft']:.2f} s, first requests {w['first']:.2f} s, p99 {w['p99']:.2f} s"


def main() -> None:
    if len(sys.argv) != 5:
        cannot("usage: stage1_70B.py <top point> <bottom point> <CAP> <X_max>")
    top, bot, cap, xmax = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
    rt, rb = rate_of(top), rate_of(bot)
    m = {(p, k): measure(p, k) for p in (top, bot) for k in PAIR}

    u = m[(top, "unified")]
    w, ratio = u["window"], u["late"]["X"] / u["early"]["X"]
    events, share = u["n"] / RANKS, (u["refused"] / u["n"] if u["n"] else 0.0)
    full = round(w["live"], 1) >= cap
    keeps = full and w["X"] >= 0.9 * xmax and ratio >= 0.9 and share < 0.05
    print(f"stage 1, unified at {rt} (cap {cap}): window X {w['X']:.3f} /s ({w['X'] / xmax:.2f} of X_max {xmax:.3f}), "
          f"live {w['live']:.1f} (max {w['live_max']}); X 2400-3000 over 1800-2400 {ratio:.2f}; {ttfts(w)}; read "
          f"events {events:.0f} ({u['n']} lines), refused host room {u['refused']} lines ({100 * share:.1f} %) -> "
          f"keeps its ceiling with all slots in use: {keeps}")
    c = m[(top, "continuum_lmcache")]["window"]
    print(f"stage 1, continuum_lmcache at {rt}: window X {c['X']:.3f} /s ({c['X'] / w['X']:.2f} of unified's), "
          f"live {c['live']:.1f} (max {c['live_max']}); {ttfts(c)}")
    low = {k: m[(bot, k)]["window"] for k in PAIR}
    for k in PAIR:
        print(f"stage 1, {k} at {rb}: window X {low[k]['X']:.3f} /s, live {low[k]['live']:.1f} (max "
              f"{low[k]['live_max']}, all {cap} slots in use: {low[k]['live_max'] >= cap}); {ttfts(low[k])}")
    print(f"stage 1, the low end: mean TTFTs differ by {abs(low[PAIR[0]]['ttft'] - low[PAIR[1]]['ttft']):.2f} s "
          f"(main: within a few tenths of a second)")

    slows = w["X"] < 0.9 * xmax or ratio < 0.9
    if slows and events >= MIN_EVENTS and share >= 0.05:
        print(f"stage 1: STOP: unified slows through its plateau with {100 * share:.1f} % of {events:.0f} read events "
              f"refused host room (main's stop, EVAL_PLAN.md 4.16.5)")
        sys.exit(3)
    print(f"stage 1: go on (unified slows: {slows}; refused {100 * share:.1f} % of {events:.0f} read events; main's stop "
          f"needs both, over {MIN_EVENTS} or more events)")


if __name__ == "__main__":
    main()
