"""The 70B rate check's summary on the box vast4xb_20261217 (the author's three methods,
evaluations/rtx70b/LOG.md:1603-1604, :1688-1690). Per point and finished method (its manifest.txt; nothing else is
read), over the window 900-3000 s:
requests answered a second (X), the mean TTFT and its p99 (cell_summary.q), the mean sessions in service, X 2400-3000
over X 1800-2400 (the late ratio), and when all CAP slots were first in use (the first once-a-minute record with every
slot live, over the whole run; never if none), as plot_rate_sweep.py:214-241 computes them; beside it the fluid model's
first-full time at the point's rate (rate_grid_70b.fill: unified at c, a baseline at 0.85 c and 0.57 c) when --c and
--cycle are given; and unified's SSD read dispatches with those refused host room (srs_dispatch lines with launched=0;
an event is 4 lines, one a rank). A run whose client ran with other --trees, rate, cap or wall cap than its point's
settings.env and queue.txt (plot_rate_sweep.py:217-221) gets a NOTE line, and its point's verdict is not computed.
Every point gets the middle-point rows; the point given as --middle gets the verdict, which holds when all three hold:
  - both baselines, vllm_lmcache and continuum_lmcache, had every slot in use by 1,500 s (the fill rule's 1,100 s plus
    the model's error: 3-30 % early on main);
  - unified's window X is at least 1.05 x the better baseline's (calib_rule.py:45's run-to-run threshold);
  - unified's mean TTFT is the lowest of the three.
Exit 0 with the summary (a VERDICT line for --middle); 2 when a point cannot be read.
  host: cd /home/wanhr/sglang/agent_cache && nice -n 19 ionice -c3 /usr/bin/python3 -I -B \
          evaluations/rtx70b/setup/sweep_vast4xb_20261217/rate_check_70b.py --cap <CAP> [--c <c> --cycle <s>] \
          [--middle <point>] <point> [<point> ...]
"""
import argparse
import os
import re
import statistics as st
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rate_grid_70b as rg  # noqa: E402  (puts evaluations/scripts on sys.path)
import closed_loop as cl  # noqa: E402

cs, ss = rg.cs, rg.ss
CHECKED = ("unified", "vllm_lmcache", "continuum_lmcache")
BASELINES = CHECKED[1:]
ORDER = ("unified", "vllm_lmcache", "continuum_lmcache", "sglang_hicache", "tokencake")
FULL_BY_S = 1500.0
LEAD = 1.05
RANKS = 4


def fail(msg: str) -> None:
    print(f"STOP: {msg}")
    sys.exit(2)


def yes(v: bool) -> str:
    return "yes" if v else "no"


def point_dir(p: str) -> str:
    return os.path.normpath(p if os.path.isabs(p) else os.path.join(cs.AC, p))


def finished(pd: str) -> dict:
    """{method: (server run dir, client.jsonl)} from the point's manifest (a method's last line wins)."""
    out, man = {}, os.path.join(pd, "manifest.txt")
    for line in open(man) if os.path.exists(man) else ():
        f = line.split()
        if len(f) >= 3:
            run = os.path.normpath(os.path.join(cs.RES, f[1]))
            out[f[0]] = (run, os.path.join(run, f[2], "client.jsonl"))
    return out


def done_line(pd: str, method: str) -> str:
    path = os.path.join(pd, "launcher.log")
    text = open(path, errors="replace").read() if os.path.exists(path) else ""
    m = re.findall(rf"^{method} DONE \S+ requests (\d+) errors (\d+)", text, re.M)
    return f"{m[-1][0]} requests, {m[-1][1]} errors" if m else "no DONE line"


def window(reqs: list, lanes: list, lo: float, hi: float):
    try:
        return cl.accounting(reqs=reqs, lanes=lanes, lo=lo, hi=hi, n_slots=None)
    except ZeroDivisionError:  # no request sent, or no once-a-minute record, in the window
        return None


def dispatches(server_log: str) -> tuple:
    n = refused = 0
    with open(server_log, errors="replace") as f:
        for line in f:
            if "srs_dispatch" in line:
                n += 1
                refused += "launched=0" in line
    return n, refused


def measure(client: str, cap: int) -> dict:
    reqs, lanes = cl.read_client(client)
    acc, early, late = (window(reqs, lanes, lo, hi) for lo, hi in ((900, 3000), (1800, 2400), (2400, 3000)))
    if acc is None:
        fail(f"{client} has no answered request or no once-a-minute record in 900-3000 s")
    ttft = [r[1] for r in reqs if 900 <= r[0] < 3000]
    full = [t for t, live, _f, _t in lanes if live >= cap]
    return {"X": acc["x_per_s"], "ttft": st.mean(ttft), "p99": cs.q(ttft, 0.99), "live": acc["live"],
            "ratio": late["x_per_s"] / early["x_per_s"] if late and early and early["x_per_s"] else None,
            "full": round(min(full)) if full else None}


def property_rows(rows: dict) -> tuple:
    """(holds, text, fields) of the three middle-point rows; holds None when a checked method has no finished run."""
    missing = [m for m in CHECKED if m not in rows]
    if missing:
        return None, f"not computed: {', '.join(missing)} not finished", "holds=unknown"
    stray = [m for m in CHECKED if not rows[m]["record"]]
    if stray:
        return None, f"not computed: the run of {', '.join(stray)} is not this point's (NOTE above)", "holds=unknown"
    u, base = rows["unified"], {m: rows[m] for m in BASELINES}
    full = all(b["full"] is not None and b["full"] <= FULL_BY_S for b in base.values())
    best = max(base, key=lambda m: base[m]["X"])
    lead = u["X"] / base[best]["X"] if base[best]["X"] else float("inf")
    lowest = all(u["ttft"] < b["ttft"] for b in base.values())
    holds = full and lead >= LEAD and lowest
    fills = ", ".join(f"{m} {rg.secs(b['full'])}" for m, b in base.items())
    ttfts = ", ".join(f"{m} {b['ttft']:.2f}" for m, b in base.items())
    text = (f"both baselines full by {FULL_BY_S:,.0f} s: {yes(full)} ({fills}); unified X over the better baseline's "
            f"({best} {base[best]['X']:.3f}): {lead:.3f} (at least {LEAD}: {yes(lead >= LEAD)}); unified's mean TTFT "
            f"the lowest: {yes(lowest)} ({u['ttft']:.2f} s; {ttfts})")
    return holds, text, f"holds={yes(holds)} full_by_{FULL_BY_S:.0f}={yes(full)} lead={lead:.3f} ttft_lowest={yes(lowest)}"


def point(pd: str, cap: int, c, L0) -> dict:
    if not os.path.exists(os.path.join(pd, "settings.env")):
        fail(f"{pd} is not a point")
    s = cs.settings(pd)
    if int(s["CAP"]) != cap:
        fail(f"{pd} has CAP {s['CAP']}, not {cap}")
    rate, seed = float(s["RATE"]), int(s["SEED"])
    ks = set(cs.trees_of(pd).values())
    if len(ks) != 1 or None in ks:
        fail(f"{pd}/queue.txt gives its methods different --trees: {sorted(map(str, ks))}")
    k = ks.pop()
    runs = finished(pd)
    rel = os.path.relpath(pd, cs.AC)
    print(f"\npoint {rel}: rate {rate}, K {k}, CAP {cap}; finished: {', '.join(m for m in ORDER if m in runs) or 'none'}")
    if not runs:
        return {}
    n_req = rg.requests_a_session(runs[next(iter(runs))][1])
    inside = [i for i, t in enumerate(ss.arrivals(seed, rate, k)) if 900 <= t < 3000]
    offered = sum(n_req[i] for i in inside) / 2100
    load = f" = {len(inside) / 2100 / c:.2f} c" if c else ""
    print(f"  window 900-3000 s: {len(inside)} arrivals ({len(inside) / 2100:.4f} a second{load}), offered "
          f"{offered:.3f} requests a second{f' = {offered / (57.5 * c):.2f} c' if c else ''}")
    print(f"  {'method':18s} {'X /s':>6} {'TTFT s':>7} {'p99 s':>7} {'live':>5} {'late':>5}  {'all slots from s':>16}  "
          f"model first-full s{'' if c else ' (no --c, --cycle)'}; launcher")
    want = (k, rate, cap, float(s["DURATION"]))
    rows = {}
    for m in (m for m in ORDER if m in runs):
        run, client = runs[m]
        a = rg.run_args(client)
        got = (a.get("trees"), a.get("arrival_rate"), a.get("max_active"), a.get("duration"))
        r = rows[m] = measure(client, cap)
        r["record"] = got == want
        model = ""
        if c:
            fracs = (1.0,) if m == "unified" else (0.85, 0.57)
            model = ", ".join(f"{rg.secs(rg.fill(rate, L0, f * c, cap)[0])} at {f}c" for f in fracs)
        ratio = "-" if r["ratio"] is None else f"{r['ratio']:.2f}"
        print(f"  {m:18s} {r['X']:6.3f} {r['ttft']:7.2f} {r['p99']:7.2f} {r['live']:5.1f} {ratio:>5}  "
              f"{rg.secs(r['full']):>16}  {model}; {done_line(pd, m)}")
        if not r["record"]:
            print(f"  NOTE: {m}'s client ran with --trees {got[0]}, rate {got[1]}, cap {got[2]} and wall cap {got[3]}, "
                  f"not this point's {k}, {rate}, {cap} and {want[3]:g}: its row is not this point's")
        if m == "unified":
            log = os.path.join(run, "server.log")
            if not os.path.exists(log):
                fail(f"no {log}")
            n, refused = dispatches(log)
            print(f"  unified's SSD reads: {n} srs_dispatch lines = {n / RANKS:.2f} events, refused host room "
                  f"{refused} ({100 * refused / n if n else 0.0:.1f} %)")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("points", nargs="+", help="point folders, absolute or relative to agent_cache/")
    ap.add_argument("--cap", type=int, required=True)
    ap.add_argument("--c", type=float, help="unified's capacity, sessions a second (the model's)")
    ap.add_argument("--cycle", type=float, help="the window cycle at cb, s (the model's L0 = 57.5 x cycle)")
    ap.add_argument("--middle", help="the point whose middle-point verdict is printed")
    a = ap.parse_args()
    if bool(a.c) != bool(a.cycle):
        fail("give --c and --cycle together")
    pts = [point_dir(p) for p in a.points]
    middle = point_dir(a.middle) if a.middle else None
    if middle and middle not in pts:
        fail(f"--middle {a.middle} is not among the points")
    L0 = 57.5 * a.cycle if a.cycle else None
    print(f"rate check at CAP {a.cap}" + (f"; model c {a.c:.6f}, L0 {L0:.0f} s" if a.c else ""))
    verdict = None
    for pd in pts:
        rows = point(pd, a.cap, a.c, L0)
        holds, text, fields = property_rows(rows)
        print(f"  the middle-point rows: {text}")
        if pd == middle:
            verdict = f"VERDICT point={os.path.relpath(pd, cs.AC)} {fields}"
            word = {True: "HOLDS", False: "DOES NOT HOLD", None: "NOT COMPUTED"}[holds]
            print(f"  the middle-point property at {os.path.relpath(pd, cs.AC)}: {word}")
    if verdict:
        print(verdict)
    return 0


if __name__ == "__main__":
    sys.exit(main())
