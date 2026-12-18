"""What the 70B calibration on vast4xb_20261217 measures next, for overnight_70b.sh. calib_rule.py (imported, not
changed) gives the per-cap table over every measured cap, built as its main() builds it, and main's rule
(evaluations/EVAL_PLAN.md 4.16.3, :2128-2135): X_max, cb (the largest cap whose window TTFT is under 1 s),
N* = X_max x cycle(cb), CAP = 1.85 N* to the nearest multiple of 8, at most 64, and c = X_max / 57.5. Where the rule
cannot settle, a cap is measured first (the author, evaluations/rtx70b/LOG.md:1610-1611: "maybe we need try more
caps if we don't find the proper cap following the above plan. If so, just add more evaluations"). The last line
printed is one of
  ACTION add <cap> <reason>    measure <cap> (METHODS=none chain.sh <cap>), then run this again        exit 0
  ACTION final CAP=<n> XMAX=<x> C=<c> TOP=<cap> CB=<cap> CYCLE=<s> NSTAR=<v> XCAP=<x>                 exit 0
  ACTION stop <reason>         for the author; nothing more is measured                              exit 3
and exit 2 (with an ACTION stop line) is a failure of this script. The first branch that applies decides:
  1. a cap's point is not finished (no "unified DONE" line, or not one client.jsonl) or closed_loop.py cannot read it:
     stop (calib_rule.py:112-114 and :134-136 apply no rule then);
  2. X still rising, X(highest cap) >= 1.05 X(next lower) (calib_rule.py:139-144): the next of 64, 96 and 128 above
     the highest cap ("add the next cap (64 after 48, 96 after 64, 128 after 96)", EVAL_PLAN.md:2147-2148); still
     rising at 128: stop (its next, 256, is no cap chain.sh runs, chain.sh:44);
  3. no cap's window TTFT under 1 s (calib_rule.py:145-148): cap 8 ("add a cap of half the lowest", EVAL_PLAN.md:2149;
     calib_rule.py:147 names 8, as chain.sh runs no 6); 8 measured already: stop;
  4. and 5. CAP and the ceiling (calib_rule.py:176-189): walking k = CAP, CAP - 8, ..., the first k at which every
     measured cap from X_max's cap up to k keeps the ceiling (X at least 0.9 X_max and not 5 % or more of 25 or more
     read events refused host room) is CAP. Unmeasured, it is measured first (k = CAP: calib_rule.py:186-189, main
     checks CAP's ceiling at the sweep's top rate, EVAL_PLAN.md:2293, which the rate check here does not run; k under
     CAP: "take the next lower multiple of 8 as the cell's cap (or measure it first)", EVAL_PLAN.md:2298-2300). A CAP
     above a measured cap that already breaks the ceiling is not measured: it could not hold there. The walk stops
     under 12 unless that cap is measured: below the knee X grows with the sessions (N = X x cycle, closed_loop.py),
     so cap 8 serves about 8/12 of cap 12's requests or less, under 0.9 X_max, unless the knee lies under 8, which
     branch 3 measures;
  6. at the final CAP, 5 % or more of 25 or more read events refused host room ("under 5% of its SSD read dispatches
     refused", EVAL_PLAN.md:2293; the 25-event floor, calib_rule.py:49): stop; also its X under 0.9 X_max ("within
     10%", EVAL_PLAN.md:2293), which only a CAP under X_max's cap can show and a lower cap cannot lift: stop;
  7. a fifth added cap (beyond calib_rule.CAPS), or a cap chain.sh does not run (chain.sh:44): stop.
  host: cd /home/wanhr/sglang/agent_cache && nice -n 19 ionice -c3 /usr/bin/python3 -I -B \
          results/calib_70b_vast4xb_20261217/calib_next.py
"""
import argparse
import glob
import os
import re
import subprocess
import sys

sys.dont_write_bytecode = True  # importing calib_rule must leave no __pycache__ in the calibration folder
CALIB = "/home/wanhr/sglang/agent_cache/results/calib_70b_vast4xb_20261217"
sys.path.insert(0, CALIB)
import calib_rule as cr  # noqa: E402

CHAIN_CAPS = (8, 12, 16, 24, 32, 40, 48, 56, 64, 96, 128)  # chain.sh:44
LADDER = (64, 96, 128)
MAX_ADDED = 4  # caps measured beyond calib_rule.CAPS, in all: the overnight follow-up's bound
LOWEST = 12  # calib_rule.CAPS's lowest
SHARE = 0.05


def table(d: str, h: str) -> tuple:
    """calib_rule.main's per-cap rows: (caps, {cap: row} of the finished caps, why a cap was left out)."""
    extra = sorted(int(m.group(1)) for m in (re.search(r"/n(\d+)_s0$", p) for p in
                   glob.glob(f"{d}/h{h}/70B_FreeInference/points/n*_s0")) if m and int(m.group(1)) not in cr.CAPS)
    caps = sorted(cr.CAPS + tuple(extra))
    res, problems = {}, []
    for cap in caps:
        pt = f"{d}/h{h}/70B_FreeInference/points/n{cap}_s0"
        run = f"{d}/h{h}/70B_FreeInference/unified/n{cap}_s0"
        launcher = f"{pt}/launcher.log"
        text = open(launcher, errors="replace").read() if os.path.exists(launcher) else ""
        done = re.search(r"unified DONE \S+ requests (\d+) errors (\d+)", text)
        clients = glob.glob(f"{run}/programs_*/client.jsonl")
        if not done or len(clients) != 1:
            stop = "; a STOP line in its launcher.log" if re.search(r"^unified STOP ", text, re.M) else ""
            problems.append(f"cap {cap} is not finished (a DONE line: {bool(done)}, clients {len(clients)}{stop})")
            continue
        try:
            w = cr.windows(clients[0])
            n, refused = cr.refused_share(f"{run}/server.log")
        except (SystemExit, subprocess.CalledProcessError, OSError, ValueError, KeyError) as e:
            why = (getattr(e, "stderr", None) or str(e) or type(e).__name__).strip().splitlines()
            problems.append(f"cap {cap}: calib_rule.py could not read it ({type(e).__name__}: {why[-1] if why else ''})")
            continue
        share = refused / n if n else 0.0
        late, last = w["1800-2400"], w["2400-3000"]
        ratio = last["X"] / late["X"] if late["X"] else 0.0
        full = round(late["live"], 1) == cap and round(last["live"], 1) == cap
        res[cap] = {**w["900-3000"], "passes": full and ratio >= 0.9 and share < 0.05, "events": n / 4,
                    "share": share, "ttft5": [w[name]["TTFT"] for name in cr.FIVE_MIN],
                    "requests": int(done.group(1)), "errors": int(done.group(2)), "lines": n, "refused": refused,
                    "ratio": ratio, "full": full}
    return caps, res, problems


def refused_problem(r: dict) -> bool:
    return r["events"] >= cr.MIN_EVENTS and r["share"] >= SHARE


def broken(r: dict, xmax: float) -> bool:
    return r["X"] < 0.9 * xmax or refused_problem(r)


def decide(res: dict) -> tuple:
    """(kind, cap, reason, rule) from the finished caps' rows; kind is add, final or stop."""
    caps = sorted(res)
    added = [k for k in caps if k not in cr.CAPS]
    xmax = max(res[k]["X"] for k in caps)
    top = max(res, key=lambda k: res[k]["X"])
    hi, lo = caps[-1], caps[-2]
    rule = {"xmax": xmax, "top": top, "hi": hi, "lo": lo, "added": added,
            "rise": res[hi]["X"] / res[lo]["X"] if res[lo]["X"] else float("inf")}

    def add(cap: int, why: str) -> tuple:
        if cap in res:
            return "stop", None, f"the rule asks for cap {cap}, measured already ({why})", rule
        if cap not in CHAIN_CAPS:
            return "stop", None, f"the rule needs cap {cap}, which chain.sh does not run (chain.sh:44) ({why})", rule
        if len(added) >= MAX_ADDED:
            return ("stop", None, f"the rule needs cap {cap}, a fifth added cap (added: "
                    f"{', '.join(map(str, added))}; at most {MAX_ADDED}) ({why})", rule)
        return "add", cap, why, rule

    if res[hi]["X"] >= cr.RISE * res[lo]["X"]:
        nxt = next((k for k in LADDER if k > hi), None)
        why = (f"X at cap {hi} is {rule['rise']:.3f} x cap {lo}'s, still rising (calib_rule.py:139-144): main adds "
               f"the next cap, 64 after 48, 96 after 64, 128 after 96 (EVAL_PLAN.md:2147-2148)")
        if nxt is None:
            return "stop", None, f"{why}; after {hi} that is 256, a cap chain.sh does not run (chain.sh:44)", rule
        if hi not in cr.NEXT_CAP:
            why += (f"; calib_rule.py:142 names {2 * hi} after {hi}, a cap chain.sh does not run (chain.sh:44), so "
                    f"{nxt}, the next above {hi} that it runs")
        return add(nxt, why)
    below = [k for k in caps if res[k]["TTFT"] < 1.0]
    if not below:
        why = ("no cap's window TTFT is under 1 s, so the knee lies below the lowest cap (calib_rule.py:145-148): "
               "main adds a cap of half the lowest (EVAL_PLAN.md:2149); calib_rule.py:147 names 8, which chain.sh runs")
        if 8 in res:
            return "stop", None, f"{why}; cap 8 is measured, its window TTFT {res[8]['TTFT']:.2f} s", rule
        return add(8, why)
    cb = max(below)
    nstar = xmax * res[cb]["cycle"]
    by_rule = cr.nearest8(cr.KNEE_RATIO * nstar)
    cap = min(by_rule, cr.SERVER_LIMIT)
    rule.update(cb=cb, cycle=res[cb]["cycle"], nstar=nstar, by_rule=by_rule, cap=cap, c=xmax / cr.REQUESTS_A_SESSION)
    k, lowered = cap, []
    while True:
        bad = [j for j in caps if top <= j <= k and broken(res[j], xmax)]
        if not bad:
            if k in res:
                break
            if k == cap:
                return add(cap, f"CAP {cap} (1.85 N* = {cr.KNEE_RATIO * nstar:.1f}"
                                f"{', clamped to the servers limit 64' if by_rule > cap else ''}) is not measured "
                                f"(calib_rule.py:186-189): measured before the rates rest on it, as main's top-rate "
                                f"run checks it (EVAL_PLAN.md:2293)")
            return add(k, lowered[-1])
        why = (f"the ceiling does not hold to cap {k}{'' if k in res else ' (not measured)'}: at cap "
               f"{', '.join(map(str, bad))} X is under 0.9 X_max ({0.9 * xmax:.3f} /s) or 5 % or more of "
               f"{cr.MIN_EVENTS} or more read events were refused host room (calib_rule.py:176-182); main takes the "
               f"next lower multiple of 8, or measures it first (EVAL_PLAN.md:2298-2300)")
        lowered.append(why)
        k -= 8
        if k < 8 or (k < LOWEST and k not in res):
            return ("stop", None, f"{why}; the next, {k}, is under {LOWEST}, the calibration's lowest cap, where X "
                    f"falls with the sessions (about {k}/{LOWEST} of cap {LOWEST}'s): the author decides", rule)
    rule["final"] = k
    r = res[k]
    if refused_problem(r):
        return ("stop", None, f"at the final CAP {k} {r['refused']} of {r['lines']} read dispatch lines "
                f"({100 * r['share']:.1f} % of {r['events']:.0f} events) were refused host room: 5 % or more of "
                f"{cr.MIN_EVENTS} or more (EVAL_PLAN.md:2293, :2298), shown to the author before any rate run", rule)
    if r["X"] < 0.9 * xmax:
        return ("stop", None, f"the final CAP {k} lies under X_max's cap {top} and its window X {r['X']:.3f} /s is "
                f"under 0.9 X_max ({0.9 * xmax:.3f}): unified does not keep its ceiling at CAP (EVAL_PLAN.md:2293), "
                f"and a lower cap only lowers X: the author decides (c from X(CAP), or another CAP)", rule)
    note = f"; lowered from the rule's CAP {cap}: {lowered[0]}" if lowered else ""
    return ("final", k, f"CAP {k} is measured and keeps the ceiling (X {r['X']:.3f} /s = {r['X'] / xmax:.3f} X_max; "
            f"read events {r['events']:.0f}, refused {100 * r['share']:.1f} %){note}", rule)


def show(caps: list, res: dict) -> None:
    for cap in caps:
        if cap not in res:
            continue
        r = res[cap]
        errors = f" ({r['errors']} client errors)" if r["errors"] else ""
        print(f"== cap {cap}: {r['requests']} requests{errors}; window 900-3000 s: X {r['X']:.3f} /s, TTFT "
              f"{r['TTFT']:.2f} s, cycle {r['cycle']:.2f} s, live {r['live']:.1f}")
        print(f"   late: X 2400-3000 over 1800-2400 {r['ratio']:.2f}, live at the cap in both parts {r['full']}; read "
              f"dispatches {r['lines']} lines = {r['events']:.2f} events, refused host room {r['refused']} "
              f"({100 * r['share']:.1f} %), a refused-read problem (5 % or more of {cr.MIN_EVENTS} or more events): "
              f"{refused_problem(r)}; calib_rule.py's late test passes: {r['passes']}")
        print(f"   5-minute mean TTFTs over 900-3000 s: {', '.join(f'{v:.2f}' for v in r['ttft5'])} s")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=cr.D, help="the calibration folder (default calib_rule.D; tests only)")
    a = ap.parse_args()
    caps, res, problems = table(a.dir, "400")
    show(caps, res)
    if problems:
        print(f"ACTION stop {'; '.join(problems)}: no retry, the author decides (calib_rule.py:134-136)")
        return 3
    kind, cap, why, rule = decide(res)
    print(f"\nrule over caps {', '.join(map(str, caps))} (calib_rule.py's computations): X_max {rule['xmax']:.3f} /s at "
          f"cap {rule['top']}; X at cap {rule['hi']} over cap {rule['lo']}: {rule['rise']:.3f}; added caps: "
          f"{', '.join(map(str, rule['added'])) or 'none'} (at most {MAX_ADDED})")
    if "cb" in rule:
        cb, clamp = rule["cb"], f", clamped to {rule['cap']}" if rule["by_rule"] != rule["cap"] else ""
        print(f"   cb {cb} (TTFT {res[cb]['TTFT']:.2f} s, cycle {rule['cycle']:.2f} s); N* = {rule['nstar']:.2f}; "
              f"1.85 N* -> CAP {rule['by_rule']}{clamp}; c = X_max / 57.5 = {rule['c']:.6f} sessions a second")
    print(f"decision: {kind}: {why}")
    if kind == "add":
        print(f"ACTION add {cap} {why}")
        return 0
    if kind == "stop":
        print(f"ACTION stop {why}")
        return 3
    if res[cap]["X"] < 0.95 * rule["xmax"]:
        print(f"note: X at CAP is {res[cap]['X'] / rule['xmax']:.3f} X_max: c = X_max / 57.5 (main's rule) is above "
              f"what unified sustains at CAP")
    print(f"ACTION final CAP={cap} XMAX={rule['xmax']:.3f} C={rule['c']:.8f} TOP={rule['top']} CB={rule['cb']} "
          f"CYCLE={rule['cycle']:.2f} NSTAR={rule['nstar']:.2f} XCAP={res[cap]['X']:.3f}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001
        print(f"ACTION stop calib_next.py failed: {type(e).__name__}: {e}")
        sys.exit(2)
