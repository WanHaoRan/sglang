"""The 70B's five arrival rates on the box vast4xb_20261217, by the fill rule (the author,
evaluations/rtx70b/LOG.md:1680-1687: "we want the saturation point to be faster, since we only run each for one
hour"). Five evenly spaced rates s, 2s, 3s, 4s and 5s, main's shape, with s = m_mid x c / 3: m_mid is the smallest of
1.5, 1.75, ..., 4.0 at which the fluid model below has a baseline of capacity 0.85 c (the later-filling of the two
modelled baselines) use all CAP slots by 1,100 s (main's middle rate filled at 1,080 to 1,140 s,
evaluations/rate/README.md:120-131); if none does, 4.0, said so.
Every rate, each candidate's too, is the one on a 0.0005 grid (4-digit tags; write_points.sh:37) whose seed-0 window
(900-3000 s) load is nearest its target m x c: the least worst error of window arrivals a second (against m x c) and
offered requests a second (against m x c x 57.5), ties to the rate nearest the target. The model runs at that rate,
the one a point would run.
The model (fill): the client's seeded arrivals (Random("0:arrivals") until 3,600 s); the n sessions in service end at
min(n / L0, c_m) sessions a second, L0 = 57.5 x the window cycle at cb; an arrival waits while n = CAP. On main it put
the first all-slots-full time 3-30 % early (the self-test's rows). Offered requests: the trace's requests of the
sessions arriving in the window (the i-th to arrive plays load_trees' i-th program; plot_rate_sweep.py:145-161), from
the trace arguments of a client.jsonl's run record.
Exit 0: the grid (machine lines GRID and RATE); 3: a point that --need names (default all five; the rate check, which
runs points 2 and 3, gives 2,3) errs by over 10 % or has under 15 window arrivals (under 25 flagged), or K does not
rise over those points; the other points' problems are NOTE lines; 2: a failure (the self-test, the client, the
arguments).
  host: cd /home/wanhr/sglang/agent_cache && nice -n 19 ionice -c3 /usr/bin/python3 -I -B \
          evaluations/rtx70b/setup/sweep_vast4xb_20261217/rate_grid_70b.py --c <c> --cap <CAP> --cycle <s> \
          [--need 2,3] [--client <client.jsonl>] [--self-test]
"""
import argparse
import glob
import json
import random
import sys

sys.dont_write_bytecode = True
AC = "/home/wanhr/sglang/agent_cache"
CALIB = f"{AC}/results/calib_70b_vast4xb_20261217"
sys.path.insert(0, f"{AC}/evaluations/scripts")
sys.path.insert(0, CALIB)
import calib_rule as cr  # noqa: E402
import cell_summary as cs  # noqa: E402
import session_summary as ss  # noqa: E402

CALIB_CLIENTS = f"{CALIB}/h400/70B_FreeInference/unified/n*_s0/programs_*/client.jsonl"
MAIN_CLIENT = f"{AC}/evaluations/rate/r125/14B_FreeInference/unified/n48_s0/programs_*/client.jsonl"
# The 70B points' load_trees arguments: the calibration points' settings.env, equal to main's 14B runs'
TRACE_ARGS = {"trace": "/sgl-workspace/sglang/agent_cache/data/eval/freeinference_swebench.programs.jsonl.gz",
              "wait_field": "wait", "split_idle": None, "split_compaction": False, "max_context": 131072,
              "sample": "shuffle", "seed": 0}
LO, HI = 900.0, 3000.0
M_GRID = tuple(1.5 + 0.25 * i for i in range(11))
STEP = 0.0005
FILL_BY_S = 1100.0
FRACS = (1.0, 0.85, 0.57)  # unified, the later- and the earlier-filling modelled baseline
MAX_ERR = 0.10
MIN_WIN, FLAG_WIN = 15, 25
# The research's validation on main (workflow wf_0a8aff3f-c2c, LOG.md:1664-1676): name, L0 s, c_m, cap, {rate: (model
# first-full s, model mean in service 900-3000 s, measured first-full s)}; None is never
VALIDATION = (
    ("14B unified", 523.0, 2.847 / 57.5, 48,
     {0.05: (None, 31.2, None), 0.075: (1080, 47.2, 1140), 0.1: (770, 48.0, 840), 0.125: (525, 48.0, 540)}),
    ("14B continuum", 523.0, 1.61 / 57.5, 48,
     {0.05: (1612, 43.6, 1740), 0.075: (906, 48.0, 1080), 0.1: (634, 48.0, 660), 0.125: (451, 48.0, 540)}),
    ("30B unified", 8.06 * 57.5, 4.482 / 57.5, 64,
     {0.05: (None, 24.3, None), 0.075: (None, 37.3, None), 0.1: (1571, 61.6, 1740), 0.125: (809, 63.9, 840)}),
    ("30B continuum", 8.06 * 57.5, 2.876 / 57.5, 64,
     {0.075: (1463, 59.8, 2100), 0.1: (906, 63.9, 960), 0.125: (663, 63.9, 720)}),
)


def fail(msg: str) -> None:
    print(f"STOP: {msg}")
    sys.exit(2)


def arrival_times(rate: float, wall: float = 3600.0) -> list:
    rng, t, out = random.Random("0:arrivals"), 0.0, []
    while t < wall:
        out.append(t)
        t += rng.expovariate(rate)
    return out


def fill(rate: float, L0: float, c_m: float, cap: int, dt: float = 1.0, wall: float = 3600.0) -> tuple:
    """(first time all cap slots are in use, s, None if never; mean sessions in service 900-3000 s): the research's
    model (wf_0a8aff3f-c2c), unchanged."""
    arr = arrival_times(rate)
    i, n, q, t, first, live = 0, 0.0, 0.0, 0.0, None, []
    while t < wall:
        while i < len(arr) and arr[i] <= t:
            q += 1
            i += 1
        adm = min(q, max(0.0, cap - n))
        n += adm
        q -= adm
        n -= min(n / L0, c_m) * dt
        if first is None and n >= cap - 0.5:
            first = t
        if 900 <= t < 3000:
            live.append(n)
        t += dt
    return first, sum(live) / len(live)


def secs(v) -> str:
    return "never" if v is None else f"{v:,.0f}"


def fills_in_time(first) -> bool:
    return first is not None and first <= FILL_BY_S


def self_test() -> None:
    rows, bad = [], []
    for name, L0, c_m, cap, cases in VALIDATION:
        for rate, (want_first, want_live, measured) in cases.items():
            first, live = fill(rate, L0, c_m, cap)
            got = (None if first is None else int(first), round(live, 1))
            if got != (want_first, want_live):
                bad.append(f"{name} at {rate}: {got}, not {(want_first, want_live)}")
            rows.append(f"{name} {rate}: {secs(got[0])} [{secs(measured)}]")
    if bad:
        fail(f"the fluid model does not reproduce the research's validation: {'; '.join(bad)}")
    print(f"fluid model self-test: {len(rows)} of {len(rows)} validation rows reproduced (model first-full s "
          f"[measured]): {'; '.join(rows)}")


def run_args(client: str) -> dict:
    """The arguments in the client's run record (plot_rate_sweep.py's run_header)."""
    with open(client) as fh:
        hdr = next((json.loads(line) for line in fh if '"kind": "run"' in line or '"kind":"run"' in line), None)
    if hdr is None:
        fail(f"{client} has no run record")
    return hdr["args"]


def requests_a_session(client: str) -> list:
    """Each program's request count, in load_trees' order, on the client's own trace arguments, every program."""
    args = run_args(client)
    differ = {k: (args.get(k), v) for k, v in TRACE_ARGS.items() if args.get(k) != v}
    if differ:
        fail(f"{client}'s trace arguments are not the 70B points' (got, want): {differ}")
    times = cs.request_times({"args": dict(args, trees=0)})
    return [cs.to_send(ts, 0.0) for ts in times.values()]


def loads(n_req: list) -> dict:
    """{rate: (K, window arrivals, offered requests a second)} over the 0.0005 grid, while K stays within the trace."""
    out = {}
    for i in range(1, 2000):
        rate = round(STEP * i, 4)
        k, win = cr.arrivals(rate)
        if k > len(n_req):
            break
        inside = [j for j, t in enumerate(ss.arrivals(0, rate, k)) if LO <= t < HI]
        if len(inside) != win:
            fail(f"session_summary.arrivals and calib_rule.arrivals differ at {rate}")
        out[rate] = (k, win, sum(n_req[j] for j in inside) / (HI - LO))
    return out


def pick(target: float, table: dict) -> tuple:
    """(rate, worst error) of the grid rate whose window load is nearest target sessions a second."""
    def err(r: float) -> float:
        _, win, offered = table[r]
        return max(abs(win / (HI - LO) / target - 1), abs(offered / (target * cr.REQUESTS_A_SESSION) - 1))
    best = min(table, key=lambda r: (round(err(r), 3), abs(r - target)))
    return best, err(best)


def tag(rate: float) -> str:
    return f"{rate:.4f}"[2:]


def row(m: float, c: float, rate: float, e: float, table: dict, models: dict) -> str:
    k, win, offered = table[rate]
    cells = "  ".join(f"{secs(models[f][0]):>6}/{models[f][1]:4.1f}" for f in FRACS)
    return (f"{m:5.2f} {m * c:7.4f} {rate:7.4f} {tag(rate):>4} {k:4d} {win:4d} {win / (HI - LO) / c:6.2f} "
            f"{offered / (c * cr.REQUESTS_A_SESSION):6.2f} {100 * e:5.1f}   {cells}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--c", type=float, help="unified's capacity, X_max / 57.5 sessions a second")
    ap.add_argument("--cap", type=int, help="the sweep's cap")
    ap.add_argument("--cycle", type=float, help="the window cycle at cb, s (TTFT + decode + think)")
    ap.add_argument("--need", default="1,2,3,4,5", help="the points whose problems stop it (exit 3), e.g. 2,3; the "
                    "other points' problems are NOTE lines (default all five)")
    ap.add_argument("--client", help="a client.jsonl whose run record gives the trace arguments")
    ap.add_argument("--self-test", action="store_true", help="the fluid model's self-test alone")
    a = ap.parse_args()
    self_test()
    if a.self_test:
        return 0
    if not (a.c and a.c > 0 and a.cap and a.cap >= 8 and a.cycle and a.cycle > 0):
        fail("give --c, --cap and --cycle, each above 0 (--cap at least 8)")
    need = sorted(set(int(j) for j in a.need.split(",") if j.isdigit()))
    if not need or need[0] < 1 or need[-1] > 5 or len(need) != len(a.need.split(",")):
        fail(f"--need names points 1 to 5, each once, comma-separated (got '{a.need}')")
    c, cap, L0 = a.c, a.cap, cr.REQUESTS_A_SESSION * a.cycle
    client = a.client or next(iter(sorted(glob.glob(CALIB_CLIENTS)) + sorted(glob.glob(MAIN_CLIENT))), None)
    if not client:
        fail("no client.jsonl for the trace arguments")
    n_req = requests_a_session(client)
    table = loads(n_req)
    print(f"client {client}: {len(n_req)} programs, {sum(n_req[:288]) / 288:.2f} requests a session over the first 288; "
          f"grid {min(table):.4f} to {max(table):.4f}")
    print(f"c {c:.6f} sessions a second (X_max {c * cr.REQUESTS_A_SESSION:.3f} requests a second), CAP {cap}, cycle "
          f"{a.cycle:.2f} s (L0 = 57.5 x cycle = {L0:.0f} s)")
    head = (f"{'m':>5} {'target':>7} {'rate':>7} {'tag':>4} {'K':>4} {'win':>4} {'arr/c':>6} {'off/c':>6} {'err %':>5}   "
            f"model first-full s / mean in service 900-3000 s: unified 1.0c, baselines 0.85c and 0.57c")
    print(f"\nthe middle point's candidates (3s = m x c):\n{head}")
    m_mid = m_nominal = None
    for m in M_GRID:
        rate, e = pick(m * c, table)
        models = {f: fill(rate, L0, f * c, cap) for f in FRACS}
        print(row(m, c, rate, e, table, models))
        if m_mid is None and fills_in_time(models[0.85][0]):
            m_mid = m
        if m_nominal is None and fills_in_time(fill(m * c, L0, 0.85 * c, cap)[0]):
            m_nominal = m
    if m_mid is None:
        m_mid = M_GRID[-1]
        print(f"no m up to {m_mid} has the 0.85c baseline fill every slot by {FILL_BY_S:,.0f} s: m_mid = {m_mid}, the "
              f"grid's top")
    else:
        print(f"m_mid = {m_mid}: the smallest m whose 0.85c baseline fills every slot by {FILL_BY_S:,.0f} s (model)")
    print(f"beside it, the model at the nominal rate m x c instead of the matched one (the research's estimates, "
          f"LOG.md:1685-1686) gives m_mid {m_nominal if m_nominal is not None else 'none up to 4.0'}")
    s = m_mid / 3
    print(f"\nthe five rates, s = m_mid / 3 = {s:.4f} c (point 3 the middle, point 2 the second):\n   {head}")
    five, problems, others = [], [], []
    for j in range(1, 6):
        rate, e = pick(j * s * c, table)
        models = {f: fill(rate, L0, f * c, cap) for f in FRACS}
        five.append((j, rate, e, models))
        k, win, _ = table[rate]
        notes = []
        found = [f"point {j} errs by {100 * e:.1f} %"] if e > MAX_ERR else []
        if win < MIN_WIN:
            found.append(f"point {j} has {win} window arrivals")
        elif win < FLAG_WIN:
            notes.append(f"<- {win} window arrivals, under {FLAG_WIN}")
        (problems if j in need else others).extend(found)
        if j == 1 and models[0.57][0] is not None:
            notes.append(f"<- the 0.57c baseline fills here at {secs(models[0.57][0])} s (model): the bottom may not tie")
        print(f"{j}: {row(j * s, c, rate, e, table, models)}{'  ' + '; '.join(notes) if notes else ''}")
    ks = {j: table[r][0] for j, r, _, _ in five}
    if any(ks[b] <= ks[a] for a, b in zip(need, need[1:])):
        problems.append(f"K does not rise strictly over points {','.join(map(str, need))} "
                        f"({', '.join(str(ks[j]) for j in need)})")
    elif any(ks[j + 1] <= ks[j] for j in range(1, 5)):
        others.append(f"K does not rise strictly over the five ({', '.join(str(ks[j]) for j in range(1, 6))})")
    print(f"GRID m_mid={m_mid:.2f} m_nominal={'none' if m_nominal is None else f'{m_nominal:.2f}'} s_over_c={s:.4f}")
    for j, rate, e, _ in five:
        k, win, _ = table[rate]
        print(f"RATE point={j} m={j * s:.4f} rate={rate:.4f} tag={tag(rate)} K={k} win={win} err={e:.3f}")
    for p in others:
        print(f"NOTE: {p} (not a point that --need {','.join(map(str, need))} names: no stop)")
    if problems:
        print(f"STOP: {'; '.join(problems)}")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
