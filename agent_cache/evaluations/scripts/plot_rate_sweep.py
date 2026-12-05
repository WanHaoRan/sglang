"""The arrival-rate sweep at one cap (EVAL_PLAN.md section 4.15.4): throughput, TTFT and the wait for a slot against the
arrival rate, one line per method. Needs matplotlib, which the sglang_hicache container has (run it there as the host
user, so the figures stay yours):

    docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl sglang_hicache python3 -B \
        /sgl-workspace/sglang/agent_cache/evaluations/scripts/plot_rate_sweep.py [--seed 0] [--partial] \
        [--window-lo 900] [--window-hi 3000] [--out evaluations/rate/figures]

Input: every point evaluations/rate/r*/14B_FreeInference/points/n48_s<seed> whose queue's methods are all in its
manifest, and only the runs its manifest lists; the points left out are printed with the methods they wait for.
--partial takes every point, for interim views: a method with no finished run at a rate leaves a gap in its line.
Writes in --out, relative to agent_cache/ or absolute (in the container an absolute path is the container's own: /tmp/x
stays inside it, for docker cp), and prints the CSV's rows as tables:
  rate_sweep_s<seed>.png, .pdf          three panels over the sessions arriving a second in the window: requests
                                        answered a second beside the offered line, mean TTFT (log scale), and the
                                        sessions waiting for a slot at the window's end. Right of a dotted line, not
                                        joined to the lines: the pilot cell's cap-48 runs (evaluations/headline/
                                        14B_FreeInference, seed 0: 144 sessions at 0.65 a second, run to completion)
                                        over their closed-loop windows (closed_loop.py's cell_rows, settle 240 s)
  rate_sweep_tokens_s<seed>.png, .pdf   Strata's form: mean TTFT (log scale) against output tokens a second, one
                                        marker per rate, joined in rate order
  rate_sweep_s<seed>.csv                every value drawn: a row a rate (kind "rate"), a row a run ("run"), a row a
                                        method for the pilot ("pilot", its closed-loop window's values only)
The figures have no footnote, as the cross-cap ones (plot_ttft_vs_cap.py, plot_queue_vs_cap.py): the CSV has every
value. --footnote adds one carrying the numbers and, under --partial, the runs still to come.
Per rate, over the window [lo, hi): the sessions arriving a second, from the client's seeded arrival times
(session_summary.arrivals with the point's SEED, RATE and K), and the offered requests a second, the trace's requests of
those sessions over the window's length (the i-th session to arrive plays the i-th program of load_trees' order). Per
run, over the requests sent in the window: requests answered a second and the mean sessions in service
(closed_loop.accounting), output tokens a second, the mean TTFT and its percentiles (cell_summary.q,
xs[min(n - 1, int(p * n))]), and when all slots were first in use (the first once-a-minute record with every slot
live, over the whole run; empty if never). A session's wait for a slot is its start minus its arrival, or the wall cap
(DURATION) minus its arrival if it never started, so their median over the sessions arriving in the window is a lower
bound once any never started; the sessions waiting at the window's end arrived before hi and had not started by hi.
A request still in flight when the client stops (it cancels them at the wall cap plus its grace) leaves no record, so
X and TTFT leave it out: unanswered_in_window counts those sent in the window, at most (a cut session whose request in
flight had no first token counts when that request can have been sent before hi), and a CHECK line names each run
with any.
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import closed_loop as cl  # noqa: E402
import plot_closed_loop as pcl  # noqa: E402
import plot_ttft_over_time as pto  # noqa: E402  (imports cell_summary and jit_vs_hicache, selects the Agg backend)
import plot_ttft_vs_cap as pvc  # noqa: E402
import session_summary as ss  # noqa: E402
from matplotlib import patheffects  # noqa: E402

cs, jv, plt = pto.cs, pto.jv, pto.plt
CELL, CAP = "14B_FreeInference", 48
# The reference far past saturation (EVAL_PLAN.md section 4.15): the pilot cell's cap-48 point, which has seed 0 only.
REFERENCE, REFERENCE_SEED = os.path.join("evaluations", "headline", CELL), 0
SETTLE_S = 240.0   # closed_loop.py's default --settle, behind the pilot cell's KNEE.md
PCTS = (0.5, 0.9, 0.95, 0.99)
# The client writes arrival_s to the millisecond; a larger gap means play ids do not follow the seeded arrivals.
ARRIVAL_TOL_S = 0.002
# The client's once-a-minute records (replay_programs.MONITOR_S): a start read from them is at most this late.
MINUTE_S = 60.0
FOOT_LINE_IN = 8 * 1.45 / 72   # one line of pto.footnote: 8 pt at a line spacing of 1.45
OFFERED_DASH, DOTTED = (0, (4, 2.5)), (0, (1, 2.5))
GAP_NOTE = ' ("-": no finished run)'
PANELS = (("answered_per_s", "Requests answered per second", "requests/s"),
          ("ttft_mean_s", "Mean time to first token (log scale)", "seconds"),
          ("waiting_at_window_end", "Sessions waiting for a slot at {hi}", "sessions"))
COLUMNS = ("kind", "seed", "rate", "K", "arrivals_per_s", "offered_req_per_s", "method", "window_from_s", "window_to_s",
           "requests", "unanswered_in_window", "answered_per_s", "out_tok_per_s", "ttft_mean_s", "ttft_p50_s",
           "ttft_p90_s", "ttft_p95_s", "ttft_p99_s", "in_service_mean", "all_slots_from_s", "arrived_in_window",
           "slot_wait_p50_s", "never_started", "waiting_at_window_end", "run")


def finished_runs(pd: str) -> dict:
    """{method: its client.jsonl} of the runs the point's manifest lists (a method's last line wins)."""
    runs, man = {}, os.path.join(pd, "manifest.txt")
    for line in open(man) if os.path.exists(man) else ():
        f = line.split()
        if len(f) >= 3:
            runs[f[0]] = os.path.join(cs.RES, f[1], f[2], "client.jsonl")
    return runs


def sweep_points(seed: int, partial: bool) -> list:
    """The points drawn, by rate: rate, folder, settings, K, finished runs and the methods not finished. Prints each
    point left out (or, with partial, drawn in part) and the methods it waits for."""
    out, found = [], glob.glob(os.path.join(cs.AC, "evaluations", "rate", "r*", CELL, "points", f"n{CAP}_s{seed}"))
    if not found:
        sys.exit(f"STOP: no point folder evaluations/rate/r*/{CELL}/points/n{CAP}_s{seed}")
    for pd in found:
        s, queue, runs = cs.settings(pd), cs.trees_of(pd), finished_runs(pd)
        missing = [m for m in queue if m not in runs]
        if missing:
            print(f"{'partial' if partial else 'left out'}: rate {s['RATE']} ({os.path.relpath(pd, cs.AC)}): "
                  f"{len(queue) - len(missing)} of {len(queue)} methods finished; waiting for {', '.join(missing)}")
            if not partial:
                continue
        ks = set(queue.values())
        if len(ks) != 1 or None in ks:
            sys.exit(f"STOP: {pd}/queue.txt gives its methods different --trees: {sorted(map(str, ks))}")
        out.append(dict(rate=float(s["RATE"]), pd=pd, s=s, k=ks.pop(), runs=runs, missing=missing))
    return sorted(out, key=lambda p: p["rate"])


def run_header(path: str) -> dict:
    """The client's "run" record, its first line: the replay's resolved arguments."""
    with open(path) as fh:
        for line in fh:
            if '"kind": "run"' in line or '"kind":"run"' in line:
                return json.loads(line)
    sys.exit(f"STOP: {path} has no run record")


def check_trace_pin(pd: str, trace: str) -> None:
    """Stop when the trace changed since the point's launch. inputs.sha256 names it by the launching shell's absolute
    path, the host's, which cs.check_pins cannot match in the container: the line is found by its path under
    agent_cache/ instead."""
    pins = os.path.join(pd, "inputs.sha256")
    if not os.path.exists(pins):
        return
    tail = "/" + os.path.relpath(trace, cs.AC)
    want = [w for w, name in (line.split(maxsplit=1) for line in open(pins)) if ("/" + name.strip()).endswith(tail)]
    if len(want) != 1:
        sys.exit(f"STOP: {pins} pins {tail[1:]} {len(want)} times, not once")
    with open(trace, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != want[0]:
            sys.exit(f"STOP: {trace} changed since {pd} was launched ({pins}); its request counts would not match")


def rate_values(p: dict, header: dict, lo: float, hi: float) -> dict:
    """The point's seeded arrival times, the sessions arriving in the window, and per second those and their requests.
    header is the "run" record of a run of this point or of another point: load_trees cuts one seeded order to --trees,
    so the points share its first K programs, and the i-th session to arrive plays the i-th of them."""
    s, k = p["s"], p["k"]
    args = dict(header["args"], trees=k)
    if (args["trace"], args["seed"], args["max_context"]) != (s["TRACE"], int(s["SEED"]), int(s["MAX_CONTEXT"])):
        sys.exit(f"STOP: {p['pd']}: settings.env and the client's arguments differ in the trace, seed or max context")
    trace = os.path.normpath(cs.host_trace(s["TRACE"]))
    cs.check_pins(p["pd"], trace)   # scripts/replay_programs.py and scripts/program_trace.py
    check_trace_pin(pd=p["pd"], trace=trace)
    # request_times is a dict in load_trees' order; cut 0: an arrival-mode session sends every request.
    n_req = [cs.to_send(ts, 0.0) for ts in cs.request_times({"args": args}).values()]
    arr = ss.arrivals(int(s["SEED"]), float(s["RATE"]), k)
    inside = [i for i, t in enumerate(arr) if lo <= t < hi]
    return dict(arr=arr, inside=inside, arrivals_per_s=round(len(inside) / (hi - lo), 4),
                offered_req_per_s=round(sum(n_req[i] for i in inside) / (hi - lo), 3))


def play_of(rid: str) -> int:
    """The session of a request id, <tag>-c<instance>-t<k>: a session has one stream, whose instance is its play id."""
    return int(rid.rsplit("-c", 1)[1].split("-t")[0])


def session_records(path: str, arr: list, duration: float) -> tuple:
    """({session: when it got a slot} for every session that started, and for each session the client's cancel cut,
    when its request then in flight was sent, as (seconds, exact)). A play id is its session's arrival rank (the slots
    go first come first served). The play record has the start; a cut session (a request in flight at the wall cap plus
    grace) has none: its first request's send time stands in (sent at the start: within 21 ms of it in the runs
    checked), else the first once-a-minute record counting it among the started (at most a minute late). Its request in
    flight was sent when its first token's record says, else (not exact) after its last request ended, or its start."""
    starts, first_send, counted, started = {}, {}, [], None
    recorded, ended, first_tokens = set(), {}, {}
    with open(path) as fh:
        for line in fh:
            d = json.loads(line)
            kind = d.get("kind")
            if kind == "play":
                if abs(d["arrival_s"] - arr[d["play"]]) > ARRIVAL_TOL_S:
                    sys.exit(f"STOP: {path}: play {d['play']} arrived at {d['arrival_s']} s, not at the seeded "
                             f"{arr[d['play']]:.3f} s")
                starts[d["play"]] = d["start"]
            elif kind == "req":
                recorded.add(d["rid"])   # any phase: a first_token record with no req record was cut in flight
                if d.get("phase") != "profile":
                    continue
                if d["stream"] != 0:
                    sys.exit(f"STOP: {path}: session {d['play']} has a second stream; the cut count assumes one")
                ended[d["play"]] = max(ended.get(d["play"], 0.0), d["t_send"] + (d.get("latency") or 0.0))
                if d["k"] == 0:
                    first_send[d["play"]] = d["t_send"]
            elif kind == "first_token":
                first_tokens[d["rid"]] = d["t_send"]
            elif kind == "lanes":
                counted.append((d["t"], d["plays"]))
            elif kind == "summary":
                started = d["plays"]
    if started is None:
        sys.exit(f"STOP: {path} has no summary record, so which sessions started is unknown")
    for rid, t in first_tokens.items():
        if rid.endswith("-t0"):   # session_summary.py's first requests
            first_send.setdefault(play_of(rid), t)
    cut = [i for i in range(started) if i not in starts]
    for i in cut:
        starts[i] = first_send.get(i, next((t for t, n in counted if n > i), duration))
    flying = {play_of(rid): t for rid, t in first_tokens.items() if rid not in recorded}
    return starts, [(flying[i], True) if i in flying else (ended.get(i, starts[i] - MINUTE_S), False) for i in cut]


def run_row(path: str, v: dict, lo: float, hi: float, s: dict) -> dict:
    """One run over the window: what it answered, its TTFT, its sessions in service and its waits for a slot."""
    cap, duration = int(s["CAP"]), float(s["DURATION"])
    a = run_header(path)["args"]
    want = (len(v["arr"]), float(s["RATE"]), cap, duration)
    if (a["trees"], a["arrival_rate"], a["max_active"], a["duration"]) != want:
        sys.exit(f"STOP: {path} ran with --trees {a['trees']}, rate {a['arrival_rate']}, cap {a['max_active']} and "
                 f"wall cap {a['duration']}, not its point's settings.env")
    reqs, lanes = cl.read_client(path)
    w = [r for r in reqs if lo <= r[0] < hi]   # accounting's requests: answered, counted by send time
    if not w or not any(lo <= x[0] <= hi for x in lanes):
        sys.exit(f"STOP: {path} has no answered request or no once-a-minute record in {lo:g}-{hi:g} s; widen the "
                 f"window")
    acc = cl.accounting(reqs=reqs, lanes=lanes, lo=lo, hi=hi, n_slots=None)
    ttft = [r[1] for r in w]
    full = [t for t, live, _f, _t in lanes if live >= cap]
    arr = v["arr"]
    starts, in_flight = session_records(path=path, arr=arr, duration=duration)
    waits = [starts.get(i, duration) - arr[i] for i in v["inside"]]
    return dict(window_from_s=lo, window_to_s=hi, requests=acc["requests"],
                unanswered_in_window=sum(t < hi and (lo <= t or not exact) for t, exact in in_flight),
                answered_per_s=acc["x_per_s"],
                out_tok_per_s=round(sum(r[5] for r in w) / (hi - lo), 1), ttft_mean_s=round(st.mean(ttft), 3),
                **{f"ttft_p{round(100 * p)}_s": cs.q(ttft, p) for p in PCTS}, in_service_mean=acc["live"],
                all_slots_from_s=round(min(full)) if full else "", arrived_in_window=len(waits),
                slot_wait_p50_s=round(cs.q(waits, 0.5), 1) if waits else "",
                never_started=sum(i not in starts for i in v["inside"]),
                waiting_at_window_end=sum(t < hi and starts.get(i, math.inf) > hi for i, t in enumerate(arr)))


def pilot_rows() -> tuple:
    """(a row per method: the pilot cell's closed-loop window at cap 48, from closed_loop.cell_rows; its settings)."""
    cell = os.path.join(cs.AC, REFERENCE)
    pd = os.path.join(cell, "points", f"n{CAP}_s{REFERENCE_SEED}")
    s, k = cs.settings(pd), max(cs.trees_of(pd).values())
    rows = [dict(kind="pilot", seed=REFERENCE_SEED, rate=float(s["RATE"]), K=k, method=r["method"],
                 window_from_s=r["window_from_s"], window_to_s=r["window_to_s"], requests=r["requests"],
                 answered_per_s=r["x_per_s"], ttft_mean_s=r["ttft_s"], in_service_mean=r["live"],
                 run=os.path.relpath(pd, cs.AC))
            for r in cl.cell_rows(cell=cell, seed=REFERENCE_SEED, settle=SETTLE_S) if r["cap"] == CAP]
    return rows, s


def print_tables(rates: list, rows: list) -> None:
    f = lambda r, key, d: "-" if r.get(key, "") == "" else f"{r[key]:.{d}f}"
    print(f"{'rate':>6} {'K':>4} {'arrive /s':>9} {'offered req/s':>13}")
    for r in rates:
        print(f"{r['rate']:6.3f} {r['K']:4d} {r['arrivals_per_s']:9.4f} {r['offered_req_per_s']:13.2f}")
    print(f"\n{'kind':5} {'rate':>5} {'method':17} {'requests':>8} {'unans':>5} {'X /s':>6} {'out tok/s':>9} "
          f"{'TTFT mean':>9} {'p50':>7} {'p90':>7} {'p95':>7} {'p99':>8} {'live':>5} {'full s':>6} {'arrived':>7} "
          f"{'wait p50':>8} {'never':>5} {'waiting':>7}")
    for r in rows:
        print(f"{r['kind']:5} {r['rate']:5.3f} {r['method']:17} {r['requests']:8d} "
              f"{f(r, 'unanswered_in_window', 0):>5} {f(r, 'answered_per_s', 3):>6} "
              f"{f(r, 'out_tok_per_s', 0):>9} {f(r, 'ttft_mean_s', 3):>9} {f(r, 'ttft_p50_s', 3):>7} "
              f"{f(r, 'ttft_p90_s', 3):>7} {f(r, 'ttft_p95_s', 3):>7} {f(r, 'ttft_p99_s', 3):>8} "
              f"{f(r, 'in_service_mean', 1):>5} {f(r, 'all_slots_from_s', 0):>6} {f(r, 'arrived_in_window', 0):>7} "
              f"{f(r, 'slot_wait_p50_s', 1):>8} {f(r, 'never_started', 0):>5} {f(r, 'waiting_at_window_end', 0):>7}")
    for r in rows:
        if r.get("unanswered_in_window"):
            print(f"CHECK: {r['run']}: up to {r['unanswered_in_window']} requests sent in the window had no reply when "
                  f"the client stopped; its X, TTFT and output tokens leave them out")


# ----------------------------------------------------------------------------- figures
def legend_entries(ax, rows: list) -> None:
    """A legend entry per method drawn anywhere (the pilot has all of them), in plot_ttft_over_time.py's order."""
    for m, label, _short, color in pto.METHODS:
        if any(r["method"] == m for r in rows):
            ax.plot([], [], color=color, lw=1.8, marker=pvc.MARKERS.get(m, "o"), ms=6.5, mfc=color, mec=jv.SURFACE,
                    mew=1.0, label=label)


def method_lines(ax, rows: list, rates: list, x_key: str, y_key: str) -> list:
    """A line per method through its runs in rate order, broken where it has no finished run; the values drawn."""
    values = []
    for m, _label, _short, color in pto.METHODS:
        by = {r["rate"]: r for r in rows if r["method"] == m}
        if not by:
            continue
        pts = [(by[x][x_key], by[x][y_key]) if x in by else (math.nan, math.nan) for x in rates]
        ax.plot(*zip(*pts), color=color, lw=1.8, marker=pvc.MARKERS.get(m, "o"), ms=6.5, mfc=color, mec=jv.SURFACE,
                mew=1.0, solid_capstyle="round", zorder=3 if m == pto.OURS else 2)
        values += [r[y_key] for r in by.values()]
    return values


def pilot_markers(ax, pilot: list, key: str, x: float, step: float) -> list:
    """The pilot's value per method, hollow and unjoined, side by side around x (step apart, in the legend's order) so
    none hides another; the values drawn."""
    drawn = [m for m in pto.METHODS if any(r["method"] == m[0] for r in pilot)]
    for i, (m, _label, _short, color) in enumerate(drawn):
        for r in (r for r in pilot if r["method"] == m):
            ax.plot([x + (i - (len(drawn) - 1) / 2) * step], [r[key]], ls="none", marker=pvc.MARKERS.get(m, "o"),
                    ms=6.5, mfc=jv.SURFACE, mec=color, mew=1.6, zorder=3 if m == pto.OURS else 2)
    return [r[key] for r in pilot]


def rate_labels(ax, rows: list) -> None:
    """Each of our markers' arrivals a second, set off from the marker away from its neighbours on our line, so the
    label stays off the line, and beside the marker where below it would cross the x axis; call it once the figure's
    layout is final, since both are measured on it."""
    ours = [r for r in rows if r["method"] == pto.OURS]
    if not ours:
        return
    renderer = ax.figure.canvas.get_renderer()
    bottom = ax.get_window_extent(renderer).y0
    pts = ax.transData.transform([(r["out_tok_per_s"], r["ttft_mean_s"]) for r in ours])
    halo = [patheffects.withStroke(linewidth=2.4, foreground=jv.SURFACE)]
    for i, r in enumerate(ours):
        away = [0.0, 0.0]
        for j in (i - 1, i + 1):
            if 0 <= j < len(pts):
                d = pts[i] - pts[j]
                away = [a + c / (math.hypot(*d) or 1.0) for a, c in zip(away, d)]
        n = math.hypot(*away)
        ux, uy = (away[0] / n, away[1] / n) if n > 1e-6 else (1.0, 0.0)
        ha = "left" if ux >= -0.3 else "right"
        label = ax.annotate(f"{r['arrivals_per_s']:.3f}", (r["out_tok_per_s"], r["ttft_mean_s"]),
                            xytext=(9 * ux, 9 * uy), textcoords="offset points", ha=ha,
                            va="bottom" if uy > 0.3 else "top" if uy < -0.3 else "center", fontsize=8, color=jv.INK2,
                            path_effects=halo, zorder=6)
        if label.get_window_extent(renderer).y0 < bottom:
            label.xyann = (9 if ha == "left" else -9, 0)
            label.set_verticalalignment("center")


def fit_height(fig, ax, width: float, plot_in: float, below_in: float, lines: int) -> dict:
    """Size the figure for its footnote's lines; the subplots_adjust top and bottom that keep the header (its legend in
    pto.header's rows of three, from ax) above the panels, and the x axis and footnote below them."""
    h = plot_in + FOOT_LINE_IN * lines
    fig.set_size_inches(width, h)
    legend_rows = -(-len(ax.get_legend_handles_labels()[0]) // 3)
    return dict(top=0.958 - (0.35 + 0.25 * legend_rows) / h, bottom=(0.012 * h + FOOT_LINE_IN * lines + below_in) / h)


def save(fig, base: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(f"{base}.{ext}", dpi=180, facecolor=jv.SURFACE)
    plt.close(fig)


def draw_sweep(rates: list, rows: list, pilot: list, hi: float, titles: list, foot: list, base: str) -> None:
    xs, keys = [r["arrivals_per_s"] for r in rates], [r["rate"] for r in rates]
    span = (max(xs) - min(xs)) or 0.05
    # The pilot's five markers sit 0.07 of the span apart, the diamond's width here, right of a dotted line.
    x_sep, x_pilot, step = max(xs) + 0.16 * span, max(xs) + 0.38 * span, 0.07 * span
    fig, axes = plt.subplots(1, len(PANELS), figsize=(12.0, 4.6), facecolor=jv.SURFACE)
    legend_entries(axes[0], rows + pilot)
    for ax, (key, title, unit) in zip(axes, PANELS):
        jv.style(ax, title.format(hi=f"{hi:,.0f}{pto.NB}s"), unit)
        values = method_lines(ax=ax, rows=rows, rates=keys, x_key="arrivals_per_s", y_key=key)
        ticks, labels = list(xs), [f"{x:.3f}" for x in xs]
        if key == "answered_per_s":
            offered = [r["offered_req_per_s"] for r in rates]
            ax.plot(xs, offered, color=jv.INK2, lw=1.3, ls=OFFERED_DASH, marker="o", ms=2.8, zorder=1,
                    label="Offered: the requests of the sessions arriving, a second")
            values += offered
        right = max(xs) + 0.1 * span
        # No pilot marker for the slot queue: the pilot's sessions all arrive in its first minutes, not at a rate.
        if key != "waiting_at_window_end" and pilot:
            values += pilot_markers(ax=ax, pilot=pilot, key=key, x=x_pilot, step=step)
            ax.axvline(x_sep, color=jv.AXIS, lw=1.0, ls=DOTTED, zorder=1)
            ticks.append(x_pilot)
            labels.append("pilot\nslots full")   # not its rate: no session arrives in the pilot's windows
            right = x_pilot + 0.2 * span
        if key == "ttft_mean_s":
            pto.log_axis(ax, values)
        else:
            top = 1.08 * max(values + [1])
            ax.set_ylim(-pcl.BELOW_ZERO * top, top)
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
        ax.set_xlim(min(xs) - 0.1 * span, right)
        ax.set_xlabel("sessions arriving per second in the window", color=jv.INK2)
    fig.align_xlabels(axes)
    pto.header(fig, axes[0], titles, x=0.055)
    lines = pto.footnote(fig, 0.055, foot) if foot else 0
    fig.subplots_adjust(**fit_height(fig, axes[0], width=12.0, plot_in=4.6, below_in=0.68, lines=lines), left=0.055,
                        right=0.985, wspace=0.26)
    save(fig, base)


def draw_tokens(rates: list, rows: list, titles: list, foot: list, base: str) -> None:
    # plot_ttft_over_time's width: the narrowest at which a title keeps the benchmark, the cap and what is drawn.
    fig, ax = plt.subplots(figsize=(8.6, 4.8), facecolor=jv.SURFACE)
    jv.style(ax, "Mean time to first token (log scale) by output tokens a second", "seconds")
    legend_entries(ax, rows)
    values = method_lines(ax=ax, rows=rows, rates=[r["rate"] for r in rates], x_key="out_tok_per_s",
                          y_key="ttft_mean_s")
    pto.log_axis(ax, values)
    ax.set_xlim(0, 1.15 * max(r["out_tok_per_s"] for r in rows))   # room for a label right of the last marker
    ax.set_xlabel("output tokens per second (requests sent in the window)", color=jv.INK2)
    pto.header(fig, ax, titles, x=0.085)
    lines = pto.footnote(fig, 0.085, foot) if foot else 0
    fig.subplots_adjust(**fit_height(fig, ax, width=8.6, plot_in=4.8, below_in=0.55, lines=lines), left=0.085,
                        right=0.975)
    rate_labels(ax, rows)
    save(fig, base)


# ----------------------------------------------------------------------------- footnotes
def secs(v) -> str:
    return "-" if v == "" else f"{v:,.0f}" if v >= 100 else f"{v:.1f}" if v >= 10 else f"{v:.2f}"


def by_method(rows: list, rates: list, key: str, fmt) -> str:
    """Per method in the legend's order: its values at the rates in order, "-" where it has no finished run."""
    parts = []
    for m, _label, short, _color in pto.METHODS:
        by = {r["rate"]: r[key] for r in rows if r["method"] == m}
        if by:
            parts.append(f"{short} " + ", ".join(fmt(by[x]) if x in by else "-" for x in rates))
    return "; ".join(parts)


def interim_note(rates: list, rows: list) -> str:
    """With runs still to come: how many finished, and the rates each method lacks (methods lacking the same rates
    named together); empty once every run finished."""
    missing = sum(len(r["missing"]) for r in rates)
    if not missing:
        return ""
    every, groups = [r["s"]["RATE"] for r in rates], {}
    for m, _label, short, _color in pto.METHODS:
        at = [r["s"]["RATE"] for r in rates if m in r["missing"]]
        if at:
            groups.setdefault(tuple(at), []).append(short)
    to_come = "; ".join(f"{pto.listing(names)} at {'every rate' if list(at) == every else pto.listing(list(at))}"
                        for at, names in groups.items())
    return f"Interim: {len(rows)} of {len(rows) + missing} runs finished; to come: {to_come}. "


def sweep_paragraphs(rates: list, rows: list, pilot: list, pilot_s: dict, lo: float, hi: float, seed: int) -> list:
    s = rates[0]["s"]
    keys, cap, wall = [r["rate"] for r in rates], int(s["CAP"]), float(s["DURATION"])
    at = lambda key, fmt: by_method(rows=rows, rates=keys, key=key, fmt=fmt)
    gaps = GAP_NOTE if any(r["missing"] for r in rates) else ""
    first = (f"Over the requests each run sent from {lo:,.0f} to {hi:,.0f}{pto.NB}s, values at the rates in order"
             f"{gaps}. Requests answered a second: {at('answered_per_s', lambda v: f'{v:.2f}')}. "
             f"Mean TTFT in seconds: {at('ttft_mean_s', secs)}. Sessions waiting for a slot at {hi:,.0f}{pto.NB}s: "
             f"{at('waiting_at_window_end', str)}. Median wait for a slot of the sessions arriving in the window, in "
             f"seconds: {at('slot_wait_p50_s', secs)}; of them never started: {at('never_started', str)} (each counted "
             f"as waiting until the wall cap, so a median with any is a lower bound).")
    second = (f"x: the sessions arriving in the window a second, from the client's seeded arrival times: "
              f"{pto.listing([r['arrivals_per_s'] for r in rates], lambda v: f'{v:.4f}')} at nominal rates "
              f"{pto.listing([r['s']['RATE'] for r in rates])}, of {pto.listing([r['K'] for r in rates])} sessions "
              f"arriving before the {wall / 3600:g}{pto.NB}h wall cap. Offered: the trace's requests of those sessions "
              f"over the window's length, {pto.listing([r['offered_req_per_s'] for r in rates], lambda v: f'{v:.2f}')} "
              f"a second. At most {cap} sessions in service; all {cap} slots first in use, by minute: "
              f"{at('all_slots_from_s', lambda v: 'never' if v == '' else f'{v / 60:.0f}')}.")
    paragraphs = [first, second]
    if pilot:
        pw = float(pilot_s["DURATION"])
        paragraphs.append(
            f"Right of the dotted line, hollow and side by side in the legend's order: the pilot cell's cap-{cap} "
            f"runs, {pilot[0]['K']} sessions arriving at {pilot[0]['rate']:g} a second and run to completion (a "
            f"{pw / 3600:g}{pto.NB}h wall cap), over the stretch with all {cap} slots in use from "
            f"{SETTLE_S:.0f}{pto.NB}s after they filled (closed_loop.py): requests answered a second "
            f"{pto.listing([r['answered_per_s'] for r in pilot], lambda v: f'{v:.2f}')} and mean TTFT "
            f"{pto.listing([r['ttft_mean_s'] for r in pilot], secs)}{pto.NB}s, methods in the legend's order.")
    paragraphs.append(interim_note(rates=rates, rows=rows)
                      + f"One run each (seed {seed}); where lines coincide, ours is drawn on top.")
    return paragraphs


def tokens_paragraphs(rates: list, rows: list, lo: float, hi: float, seed: int, model: str, bench: str) -> list:
    s, keys = rates[0]["s"], [r["rate"] for r in rates]
    at = lambda key, fmt: by_method(rows=rows, rates=keys, key=key, fmt=fmt)
    gaps = any(r["missing"] for r in rates)
    breaks = "; a line breaks at a rate with no finished run" if gaps else ""
    first = (f"{model} on {bench}: sessions arriving at nominal rates {pto.listing([r['s']['RATE'] for r in rates])} "
             f"a second until the {float(s['DURATION']) / 3600:g}{pto.NB}h wall cap, at most {s['CAP']} in service. "
             f"One marker per rate, joined in rate order{breaks}; the numbers by our markers are the sessions arriving "
             f"in the window a second. Output tokens a second over the requests sent from {lo:,.0f} to "
             f"{hi:,.0f}{pto.NB}s, at the rates in order{GAP_NOTE if gaps else ''}: "
             f"{at('out_tok_per_s', lambda v: f'{v:,.0f}')}. The mean TTFT is rate_sweep_s{seed}'s middle panel.")
    second = (f"TTFT leaves out the wait for a slot. Median wait of the sessions arriving in the window, in seconds: "
              f"{at('slot_wait_p50_s', secs)}; of them never started: {at('never_started', str)} (each counted as "
              f"waiting until the wall cap, so a median with any is a lower bound). The sessions waiting for a slot at "
              f"{hi:,.0f}{pto.NB}s are rate_sweep_s{seed}'s right panel.")
    return [first, second, interim_note(rates=rates, rows=rows)
            + f"One run each (seed {seed}); where lines coincide, ours is drawn on top."]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--partial", action="store_true", help="also take points with fewer finished methods")
    ap.add_argument("--window-lo", type=float, default=900.0, help="the window's start, seconds since the client began")
    ap.add_argument("--window-hi", type=float, default=3000.0, help="the window's end")
    ap.add_argument("--out", default=os.path.join("evaluations", "rate", "figures"),
                    help="the output folder, absolute or relative to agent_cache/")
    ap.add_argument("--footnote", action="store_true", help="add a footnote carrying the numbers to each figure")
    a = ap.parse_args()
    lo, hi = a.window_lo, a.window_hi
    out = a.out if os.path.isabs(a.out) else os.path.join(cs.AC, a.out)
    try:   # before the reading, so a folder this side cannot reach (a host path in the container) stops at once
        os.makedirs(out, exist_ok=True)
    except OSError as e:
        sys.exit(f"STOP: cannot create --out {out} here ({e.strerror}); give it relative to agent_cache/")
    points = sweep_points(seed=a.seed, partial=a.partial)
    if not points:
        sys.exit(f"STOP: no point of seed {a.seed} has every method done; try --partial")
    if not 0 <= lo < hi <= min(float(p["s"]["DURATION"]) for p in points):
        sys.exit(f"STOP: the window {lo:g}-{hi:g} s is not inside every point's wall cap")
    unknown = sorted({m for p in points for m in p["runs"]} - {m[0] for m in pto.METHODS})
    if unknown:
        sys.exit(f"STOP: no colour for {unknown}; add them to plot_ttft_over_time.METHODS")
    any_run = next((path for p in points for path in p["runs"].values()), None)
    if any_run is None:
        sys.exit(f"STOP: no point of seed {a.seed} has a finished run")
    rates, rows = [], []
    for p in points:
        own = next(iter(p["runs"].values()), any_run)
        v = rate_values(p=p, header=run_header(own), lo=lo, hi=hi)
        rate = dict(kind="rate", seed=a.seed, rate=p["rate"], K=p["k"], arrivals_per_s=v["arrivals_per_s"],
                    offered_req_per_s=v["offered_req_per_s"])
        rates.append(dict(rate, s=p["s"], missing=p["missing"]))
        for m in [m[0] for m in pto.METHODS if m[0] in p["runs"]]:
            path = p["runs"][m]
            rows.append(dict(rate, kind="run", method=m, **run_row(path=path, v=v, lo=lo, hi=hi, s=p["s"]),
                             run=os.path.relpath(os.path.dirname(path), cs.AC)))
    pilot, pilot_s = pilot_rows()
    print_tables(rates=rates, rows=rows + pilot)

    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": jv.AXIS, "xtick.color": jv.INK2, "ytick.color": jv.INK2,
                         "axes.labelcolor": jv.INK2, "pdf.fonttype": 42})
    s = points[0]["s"]
    model = pto.env(os.path.join(cs.AC, s["MODEL_PROFILE"]))["MODEL"].split("/")[-1]
    bench = pto.BENCHMARKS.get(os.path.basename(s["TRACE"]).split(".")[0], s["TRACE"])
    note = " (interim)" if any(r["missing"] for r in rates) else ""
    base = os.path.join(out, f"rate_sweep_s{a.seed}")
    draw_sweep(rates=rates, rows=rows, pilot=pilot, hi=hi, base=base,
               foot=sweep_paragraphs(rates=rates, rows=rows, pilot=pilot, pilot_s=pilot_s, lo=lo, hi=hi, seed=a.seed)
               if a.footnote else [],
               titles=[f"{model}, {bench}, at most {CAP} sessions in service: throughput, TTFT and the wait for a slot "
                       f"by arrival rate{note}",
                       f"{model}, {bench}, {CAP} slots: throughput, TTFT and the wait for a slot by arrival rate{note}",
                       f"{model}, {bench}, {CAP} slots: by arrival rate{note}"])
    draw_tokens(rates=rates, rows=rows, base=os.path.join(out, f"rate_sweep_tokens_s{a.seed}"),
                foot=tokens_paragraphs(rates=rates, rows=rows, lo=lo, hi=hi, seed=a.seed, model=model, bench=bench)
                if a.footnote else [],
                titles=[f"{model}, {bench}, {CAP} slots: TTFT by output tokens/s{note}",
                        f"{model}, {bench}: TTFT by output tokens/s{note}", f"{model}, {bench}, {CAP} slots{note}",
                        f"{model}, {bench}{note}"])
    with open(f"{base}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(rates + rows + pilot)
    print(f"\nrates {pto.listing([r['s']['RATE'] for r in rates])}; wrote {base}.png, .pdf and .csv and "
          f"{os.path.join(out, f'rate_sweep_tokens_s{a.seed}')}.png and .pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
