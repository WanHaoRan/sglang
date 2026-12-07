"""Time to finish a session by arrival rate (EVAL_PLAN.md section 4.15): plot_rate_ttft.py's figure for sessions, not
requests. CPU only. It needs matplotlib, which the sglang_hicache container has (run it there as the host user, so the
figures stay yours), and it reads the trace for each session's request count (cell_summary.request_times):

    docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl -w /sgl-workspace/sglang/agent_cache sglang_hicache \
        python3 -B evaluations/scripts/plot_rate_session_time.py [--seed 0] [--partial] [--window-lo 900] \
        [--window-hi 3000] [--out evaluations/rate/figures_14B] [--cell 14B_FreeInference] [--cap 48]

--cell and --cap name another sweep under evaluations/rate/r*/<cell>/points/n<cap>_s<seed>. --out is by default its
own folder, evaluations/rate/figures_<model> (plot_rate_sweep.figures_dir), since the file names carry no cell.

Left panel: a session's time to finish runs from its arrival (the client's seeded arrival time) to its last reply, the
wait for one of the cap's slots included: a job's completion time. The sessions are those that arrived in the window,
as for plot_rate_sweep.py's wait for a slot, and every method is scored on the same sessions. The client stops at the
wall cap (DURATION), so a session still waiting or in service then has no finish time; it counts until the wall cap,
as plot_rate_sweep.py counts a session that never started, and a session whose last reply came after the wall cap
counts until it too. So every mean is a lower bound, at most the dashed line: the value if no session finished, the
mean of the wall cap minus the arrival. Where fewer than half the sessions finished the marker is hollow: the value is
then mostly the wall cap, and the true mean, unknown, is larger. From 0.075 sessions a second on the 14B more sessions
arrive than any method finishes, so the true mean grows with the run's length and has no steady value to measure.
A mean over the finished sessions alone is not drawn: it compares different sessions for each method (the few a slow
method finished are its earliest arrivals) and has no value for a method that finished none.
Right panel: sessions finished per hour, those (whatever their arrival) whose last reply came in the window, beside
the sessions arriving per hour; it separates the methods where the left panel's lower bounds cannot. A session counts
as finished once every request its trace has was answered; a session dropped at the wall cap with requests unsent did
not finish.
The figure always has a footnote, unlike plot_rate_ttft.py's: without it the left panel reads as the true mean.

Writes <out>/session_time_vs_rate_s<seed>.png, .pdf and .csv, and prints the CSV's rows (a row per run drawn): the
window's sessions and those finished by the wall cap; the mean time to finish, the dashed line's value, and the mean's
two parts, the wait for a slot and the time in service, each counted until the wall cap (a session that never started
adds no time in service); the median, written only where the unfinished sessions cannot move it (each of them had more
time before the wall cap than the median); the mean over the finished sessions alone, for reference; and the sessions
finished in the window. Even with no time in service a few sessions cannot finish: their recorded think gaps (capped
at GAP_CAP) outlast the time left before the wall cap (on the 14B at 0.025: four of the window's sessions, the same for
every method).
The points and runs are plot_rate_sweep.py's (sweep_points, and its pin checks of the trace and the client): a point
counts once every method of its queue is in its manifest; --partial also takes a point with fewer finished methods.
"""
import argparse
import csv
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_closed_loop as pcl  # noqa: E402
import plot_rate_sweep as prs  # noqa: E402  (imports the style helpers, selects the Agg backend)
import plot_rate_ttft as prt  # noqa: E402

cs, jv, plt, pto, pvc, ss = prs.cs, prs.jv, prs.plt, prs.pto, prs.pvc, prs.ss
HOUR_S = 3600.0
HOLLOW_BELOW_PCT = 50.0   # arbitrary: under half finished, the capped mean is mostly the wall cap
WIDTH_IN, PLOT_IN, LEFT = 12.0, 4.8, 0.06   # plot_rate_sweep.draw_sweep's width, for two panels and a footnote
COLUMNS = ("seed", "rate", "arrivals_per_s", "arriving_per_h", "K", "method", "window_from_s", "window_to_s",
           "wall_cap_s", "sessions_arrived", "sessions_finished", "finished_pct", "finish_mean_s", "no_finish_s",
           "slot_wait_to_cap_mean_s", "in_service_to_cap_mean_s", "finish_p50_s", "finish_mean_of_finished_s",
           "finished_in_window", "finished_per_h", "never_started", "run")


def check_run(path: str, k: int, s: dict) -> None:
    """plot_rate_sweep.run_row's check: the client ran with its point's sessions, rate, cap and wall cap."""
    a = prs.run_header(path)["args"]
    want = (k, float(s["RATE"]), int(s["CAP"]), float(s["DURATION"]))
    if (a["trees"], a["arrival_rate"], a["max_active"], a["duration"]) != want:
        sys.exit(f"STOP: {path} ran with --trees {a['trees']}, rate {a['arrival_rate']}, cap {a['max_active']} and "
                 f"wall cap {a['duration']}, not its point's settings.env")


def exact_median(finish: dict, inside: list, arr: list, wall: float):
    """The median time to finish of the window's sessions, unfinished ones ranked last; None unless that ranking is
    known to hold, i.e. every unfinished session had more time before the wall cap than the median."""
    v = cs.q(xs=[finish.get(i, math.inf) for i in inside], p=0.5)
    left = [wall - arr[i] for i in inside if i not in finish]
    return v if v < math.inf and all(v <= t for t in left) else None


def session_values(path: str, arr: list, inside: list, k: int, wall: float, lo: float, hi: float) -> dict:
    """One run: its window's sessions (how many finished by the wall cap, and their time from arrival, split into the
    wait for a slot and the time in service, each counted until the wall cap), and the sessions it finished in the
    window, whatever their arrival."""
    starts, _in_flight = prs.session_records(path=path, arr=arr, duration=wall)
    _first, end, _later, _stop = ss.sessions(path=path, k=k)
    finish = {i: end[i] - arr[i] for i in inside if end.get(i, math.inf) <= wall}
    capped = [finish.get(i, wall - arr[i]) for i in inside]
    wait = [min(starts.get(i, wall), wall) - arr[i] for i in inside]
    p50 = exact_median(finish=finish, inside=inside, arr=arr, wall=wall)
    in_window = sum(lo <= t < hi for t in end.values())
    return dict(wall_cap_s=wall, sessions_arrived=len(inside), sessions_finished=len(finish),
                finished_pct=round(100.0 * len(finish) / len(inside), 1), finish_mean_s=round(st.mean(capped), 1),
                slot_wait_to_cap_mean_s=round(st.mean(wait), 1),
                in_service_to_cap_mean_s=round(st.mean(c - w for c, w in zip(capped, wait)), 1),
                finish_p50_s="" if p50 is None else round(p50, 1),
                finish_mean_of_finished_s=round(st.mean(finish.values()), 1) if finish else "",
                finished_in_window=in_window, finished_per_h=round(HOUR_S * in_window / (hi - lo), 1),
                never_started=sum(i not in starts for i in inside))


def sweep_rows(points: list, lo: float, hi: float) -> tuple:
    """(a row per rate drawn, a row per finished run). The window's sessions and the pin checks are
    plot_rate_sweep.rate_values'."""
    rates, rows = [], []
    for p in (p for p in points if p["runs"]):
        s, wall = p["s"], float(p["s"]["DURATION"])
        methods = [m[0] for m in pto.METHODS if m[0] in p["runs"]]
        rv = prs.rate_values(p=p, header=prs.run_header(p["runs"][methods[0]]), lo=lo, hi=hi)
        arr, inside = rv["arr"], rv["inside"]
        if not inside:
            sys.exit(f"STOP: {p['pd']}: no session arrived in the window {lo:g}-{hi:g} s; widen it")
        rate = dict(seed=int(s["SEED"]), rate=p["rate"], K=p["k"], arrivals_per_s=rv["arrivals_per_s"],
                    arriving_per_h=round(HOUR_S * len(inside) / (hi - lo), 1), window_from_s=lo, window_to_s=hi,
                    no_finish_s=round(st.mean(wall - arr[i] for i in inside), 1))
        rates.append(dict(rate, s=s, missing=p["missing"]))
        for m in methods:
            path = p["runs"][m]
            check_run(path=path, k=p["k"], s=s)
            v = session_values(path=path, arr=arr, inside=inside, k=p["k"], wall=wall, lo=lo, hi=hi)
            rows.append(dict(rate, method=m, **v, run=os.path.relpath(os.path.dirname(path), cs.AC)))
    return rates, rows


def method_lines(ax, rows: list, rates: list, key: str, hollow) -> list:
    """plot_rate_sweep.method_lines' lines, with a hollow marker where hollow(row) holds; the values drawn."""
    values = []
    for m, _label, _short, color in pto.METHODS:
        by = {r["rate"]: r for r in rows if r["method"] == m}
        if not by:
            continue
        z = 3 if m == pto.OURS else 2
        ax.plot(rates, [by[x][key] if x in by else math.nan for x in rates], color=color, lw=1.8,
                solid_capstyle="round", zorder=z)
        for x, r in by.items():
            h = hollow(r)
            ax.plot([x], [r[key]], ls="none", marker=pvc.MARKERS.get(m, "o"), ms=6.5, mfc=jv.SURFACE if h else color,
                    mec=color if h else jv.SURFACE, mew=1.6 if h else 1.0, zorder=z)
        values += [r[key] for r in by.values()]
    return values


def reference_line(ax, rates: list, key: str, label) -> list:
    """A rate's value shared by every method, drawn grey and dashed."""
    xs, ys = [r["rate"] for r in rates], [r[key] for r in rates]
    ax.plot(xs, ys, color=jv.INK2, lw=1.3, ls=prs.OFFERED_DASH, marker="o", ms=2.8, zorder=1, label=label)
    return ys


def draw(rates: list, rows: list, panels: list, titles: list, foot: list, base: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, PLOT_IN), facecolor=jv.SURFACE)
    prs.legend_entries(ax=axes[0], rows=rows)
    keys = [r["rate"] for r in rates]
    for ax, (key, title, unit, ref_key, ref_label, hollow) in zip(axes, panels):
        jv.style(ax=ax, title=title, unit=unit)
        values = method_lines(ax=ax, rows=rows, rates=keys, key=key, hollow=hollow)
        values += reference_line(ax=ax, rates=rates, key=ref_key, label=ref_label)
        top = 1.08 * max(values)
        ax.set_ylim(-pcl.BELOW_ZERO * top, top)
        prt.rate_axis(ax=ax, rates=keys)
    # The right panel's reference line has no legend entry (the legend is the left panel's): a label at its end.
    last = rates[-1]
    axes[1].annotate("sessions arriving", (last["rate"], last[panels[1][3]]), xytext=(-8, 4),
                     textcoords="offset points", ha="right", va="bottom", fontsize=8.5, color=jv.INK2)
    fig.align_xlabels(axes)
    pto.header(fig=fig, ax=axes[0], titles=titles, x=LEFT)
    lines = pto.footnote(fig=fig, x=LEFT, paragraphs=foot)
    edges = prs.fit_height(fig=fig, ax=axes[0], width=WIDTH_IN, plot_in=PLOT_IN, below_in=0.55, lines=lines)
    fig.subplots_adjust(**edges, left=LEFT, right=0.985, wspace=0.2)
    prs.save(fig=fig, base=base)


def print_table(rows: list) -> None:
    print(f"\n{'rate':>5} {'arrive /h':>9} {'method':17} {'arrived':>7} {'finished':>8} {'%':>5} {'mean s':>7} "
          f"{'no-finish':>9} {'wait':>6} {'service':>7} {'p50':>6} {'finished-only':>13} {'fin /h':>6}")
    for r in rows:
        print(f"{r['rate']:5.3f} {r['arriving_per_h']:9.1f} {r['method']:17} {r['sessions_arrived']:7d} "
              f"{r['sessions_finished']:8d} {r['finished_pct']:5.1f} {r['finish_mean_s']:7.1f} {r['no_finish_s']:9.1f} "
              f"{r['slot_wait_to_cap_mean_s']:6.1f} {r['in_service_to_cap_mean_s']:7.1f} "
              f"{str(r['finish_p50_s']) or '-':>6} {str(r['finish_mean_of_finished_s']) or '-':>13} "
              f"{r['finished_per_h']:6.1f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--partial", action="store_true", help="also take points with fewer finished methods")
    ap.add_argument("--window-lo", type=float, default=900.0, help="the window's start, seconds since the client began")
    ap.add_argument("--window-hi", type=float, default=3000.0, help="the window's end")
    ap.add_argument("--out", default=None, help="the output folder, absolute or relative to agent_cache/; by default "
                    "evaluations/rate/figures_<model>, <model> the cell's part before its first _")
    ap.add_argument("--cell", default=prs.CELL, help="the sweep's cell folder, <model>_<benchmark>")
    ap.add_argument("--cap", type=int, default=prs.CAP, help="the sweep's cap, the N of its points n<N>_s<seed>")
    a = ap.parse_args()
    lo, hi = a.window_lo, a.window_hi
    rel = a.out or prs.figures_dir(a.cell)
    out = rel if os.path.isabs(rel) else os.path.join(cs.AC, rel)
    prs.CELL, prs.CAP = a.cell, a.cap   # sweep_points reads these two module values when it globs the points
    points = prs.sweep_points(seed=a.seed, partial=a.partial)
    if not any(p["runs"] for p in points):
        sys.exit(f"STOP: no point of seed {a.seed} has a run to draw" + ("" if a.partial else "; try --partial"))
    walls = {float(p["s"]["DURATION"]) for p in points}
    if not 0 <= lo < hi <= min(walls):
        sys.exit(f"STOP: the window {lo:g}-{hi:g} s is not inside every point's wall cap")
    unknown = sorted({m for p in points for m in p["runs"]} - {m[0] for m in pto.METHODS})
    if unknown:
        sys.exit(f"STOP: no colour for {unknown}; add them to plot_ttft_over_time.METHODS")
    rates, rows = sweep_rows(points=points, lo=lo, hi=hi)
    print_table(rows)

    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": jv.AXIS, "xtick.color": jv.INK2, "ytick.color": jv.INK2,
                         "axes.labelcolor": jv.INK2, "pdf.fonttype": 42})
    s = rates[0]["s"]
    model = pto.env(os.path.join(cs.AC, s["MODEL_PROFILE"]))["MODEL"].split("/")[-1]
    bench = pto.BENCHMARKS.get(os.path.basename(s["TRACE"]).split(".")[0], s["TRACE"])
    # Over the points, not the rates drawn: a point with no finished run is not drawn but still leaves the sweep interim.
    note = " (interim)" if any(p["missing"] for p in points) else ""
    what = f"time to finish a session by arrival rate{note}"
    wall = pto.listing(sorted(f"{w:,.0f}{pto.NB}s" for w in walls))
    span = f"{lo:,.0f}-{hi:,.0f}{pto.NB}s"
    panels = [("finish_mean_s", "Mean time from arrival to last reply, unfinished counted to the wall cap", "seconds",
               "no_finish_s", f"If no session finished: mean of {wall} minus arrival",
               lambda r: r["finished_pct"] < HOLLOW_BELOW_PCT),
              ("finished_per_h", f"Sessions finished per hour (last reply in {span})", "sessions/h", "arriving_per_h",
               None, lambda r: False)]
    foot = [f"Left: sessions arriving {span} into each run, timed from arrival (the wait for a slot included) to their "
            f"last reply. The client stops at the {wall} wall cap; a session unfinished then counts until it, so each "
            f"mean is a lower bound, and a method that finished none sits on the dashed line. Hollow: under half the "
            f"sessions finished, so the value is mostly the wall cap. Right: sessions (any arrival) whose last reply "
            f"came in {span}, per hour; dashed, the sessions arriving per hour."]
    os.makedirs(out, exist_ok=True)
    base = os.path.join(out, f"session_time_vs_rate_s{a.seed}")
    draw(rates=rates, rows=rows, panels=panels, foot=foot, base=base,
         titles=[f"{model}, {bench}, {s['CAP']} slots: {what}", f"{model}, {bench}: {what}", f"{model}, {bench}{note}"])
    with open(f"{base}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nrates {pto.listing([r['s']['RATE'] for r in rates])}, {len(rows)} runs; wrote {base}.png, .pdf and .csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
