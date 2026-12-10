"""TTFT of the arrival-rate sweep at one cap (EVAL_PLAN.md section 4.15) as a figure, one line per method and one
marker per run, in the form of one of two papers' figures. Needs matplotlib and reads only the runs' client records
(no trace, no GPU), so it runs on the host or in the sglang_hicache container alike:

    python3 -B evaluations/scripts/plot_rate_ttft.py [--x rate|throughput] [--stat mean|p50|p90|p95|p99] \
        [--tail p90|p95|p99 [--panels] [--log]] [--seed 0] [--partial] [--window-lo 900] [--window-hi 3000] \
        [--out <folder>] [--cell 14B_FreeInference] [--cap 48]

--cell and --cap name another sweep under evaluations/rate/r*/<cell>/points/n<cap>_s<seed> (the 70B's, for one). --out
is by default the cell's folder, evaluations/rate/figures/<cell> (plot_rate_sweep.figures_dir), and every file name
starts with the cell (plot_rate_sweep.figure_name).

Writes <out>/<cell>_ttft_vs_<x>_s<seed>.png, .pdf and .csv for the mean and <cell>_ttft_<stat>_vs_<x>_s<seed>.* for a
percentile, and
prints the CSV's rows (a row per run drawn, with every statistic). Both axes are linear; y is the mean or the
percentile (cell_summary.q's, xs[min(n - 1, int(p * n))]) of the TTFT of the requests a run sent in the window.
--x rate (the default), the form of Continuum's Figure 8 (arXiv 2511.02230): x is the arrival rate, the sessions (their
jobs) arriving a second, JPS. It is the nominal rate, settings.env's RATE, as theirs is; the CSV also has the sessions
that arrived a second in the window. Their y is a job's delay with no cap on the jobs in progress; here a session's
wait for one of the cap's slots is not part of TTFT, so the CSV carries the sessions waiting at the window's end.
--x throughput, the form of Strata's Figure 8 (OSDI 2026): x is the output tokens a second a run answered, the markers
joined in rate order. Unlike Strata's lines, a line here can fold back to the left: with all slots in use a method can
answer fewer tokens a second at a higher arrival rate. So an arrow on each segment points to the higher rate, and our
markers carry their nominal rates.
--tail (with --x rate) puts two statistics in one panel and writes ttft_<stat>_<tail>_vs_rate_s<seed>.*: --stat as
the one-statistic figure's solid lines, and the --tail percentile as dashed lines in the same colours with the same
markers. --panels draws the two in two panels side by side instead, each as its one-statistic figure with its own
scale, under one legend (ttft_<stat>_<tail>_panels_vs_rate_s<seed>.*). The y axes are linear, as the one-statistic
figures'; --log draws log scales (the file name gains _log), on which the rates below saturation, which collapse near
zero on a linear axis, stay apart.
The points, the runs and the values are plot_rate_sweep.py's (its sweep_points and run_row), so they equal
rate_sweep_s<seed>.csv's: a point counts once every method of its queue is in its manifest; --partial also takes a
point with fewer finished methods, and a method with no finished run at a rate has no marker there (its line starts
or breaks at the gap). That script's rate_sweep figure has these axes with a log TTFT scale beside the requests
answered a second; it needs the trace for the offered load of its table, which these figures do not draw.
"""
import argparse
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_closed_loop as pcl  # noqa: E402
import plot_rate_sweep as prs  # noqa: E402  (imports the style helpers, selects the Agg backend)
from matplotlib import patheffects  # noqa: E402

cs, jv, plt, pto, ss = prs.cs, prs.jv, prs.plt, prs.pto, prs.ss
# Per --x: the row's key drawn on x, the panel's title (stat: the statistic's name; cap: the point's CAP) and the
# figure title's ending.
FORMS = {
    "rate": ("rate", "{stat} time to first token; a session's wait for one of the {cap} slots is not part of it",
             "TTFT by arrival rate"),
    "throughput": ("out_tok_per_s",
                   "{stat} time to first token; one marker per arrival rate, arrows toward higher rates",
                   "TTFT against throughput"),
}
# Per --stat: the row's key drawn on y, its name in the panel's title and in the figure's title.
STATS = {"mean": ("ttft_mean_s", "Mean", "mean"), "p50": ("ttft_p50_s", "Median", "median"),
         "p90": ("ttft_p90_s", "90th-percentile", "p90"), "p95": ("ttft_p95_s", "95th-percentile", "p95"),
         "p99": ("ttft_p99_s", "99th-percentile", "p99")}
# Arbitrary: a segment shorter than this on the page gets no arrow; its two markers would crowd it.
MIN_ARROW_PT = 32.0
# --tail's choices, keys of STATS, and the dashes of its lines (--stat's are solid).
TAILS = ("p90", "p95", "p99")
TAIL_DASH = (0, (4, 2.2))
PANELS_WIDTH_IN, PANELS_LEFT = 12.0, 0.06   # plot_rate_session_time.py's two panels
COLUMNS = ("seed", "rate", "arrivals_per_s", "K", "method", "window_from_s", "window_to_s", "requests",
           "unanswered_in_window", "answered_per_s", "out_tok_per_s", "ttft_mean_s", "ttft_p50_s", "ttft_p90_s",
           "ttft_p95_s", "ttft_p99_s", "all_slots_from_s", "waiting_at_window_end", "run")


def sweep_rows(points: list, lo: float, hi: float) -> tuple:
    """(a row per rate drawn, a row per finished run): plot_rate_sweep.py's values without its offered load, the one
    value that needs the trace."""
    rates, rows = [], []
    for p in points:
        s = p["s"]
        arr = ss.arrivals(seed=int(s["SEED"]), rate=float(s["RATE"]), k=p["k"])
        inside = [i for i, t in enumerate(arr) if lo <= t < hi]
        rate = dict(seed=int(s["SEED"]), rate=p["rate"], K=p["k"], arrivals_per_s=round(len(inside) / (hi - lo), 4))
        rates.append(dict(rate, s=s, missing=p["missing"]))
        for m in (m[0] for m in pto.METHODS if m[0] in p["runs"]):
            path = p["runs"][m]
            values = prs.run_row(path=path, v=dict(arr=arr, inside=inside), lo=lo, hi=hi, s=s)
            rows.append(dict(rate, method=m, **values, run=os.path.relpath(os.path.dirname(path), cs.AC)))
    return rates, rows


def segments(rows: list, rates: list, method: str, y_key: str) -> list:
    """The method's segments drawn, lower rate first: its runs at two consecutive rates, as ((x, y), (x, y))."""
    by = {r["rate"]: (r["out_tok_per_s"], r[y_key]) for r in rows if r["method"] == method}
    return [(by[a], by[b]) for a, b in zip(rates, rates[1:]) if a in by and b in by]


def direction_arrows(ax, rows: list, rates: list, y_key: str) -> None:
    """An open arrowhead at the middle of each segment, pointing to the higher arrival rate. Call it once the layout
    is final: a segment's length is measured on the page."""
    to_pt = 72.0 / ax.figure.dpi
    for m, _label, _short, color in pto.METHODS:
        for (x0, y0), (x1, y1) in segments(rows=rows, rates=rates, method=m, y_key=y_key):
            a, b = ax.transData.transform([(x0, y0), (x1, y1)])
            if math.hypot(*(b - a)) * to_pt < MIN_ARROW_PT:
                continue
            # The shaft lies on the line, in its colour and width; open, so it is not read as a triangle marker.
            ax.annotate("", xy=(x0 + 0.55 * (x1 - x0), y0 + 0.55 * (y1 - y0)),
                        xytext=(x0 + 0.47 * (x1 - x0), y0 + 0.47 * (y1 - y0)),
                        arrowprops=dict(arrowstyle="->", color=color, lw=1.8, mutation_scale=13, shrinkA=0, shrinkB=0),
                        zorder=3 if m == pto.OURS else 2)


def rate_labels(ax, rows: list, y_key: str) -> None:
    """Each of our markers' nominal rate, the first with the unit, set off from the marker away from its neighbours on
    our line, and beside the marker where below it would cross the x axis (plot_rate_sweep.rate_labels' placement).
    Call it once the layout is final."""
    ours = [r for r in rows if r["method"] == pto.OURS]
    if not ours:
        return
    renderer = ax.figure.canvas.get_renderer()
    bottom = ax.get_window_extent(renderer).y0
    pts = ax.transData.transform([(r["out_tok_per_s"], r[y_key]) for r in ours])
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
        label = ax.annotate(f"{r['rate']:.3f}" + (" sessions/s" if i == 0 else ""),
                            (r["out_tok_per_s"], r[y_key]), xytext=(9 * ux, 9 * uy),
                            textcoords="offset points", ha=ha,
                            va="bottom" if uy > 0.3 else "top" if uy < -0.3 else "center", fontsize=8, color=jv.INK2,
                            path_effects=halo, zorder=6)
        if label.get_window_extent(renderer).y0 < bottom:
            label.xyann = (9 if ha == "left" else -9, 0)
            label.set_verticalalignment("center")


def rate_axis(ax, rates: list) -> None:
    pad = 0.08 * (max(rates) - min(rates) or 0.05)
    ax.set_xticks(rates)
    ax.set_xticklabels([f"{x:.3f}" for x in rates])
    ax.set_xlim(min(rates) - pad, max(rates) + pad)
    ax.set_xlabel("arrival rate: sessions (jobs) per second", color=jv.INK2)


def throughput_axis(ax, rows: list) -> None:
    ax.grid(axis="x", color=jv.GRID, lw=0.6)   # x is a measure here too, read off the markers as y is
    ax.set_xlim(0, 1.1 * max(r["out_tok_per_s"] for r in rows))   # room for a label right of the last marker
    ax.set_xlabel("throughput: output tokens per second", color=jv.INK2)


def draw(rates: list, rows: list, by: str, y_key: str, panel: str, titles: list, base: str) -> None:
    # plot_rate_sweep.draw_tokens' size: the narrowest at which a title keeps the benchmark, the cap and what is drawn.
    fig, ax = plt.subplots(figsize=(8.6, 4.8), facecolor=jv.SURFACE)
    jv.style(ax=ax, title=panel, unit="seconds")
    prs.legend_entries(ax=ax, rows=rows)
    keys = [r["rate"] for r in rates]
    values = prs.method_lines(ax=ax, rows=rows, rates=keys, x_key=FORMS[by][0], y_key=y_key)
    top = 1.08 * max(values)
    ax.set_ylim(-pcl.BELOW_ZERO * top, top)
    if by == "rate":
        rate_axis(ax=ax, rates=keys)
    else:
        throughput_axis(ax=ax, rows=rows)
    pto.header(fig=fig, ax=ax, titles=titles, x=0.085)
    edges = prs.fit_height(fig=fig, ax=ax, width=8.6, plot_in=4.8, below_in=0.55, lines=0)
    fig.subplots_adjust(**edges, left=0.085, right=0.975)
    if by == "throughput":
        direction_arrows(ax=ax, rows=rows, rates=keys, y_key=y_key)
        rate_labels(ax=ax, rows=rows, y_key=y_key)
    prs.save(fig=fig, base=base)


def stat_lines(ax, rows: list, rates: list, y_key: str, dash) -> list:
    """plot_rate_sweep.method_lines' lines over the arrival rate in one line style (dash; "-" is solid), every marker
    above every line, since the panel holds two lines a method; the values drawn."""
    values = []
    for m, _label, _short, color in pto.METHODS:
        by = {r["rate"]: r for r in rows if r["method"] == m}
        if not by:
            continue
        ys = [by[x][y_key] if x in by else math.nan for x in rates]
        z = 3 if m == pto.OURS else 2
        ax.plot(rates, ys, color=color, lw=1.8, ls=dash, solid_capstyle="round", zorder=z)
        ax.plot(rates, ys, ls="none", marker=prs.pvc.MARKERS.get(m, "o"), ms=6.5, mfc=color, mec=jv.SURFACE, mew=1.0,
                zorder=z + 2)
        values += [r[y_key] for r in by.values()]
    return values


def style_key(ax, names: list) -> None:
    """A key inside the panel for the two line styles, in neutral ink; the methods' legend is the header's."""
    marks = dict(color=jv.INK2, lw=1.8, marker="o", ms=6.5, mfc=jv.INK2, mec=jv.SURFACE, mew=1.0)
    solid, = ax.plot([], [], **marks)
    dashed, = ax.plot([], [], ls=TAIL_DASH, **marks)
    ax.legend([solid, dashed], names, loc="upper left", frameon=False, fontsize=9, labelcolor=jv.INK2,
              handlelength=3.4, borderaxespad=0.6)


def draw_pair(rates: list, rows: list, y_keys: tuple, log: bool, panel: str, key: list, titles: list,
              base: str) -> None:
    """--tail's figure: draw's figure over the arrival rate with a second statistic as dashed lines."""
    fig, ax = plt.subplots(figsize=(8.6, 4.8), facecolor=jv.SURFACE)
    jv.style(ax=ax, title=panel, unit="seconds")
    prs.legend_entries(ax=ax, rows=rows)
    xs = [r["rate"] for r in rates]
    values = stat_lines(ax=ax, rows=rows, rates=xs, y_key=y_keys[0], dash="-")
    values += stat_lines(ax=ax, rows=rows, rates=xs, y_key=y_keys[1], dash=TAIL_DASH)
    if log:
        pto.log_axis(ax, values)
    else:
        top = 1.08 * max(values)
        ax.set_ylim(-pcl.BELOW_ZERO * top, top)
    rate_axis(ax=ax, rates=xs)
    style_key(ax=ax, names=key)
    pto.header(fig=fig, ax=ax, titles=titles, x=0.085)
    edges = prs.fit_height(fig=fig, ax=ax, width=8.6, plot_in=4.8, below_in=0.55, lines=0)
    fig.subplots_adjust(**edges, left=0.085, right=0.975)
    prs.save(fig=fig, base=base)


def draw_panels(rates: list, rows: list, y_keys: tuple, log: bool, panels: list, titles: list, foot: list,
                base: str) -> None:
    """--tail --panels' figure: draw's panel twice, a statistic each, with one legend and a footnote."""
    fig, axes = plt.subplots(1, 2, figsize=(PANELS_WIDTH_IN, 4.8), facecolor=jv.SURFACE)
    prs.legend_entries(ax=axes[0], rows=rows)
    xs = [r["rate"] for r in rates]
    for ax, y_key, panel in zip(axes, y_keys, panels):
        jv.style(ax=ax, title=panel, unit="seconds")
        values = prs.method_lines(ax=ax, rows=rows, rates=xs, x_key="rate", y_key=y_key)
        if log:
            pto.log_axis(ax, values)
        else:
            top = 1.08 * max(values)
            ax.set_ylim(-pcl.BELOW_ZERO * top, top)
        rate_axis(ax=ax, rates=xs)
    fig.align_xlabels(axes)
    pto.header(fig=fig, ax=axes[0], titles=titles, x=PANELS_LEFT)
    lines = pto.footnote(fig=fig, x=PANELS_LEFT, paragraphs=foot)
    edges = prs.fit_height(fig=fig, ax=axes[0], width=PANELS_WIDTH_IN, plot_in=4.8, below_in=0.55, lines=lines)
    fig.subplots_adjust(**edges, left=PANELS_LEFT, right=0.985, wspace=0.2)
    prs.save(fig=fig, base=base)


def print_table(rows: list) -> None:
    print(f"\n{'rate':>5} {'arrive /s':>9} {'method':17} {'requests':>8} {'X /s':>6} {'out tok/s':>9} {'TTFT mean':>9} "
          f"{'p50':>7} {'p95':>7} {'p99':>8} {'full s':>6} {'waiting':>7}")
    for r in rows:
        print(f"{r['rate']:5.3f} {r['arrivals_per_s']:9.4f} {r['method']:17} {r['requests']:8d} "
              f"{r['answered_per_s']:6.3f} {r['out_tok_per_s']:9.1f} {r['ttft_mean_s']:9.3f} {r['ttft_p50_s']:7.3f} "
              f"{r['ttft_p95_s']:7.3f} {r['ttft_p99_s']:8.3f} {str(r['all_slots_from_s']) or '-':>6} "
              f"{r['waiting_at_window_end']:7d}")
    for r in rows:
        if r["unanswered_in_window"]:
            print(f"CHECK: {r['run']}: up to {r['unanswered_in_window']} requests sent in the window had no reply when "
                  f"the client stopped; its TTFT leaves them out, so its percentiles are lower bounds")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x", choices=tuple(FORMS), default="rate", help="the x axis")
    ap.add_argument("--stat", choices=tuple(STATS), default="mean", help="the TTFT statistic on the y axis")
    ap.add_argument("--tail", choices=TAILS, default=None, help="--x rate only: also draw this percentile, as dashed "
                    "lines in the same colours with the same markers")
    ap.add_argument("--panels", action="store_true", help="with --tail: two panels side by side, a statistic each, "
                    "instead of dashed lines in one panel")
    ap.add_argument("--log", action="store_true", help="with --tail: a log y axis instead of the linear one")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--partial", action="store_true", help="also take points with fewer finished methods")
    ap.add_argument("--window-lo", type=float, default=900.0, help="the window's start, seconds since the client began")
    ap.add_argument("--window-hi", type=float, default=3000.0, help="the window's end")
    ap.add_argument("--out", default=None, help="the output folder, absolute or relative to agent_cache/; by default "
                    "evaluations/rate/figures/<cell>")
    ap.add_argument("--cell", default=prs.CELL, help="the sweep's cell folder, <model>_<benchmark>")
    ap.add_argument("--cap", type=int, default=prs.CAP, help="the sweep's cap, the N of its points n<N>_s<seed>")
    a = ap.parse_args()
    if a.tail and (a.x != "rate" or a.tail == a.stat):
        sys.exit("STOP: --tail needs --x rate and a percentile other than --stat")
    if (a.log or a.panels) and not a.tail:
        sys.exit("STOP: --log and --panels go with --tail; plot_rate_sweep.py draws the mean on a log scale")
    lo, hi = a.window_lo, a.window_hi
    rel = a.out or prs.figures_dir(a.cell)
    out = rel if os.path.isabs(rel) else os.path.join(cs.AC, rel)
    # sweep_points reads these two module values when it globs the points
    prs.CELL, prs.CAP = a.cell, a.cap
    points = prs.sweep_points(seed=a.seed, partial=a.partial)
    if not any(p["runs"] for p in points):
        sys.exit(f"STOP: no point of seed {a.seed} has a run to draw" + ("" if a.partial else "; try --partial"))
    if not 0 <= lo < hi <= min(float(p["s"]["DURATION"]) for p in points):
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
    note = " (interim)" if any(r["missing"] for r in rates) else ""
    _x_key, panel, form = FORMS[a.x]
    y_key, stat, short = STATS[a.stat]
    os.makedirs(out, exist_ok=True)
    if a.tail:
        tail_key, tail_stat, tail_short = STATS[a.tail]
        what = f"{short} and {tail_short} TTFT"
        titles = [f"{model}, {bench}, {s['CAP']} slots: {what} by arrival rate{note}",
                  f"{model}, {bench}, {s['CAP']} slots: {what}{note}", f"{model}, {bench}: {what}{note}",
                  f"{model}, {bench}{note}"]
        name = f"ttft_{a.stat}_{a.tail}{'_panels' if a.panels else ''}_vs_rate{'_log' if a.log else ''}_s{a.seed}"
        base = os.path.join(out, prs.figure_name(a.cell, name))
        if a.panels:
            scale = " (log scale)" if a.log else ""
            foot = [f"TTFT of the requests sent in {lo:,.0f}-{hi:,.0f}{pto.NB}s of each run; a session's wait for one "
                    f"of the {s['CAP']} slots is not part of it. Each panel has its own scale."]
            draw_panels(rates=rates, rows=rows, y_keys=(y_key, tail_key), log=a.log, base=base, titles=titles,
                        foot=foot, panels=[f"{x} time to first token{scale}" for x in (stat, tail_stat)])
        else:
            draw_pair(rates=rates, rows=rows, y_keys=(y_key, tail_key), log=a.log, base=base, titles=titles,
                      panel=f"{stat} (solid) and {tail_stat.lower()} (dashed) time to first token; "
                            + ("log scale; slot waits are" if a.log else "a session's wait for a slot is")
                            + " not part of it",
                      key=[short, tail_stat.lower().replace("-", " ")])
    else:
        what = f"{short} {form}{note}"
        name = f"ttft_{'' if a.stat == 'mean' else a.stat + '_'}vs_{a.x}_s{a.seed}"
        base = os.path.join(out, prs.figure_name(a.cell, name))
        draw(rates=rates, rows=rows, by=a.x, y_key=y_key, panel=panel.format(stat=stat, cap=s["CAP"]), base=base,
             titles=[f"{model}, {bench}, {s['CAP']} slots: {what}", f"{model}, {bench}: {what}",
                     f"{model}, {bench}{note}"])
    with open(f"{base}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nrates {pto.listing([r['s']['RATE'] for r in rates])}, {len(rows)} runs; wrote {base}.png, .pdf and .csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
