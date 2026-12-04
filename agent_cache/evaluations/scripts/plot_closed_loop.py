"""closed_loop.py's operating points as a figure, for one cell and seed: mean TTFT against the concurrent sessions (the
cap, the sessions in service at once), one line per method. Needs matplotlib, which the sglang_hicache container has
(run it there as the host user, so the figures stay yours):

    docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl sglang_hicache python3 -B \
        /sgl-workspace/sglang/agent_cache/evaluations/scripts/plot_closed_loop.py \
        evaluations/headline/14B_FreeInference [--seed 0] [--settle 240] [--partial] [--log] [--x throughput]

Writes <cell>/figures/ttft_vs_sessions_s<seed>.png, .pdf and .csv, and only reads the runs. Each point is one run over
closed_loop.py's window, the stretch in which all cap slots were in use: y is the mean TTFT of the requests sent in
it (closed_loop.py's accounting, so it equals <cell>/closed_loop_s<seed>.csv at the same --settle). This differs from
plot_ttft_vs_cap.py, whose values are over every request of a run, its start and its drain included. The y axis is
linear: past the knee TTFT = N / X - (decode + think) rises along a line (closed_loop.py); --log gives
plot_ttft_vs_cap.py's log axis. A point (points/n<N>_s<seed>/) counts once every method of its queue is in its
manifest, as in plot_ttft_vs_cap.py; --partial also draws the finished runs of a point that is still running, with
hollow markers, and dashes the stretch of a line that passes over such a cap without a run of its own. Colours,
markers and legend names are plot_ttft_vs_cap.py's. The CSV has every value drawn, the requests answered a second, and
the window's median and 99th-percentile TTFT.

--x throughput puts the window's requests answered a second on the x axis instead (a throughput-latency curve, written
to ttft_vs_throughput_s<seed>.*): the number at a point is then its cap, and where a cap's points sit at one height
the cap is written once above them. Linear y only: on a log axis the saturated runs of several methods fall on one
another.
"""
import argparse
import csv
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import closed_loop as cl  # noqa: E402
import plot_ttft_over_time as pto  # noqa: E402  (imports cell_summary and jit_vs_hicache, selects the Agg backend)
import plot_ttft_vs_cap as pvc  # noqa: E402
from matplotlib import patheffects  # noqa: E402

cs, jv, plt = pto.cs, pto.jv, pto.plt
# Arbitrary: a cap whose points span less than this share of the y axis gets one label; one each would overlap.
FLAT_SPAN = 0.03
# Room under zero, as a share of the y axis, so a sub-second point's marker is not cut by the axis.
BELOW_ZERO = 0.035
SKIP_DASH = (0, (4, 2.5))
PANEL = "Mean time to first token while all slots are in use"


def points_of(cell: str, seed: int, partial: bool) -> list:
    """(cap, point folder, every method of its queue is in its manifest), by cap; the unfinished ones only with
    partial, and only once a manifest exists."""
    complete = dict(cl.complete_points(cell, seed))
    out = [(cap, pd, True) for cap, pd in complete.items()]
    if partial:
        for name in sorted(os.listdir(os.path.join(cell, "points"))):
            m = re.fullmatch(rf"n(\d+)_s{seed}", name)
            pd = os.path.join(cell, "points", name)
            if m and int(m[1]) not in complete and os.path.exists(os.path.join(pd, "manifest.txt")):
                out.append((int(m[1]), pd, False))
    return sorted(out)


def run_rows(cell: str, seed: int, settle: float, partial: bool) -> tuple:
    """(one row per finished run of the points drawn, the last point's settings)."""
    rows, s = [], None
    for cap, pd, complete in points_of(cell=cell, seed=seed, partial=partial):
        s = cs.settings(pd)
        for line in open(os.path.join(pd, "manifest.txt")):
            f = line.split()
            if len(f) < 3:
                continue
            reqs, lanes = cl.read_client(os.path.join(cs.RES, f[1], f[2], "client.jsonl"))
            win = cl.full_slot_window(lanes, cap, settle, float(s["DURATION"]))
            if win is None:
                print(f"{f[0]} at cap {cap}: the slots never all filled for {settle:.0f} s; left out", file=sys.stderr)
                continue
            acc = cl.accounting(reqs, lanes, *win, n_slots=cap)
            ttft = [r[1] for r in reqs if win[0] <= r[0] < win[1]]
            rows.append(dict(method=f[0], cap=cap, point_complete="yes" if complete else "no",
                             window_from_s=acc["window_from_s"], window_to_s=acc["window_to_s"],
                             requests=acc["requests"], x_per_s=acc["x_per_s"], ttft_mean_s=acc["ttft_s"],
                             ttft_p50_s=cs.q(ttft, 0.5), ttft_p99_s=cs.q(ttft, 0.99)))
    return rows, s


def plot_methods(ax, rows: list, x_key: str) -> None:
    """One line with its markers per method, and the legend entries."""
    caps = sorted({r["cap"] for r in rows})
    for m, label, _short, color in pto.METHODS:
        pts = sorted((r["cap"], r[x_key], r["ttft_mean_s"], r["point_complete"] == "yes")
                     for r in rows if r["method"] == m)
        if not pts:
            continue
        marker, z = pvc.MARKERS.get(m, "o"), 3 if m == pto.OURS else 2
        for (cap0, x0, y0, _c0), (cap1, x1, y1, _c1) in zip(pts, pts[1:]):
            skips = any(cap0 < cap < cap1 for cap in caps)   # this method has no run yet at a cap drawn for others
            ax.plot([x0, x1], [y0, y1], color=color, lw=1.8, ls=SKIP_DASH if skips else "-", solid_capstyle="round",
                    zorder=z)
        for _cap, x, y, complete in pts:
            ax.plot([x], [y], ls="none", marker=marker, ms=6.5 if complete else 5.6, mfc=color if complete else jv.SURFACE,
                    mec=jv.SURFACE if complete else color, mew=1.0 if complete else 1.5, zorder=z + 1)
        ax.plot([], [], color=color, lw=1.8, marker=marker, ms=6.5, mfc=color, mec=jv.SURFACE, mew=1.0, label=label)
    running = sorted({r["cap"] for r in rows if r["point_complete"] == "no"})
    if running:
        ax.plot([], [], color=jv.INK2, lw=1.8, ls=SKIP_DASH, marker="o", ms=5.6, mfc=jv.SURFACE, mec=jv.INK2, mew=1.5,
                label=f"Cap {', '.join(str(c) for c in running)}: still running")


def cap_labels(rows: list, y_top: float) -> list:
    """(x, y, text, offset in points, horizontal alignment) of each cap label of the throughput figure."""
    out = []
    for cap in sorted({r["cap"] for r in rows}):
        pts = [(r["x_per_s"], r["ttft_mean_s"]) for r in rows if r["cap"] == cap]
        ys = [y for _x, y in pts]
        if len(pts) > 1 and max(ys) - min(ys) < FLAT_SPAN * y_top:
            out.append((sum(x for x, _y in pts) / len(pts), max(ys), str(cap), (0, 9), "center"))
        else:
            out += [(x, y, str(cap), (6, 4), "left") for x, y in pts]
    return out


def sessions_axis(ax, rows: list) -> None:
    caps = sorted({r["cap"] for r in rows})
    pad = 0.08 * (max(caps) - min(caps) or 1)
    ax.set_xticks(caps)
    ax.set_xlim(min(caps) - pad, max(caps) + pad)
    ax.set_xlabel("concurrent sessions: the sessions in service at once (the cap)", color=jv.INK2)


def throughput_axis(ax, rows: list, y_top: float) -> None:
    halo = [patheffects.withStroke(linewidth=2.4, foreground=jv.SURFACE)]
    for x, y, text, offset, ha in cap_labels(rows=rows, y_top=y_top):
        ax.annotate(text, (x, y), xytext=offset, textcoords="offset points", ha=ha, fontsize=8, color=jv.INK2,
                    path_effects=halo, zorder=6)
    ax.set_xlim(0, 1.08 * max(r["x_per_s"] for r in rows))
    ax.set_xlabel("requests answered per second", color=jv.INK2)


def draw(rows: list, by: str, log: bool, titles: list, base: str) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": jv.AXIS, "xtick.color": jv.INK2, "ytick.color": jv.INK2,
                         "axes.labelcolor": jv.INK2, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.2, 4.8), facecolor=jv.SURFACE)
    panel = PANEL + (" (log scale)" if log else "") + ("; a point's number is its cap" if by == "throughput" else "")
    jv.style(ax, panel, "seconds")
    plot_methods(ax=ax, rows=rows, x_key="cap" if by == "sessions" else "x_per_s")
    values = [r["ttft_mean_s"] for r in rows]
    y_top = 1.08 * max(values)
    if log:
        pto.log_axis(ax, values)
    else:
        ax.set_ylim(-BELOW_ZERO * y_top, y_top)
    if by == "sessions":
        sessions_axis(ax=ax, rows=rows)
    else:
        throughput_axis(ax=ax, rows=rows, y_top=y_top)
    pto.header(fig, ax, titles, x=0.1)
    fig.subplots_adjust(top=0.75, bottom=0.125, left=0.1, right=0.975)
    for ext in ("png", "pdf"):
        fig.savefig(f"{base}.{ext}", dpi=180, facecolor=jv.SURFACE)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cell", help="the cell folder holding points/, absolute or relative to agent_cache/")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--settle", type=float, default=240.0, help="seconds skipped after the slots first fill")
    ap.add_argument("--partial", action="store_true", help="also draw the finished runs of a point still running")
    ap.add_argument("--log", action="store_true", help="a log TTFT axis (with --x sessions only)")
    ap.add_argument("--x", choices=("sessions", "throughput"), default="sessions", help="the x axis")
    a = ap.parse_args()
    if a.log and a.x == "throughput":
        sys.exit("STOP: --log goes with --x sessions only (on a log axis the throughput figure's points overlap)")
    cell = a.cell if os.path.isabs(a.cell) else os.path.join(cs.AC, a.cell)
    rows, s = run_rows(cell=cell, seed=a.seed, settle=a.settle, partial=a.partial)
    if not rows:
        sys.exit(f"STOP: no point of seed {a.seed} in {cell}/points has a run to draw")
    model = pto.env(os.path.join(cs.AC, s["MODEL_PROFILE"]))["MODEL"].split("/")[-1]
    bench = pto.BENCHMARKS.get(os.path.basename(s["TRACE"]).split(".")[0], s["TRACE"])
    against = "concurrent sessions" if a.x == "sessions" else "requests answered per second"
    short = "TTFT by concurrent sessions" if a.x == "sessions" else "TTFT against throughput"
    out = os.path.join(cell, "figures")
    os.makedirs(out, exist_ok=True)
    base = os.path.join(out, f"ttft_vs_{a.x}_s{a.seed}")
    draw(rows=rows, by=a.x, log=a.log, base=base,
         titles=[f"{model}, {bench}: mean TTFT against {against}", f"{model}, {bench}: {short}"])
    with open(f"{base}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    caps = sorted({r["cap"] for r in rows})
    running = sorted({r["cap"] for r in rows if r["point_complete"] == "no"})
    print(f"caps {caps}" + (f" (still running: {running})" if running else "") + f"; wrote {base}.png, .pdf and .csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
