"""Each time point of a cell's runs, for one seed: the sessions really in service, TTFT and tokens per second, as a
table and two figures. Needs matplotlib, which the sglang_hicache container has (run it there as the host user, so the
figures stay yours):

    docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl sglang_hicache python3 -B \
        /sgl-workspace/sglang/agent_cache/evaluations/scripts/plot_time_points.py \
        evaluations/headline/14B_FreeInference [--seed 0] [--bin-s 300] [--partial] [--tokens total]

Writes <cell>/figures/time_points_s<seed>.csv, time_points_sessions_s<seed>.png and .pdf, and
time_points_tokens_s<seed>.png and .pdf, and only reads the runs. A time point is a bin of --bin-s seconds of one run
(300 by default, plot_ttft_over_time.py's bins). Its requests are those sent in it, as there, so their count and mean
TTFT equal <point>_ttft_over_time.csv, and its tokens per second are those requests' tokens over the bin's length. Its
sessions in service, requests in flight and sessions thinking are the means of the client's once-a-minute "lanes"
records of its minutes; the cap is only the most the client admits. A bin counts when it has a record for each of its
minutes and a request. A wall-capped run's bins that end within closed_loop.py's WALL_MARGIN_S of the wall cap are
left out: a request sent that late may leave no record.

Sessions figure, one panel per method with the others in grey: mean TTFT against the sessions in service, per time
point. A filled point had all slots in use at each of its minutes; a hollow one belongs to a run filling or draining.
Tokens figure, one panel per cap: mean TTFT against output tokens per second, per time point with all slots in use
(--tokens total: prompt and output tokens). A point (points/n<N>_s<seed>/) counts once every method of its queue is in
its manifest, as in plot_ttft_vs_cap.py; --partial also takes the finished runs of a point that is still running, and
the panels say which runs are then missing. Colours, markers and legend names are plot_ttft_vs_cap.py's.
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import closed_loop as cl  # noqa: E402
import plot_closed_loop as pcl  # noqa: E402
import plot_ttft_over_time as pto  # noqa: E402  (imports cell_summary and jit_vs_hicache, selects the Agg backend)
import plot_ttft_vs_cap as pvc  # noqa: E402

cs, jv, plt = pto.cs, pto.jv, pto.plt
LANES_S = 60   # the client writes a "lanes" record once a minute (scripts/replay_programs.py)
TOKENS = {"output": ("output_tokens_per_s", "output tokens per second"),
          "total": ("total_tokens_per_s", "prompt and output tokens per second")}


def read_run(path: str) -> tuple:
    """(answered requests, lanes records, the summary record) of one client.jsonl."""
    reqs, lanes, summary = [], [], {}
    with open(path) as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue  # a running client's partial last line
            if d.get("kind") == "req" and d.get("phase") == "profile" and d.get("ttft") is not None and not d.get("error"):
                reqs.append(d)
            elif d.get("kind") == "lanes":
                lanes.append(d)
            elif d.get("kind") == "summary":
                summary = d
    return reqs, lanes, summary


def time_points(reqs: list, lanes: list, cap: int, bin_s: int, last_s: float) -> list:
    """One row per bin that ends by last_s, has a lanes record for each of its minutes and a request."""
    sent, seen = {}, {}
    for d in reqs:
        sent.setdefault(int(d["t_send"] // bin_s), []).append(d)
    for d in lanes:   # a record at the end of a minute describes that minute
        seen.setdefault(int((d["t"] - LANES_S / 2) // bin_s), []).append(d)
    rows = []
    for b in sorted(sent):
        rs, ls = sent[b], seen.get(b, [])
        if len(ls) < bin_s // LANES_S or (b + 1) * bin_s > last_s:
            continue
        ttft = [d["ttft"] for d in rs]
        out, prompt = (sum(d.get(k) or 0 for d in rs) / bin_s for k in ("completion_tokens", "prompt_tokens"))
        rows.append(dict(
            t_from_s=b * bin_s, t_to_s=(b + 1) * bin_s,
            sessions_in_service=round(sum(d["live"] for d in ls) / len(ls), 2),
            requests_in_flight=round(sum(d["in_flight"] for d in ls) / len(ls), 2),
            sessions_thinking=round(sum(d["timers"] for d in ls) / len(ls), 2),
            all_slots_in_use="yes" if min(d["live"] for d in ls) >= cap else "no",
            requests=len(rs), ttft_mean_s=round(sum(ttft) / len(ttft), 4), ttft_p50_s=cs.q(ttft, 0.5),
            ttft_p99_s=cs.q(ttft, 0.99), output_tokens_per_s=round(out, 2), prompt_tokens_per_s=round(prompt, 1),
            cached_prompt_tokens_per_s=round(sum(d.get("cached_tokens") or 0 for d in rs) / bin_s, 1),
            total_tokens_per_s=round(out + prompt, 1)))
    return rows


def gather(cell: str, seed: int, bin_s: int, partial: bool) -> tuple:
    """(every time point of the finished runs drawn, the last point's settings)."""
    rows, s = [], None
    for cap, pd, complete in pcl.points_of(cell=cell, seed=seed, partial=partial):
        s = cs.settings(pd)
        duration = float(s["DURATION"])
        for line in open(os.path.join(pd, "manifest.txt")):
            f = line.split()
            if len(f) < 3:
                continue
            reqs, lanes, summary = read_run(os.path.join(cs.RES, f[1], f[2], "client.jsonl"))
            walled = summary.get("elapsed_s", 0.0) >= duration - 1
            last_s = duration - cl.WALL_MARGIN_S if walled else float("inf")
            head = dict(method=f[0], cap=cap, point_complete="yes" if complete else "no")
            rows += [dict(head, **r) for r in time_points(reqs=reqs, lanes=lanes, cap=cap, bin_s=bin_s, last_s=last_s)]
    order = [m[0] for m in pto.METHODS]
    rows.sort(key=lambda r: (order.index(r["method"]) if r["method"] in order else len(order), r["cap"], r["t_from_s"]))
    return rows, s


def missing(rows: list) -> dict:
    """{cap: the methods drawn elsewhere that have no time point at this cap}, for the caps still running."""
    methods = [m for m in pto.METHODS if any(r["method"] == m[0] for r in rows)]
    out = {}
    for cap in sorted({r["cap"] for r in rows if r["point_complete"] == "no"}):
        have = {r["method"] for r in rows if r["cap"] == cap}
        out[cap] = [m for m in methods if m[0] not in have]
    return out


def rc() -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": jv.AXIS, "xtick.color": jv.INK2, "ytick.color": jv.INK2,
                         "axes.labelcolor": jv.INK2, "pdf.fonttype": 42})


def save(fig, base: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(f"{base}.{ext}", dpi=180, facecolor=jv.SURFACE)
    plt.close(fig)


def draw_sessions(rows: list, titles: list, base: str) -> None:
    rc()
    methods = [m for m in pto.METHODS if any(r["method"] == m[0] for r in rows)]
    caps, values, gaps = sorted({r["cap"] for r in rows}), [r["ttft_mean_s"] for r in rows], missing(rows)
    fig, axes = plt.subplots(1, len(methods), figsize=(13.6, 4.1), facecolor=jv.SURFACE, sharex=True, sharey=True,
                             squeeze=False)
    for ax, (m, label, _short, color) in zip(axes[0], methods):
        jv.style(ax, label, "seconds" if ax is axes[0][0] else "")
        others = [r for r in rows if r["method"] != m]
        ax.plot([r["sessions_in_service"] for r in others], [r["ttft_mean_s"] for r in others], ls="none", marker="o",
                ms=2.6, mfc=jv.AXIS, mec="none", zorder=1)
        for full in ("no", "yes"):
            pts = [r for r in rows if r["method"] == m and r["all_slots_in_use"] == full]
            ax.plot([r["sessions_in_service"] for r in pts], [r["ttft_mean_s"] for r in pts], ls="none", marker="o",
                    ms=4.0, mfc=color if full == "yes" else jv.SURFACE, mec=color, mew=0.9, zorder=3)
        pto.log_axis(ax, values)
        for cap in [c for c, lack in gaps.items() if any(x[0] == m for x in lack)]:
            ax.annotate(f"cap {cap}:\nstill running", (cap, ax.get_ylim()[0]), xytext=(0, 5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.5, color=jv.INK2, linespacing=1.15)
        ax.set_xticks([0] + caps)
        ax.set_xlim(-0.04 * max(caps), 1.05 * max(caps))
        ax.set_xlabel("sessions in service (measured)", color=jv.INK2)
    key = dict(ls="none", marker="o", ms=5.0, mew=1.0)
    axes[0][0].plot([], [], mfc=jv.INK2, mec=jv.INK2, label="All slots in use", **key)
    axes[0][0].plot([], [], mfc=jv.SURFACE, mec=jv.INK2, label="Run filling or draining", **key)
    axes[0][0].plot([], [], ls="none", marker="o", ms=3.6, mfc=jv.AXIS, mec="none", label="The other methods")
    pto.header(fig, axes[0][0], titles, x=0.045)
    fig.subplots_adjust(top=0.76, bottom=0.14, left=0.045, right=0.99, wspace=0.07)
    save(fig, base)


def draw_tokens(rows: list, tokens: str, titles: list, base: str) -> None:
    rc()
    x_key, x_label = TOKENS[tokens]
    full = [r for r in rows if r["all_slots_in_use"] == "yes"]
    caps, gaps = sorted({r["cap"] for r in full}), missing(rows)
    fig, axes = plt.subplots(1, len(caps), figsize=(13.6, 4.4), facecolor=jv.SURFACE, squeeze=False)
    for ax, cap in zip(axes[0], caps):
        lack = ", ".join(m[2] for m in gaps.get(cap, []))
        jv.style(ax, f"Cap {cap}" + (f" ({lack}: still running)" if lack else ""), "seconds" if ax is axes[0][0] else "")
        sel = [r for r in full if r["cap"] == cap]
        for m, label, _short, color in pto.METHODS:
            pts = [r for r in sel if r["method"] == m]
            ax.plot([r[x_key] for r in pts], [r["ttft_mean_s"] for r in pts], ls="none", marker=pvc.MARKERS.get(m, "o"),
                    ms=4.6, mfc=color, mec=jv.SURFACE, mew=0.5, zorder=3 if m == pto.OURS else 2)
        ax.set_xlim(0, 1.06 * max(r[x_key] for r in sel))
        ax.set_ylim(0, 1.06 * max(r["ttft_mean_s"] for r in sel))
        ax.set_xlabel(x_label, color=jv.INK2)
    for m, label, _short, color in pto.METHODS:
        if any(r["method"] == m for r in full):
            axes[0][0].plot([], [], ls="none", marker=pvc.MARKERS.get(m, "o"), ms=6.0, mfc=color, mec=jv.SURFACE, mew=0.5,
                            label=label)
    pto.header(fig, axes[0][0], titles, x=0.045, ncol=5)
    fig.subplots_adjust(top=0.79, bottom=0.135, left=0.045, right=0.99, wspace=0.2)
    save(fig, base)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cell", help="the cell folder holding points/, absolute or relative to agent_cache/")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bin-s", type=int, default=300, help="seconds per time point, a multiple of 60")
    ap.add_argument("--partial", action="store_true", help="also take the finished runs of a point still running")
    ap.add_argument("--tokens", choices=tuple(TOKENS), default="output", help="the tokens figure's x axis")
    a = ap.parse_args()
    if a.bin_s <= 0 or a.bin_s % LANES_S:
        sys.exit(f"STOP: --bin-s must be a multiple of {LANES_S}, the client's sampling of the sessions in service")
    cell = a.cell if os.path.isabs(a.cell) else os.path.join(cs.AC, a.cell)
    rows, s = gather(cell=cell, seed=a.seed, bin_s=a.bin_s, partial=a.partial)
    if not rows:
        sys.exit(f"STOP: no point of seed {a.seed} in {cell}/points has a run to draw")
    model = pto.env(os.path.join(cs.AC, s["MODEL_PROFILE"]))["MODEL"].split("/")[-1]
    bench = pto.BENCHMARKS.get(os.path.basename(s["TRACE"]).split(".")[0], s["TRACE"])
    per = f"per {a.bin_s // 60}-minute time point" if a.bin_s > LANES_S else "per minute"
    out = os.path.join(cell, "figures")
    os.makedirs(out, exist_ok=True)
    base = os.path.join(out, "time_points")
    draw_sessions(rows=rows, base=f"{base}_sessions_s{a.seed}",
                  titles=[f"{model}, {bench}: mean TTFT (log scale) against the sessions in service, {per}",
                          f"{model}, {bench}: TTFT against the sessions in service"])
    draw_tokens(rows=rows, tokens=a.tokens, base=f"{base}_tokens_s{a.seed}",
                titles=[f"{model}, {bench}: mean TTFT against {TOKENS[a.tokens][1]}, {per} with all slots in use",
                        f"{model}, {bench}: TTFT against tokens per second"])
    with open(f"{base}_s{a.seed}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    full = sum(r["all_slots_in_use"] == "yes" for r in rows)
    print(f"{len(rows)} time points, {full} with all slots in use; wrote {base}_s{a.seed}.csv, "
          f"{base}_sessions_s{a.seed}.png and .pdf, {base}_tokens_s{a.seed}.png and .pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
