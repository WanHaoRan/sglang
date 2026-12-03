"""Mean, median and 99th-percentile TTFT against the cap, one line per method, for one cell and seed. Needs matplotlib, which
the sglang_hicache container has (run it there as the host user, so the figures stay yours):

    docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl sglang_hicache python3 -B \
        /sgl-workspace/sglang/agent_cache/evaluations/scripts/plot_ttft_vs_cap.py \
        evaluations/headline/14B_FreeInference [--seed 0]

Writes <cell>/figures/ttft_vs_cap_s<seed>.png, .pdf and .csv. A point (points/n<N>_s<seed>/) counts once every method
of its queue is in its manifest, so a running point is left out until it ends. Each value is over every request the
method answered in that run (cell_summary.py's requests, percentile xs[min(n - 1, int(p * n))]); a request still
unanswered when a wall-capped client stopped has no record and is not counted. Colours and legend names are
plot_ttft_over_time.py's; each method also has its own marker, so a line reads without its colour. The figure has no
footnote; the CSV has every value drawn, the 95th percentile, and how many first requests each run answered.
"""
import argparse
import csv
import json
import os
import re
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_ttft_over_time as pto  # noqa: E402  (imports cell_summary and jit_vs_hicache, selects the Agg backend)

cs, jv, plt = pto.cs, pto.jv, pto.plt
MARKERS = {"unified": "o", "sglang_hicache": "s", "vllm_lmcache": "^", "continuum_lmcache": "D", "tokencake": "v"}
STATS = (("mean", "Mean time to first token (log scale)"),
         ("p50", "Median time to first token (log scale)"),
         ("p99", "99th-percentile time to first token (log scale)"))


def answered(path: str) -> tuple:
    """(TTFT of every answered request, TTFT of the answered first requests (stream 0, request 0), the summary)."""
    ttft, first, summary = [], [], {}
    for line in open(path):
        d = json.loads(line)
        if d.get("kind") == "req" and d.get("phase") == "profile" and d.get("ttft") is not None and not d.get("error"):
            ttft.append(d["ttft"])
            if d["stream"] == 0 and d["k"] == 0:
                first.append(d["ttft"])
        elif d.get("kind") == "summary":
            summary = d
    return ttft, first, summary


def complete_points(cell: str, seed: int) -> list:
    """(cap, point folder) of every point of this seed whose manifest holds every method of its queue, by cap."""
    out = []
    for name in sorted(os.listdir(os.path.join(cell, "points"))):
        m = re.fullmatch(rf"n(\d+)_s{seed}", name)
        pd = os.path.join(cell, "points", name)
        if not m or not os.path.exists(os.path.join(pd, "manifest.txt")):
            continue
        done = {line.split()[0] for line in open(os.path.join(pd, "manifest.txt")) if line.split()}
        if set(cs.trees_of(pd)) <= done:
            out.append((int(m[1]), pd))
    return sorted(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cell", help="the cell folder holding points/, absolute or relative to agent_cache/")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cell = a.cell if os.path.isabs(a.cell) else os.path.join(cs.AC, a.cell)
    points = complete_points(cell, a.seed)
    if not points:
        sys.exit(f"STOP: no point of seed {a.seed} in {cell}/points has every method done")
    rows, walled, s = [], {}, None
    for cap, pd in points:
        s = cs.settings(pd)
        for line in open(os.path.join(pd, "manifest.txt")):
            f = line.split()
            if len(f) < 3:
                continue
            ttft, first, summary = answered(os.path.join(cs.RES, f[1], f[2], "client.jsonl"))
            if summary["elapsed_s"] >= float(s["DURATION"]) - 1:
                walled.setdefault(cap, []).append(f[0])
            rows.append(dict(method=f[0], cap=cap, requests=len(ttft), ttft_mean_s=round(st.mean(ttft), 4),
                             ttft_p50_s=cs.q(ttft, 0.5),
                             ttft_p95_s=cs.q(ttft, 0.95), ttft_p99_s=cs.q(ttft, 0.99), first_requests=len(first),
                             first_ttft_p50_s=cs.q(first, 0.5),
                             ended="wall" if f[0] in walled.get(cap, []) else "done"))
    methods = [m for m in pto.METHODS if any(r["method"] == m[0] for r in rows)]
    caps = [c for c, _ in points]

    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": jv.AXIS, "xtick.color": jv.INK2, "ytick.color": jv.INK2,
                         "axes.labelcolor": jv.INK2, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, len(STATS), figsize=(12.0, 4.2), facecolor=jv.SURFACE)
    for ax, (key, title) in zip(axes, STATS):
        jv.style(ax, title, "seconds")
        values = []
        for m, label, _short, color in methods:
            pts = sorted((r["cap"], r[f"ttft_{key}_s"]) for r in rows if r["method"] == m)
            values += [v for _c, v in pts]
            ax.plot(*zip(*pts), color=color, lw=1.8, marker=MARKERS.get(m, "o"), ms=6.5, mfc=color, mec=jv.SURFACE,
                    mew=1.0, label=label, zorder=3 if m == pto.OURS else 2)
        pto.log_axis(ax, values)
        ax.set_xticks(caps)
        ax.set_xlim(min(caps) - 0.08 * (max(caps) - min(caps) or 1), max(caps) + 0.08 * (max(caps) - min(caps) or 1))
        ax.set_xlabel("cap: sessions in service at once", color=jv.INK2)
    fig.align_ylabels(axes)

    prof = pto.env(os.path.join(cs.AC, s["MODEL_PROFILE"]))
    model = prof["MODEL"].split("/")[-1]
    bench = pto.BENCHMARKS.get(os.path.basename(s["TRACE"]).split(".")[0], s["TRACE"])
    pto.header(fig, axes[0], [f"{model}, {bench}: mean, median and 99th-percentile TTFT by cap",
                              f"{model}, {bench}: TTFT by cap"], x=0.065)
    # No footnote (the author's choice, 2026-12-03): the values, run settings and caveats are in the CSV and the README.
    fig.subplots_adjust(top=0.74, bottom=0.15, left=0.065, right=0.985, wspace=0.26)

    out = os.path.join(cell, "figures")
    os.makedirs(out, exist_ok=True)
    base = os.path.join(out, f"ttft_vs_cap_s{a.seed}")
    for ext in ("png", "pdf"):
        fig.savefig(f"{base}.{ext}", dpi=180, facecolor=jv.SURFACE)
    plt.close(fig)
    with open(f"{base}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"caps {caps}; wrote {base}.png, .pdf and .csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
