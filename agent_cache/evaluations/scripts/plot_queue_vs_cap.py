"""Mean, median and 99th-percentile queuing delay against the cap, one line per method, for one cell and seed: the
companion of plot_ttft_vs_cap.py. Needs matplotlib, which the sglang_hicache container has (run it there as the host
user, so the figures stay yours):

    docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl sglang_hicache python3 -B \
        /sgl-workspace/sglang/agent_cache/evaluations/scripts/plot_queue_vs_cap.py \
        evaluations/headline/14B_FreeInference [--seed 0]

Writes <cell>/figures/queue_vs_cap_s<seed>.png, .pdf and .csv. The queuing delay is each server's own clock, from a
request entering its waiting queue to its first forward pass, over the requests the client answered:
  SGLang (ReqTimeStats queue_duration in server.log)  wait-queue entry to the first forward, plus any re-queued time
                                                      after a retraction; it includes waiting for a storage read
  Continuum (scheduler_timestamps)                    arrival to the first waiting_to_running; its mean agrees with
                                                      vLLM's histogram to 0.1 % at caps 24 and 128 (2026-12-03)
  other vLLM-based servers (metrics_end_vllm.txt)     vLLM's request_queue_time histogram, first QUEUED to first
                                                      SCHEDULED; vLLM 0.33 schedules a request only once its KV
                                                      transfer is done, so a wait for LMCache counts as queueing
The histogram gives the mean exactly (sum over count; its count equals the client's answered requests) but no
per-request values, and interpolating within its buckets misses by up to 85 times in the first one (0 to 0.3 s) and
by half in the wide upper ones (checked on the three servers with per-request times). So for those servers a
percentile is drawn as the range the records allow: at least its bucket's lower edge, at most the same percentile of
the client's TTFT (a request's queuing delay is part of its TTFT). A range with no lower bound is an arrow down from
its upper bound. No footnote: the CSV has every value, range and source.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_ttft_vs_cap as pvc  # noqa: E402  (imports plot_ttft_over_time, cell_summary, matplotlib's Agg backend)

pto, cs, jv, plt = pvc.pto, pvc.cs, pvc.jv, pvc.plt
sys.path.insert(0, os.path.join(cs.AC, "scripts"))
import c30_records as rec  # noqa: E402

from matplotlib.lines import Line2D  # noqa: E402

STATS = (("mean", None, "Mean queuing delay (log scale)"), ("p50", 0.5, "Median queuing delay (log scale)"),
         ("p99", 0.99, "99th-percentile queuing delay (log scale)"))
REQ_TIME = re.compile(r"ReqTimeStats\(rid=([^,]+),.*?queue_duration=([\d.]+)ms")
HIST = re.compile(r'^vllm:request_queue_time_seconds_bucket\{[^}]*le="([^"]+)"[^}]*\} ([\d.e+]+)', re.M)
HIST_SUM = re.compile(r"^vllm:request_queue_time_seconds_sum\{[^}]*\} ([\d.e+]+)", re.M)
HIST_COUNT = re.compile(r"^vllm:request_queue_time_seconds_count\{[^}]*\} ([\d.e+]+)", re.M)
RANGE_OFFSET = 0.015   # x offset of a range bar, as a share of the cap span, so two ranges at one cap stay apart


def answered(client: str) -> tuple:
    """(rid -> TTFT, raw records) of the requests the client answered."""
    raw = rec.read_raw(client)
    return {r["rid"]: r["ttft"] for r in raw["reqs"] if rec.answered(r)}, raw


def sglang_delays(run_dir: str, rids: dict) -> list:
    out = []
    for line in open(os.path.join(run_dir, "server.log"), errors="replace"):
        if "ReqTimeStats(rid=" in line:
            g = REQ_TIME.search(line)
            if g and g[1] in rids:
                out.append(float(g[2]) / 1000)
    return out


def continuum_delays(run_dir: str, raw: dict) -> list:
    rec.MATCH_TOL_S = 10.0   # timeline_point.py's window: sends reached the scheduler up to 5.46 s late at cap 128
    reqs = [r for r in raw["reqs"] if rec.answered(r)]
    pairs, _unmatched_server, unmatched = rec.match(reqs, rec.load_scheduler(run_dir, raw["t_start"]), raw["args"]["tag"])
    if unmatched:
        sys.exit(f"STOP: {run_dir}: {len(unmatched)} answered requests have no request in scheduler_timestamps")
    return [s.first_run - s.arrival for _r, s in pairs]


def histogram(run_dir: str) -> tuple:
    """([(upper edge, cumulative count)], sum, count) of vLLM's request_queue_time histogram."""
    txt = open(os.path.join(run_dir, "metrics_end_vllm.txt")).read()
    buckets = [(math.inf if le == "+Inf" else float(le), float(n)) for le, n in HIST.findall(txt)]
    return buckets, float(HIST_SUM.search(txt)[1]), float(HIST_COUNT.search(txt)[1])


def bucket_floor(buckets: list, p: float, count: float) -> float:
    """The lower edge of the bucket holding cs.q's rank min(n - 1, int(p * n)) (0-based), so the percentile is >= it."""
    rank, lo = min(count - 1, int(p * count)) + 1, 0.0
    for upper, cum in buckets:
        if cum >= rank:
            return lo
        lo = upper
    return lo


def method_row(label: str, cap: int, run_dir: str, client: str) -> dict:
    ttft, raw = answered(client)
    row = dict(method=label, cap=cap, requests=len(ttft), ttft_mean_s=round(st.mean(ttft.values()), 4))
    if any("ReqTimeStats(rid=" in line for line in open(os.path.join(run_dir, "server.log"), errors="replace")):
        delays, source = sglang_delays(run_dir, ttft), "SGLang ReqTimeStats (per request)"
    elif os.path.exists(os.path.join(run_dir, "scheduler_timestamps")):
        delays, source = continuum_delays(run_dir, raw), "Continuum scheduler_timestamps (per request)"
    else:
        delays, source = None, "vLLM request_queue_time histogram (sum and count; percentiles as ranges)"
    row["source"] = source
    if delays is not None:
        if len(delays) != len(ttft):
            sys.exit(f"STOP: {run_dir}: {len(delays)} queue times for {len(ttft)} answered requests")
        row["queue_mean_s"] = round(st.mean(delays), 4)
        for key, p, _t in STATS[1:]:
            v = round(cs.q(delays, p), 5)
            row.update({f"queue_{key}_s": v, f"queue_{key}_lo_s": v, f"queue_{key}_hi_s": v})
        return row
    buckets, total, count = histogram(run_dir)
    if count != len(ttft):
        sys.exit(f"STOP: {run_dir}: the histogram counts {count:.0f} requests, the client answered {len(ttft)}")
    row["queue_mean_s"] = round(total / count, 4)
    for key, p, _t in STATS[1:]:
        lo, hi = bucket_floor(buckets, p, count), cs.q(list(ttft.values()), p)
        row.update({f"queue_{key}_s": None, f"queue_{key}_lo_s": round(lo, 4), f"queue_{key}_hi_s": hi})
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cell", help="the cell folder holding points/, absolute or relative to agent_cache/")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cell = a.cell if os.path.isabs(a.cell) else os.path.join(cs.AC, a.cell)
    points = pvc.complete_points(cell, a.seed)
    if not points:
        sys.exit(f"STOP: no point of seed {a.seed} in {cell}/points has every method done")
    rows, s = [], None
    for cap, pd in points:
        s = cs.settings(pd)
        for line in open(os.path.join(pd, "manifest.txt")):
            f = line.split()
            if len(f) >= 3:
                rows.append(method_row(f[0], cap, os.path.join(cs.RES, f[1]), os.path.join(cs.RES, f[1], f[2], "client.jsonl")))
    methods = [m for m in pto.METHODS if any(r["method"] == m[0] for r in rows)]
    caps = [c for c, _ in points]
    span = (max(caps) - min(caps)) or 1

    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": jv.AXIS, "xtick.color": jv.INK2, "ytick.color": jv.INK2,
                         "axes.labelcolor": jv.INK2, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, len(STATS), figsize=(12.0, 4.2), facecolor=jv.SURFACE)
    ranged = sorted({r["method"] for r in rows if r["queue_p50_s"] is None})
    for ax, (key, _p, title) in zip(axes, STATS):
        jv.style(ax, title, "seconds")
        values = []
        for m, label, _short, color in methods:
            mine = sorted((r for r in rows if r["method"] == m), key=lambda r: r["cap"])
            marker, z = pvc.MARKERS.get(m, "o"), 3 if m == pto.OURS else 2
            if key == "mean" or m not in ranged:
                xs, ys = [r["cap"] for r in mine], [r[f"queue_{key}_s"] for r in mine]
                values += ys
                ax.plot(xs, ys, color=color, lw=1.8, marker=marker, ms=6.5, mfc=color, mec=jv.SURFACE, mew=1.0,
                        label=label, zorder=z)
                continue
            dx = RANGE_OFFSET * span * (1 if ranged.index(m) % 2 else -1)
            for r in mine:   # a range: a bar from the lower bound (or an arrow when there is none) to the upper
                lo, hi, x = r[f"queue_{key}_lo_s"], r[f"queue_{key}_hi_s"], r["cap"] + dx
                values += [hi] + ([lo] if lo > 0 else [])
                if lo > 0:
                    ax.plot([x, x], [lo, hi], color=color, lw=2.2, solid_capstyle="butt", zorder=z)
                    ax.plot([x], [math.sqrt(lo * hi)], ls="none", marker=marker, ms=6.5, mfc=jv.SURFACE, mec=color,
                            mew=1.4, zorder=z + 1)
                else:
                    ax.annotate("", xy=(x, hi / 4), xytext=(x, hi), zorder=z,
                                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8, mutation_scale=9))
                    ax.plot([x], [hi], ls="none", marker=marker, ms=6.5, mfc=jv.SURFACE, mec=color, mew=1.4, zorder=z + 1)
        lo_all = min(v for v in values if v > 0)
        if key != "mean" and ranged:   # room under the upper-bound arrows
            lo_all = min([lo_all] + [r[f"queue_{key}_hi_s"] / 4 for r in rows if r["method"] in ranged])
        pto.log_axis(ax, [lo_all] + values)
        ax.set_xticks(caps)
        ax.set_xlim(min(caps) - 0.08 * span, max(caps) + 0.08 * span)
        ax.set_xlabel("cap: sessions in service at once", color=jv.INK2)
    fig.align_ylabels(axes)

    prof = pto.env(os.path.join(cs.AC, s["MODEL_PROFILE"]))
    model = prof["MODEL"].split("/")[-1]
    bench = pto.BENCHMARKS.get(os.path.basename(s["TRACE"]).split(".")[0], s["TRACE"])
    handles, labels = axes[0].get_legend_handles_labels()
    if ranged:
        handles.append(Line2D([], [], color=jv.INK2, lw=2.2, marker="o", ms=6.5, mfc=jv.SURFACE, mec=jv.INK2, mew=1.4))
        labels.append("hollow + bar: range from vLLM's histogram and the TTFT (no per-request log)")
    axes[0].legend_ = None
    rows_n = -(-len(handles) // 3)
    order = [r * 3 + c for c in range(3) for r in range(rows_n) if r * 3 + c < len(handles)]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left", bbox_to_anchor=(0.065, 0.958),
               ncol=3, frameon=False, fontsize=9.5, handlelength=1.8, columnspacing=1.6, labelcolor=jv.INK)
    fig.text(0.065, 0.985, f"{model}, {bench}: mean, median and 99th-percentile queuing delay by cap", fontsize=12,
             color=jv.INK, va="top", weight="semibold")
    fig.subplots_adjust(top=0.70, bottom=0.15, left=0.065, right=0.985, wspace=0.26)

    out = os.path.join(cell, "figures")
    os.makedirs(out, exist_ok=True)
    base = os.path.join(out, f"queue_vs_cap_s{a.seed}")
    for ext in ("png", "pdf"):
        fig.savefig(f"{base}.{ext}", dpi=180, facecolor=jv.SURFACE)
    plt.close(fig)
    for r in rows:
        r["queue_share_of_mean_ttft"] = round(r["queue_mean_s"] / r["ttft_mean_s"], 4)
    with open(f"{base}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"caps {caps}; ranges for {ranged or 'none'}; wrote {base}.png, .pdf and .csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
