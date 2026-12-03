"""TTFT over one point's run, one line per method, in the timeline style of scripts/jit_vs_hicache.py. CPU only; needs
matplotlib, which the sglang_hicache container has (run it there as the host user, so the figures stay yours):

    docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl sglang_hicache python3 -B \
        /sgl-workspace/sglang/agent_cache/evaluations/scripts/plot_ttft_over_time.py \
        evaluations/headline/14B_FreeInference/points/n24_s0 [--bin-s 300]

The point folder is absolute or relative to agent_cache/. Writes <cell>/figures/<point>_ttft_over_time.png, .pdf and
.csv, where <cell> is the folder holding points/ (e.g. headline/14B_FreeInference/figures/n24_s0_ttft_over_time.png).
Panels over bins of send time: mean, median and 99th-percentile TTFT (log scale), and requests sent per second. Every
request the client answered counts in the bin of its send time. A request still unanswered when the client stopped has
no record, so a wall-capped run's last bins miss its slowest requests (the footnote names such runs). The footnote's
whole-run numbers come from cell_summary.py, so they match the point's table; each method's host memory and SSD come
from its run.txt.
"""
import argparse
import csv
import json
import os
import re
import statistics as st
import sys
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
AC = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(AC, "scripts"))
import cell_summary as cs  # noqa: E402
import jit_vs_hicache as jv  # noqa: E402  (style helpers; selects the Agg backend)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

# Legend order, short names and colours of scripts/c30_baseline_figures.py, so a method keeps its colour across figures.
METHODS = (("unified", "Unified design (ours)", "ours", "#a0307a"),
           ("sglang_hicache", "SGLang + HiCache", "SGLang + HiCache", "#2a78d6"),
           ("vllm_lmcache", "vLLM + LMCache", "vLLM + LMCache", "#1baf7a"),
           ("continuum_lmcache", "Continuum + LMCache", "Continuum + LMCache", "#4a3aa7"),
           ("tokencake", "TokenCake", "TokenCake", "#eda100"))
OURS = "unified"
BENCHMARKS = {"freeinference_swebench": "FreeInference SWE-bench", "lmcache_agentic": "LMCache agentic",
              "copilot2026_span90m_vs": "GitHub Copilot 2026"}
PANELS = (("mean", "Mean time to first token (log scale)", "seconds"),
          ("p50", "Median time to first token (log scale)", "seconds"),
          ("p99", "99th-percentile time to first token (log scale)", "seconds"),
          ("rate", "Requests sent per second", "requests/s"))
LOG_TICKS = ((0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000),
             (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000))
NB = "\u00a0"   # a no-break space: textwrap does not split a number from its unit there
# With cell_summary's percentile, xs[min(n - 1, int(p * n))], the p99 of 100 requests or fewer is the slowest one.
FEW = 100


def env(path: str) -> dict:
    out = {}
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k] = v.strip("'")
    return out


def requests_of(path: str) -> list:
    """(send time in seconds since the client started, TTFT) of every answered request of the run."""
    out = []
    for line in open(path):
        d = json.loads(line)
        if d.get("kind") == "req" and d.get("phase") == "profile" and d.get("ttft") is not None and not d.get("error"):
            out.append((d["t_send"], d["ttft"]))
    return out


def last_start_s(path: str, k: int):
    """When the run's last session started, if all K finished; else None (the slots may have stayed full to the end)."""
    starts = []
    for line in open(path):
        d = json.loads(line)
        if d.get("kind") == "play" and d.get("start") is not None:
            starts.append(d["start"])
    return max(starts) if k and len(starts) >= k else None


def bins_of(reqs: list, bin_s: int) -> dict:
    by = {}
    for t, ttft in reqs:
        by.setdefault(int(t // bin_s), []).append(ttft)
    return {b: dict(n=len(v), mean=st.mean(v), p50=cs.q(v, 0.5), p90=cs.q(v, 0.9), p99=cs.q(v, 0.99),
                    rate=len(v) / bin_s) for b, v in sorted(by.items())}


def tiers(run_dir: str) -> tuple:
    """(host memory as the run states it, whether it has an SSD tier), from the run's run.txt."""
    kv = env(os.path.join(run_dir, "run.txt"))
    m = re.match(r"([\d.]+)(?: \(([\d.]+) GiB\))?", kv.get("host_gb", ""))
    if not m:
        sys.exit(f"STOP: no host_gb in {run_dir}/run.txt")
    gb, gib = float(m[1]), float(m[2]) if m[2] else None
    host = f"{gib:g}{NB}GiB" if gib and abs(gib * 2**30 / 1e9 - gb) > 0.5 else f"{gb:g}{NB}GB"
    return host, kv.get("ssd") != "none"


def log_axis(ax, values: list) -> None:
    lo, hi = min(values) / 1.4, max(values) * 1.4
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    for steps in LOG_TICKS:   # 1-3-10 when it gives three ticks, else 1-2-5
        ticks = [t for t in steps if lo <= t <= hi]
        if len(ticks) >= 3:
            break
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.yaxis.set_minor_locator(NullLocator())


def fits(fig, artist, right: float = 0.985) -> bool:
    return artist.get_window_extent(fig.canvas.get_renderer()).x1 <= right * fig.bbox.width


def header(fig, ax, titles: list, x: float, ncol: int = 3) -> None:
    """jv.header's layout in rows of three (matplotlib fills legend columns first, so reorder to read by rows), with the
    first title that fits the width."""
    handles, labels = ax.get_legend_handles_labels()
    rows = -(-len(handles) // ncol)
    order = [r * ncol + c for c in range(ncol) for r in range(rows) if r * ncol + c < len(handles)]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left", bbox_to_anchor=(x, 0.958),
               ncol=ncol, frameon=False, fontsize=9.5, handlelength=1.8, columnspacing=1.6, labelcolor=jv.INK)
    for title in titles:
        t = fig.text(x, 0.985, title, fontsize=12, color=jv.INK, va="top", weight="semibold")
        if fits(fig, t) or title is titles[-1]:
            return
        t.remove()


def footnote(fig, x: float, paragraphs: list) -> int:
    """jv.footnote's text, each paragraph wrapped at the most characters a line that still ends inside the figure
    (measured on the renderer); returns the number of lines."""
    for width in range(170, 59, -2):
        text = "\n".join(textwrap.fill(p, width) for p in paragraphs)
        t = fig.text(x, 0.012, text, fontsize=8, color=jv.INK2, va="bottom", linespacing=1.45)
        if fits(fig, t):
            return text.count("\n") + 1
        t.remove()
    sys.exit("STOP: the footnote does not fit at 60 characters a line")


def listing(values: list, fmt=str) -> str:
    v = [fmt(x) for x in values]
    return v[0] if len(v) == 1 else ", ".join(v[:-1]) + " and " + v[-1]


def ordinal(k: int) -> str:
    return f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')}"


def each(values: list, fmt=str) -> str:
    """One value when every method has it, else the values in the legend's order."""
    return fmt(values[0]) if len(set(values)) == 1 else listing(values, fmt)


def paragraphs_of(s: dict, prof: dict, methods: list, whole: dict, tier: dict, last: dict) -> list:
    n, w = int(s["CAP"]), [whole[m[0]] for m in methods]
    short = {m[0]: m[2] for m in methods}
    num = lambda v: f"{v:,}"
    first = (f"Mean TTFT in seconds, methods in the legend's order: whole run "
             f"{listing([r['ttft_mean'] for r in w], lambda v: f'{v:.3f}')}; the {ordinal(n + 1)} to {ordinal(2 * n)} "
             f"sessions to arrive, which find all {n} slots taken ({each([r['steady_n'] for r in w], num)} requests"
             f"{' each' if len({r['steady_n'] for r in w}) == 1 else ''}), "
             f"{listing([r['steady_mean'] for r in w], lambda v: f'{v:.3f}')}. Whole-run p99: "
             f"{listing([r['ttft_p99'] for r in w], lambda v: f'{v:.2f}')}. TTFT leaves out a session's wait for a "
             f"slot (mean {listing([round(r['slot_wait_mean']) for r in w], num)}{NB}s).")
    k = int(next(iter(whole.values()))["K"] or 0)
    load = (f"The {k} sessions arrive at {s['RATE']} a second and at most {n} run at once, with recorded gaps "
            f"x{s['GAP']} capped at {int(s['GAP_CAP']):,}{NB}s.")
    starts = [v for v in last.values() if v is not None]
    if len(starts) == len(methods):
        load += (f" The slots stay full until the last session starts (shaded: minute {min(starts) / 60:.1f} to "
                 f"{max(starts) / 60:.1f}), then the run drains.")
    load += f" Hollow points: bins of {FEW} requests or fewer, whose p99 is their slowest request."
    walled = [short[m[0]] for m in methods if float(s.get("DURATION") or 0)
              and (whole[m[0]]["elapsed_s"] or 0) >= float(s["DURATION"]) - 1]
    if walled:
        load += (f" {listing(walled)} ended at the {float(s['DURATION']) / 3600:g} h wall cap; requests unanswered then "
                 f"have no record, so their last bins miss them.")
    hosts = {m[0]: tier[m[0]][0] for m in methods}
    common = max(set(hosts.values()), key=list(hosts.values()).count)
    odd = [f"{short[m]} {h}" for m, h in hosts.items() if h != common]
    no_ssd = [short[m[0]] for m in methods if not tier[m[0]][1]]
    ssd = ("all also use the SSD" if not no_ssd else
           "none uses the SSD" if len(no_ssd) == len(methods) else f"all but {listing(no_ssd)} also use the SSD")
    setup = (f"Sessions finished: {each([r['sessions'] for r in w])}; requests answered: "
             f"{each([r['requests'] for r in w], num)}; errors: {each([r['errors'] or 0 for r in w])}. Every method "
             f"has the same {int(prof['GPU_KV_TOKENS']):,}-token GPU pool on one H200 and {common} of host memory"
             f"{' (' + ', '.join(odd) + ')' if odd else ''}; {ssd}. One run each (seed {s['SEED']}). Where lines "
             f"coincide, ours is drawn on top.")
    return [first, load, setup]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("point")
    ap.add_argument("--bin-s", type=int, default=300)
    a = ap.parse_args()
    pd = a.point if os.path.isabs(a.point) else os.path.join(AC, a.point)
    s = env(os.path.join(pd, "settings.env"))
    prof = env(os.path.join(AC, s["MODEL_PROFILE"]))
    n, point = int(s["CAP"]), os.path.basename(os.path.normpath(pd))
    trees = cs.trees_of(pd)
    runs = {}
    for line in open(os.path.join(pd, "manifest.txt")):
        f = line.split()
        if len(f) >= 3:
            runs[f[0]] = (os.path.join(cs.RES, f[1]), os.path.join(cs.RES, f[1], f[2], "client.jsonl"))
    methods = [m for m in METHODS if m[0] in runs]
    unknown = sorted(set(runs) - {m[0] for m in methods})
    if unknown:
        sys.exit(f"STOP: no colour for {unknown}; add them to METHODS")
    data = {m[0]: bins_of(requests_of(runs[m[0]][1]), a.bin_s) for m in methods}
    whole = {m[0]: dict(cs.arm(runs[m[0]][1], n), K=trees.get(m[0])) for m in methods}
    tier = {m[0]: tiers(runs[m[0]][0]) for m in methods}
    last = {m[0]: last_start_s(runs[m[0]][1], trees.get(m[0]) or 0) for m in methods}

    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": jv.AXIS, "xtick.color": jv.INK2, "ytick.color": jv.INK2,
                         "axes.labelcolor": jv.INK2, "pdf.fonttype": 42})
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(8.6, 10.8), sharex=True, facecolor=jv.SURFACE)
    end = max(max(b) for b in data.values())
    starts = [v for v in last.values() if v is not None]
    for ax, (key, title, unit) in zip(axes, PANELS):
        jv.style(ax, title, unit)
        if len(starts) == len(methods):
            ax.axvspan(min(starts) / 60, max(starts) / 60, color=jv.GRID, alpha=0.55, lw=0, zorder=0)
        values = []
        for m, label, _, color in methods:
            bs = data[m]
            z = 3 if m == OURS else 2
            x = [(b + 0.5) * a.bin_s / 60 for b in bs]
            y = [bs[b][key] for b in bs]
            values += y
            ax.plot(x, y, color=color, lw=1.8, label=label, solid_capstyle="round", zorder=z)
            few = [bs[b]["n"] <= FEW and key != "rate" for b in bs]
            for hollow in (False, True):
                pts = [(xi, yi) for xi, yi, f in zip(x, y, few) if f == hollow]
                if pts:
                    ax.plot(*zip(*pts), ls="none", marker="o", ms=3.4 if hollow else 2.6, color=color, zorder=z,
                            mfc=jv.SURFACE if hollow else color, mew=1.0)
        if key == "rate":
            ax.set_ylim(bottom=0)
        else:
            log_axis(ax, values)
    if len(starts) == len(methods):   # labelled in the rate panel, whose top is clear of the lines there
        rate = axes[-1]
        rate.text((min(starts) + max(starts)) / 120, 0.97, "last sessions start", transform=rate.get_xaxis_transform(),
                  ha="center", va="top", fontsize=8.5, color=jv.INK2)
    axes[-1].set_xlim(0, (end + 1) * a.bin_s / 60)
    axes[-1].set_xlabel(f"minutes since the client started (send time, {a.bin_s // 60}-minute bins)")
    fig.align_ylabels(axes)

    model = prof["MODEL"].split("/")[-1]
    trace = os.path.basename(s["TRACE"]).split(".")[0]
    bench = BENCHMARKS.get(trace, trace)
    header(fig, axes[0], [f"{model}, {bench}, at most {n} sessions at once: TTFT over the run",
                          f"{model}, {bench}, {n} sessions at once: TTFT over the run"], x=0.085)
    lines = footnote(fig, 0.085, paragraphs_of(s, prof, methods, whole, tier, last))
    fig.subplots_adjust(top=0.878, bottom=0.07 + 0.0148 * lines, left=0.085, right=0.97, hspace=0.42)

    out = os.path.join(os.path.dirname(os.path.dirname(os.path.normpath(pd))), "figures")
    os.makedirs(out, exist_ok=True)
    base = os.path.join(out, f"{point}_ttft_over_time")
    for ext in ("png", "pdf"):
        fig.savefig(f"{base}.{ext}", dpi=180, facecolor=jv.SURFACE)
    plt.close(fig)
    with open(f"{base}.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["method", "bin_start_min", "requests", "requests_per_s", "ttft_mean_s", "ttft_p50_s",
                     "ttft_p90_s", "ttft_p99_s"])
        for m in methods:
            for b, v in data[m[0]].items():
                wr.writerow([m[0], b * a.bin_s // 60, v["n"], round(v["rate"], 4), round(v["mean"], 4), v["p50"],
                             v["p90"], v["p99"]])
    print(f"wrote {base}.png, .pdf and .csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
