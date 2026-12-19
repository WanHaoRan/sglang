"""TTFT over one point's run, one line per method, in the timeline style of scripts/jit_vs_hicache.py. CPU only; needs
matplotlib, which the sglang_hicache container has (run it there as the host user, so the figures stay yours):

    docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl sglang_hicache python3 -B \
        /sgl-workspace/sglang/agent_cache/evaluations/scripts/plot_ttft_over_time.py \
        evaluations/headline/14B_FreeInference/points/n24_s0 [--bin-s 300] [--gpus TEXT] [--host-memory TEXT]

The point folder is absolute or relative to agent_cache/. Writes <cell>/figures/<point>_ttft_over_time.png, .pdf and
.csv, where <cell> is the folder holding points/ (e.g. headline/14B_FreeInference/figures/n24_s0_ttft_over_time.png).
Panels over bins of send time: mean, median and 99th-percentile TTFT (log scale), and requests sent per second. Every
request the client answered counts in the bin of its send time. A request still unanswered when the client stopped has
no record, so a wall-capped run's last bins miss its slowest requests (the footnote names such runs). The footnote's
whole-run numbers come from cell_summary.py, so they match the point's table; each method's host memory and SSD come
from its run.txt. --gpus and --host-memory replace the footnote's "one H200" and its host memory from run.txt, for
points on other hardware or where run.txt states some methods' host memory a TP rank (the 70B points at TP 4).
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
              "copilot2026_span90m_vs": "GitHub Copilot 2026", "openhands_gaia": "GAIA",
              "openhands_gaia_bymodel": "GAIA", "terminal_bench": "Terminal-Bench 2.0",
              "terminal_bench_v2": "Terminal-Bench 2.0", "terminal_bench_v2_bymodel": "Terminal-Bench 2.0"}
PANELS = (("mean", "Mean time to first token (log scale)", "seconds"),
          ("p50", "Median time to first token (log scale)", "seconds"),
          ("p99", "99th-percentile time to first token (log scale)", "seconds"),
          ("rate", "Requests sent per second", "requests/s"))
LOG_TICKS = ((0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000),
             (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000,
              10000))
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


def first_and_later(path: str) -> tuple:
    """Median TTFT of each session's first request (its root stream's first, which every other one waits for) and
    median TTFT of the rest."""
    first, later = [], []
    for line in open(path):
        d = json.loads(line)
        if d.get("kind") == "req" and d.get("phase") == "profile" and d.get("ttft") is not None and not d.get("error"):
            (first if d["stream"] == 0 and d["k"] == 0 else later).append(d["ttft"])
    return cs.q(first, 0.5), cs.q(later, 0.5)


def last_start_s(path: str, k: int):
    """When the run's last session started, if all K started (each wrote a play record) and the last one waited for a
    slot; else None (the slots may have stayed full to the end, or never filled, as at a low arrival rate)."""
    plays = []
    for line in open(path):
        d = json.loads(line)
        if d.get("kind") == "play" and d.get("start") is not None:
            plays.append(d)
    if not k or len(plays) < k:
        return None
    last = max(plays, key=lambda d: d["start"])
    # Arbitrary: a session that finds a free slot starts within milliseconds (client bookkeeping).
    return last["start"] if last["start"] - last["arrival_s"] > 1.0 else None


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
    for steps in LOG_TICKS:   # 1-3-10 when it gives three ticks and labels the top of the axis, else 1-2-5
        ticks = [t for t in steps if lo <= t <= hi]
        if len(ticks) >= 3 and ticks[-1] * 2.5 >= hi:
            break
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.yaxis.set_minor_locator(NullLocator())


def clear_labels(fig, ax, pad: float = 0.03) -> None:
    """Raise a linear panel's top until the labels at its top clear its lines. An open-loop run's rate stays high to the
    end, under the last-bin label; a closed loop's has fallen there, and its panel keeps its limits."""
    r = fig.canvas.get_renderer()
    lo, top = ax.get_ylim()
    x_lo, x_hi = ax.get_xlim()
    need = top
    for t in ax.texts:
        bb = t.get_window_extent(r).transformed(ax.transAxes.inverted())
        a, b = x_lo + bb.x0 * (x_hi - x_lo), x_lo + bb.x1 * (x_hi - x_lo)
        ys = []
        for ln in ax.get_lines():   # the points under the label, and each line where it enters and leaves the label
            pts = list(zip(ln.get_xdata(), ln.get_ydata()))
            ys += [y for x, y in pts if a <= x <= b]
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                ys += [y0 + (y1 - y0) * (e - x0) / (x1 - x0) for e in (a, b) if x0 < e < x1]
        if ys and max(ys) > lo + (bb.y0 - pad) * (top - lo):
            need = max(need, lo + (max(ys) - lo) / (bb.y0 - pad))
    if need > top:
        ax.set_ylim(lo, need)


def fits(fig, artist, right: float = 0.985) -> bool:
    return artist.get_window_extent(fig.canvas.get_renderer()).x1 <= right * fig.bbox.width


def header(fig, ax, titles: list, x: float, ncol: int = 3) -> None:
    """jv.header's layout in rows of three (matplotlib fills legend columns first, so reorder to read by rows), with the
    first title that fits the width, else the last one at the largest size that fits (10 at the least)."""
    handles, labels = ax.get_legend_handles_labels()
    rows = -(-len(handles) // ncol)
    order = [r * ncol + c for c in range(ncol) for r in range(rows) if r * ncol + c < len(handles)]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left", bbox_to_anchor=(x, 0.958),
               ncol=ncol, frameon=False, fontsize=9.5, handlelength=1.8, columnspacing=1.6, labelcolor=jv.INK)
    for title, size in [(t, 12) for t in titles] + [(titles[-1], 11), (titles[-1], 10)]:
        t = fig.text(x, 0.985, title, fontsize=size, color=jv.INK, va="top", weight="semibold")
        if fits(fig, t) or size == 10:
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


def walled_methods(s: dict, methods: list, whole: dict) -> list:
    """Short names of the methods whose client ran until the wall cap (DURATION) stopped it."""
    cap = float(s.get("DURATION") or 0)
    return [m[2] for m in methods if cap and (whole[m[0]]["elapsed_s"] or 0) >= cap - 1]


def paragraphs_of(s: dict, prof: dict, methods: list, whole: dict, tier: dict, last: dict, split: dict,
                  gpus: str = "one H200", host_memory: str = None) -> list:
    n, w = int(s["CAP"]), [whole[m[0]] for m in methods]
    short = {m[0]: m[2] for m in methods}
    num = lambda v: f"{v:,}"
    secs = lambda v: "-" if v is None else f"{v:,.0f}" if v >= 100 else f"{v:.1f}" if v >= 10 else f"{v:.2f}"
    walled = walled_methods(s, methods, whole)
    # Under a wall cap the sessions that waited longest for a slot have no play record, so the means would mislead.
    waits = ("" if walled else
             f" (mean {listing([round(r['slot_wait_mean']) for r in w], num)}{NB}s)")
    # steady_mean is None for every method when K <= CAP: no session ranks past the first CAP.
    steady = "" if all(r["steady_mean"] is None for r in w) else (
        f"; the {ordinal(n + 1)} to {ordinal(2 * n)} sessions in arrival order, which come once the first {n} have "
        f"started ({each([r['steady_n'] for r in w], num)} requests"
        f"{' each' if len({r['steady_n'] for r in w}) == 1 else ''}), "
        f"{listing([r['steady_mean'] for r in w], lambda v: '-' if v is None else f'{v:.3f}')}")
    first = (f"Mean TTFT in seconds, methods in the legend's order: whole run "
             f"{listing([r['ttft_mean'] for r in w], lambda v: f'{v:.3f}')}{steady}. Whole-run p99: "
             f"{listing([r['ttft_p99'] for r in w], lambda v: f'{v:.2f}')}. Median TTFT of a session's first request: "
             f"{listing([split[m[0]][0] for m in methods], secs)}; of its later requests: "
             f"{listing([split[m[0]][1] for m in methods], secs)}. TTFT leaves out a session's wait for a slot"
             f"{waits}.")
    k = int(next(iter(whole.values()))["K"] or 0)
    load = (f"The {k} sessions arrive at {s['RATE']} a second and at most {n} run at once, with recorded gaps "
            f"x{s['GAP']} capped at {int(s['GAP_CAP']):,}{NB}s.")
    starts = [v for v in last.values() if v is not None]
    if len(starts) == len(methods):
        load += (f" The slots stay full until the last session starts (shaded: minute {min(starts) / 60:.1f} to "
                 f"{max(starts) / 60:.1f}), then the run drains.")
    load += f" Hollow points: bins of {FEW} requests or fewer, whose p99 is their slowest request."
    if walled:
        cap = float(s["DURATION"])
        span = f"{cap / 3600:g}{NB}h" if cap >= 3600 else f"{cap / 60:g}{NB}min"
        runs = "every method's run" if len(walled) == len(methods) else f"the runs of {listing(walled)}"
        load += (f" The {span} wall cap ended {runs}; requests still unfinished then are left out, most of them sent "
                 f"in the shaded last bin.")
    hosts = {m[0]: tier[m[0]][0] for m in methods}
    common = max(set(hosts.values()), key=list(hosts.values()).count)
    odd = [f"{short[m]} {h}" for m, h in hosts.items() if h != common]
    no_ssd = [short[m[0]] for m in methods if not tier[m[0]][1]]
    ssd = ("all also use the SSD" if not no_ssd else
           "none uses the SSD" if len(no_ssd) == len(methods) else f"all but {listing(no_ssd)} also use the SSD")
    host_memory = host_memory or f"{common} of host memory{' (' + ', '.join(odd) + ')' if odd else ''}"
    cut = [r["cut"] for r in w]
    setup = (f"Sessions finished: {each([r['sessions'] for r in w])}"
             f"{'; cut by the wall cap between requests: ' + each(cut) if any(cut) else ''}; requests answered: "
             f"{each([r['requests'] for r in w], num)}; errors: {each([r['errors'] or 0 for r in w])}. Every method "
             f"has the same {int(prof['GPU_KV_TOKENS']):,}-token GPU pool on {gpus} and {host_memory}; {ssd}. "
             f"One run each (seed {s['SEED']}). Where lines "
             f"coincide, ours is drawn on top.")
    return [first, load, setup]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("point")
    ap.add_argument("--bin-s", type=int, default=300)
    ap.add_argument("--gpus", default="one H200", help="where the GPU pool sits, for the footnote")
    ap.add_argument("--host-memory", default=None,
                    help="the footnote's host memory phrase, instead of each run.txt's host_gb")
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
    split = {m[0]: first_and_later(runs[m[0]][1]) for m in methods}

    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": jv.AXIS, "xtick.color": jv.INK2, "ytick.color": jv.INK2,
                         "axes.labelcolor": jv.INK2, "pdf.fonttype": 42})
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(8.6, 10.8), sharex=True, facecolor=jv.SURFACE)
    end = max(max(b) for b in data.values())
    starts = [v for v in last.values() if v is not None]
    cap_s = float(s.get("DURATION") or 0)
    # The bin of the last sends under a wall cap: its slowest requests were still unfinished when the client stopped.
    cut_bin = ((cap_s - 1) // a.bin_s) * a.bin_s if walled_methods(s, methods, whole) else None
    for ax, (key, title, unit) in zip(axes, PANELS):
        jv.style(ax, title, unit)
        if len(starts) == len(methods):
            ax.axvspan(min(starts) / 60, max(starts) / 60, color=jv.GRID, alpha=0.55, lw=0, zorder=0)
        if cut_bin is not None:
            ax.axvspan(cut_bin / 60, cap_s / 60, color=jv.GRID, alpha=0.55, lw=0, zorder=0)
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
                if pts:   # hollow points above every line, so another method's marker cannot hide one
                    ax.plot(*zip(*pts), ls="none", marker="o", ms=3.4 if hollow else 2.6, color=color,
                            zorder=5 if hollow else z, mfc=jv.SURFACE if hollow else color, mew=1.0)
        if key == "rate":
            ax.set_ylim(bottom=0)
        else:
            log_axis(ax, values)
    rate = axes[-1]   # the bands are labelled in the rate panel, its top raised later to clear the lines
    if len(starts) == len(methods):
        rate.text((min(starts) + max(starts)) / 120, 0.97, "last sessions start", transform=rate.get_xaxis_transform(),
                  ha="center", va="top", fontsize=8.5, color=jv.INK2)
    if cut_bin is not None:
        rate.text(cut_bin / 60 - 0.8, 0.97, "last bin: misses requests unfinished at the wall cap",
                  transform=rate.get_xaxis_transform(), ha="right", va="top", fontsize=8.5, color=jv.INK2)
    axes[-1].set_xlim(0, (end + 1) * a.bin_s / 60)
    axes[-1].set_xlabel(f"minutes since the client started (send time, {a.bin_s // 60}-minute bins)")
    fig.align_ylabels(axes)

    model = prof["MODEL"].split("/")[-1]
    trace = os.path.basename(s["TRACE"]).split(".")[0]
    bench = BENCHMARKS.get(trace, trace)
    header(fig, axes[0], [f"{model}, {bench}, at most {n} sessions at once: TTFT over the run",
                          f"{model}, {bench}, {n} session slots: TTFT over the run",
                          f"{model}, {bench}, {n} slots: TTFT over the run"], x=0.085)
    lines = footnote(fig, 0.085, paragraphs_of(s, prof, methods, whole, tier, last, split, a.gpus, a.host_memory))
    fig.subplots_adjust(top=0.878, bottom=0.07 + 0.0148 * lines, left=0.085, right=0.97, hspace=0.42)
    clear_labels(fig, rate)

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
