"""Campaign 30's baselines beside our two designs, campaign 34's ec_full (the four rules) and campaign 40's unified_load (the
unified design), and campaign 34's hicache, in the style of results/compare_c34_designs.
On the host, from agent_cache/scripts/ (no GPU; any Python with matplotlib, e.g. TokenCake's venv):
  ../baselines/tokencake/.venv/bin/python -B c30_baseline_figures.py
Writes results/compare_c30_baselines/:
  compare.png / .csv                    timeline.py's comparison: requests done over time, TTFT ECDFs of returning and first
                                        requests, where returning requests found their prefix
  ttft_over_time_60s.png / .csv         mean TTFT per minute of send time, requests sent per minute, users waiting for a slot
  baselines_vs_ours.png / .pdf / .csv   pricing_vs_jit.png's 5-minute panels: mean TTFT, requests completed per second,
                                        history recomputed per returning request, users waiting for a slot; the footnote
                                        gives each arm's mean and its paired difference with the four rules (compare_arms.py's rules)
  timeline_<arm>.png                    per run: timeline.py's figure for the SGLang runs; for the vLLM-based ones the same
                                        request lanes over the stats line vLLM logs every 10 s
  turns_<arm>.csv, events_/stats_<arm>.csv  the lanes' requests; SGLang's tier events or the vLLM stats lines (ec_full's
                                        and hicache's are in compare_c34_designs)
  runs/<arm>/client_<arm>/client.jsonl  campaigns 30's and 40's client records in timeline.py's format (c27_programs/adapt_runs.py)
The vLLM-based servers report how many prompt tokens were cached, not from which tier: a returning request served from
cache counts as "cached, tier not reported" on a server with a tier beside the GPU, and as a device hit on a GPU-only one.
"""
import bisect
import collections
import contextlib
import csv
import datetime as dt
import json
import os
import random
import re
import statistics as st
import sys
import textwrap
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
STAGING = os.path.join(HERE, "..", "frozen", "oracle_scripts_staging")
for sub in ("c26_ec", "c27_programs", "c28_users"):
    sys.path.insert(0, os.path.join(STAGING, sub))
sys.path.insert(0, HERE)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

import adapt_runs  # noqa: E402
import compare_arms as ca  # noqa: E402
import jit_vs_hicache as jv  # noqa: E402
import plot_pricing_vs_jit as pv  # noqa: E402
import timeline as tl  # noqa: E402

RES = os.path.normpath(os.path.join(HERE, "..", "results"))
OUT = os.path.join(RES, "compare_c30_baselines")
SETTINGS = dict(line.strip().split("=", 1) for line in open(os.path.join(RES, "campaign30", "settings.env")) if "=" in line)
DURATION = int(float(SETTINGS["DURATION"]))
CUT = DURATION - 600   # compare_arms.py's cut
GPU_POOL_TOKENS = 668_096   # every server's GPU pool (campaign 30's record, from each boot log)
UNKNOWN = "cached"   # a vLLM offload server's cache hit: tier not reported
UNKNOWN_COLOR = "#9cc3ee"
UNKNOWN_LABEL = "cached, tier not reported"
tl.TIER_COLOR[UNKNOWN] = UNKNOWN_COLOR


class ArmSpec:
    def __init__(self, key, campaign, legend, short, color, dash, engine, tiers):
        self.key, self.campaign, self.legend, self.short, self.color, self.dash = key, campaign, legend, short, color, dash
        self.engine, self.tiers = engine, tiers   # engine: "sglang" or "vllm"; tiers (vllm): "gpu" or "offload"
        self.name = f"{key} ({legend})"


# In the order of the legends and bars: ours, then the baselines by mean TTFT.
ARMS = (
    ArmSpec("ec_full", 34, "ours: pricing the room, all four rules", "Four rules (ours)", "#eb6834", "-", "sglang", None),
    ArmSpec("unified_load", 40, "ours: unified design, four actions and three prices", "Unified design (ours)", "#a0307a", "-", "sglang", None),
    ArmSpec("hicache", 34, "SGLang + HiCache", "SGLang + HiCache", "#2a78d6", "-", "sglang", None),
    ArmSpec("vllm_lmcache", 30, "vLLM 0.33 + LMCache", "vLLM + LMCache", "#1baf7a", "-", "vllm", "offload"),
    ArmSpec("continuum_lmcache", 30, "Continuum + LMCache", "Continuum + LMCache", "#4a3aa7", "-", "vllm", "offload"),
    ArmSpec("tokencake", 30, "TokenCake, CPU tier", "TokenCake", "#eda100", "-", "vllm", "offload"),
    ArmSpec("continuum", 30, "Continuum, GPU only", "GPU-only Continuum", "#4a3aa7", "--", "vllm", "gpu"),
    ArmSpec("sglang_vanilla", 30, "SGLang, GPU only", "GPU-only SGLang", "#9a9891", "-", "sglang", None),
    ArmSpec("vllm_vanilla", 30, "vLLM 0.33, GPU only", "GPU-only vLLM", "#1baf7a", "--", "vllm", "gpu"),
)


def manifest(campaign):
    with open(os.path.join(RES, f"campaign{campaign}", "manifest.txt")) as f:
        return {p[0]: (p[1], p[2]) for p in (line.split() for line in f) if p}


RUNS = {a.key: manifest(a.campaign)[a.key] for a in ARMS}


def raw_client(a):
    run, programs = RUNS[a.key]
    return os.path.join(RES, run, programs, "client.jsonl")


def adapted_client(a):
    """timeline.py's client file: campaign 34's from compare_c34_designs, the others adapted here."""
    if a.campaign == 34:
        return os.path.join(RES, "compare_c34_designs", "runs", a.key, f"client_{a.key}", "client.jsonl")
    dst = os.path.join(OUT, "runs", a.key, f"client_{a.key}", "client.jsonl")
    adapt_runs.adapt_client(raw_client(a), dst, lambda _t: 0)
    return dst


def server_log(a):
    if a.campaign == 34:
        return os.path.join(RES, "compare_c34_designs", "runs", a.key, "server.log")
    return os.path.join(RES, RUNS[a.key][0], "server.log")


# ----------------------------------------------------------------------------- loading
def waiting_users(a, caps):
    """Users arrived and not yet started at each users record: arrivals are the client's own draws
    (Random("<seed>:arrivals")), starts its play records, else a user's first measured request."""
    start, args = {}, None
    for line in open(raw_client(a)):
        r = json.loads(line)
        if r.get("kind") == "run":
            args = r["args"]
        elif r.get("kind") == "play" and "start" in r:
            start[r["play"]] = r["start"]
        elif r.get("kind") == "req" and r.get("phase") == "profile" and "t_send" in r and r["play"] not in start:
            start[r["play"]] = min(start.get(r["play"], float("inf")), r["t_send"])
    rng, t, arrivals = random.Random(f"{args['seed']}:arrivals"), 0.0, []
    while t < args["duration"]:
        arrivals.append(t)
        t += rng.expovariate(args["arrival_rate"])
    starts = sorted(start.values())
    return [{**c, "waiting": bisect.bisect_right(arrivals, c["t"]) - bisect.bisect_right(starts, c["t"])} for c in caps]


STATS = re.compile(r"INFO (\d\d)-(\d\d) (\d\d):(\d\d):(\d\d) \[loggers\.py:\d+\] Engine 000: (.*)")
FIELDS = {"prompt_tps": r"Avg prompt throughput: ([\d.]+)", "gen_tps": r"Avg generation throughput: ([\d.]+)",
          "running": r"Running: (\d+) reqs", "waiting": r"Waiting: (\d+) reqs", "kv_usage": r"GPU KV cache usage: ([\d.]+)%",
          "prefix_hit": r"(?<!External )Prefix cache hit rate: ([\d.]+)%", "external_hit": r"External prefix cache hit rate: ([\d.]+)%"}
FIELDS = {k: re.compile(v) for k, v in FIELDS.items()}


def vllm_stats(path, t_start):
    """The stats line vLLM logs every 10 s, stamped in UTC to the second, as seconds since the client started."""
    year = dt.datetime.fromtimestamp(t_start, dt.timezone.utc).year
    rows = []
    with open(path, errors="replace") as f:
        for line in f:
            m = STATS.search(line)
            if not m:
                continue
            stamp = dt.datetime(year, int(m[1]), int(m[2]), int(m[3]), int(m[4]), int(m[5]), tzinfo=dt.timezone.utc).timestamp()
            row = {"t": stamp - t_start}
            for k, rx in FIELDS.items():
                v = rx.search(m[6])
                row[k] = float(v[1]) if v else None
            rows.append(row)
    return rows


EMPTY_SERVER = dict(batches=[], d2h=[], h2d=[], h2s={}, s2h={}, evict_device=[], evict_host=[], load_back_init=[], s2h_staged={}, ntp=[])


def load(a):
    """(client, server, metrics, vLLM stats or None) for timeline.py's figures."""
    cl = tl.parse_client(adapted_client(a), "prompt")
    cl["caps"] = waiting_users(a, cl["caps"])
    if a.engine == "sglang":
        sv = tl.parse_server(server_log(a), cl["t_start"], {t["rid"]: t["t0"] for t in cl["turns"]})
        stats = None
    else:
        sv, stats = EMPTY_SERVER, vllm_stats(server_log(a), cl["t_start"])
        if a.tiers == "offload":
            for t in cl["turns"]:
                if t["tier"] == "device":
                    t["tier"] = UNKNOWN
    m = tl.arm_metrics(a.name, cl, sv)
    m["hits_cached_tier_not_reported"] = sum(1 for t in cl["turns"] if tl.is_returning(t) and t["tier"] == UNKNOWN)
    if stats is not None:
        m["peak_queue"] = int(max((s["waiting"] or 0 for s in stats), default=0))
    return cl, sv, m, stats


# ----------------------------------------------------------------------------- compare.png and ttft_over_time_60s.png
@contextlib.contextmanager
def one_legend(ncol):
    """plot_arms.py's: timeline.py's per-panel legends of the arms give way to one above the panels."""
    plain_legend, plain_save, seen = Axes.legend, Figure.savefig, {}

    def legend(ax, *args, **kw):
        if "handles" in kw:
            return plain_legend(ax, *args, **kw)
        if not seen:
            seen["handles"], seen["labels"] = ax.get_legend_handles_labels()
        return None

    def save(fig, *args, **kw):
        if seen:
            fig.legend(seen["handles"], seen["labels"], loc="lower left", bbox_to_anchor=(0.035, 1.0), ncol=ncol, frameon=False,
                       fontsize=9.5, handlelength=2.6, columnspacing=2.0)
        return plain_save(fig, *args, **kw)

    with mock.patch.object(Axes, "legend", legend), mock.patch.object(Figure, "savefig", save):
        yield


def tier_panel(ax, results):
    """timeline.draw_compare's bar of where returning requests found their prefix, with the tier-not-reported share."""
    order = (("hits_device", "device"), ("hits_host", "host"), ("hits_storage", "storage"),
             ("hits_cached_tier_not_reported", UNKNOWN), ("cold_returns", "cold"))
    for i, (_, _, _, m) in enumerate(results):
        n = max(1, sum(m[k] for k, _ in order))
        left = 0
        for key, tier in order:
            w = m[key] / n
            if w > 0:
                ax.barh(i, w, left=left, color=tl.TIER_COLOR[tier], height=0.55, edgecolor="#fcfcfb", linewidth=2)
                if w > 0.06:
                    ax.text(left + w / 2, i, f"{100 * w:.0f}%", ha="center", va="center", fontsize=7,
                            color=tl.INK if tier == UNKNOWN else "#fcfcfb")
            left += w
        ax.text(1.01, i, f"uncached/turn {m['ret_uncached_mean']}", fontsize=7, color=tl.MUTED, va="center")
    ax.set_yticks(range(len(results)))
    ax.set_yticklabels([r[0] for r in results], fontsize=8)
    ax.set_xlim(0, 1.0)
    ax.invert_yaxis()
    tl.style(ax, "where returning turns found their prefix", None)
    labels = {"cold": tl.COLD_LABEL["prompt"], UNKNOWN: UNKNOWN_LABEL}
    ax.legend(handles=[Patch(color=tl.TIER_COLOR[k], label=labels.get(k, k)) for k in ("device", "host", "storage", UNKNOWN, "cold")],
              fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=5)


def draw_compare(results, out_png):
    """timeline.draw_compare's figure with tier_panel as its fourth panel and one legend above the panels."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    fig.patch.set_facecolor("#fcfcfb")
    a_done, a_cdf, a_cdf0, a_tier = axes.flatten()
    _draw_lines(a_done, a_cdf, a_cdf0, results)
    tier_panel(a_tier, results)
    handles, labels = a_done.get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.035, 1.0), ncol=3, frameon=False, fontsize=9.5, handlelength=2.6,
               columnspacing=2.0)
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _draw_lines(a_done, a_cdf, a_cdf0, results):
    """The first three panels of timeline.draw_compare: its code, without per-panel legends."""
    colors = tl.arm_colors([r[0] for r in results])
    for arm, cl, _, _ in results:
        ends = sorted(t["t0"] + t["lat"] for t in cl["turns"])
        a_done.plot(ends, range(1, len(ends) + 1), color=colors[arm], linewidth=1.8, label=arm, drawstyle="steps-post",
                    linestyle=tl.ARM_DASH.get(arm, "-"))
    tl.style(a_done, "turns completed over time (all conversations)", "turns done")
    a_done.set_xlabel("seconds since the client started", fontsize=8, color=tl.MUTED)

    def spans_decades(sel):
        per_arm = [sorted(t["ttft"] for t in cl["turns"] if sel(t)) for _, cl, _, _ in results]
        per_arm = [xs for xs in per_arm if xs]
        lo = min(xs[len(xs) // 2] for xs in per_arm)
        hi = max(xs[min(len(xs) - 1, int(0.99 * len(xs)))] for xs in per_arm)
        return lo > 0 and hi / lo > 50

    for arm, cl, _, _ in results:
        for ax, sel in ((a_cdf, tl.is_returning), (a_cdf0, tl.is_first)):
            xs = sorted(max(0.01, t["ttft"]) for t in cl["turns"] if sel(t))
            if xs:
                ax.plot(xs, [(i + 1) / len(xs) for i in range(len(xs))], color=colors[arm], linewidth=1.8, label=arm,
                        drawstyle="steps-post", linestyle=tl.ARM_DASH.get(arm, "-"))
    for ax, sel in ((a_cdf, tl.is_returning), (a_cdf0, tl.is_first)):
        log = spans_decades(sel)
        if log:
            ax.set_xscale("log")
        ax.set_xlabel("seconds (log)" if log else "seconds", fontsize=8, color=tl.MUTED)
    tl.style(a_cdf, "TTFT of returning turns (ECDF)", "fraction of turns")
    tl.style(a_cdf0, "TTFT of first turns (ECDF; cold prefill)", "fraction of turns")


def table(path, rows, fields=None):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def comparison(loaded):
    for a in ARMS:
        tl.ARM_COLOR[a.name] = a.color
        if a.dash != "-":
            tl.ARM_DASH[a.name] = a.dash
    shown = [(a.name, *loaded[a.key][:3]) for a in ARMS]
    draw_compare(shown, os.path.join(OUT, "compare.png"))
    table(os.path.join(OUT, "compare.csv"), [dict(loaded[a.key][2], arm=a.key) for a in ARMS])
    with one_legend(ncol=3):
        rows = tl.draw_ttft_over_time(shown, os.path.join(OUT, "ttft_over_time_60s.png"), 60.0)
    short = {a.name: a.key for a in ARMS}
    table(os.path.join(OUT, "ttft_over_time_60s.csv"), [{**r, "arm": short[r["arm"]]} for r in rows],
          ["arm", "t_from_s", "turns", "ttft_mean_s"])
    print("wrote compare.png and ttft_over_time_60s.png", flush=True)


# ----------------------------------------------------------------------------- timelines
def draw_vllm_timeline(title, cl, stats, out_png):
    """timeline.draw_timeline's request lanes over the stats vLLM logs every 10 s (its tier events are SGLang's)."""
    turns = cl["turns"]
    t_end = max([t["t0"] + t["lat"] for t in turns] + [1.0])
    convs = sorted({t["conv"] for t in turns})
    lane = 4.2 * min(2.0, max(1.0, len(convs) / 128))
    ratios = [lane, 1.2, 1.2, 1.2, 1.2]
    fig, axes = plt.subplots(len(ratios), 1, figsize=(16, sum(ratios) * 14 / 10.4), sharex=True,
                             gridspec_kw=dict(height_ratios=ratios, hspace=0.28))
    fig.patch.set_facecolor("#fcfcfb")
    a_req, a_pool, a_hit, a_queue, a_tps = axes

    row = {c: i for i, c in enumerate(convs)}
    pitch = a_req.get_position().height * fig.get_figheight() * 72 / max(1, len(convs))
    scale = min(1.0, pitch / 2.0)
    segs, colors, widths = [], [], []
    for t in turns:
        y, c = row[t["conv"]], tl.TIER_COLOR[t["tier"]]
        segs += [[(t["t0"], y), (t["t0"] + t["ttft"], y)], [(t["t0"] + t["ttft"], y), (t["t0"] + t["lat"], y)]]
        colors += [to_rgba(c), to_rgba(c, 0.7)]
        widths += [4 * scale, 1.2 * scale]
    a_req.add_collection(LineCollection(segs, colors=colors, linewidths=widths, capstyle="butt"))
    a_req.autoscale_view()
    step = max(1, len(convs) // 32)
    a_req.set_yticks(range(0, len(convs), step))
    a_req.set_yticklabels([f"c{c}" for c in convs[::step]], fontsize=7)
    a_req.invert_yaxis()
    tl.style(a_req, f"{title}: requests per user stream (thick = send to first token, thin = decode); color = whether the "
                    "prefix was found", "users")
    present = [k for k in ("cold", "device", UNKNOWN) if any(t["tier"] == k for t in turns)]
    labels = {"cold": tl.COLD_LABEL["prompt"], "device": "device (GPU)", UNKNOWN: UNKNOWN_LABEL}
    a_req.legend(handles=[Patch(color=tl.TIER_COLOR[k], label=labels[k]) for k in present], loc="upper right", fontsize=8,
                 frameon=False, ncol=len(present))

    ts = [s["t"] for s in stats]
    a_pool.plot(ts, [(s["kv_usage"] or 0) / 100 for s in stats], color=tl.BLUE, linewidth=1.5)
    a_pool.set_ylim(0, 1.05)
    tl.style(a_pool, f"GPU KV cache usage (fraction of the {GPU_POOL_TOKENS:,}-token pool, as vLLM logs it every 10 s)", "usage")

    a_hit.plot(ts, [(s["prefix_hit"] or 0) / 100 for s in stats], color=tl.BLUE, linewidth=1.5, label="GPU prefix cache")
    if any(s["external_hit"] for s in stats):
        a_hit.plot(ts, [(s["external_hit"] or 0) / 100 for s in stats], color=tl.ORANGE, linewidth=1.5, label="external (offload connector)")
    a_hit.set_ylim(0, 1.05)
    tl.style(a_hit, "prefix cache hit rate as vLLM logs it (over its most recent requests)", "hit rate")
    a_hit.legend(loc="center right", fontsize=8, frameon=False, ncol=2)

    a_queue.plot(ts, [s["waiting"] or 0 for s in stats], color=tl.ORANGE, linewidth=1.5, label="waiting")
    a_queue.plot(ts, [s["running"] or 0 for s in stats], color=tl.BLUE, linewidth=1.5, label="running")
    a_queue.set_ylim(0, 1.3 * max([s["waiting"] or 0 for s in stats] + [s["running"] or 0 for s in stats] + [1]))
    tl.style(a_queue, "scheduler queue and running requests (vLLM stats)", "requests")
    a_queue.legend(loc="upper right", fontsize=8, frameon=False, ncol=2)

    a_tps.plot(ts, [(s["prompt_tps"] or 0) / 1000 for s in stats], color=tl.BLUE, linewidth=1.2, label="prompt tokens computed")
    a_tps.plot(ts, [(s["gen_tps"] or 0) / 1000 for s in stats], color=tl.ORANGE, linewidth=1.2, label="tokens generated")
    a_tps.set_ylim(bottom=0)
    tl.style(a_tps, "throughput (10-s averages, vLLM stats)", "K tokens/s")
    a_tps.legend(loc="upper right", fontsize=8, frameon=False, ncol=2)
    a_tps.set_xlabel("seconds since the client started", fontsize=8, color=tl.MUTED)
    a_tps.set_xlim(0, t_end * 1.02)
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)


def timelines(loaded):
    trace = "FreeInference"
    for a in ARMS:
        cl, sv, m, stats = loaded[a.key]
        out_png = os.path.join(OUT, f"timeline_{a.key}.png")
        if a.engine == "sglang":
            tl.draw_timeline(f"{a.name}, {trace}", cl, sv, out_png)
            if a.campaign != 34:
                tl.write_csvs(a.key, cl, sv, OUT)
        else:
            draw_vllm_timeline(f"{a.name}, {trace}", cl, stats, out_png)
            table(os.path.join(OUT, f"turns_{a.key}.csv"), cl["turns"])
            table(os.path.join(OUT, f"stats_{a.key}.csv"), stats)
        print(f"{a.key}: {m['turns']} requests / {m['conversations']} streams; returning TTFT mean {m['ret_ttft_mean']} p50 {m['ret_ttft_p50']} "
              f"p90 {m['ret_ttft_p90']} s; device/host/storage/cached-unreported/recompute {m['hits_device']}/{m['hits_host']}/"
              f"{m['hits_storage']}/{m['hits_cached_tier_not_reported']}/{m['cold_returns']}", flush=True)


# ----------------------------------------------------------------------------- baselines_vs_ours.png
PANELS = {"ttft": ("Mean time to first token (log scale)", "seconds"), "tps": ("Requests completed per second", "requests/s"),
          "recomputed": ("History recomputed per returning request", "tokens"),
          "waiting": ("Users waiting for a session slot (not in TTFT)", "users")}


def binned(a, cl):
    """Per 5-minute bin by send time, from the arm's own client records (as adapt_runs.py reads them)."""
    ttft, done, rec = collections.defaultdict(list), collections.Counter(), collections.defaultdict(list)
    for line in open(raw_client(a)):
        r = json.loads(line)
        if r.get("kind") != "req" or r.get("ttft") is None or r.get("error") or r["t_send"] >= DURATION:
            continue
        b = int(r["t_send"] // pv.BIN)
        ttft[b].append(r["ttft"])
        done[int((r["t_send"] + r["latency"]) // pv.BIN)] += 1
        if r["k"] > 0 and r["phase"] != "warmup":
            details = r.get("cached_details") or {}
            cached = sum(int(details.get(k) or 0) for k in ("device", "host", "storage")) if details else int(r.get("cached_tokens") or 0)
            rec[b].append(max(0, r["ideal_cached"] - cached))
    waiting = collections.defaultdict(list)
    for c in cl["caps"]:
        waiting[int(c["t"] // pv.BIN)].append(c["waiting"])
    nan, bins = float("nan"), range(DURATION // pv.BIN)
    return dict(ttft=[st.mean(ttft[b]) if ttft[b] else nan for b in bins], tps=[done[b] / pv.BIN if ttft[b] else nan for b in bins],
                recomputed=[st.mean(rec[b]) if rec[b] else nan for b in bins],
                waiting=[st.mean(waiting[b]) if waiting[b] else nan for b in bins])


def own_and_paired():
    """compare_arms.py's numbers: each arm's measured requests sent before the cut, and B - ours on the requests both sent."""
    arms = {}
    for a in ARMS:
        arm = ca.load_arm(raw_client(a))
        cut = [r for r in arm["reqs"] if r["t_send"] < CUT]
        arms[a.key] = {(r["play"], r["stream"], r["k"]): r["ttft"] for r in cut}
    ours = arms[ARMS[0].key]
    out = {}
    for a in ARMS:
        p = ca.paired(ours, arms[a.key], random.Random(0)) if a is not ARMS[0] else None
        out[a.key] = dict(requests=len(arms[a.key]), mean=st.mean(arms[a.key].values()), paired=p)
    return out


def overview(loaded):
    pv.BIN, pv.END_S = jv.BIN_S, DURATION
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": jv.AXIS, "xtick.color": jv.INK2, "ytick.color": jv.INK2, "axes.labelcolor": jv.INK2})
    arms = [pv.Arm(a.key, a.legend.replace("ours:", "Ours:").replace(", four actions and three prices", ""), a.short, a.color, a.dash, None, None)
            for a in ARMS]
    series = {a.key: binned(a, loaded[a.key][0]) for a in ARMS}
    nums = own_and_paired()
    x = [b * pv.BIN / 60 + pv.BIN / 120 for b in range(DURATION // pv.BIN)]
    own = "; ".join(f"{a.short} {nums[a.key]['mean']:.2f} s ({nums[a.key]['requests']:,})" for a in ARMS)
    signed = lambda v: f"{v:+.2f}".replace("-", "\u2212")
    slower = "; ".join(f"{a.short} {signed(nums[a.key]['paired']['diff'])} s" for a in ARMS[1:])
    foot = [f"Mean TTFT over each arm's own requests sent before minute {CUT // 60} (requests): {own}. Each arm minus the four rules on the "
            f"requests both sent (paired by user, stream and request): {slower}.",
            f"Recorded waits at x{SETTINGS['GAP']}, one run per arm. {SETTINGS['RATE']} users arrive a second and at most {SETTINGS['CAP']} are in "
            f"session; the others wait for a slot, a wait TTFT leaves out. Prompts are synthetic token ids of the recorded lengths and outputs have "
            f"the recorded length; sessions with a request over {int(SETTINGS['MAX_CONTEXT']):,} tokens are left out. Every server has the same "
            f"{GPU_POOL_TOKENS:,}-token GPU pool; host-memory tiers hold {SETTINGS['HOST_GB']} GB (TokenCake 120 GiB, no disk), and our two "
            "designs, SGLang + HiCache and the two LMCache systems also use the SSD. The SGLang runs use FlashAttention 3. The unified design "
            "(Fetch, Retain, Preempt and Price on all tiers, and the load hold) ran three days after the four rules on another H200 unit, "
            "where the four rules repeat within 0.01 s (10.97 against 10.96 s); the vLLM-based systems ran on a third unit, whose mean cold "
            "prefill was 13 to 16 % higher. Continuum's means are lower bounds: requests still running at the end (67, and 21 with LMCache) "
            "leave no record."]
    lines = [line for part in foot for line in textwrap.wrap(part, pv.WRAP - 10)]   # these lines hold many digits, wider than the average character
    ncol = pv.legend_columns([a.label for a in arms])
    legend_rows = -(-len(arms) // ncol)
    top_in, bottom_in = 0.85 + 0.22 * legend_rows, 0.62 + 0.165 * len(lines)
    height = pv.PANEL_IN * len(PANELS) + top_in + bottom_in
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(pv.WIDTH_IN, height), sharex=True, facecolor=jv.SURFACE, squeeze=False)
    axes = axes[:, 0]
    for ax, key in zip(axes, PANELS):
        jv.style(ax, *PANELS[key])
        for a in arms:
            ax.plot(x, series[a.key][key], color=a.color, lw=1.8, ls=a.dash, label=a.label, solid_capstyle="round")
        if key == "ttft":
            ax.set_yscale("log")
            values = [v for s in series.values() for v in s["ttft"] if v == v]
            ticks = [t for t in (0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000) if min(values) / 2 <= t <= max(values) * 1.5]
            ax.set_yticks(ticks)
            ax.set_yticklabels([f"{t:g}" for t in ticks])
            ax.yaxis.set_minor_locator(NullLocator())
        else:
            ax.set_ylim(bottom=0)
        if key == "recomputed":
            pv.kilo(ax)
    axes[-1].set_xlabel("minutes since the client started (send time, 5-minute bins)")
    axes[-1].set_xlim(0, DURATION // 60)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.text(pv.LEFT, 1 - 0.14 / height, f"FreeInference, {SETTINGS['CAP']} users, {SETTINGS['HOST_GB']} GB: the baselines against our two designs",
             fontsize=12, color=jv.INK, va="top", weight="semibold")
    fig.legend(pv.row_major(handles, ncol), pv.row_major(labels, ncol), loc="upper left", bbox_to_anchor=(pv.LEFT, 1 - 0.42 / height), ncol=ncol,
               labelcolor=jv.INK, **pv.LEGEND)
    jv.footnote(fig, pv.LEFT, "\n".join(lines))
    fig.subplots_adjust(top=1 - top_in / height, bottom=bottom_in / height, left=pv.LEFT, right=0.97, hspace=0.42)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"baselines_vs_ours.{ext}"), dpi=pv.DPI, facecolor=jv.SURFACE)
    plt.close(fig)
    with open(os.path.join(OUT, "baselines_vs_ours.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "label", "minute", *PANELS])
        for a in arms:
            for b in range(DURATION // pv.BIN):
                w.writerow([a.key, a.label, b * pv.BIN // 60, *(round(series[a.key][k][b], 4) for k in PANELS)])
    with open(os.path.join(OUT, "paired_with_ours.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "requests_before_cut", "ttft_mean_s", "pairs", "paired_diff_s", "ci_lo_s", "ci_hi_s"])
        for a in ARMS:
            n, p = nums[a.key], nums[a.key]["paired"]
            w.writerow([a.key, n["requests"], round(n["mean"], 4), *((p["n"], round(p["diff"], 4), round(p["lo"], 4), round(p["hi"], 4)) if p else ("", "", "", ""))])
    print("\n".join(lines))


def main():
    os.makedirs(OUT, exist_ok=True)
    loaded = {}
    for a in ARMS:
        loaded[a.key] = load(a)
        print(f"loaded {a.key}", flush=True)
    timelines(loaded)
    comparison(loaded)
    overview(loaded)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
