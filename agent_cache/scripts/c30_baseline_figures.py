"""Campaign 30's baselines beside our two designs, campaign 34's ec_full (the four rules) and campaign 40's unified_load (the
unified design), and campaign 34's hicache, in the style of results/compare_c34_designs.
On any host, from agent_cache/scripts/ (no GPU; any Python with matplotlib):
  python3 -B c30_baseline_figures.py [--out DIR]
Writes results/compare_c30_baselines/ (or DIR):
  compare.png / .csv                    requests done over time, TTFT ECDFs of returning and first requests sent before
                                        minute 110, where answered returning requests found their prefix
  ttft_over_time_60s.png / .csv         per minute of send time: mean TTFT, requests sent, users waiting for a slot, users
                                        in session still waiting for their first token
  baselines_vs_ours.png / .pdf / .csv   5-minute panels: mean TTFT, requests completed per second, history recomputed per
                                        answered returning request, users waiting for a slot, users in session still
                                        waiting for their first token; the footnote gives each arm's mean and its paired
                                        difference with the four rules (compare_arms.py's rules)
  paired_with_ours.csv                  those numbers, with a 95 % interval over users
  timeline_<arm>.png                    per run: timeline.py's figure for the SGLang runs; for the vLLM-based ones the same
                                        request lanes over the stats line vLLM logs every 10 s
  turns_<arm>.csv, events_/stats_<arm>.csv  the lanes' requests; SGLang's tier events or the vLLM stats lines (ec_full's
                                        and hicache's are in compare_c34_designs)
  runs/<arm>/client_<arm>/client.jsonl  campaigns 30's and 40's client records in timeline.py's format
TTFT counts every request sent before minute 110 (c30_records.complete_requests). A client records a request only when
it ends, so one Continuum had not answered when the client stopped (7,200 s + 30 s grace) has no record: it enters
with its wait until the stop, or until Continuum first admitted it, a lower bound (its scheduler log has every
request); one the client gave up on after its 3,600 s read timeout enters at 3,600 s. A request re-sent after the clients' 3,600 s read timeout counts from its first send. After minute 110 every
arm still had requests in flight at the stop, so the TTFT curves end there. The vLLM-based servers report how many
prompt tokens were cached, not from which tier: a returning request served from cache counts as "cached, tier not
reported" on a server with a tier beside the GPU, and as a device hit on a GPU-only one.
"""
import argparse
import collections
import csv
import datetime as dt
import inspect
import lzma
import math
import os
import random
import re
import shutil
import statistics as st
import sys
import tempfile
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42   # TrueType in the PDF, so the footnote's >= and minus signs copy out as text
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

import c30_records as rec  # noqa: E402
import jit_vs_hicache as jv  # noqa: E402
import timeline as tl  # noqa: E402

RES = os.path.normpath(os.path.join(HERE, "..", "results"))
SETTINGS = dict(line.strip().split("=", 1) for line in open(os.path.join(RES, "campaign30", "settings.env")) if "=" in line)
DURATION = int(float(SETTINGS["DURATION"]))
CUT = DURATION - 600   # compare_arms.py's cut
CUT_LABEL = f" before minute {CUT // 60}"   # how the ECDF titles name the requests they hold
STARVED_FROM_S = 3300   # the footnote's "users let in after minute 55" (where GPU-only Continuum stops answering new users)
GPU_POOL_TOKENS = 668_096   # every server's GPU pool (campaign 30's record, from each boot log)
UNKNOWN = "cached"   # a vLLM offload server's cache hit: tier not reported
UNKNOWN_COLOR = "#9cc3ee"
UNKNOWN_LABEL = "cached, tier not reported"
MISSING_COLOR = "#e34948"   # a request the client never recorded
SHADE = "#ecebe6"
NBSP = " "
tl.TIER_COLOR[UNKNOWN] = UNKNOWN_COLOR
# The 5-minute figure's layout, as the box's plot_pricing_vs_jit drew it (measured from its 180-dpi PNG and footnote)
BIN_S, WRAP, PANEL_IN, WIDTH_IN, LEFT, DPI = jv.BIN_S, 132, 1.86, 8.6, 0.085, 180
LEGEND = dict(frameon=False, fontsize=9.5, handlelength=1.8, columnspacing=1.6)
BOUND_NOTE = ("the bin holds requests not answered when the client stopped, counted until the stop or their\n"
              "first admission, or at the client's 3,600 s read timeout where it gave up: a lower bound.\n"
              "Shaded: after minute 110 every arm had requests in flight at the stop")
NOT_SENT_BOUND = ("cancelled_waiting", "cancelled_running", "in_flight_at_stop")   # no record when the client stopped


class ArmSpec:
    def __init__(self, key, campaign, legend, short, color, dash, engine, tiers):
        self.key, self.campaign, self.legend, self.short, self.color, self.dash = key, campaign, legend, short, color, dash
        self.engine, self.tiers = engine, tiers   # engine: "sglang" or "vllm"; tiers (vllm): "gpu" or "offload"
        self.name = f"{key} ({legend})"
        self.label = legend.replace("ours:", "Ours:").replace(", four actions and three prices", "")


# In the order of the legends and bars: ours, then the baselines with a tier beside the GPU, then the GPU-only ones.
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


def adapted_client(a, out):
    """timeline.py's client file: campaign 34's from compare_c34_designs, the others adapted here."""
    if a.campaign == 34:
        return os.path.join(RES, "compare_c34_designs", "runs", a.key, f"client_{a.key}", "client.jsonl")
    dst = os.path.join(out, "runs", a.key, f"client_{a.key}", "client.jsonl")
    rec.adapt_client(raw_client(a), dst, lambda _t: 0)
    return dst


def server_log(a, tmp):
    """The run's server log. Where git holds it only as server.log.xz (logs over 25 MB, agent_cache/large_files.sha256),
    it is decompressed into tmp, never next to the original."""
    if a.campaign == 34:
        path = os.path.join(RES, "compare_c34_designs", "runs", a.key, "server.log")
    else:
        path = os.path.join(RES, RUNS[a.key][0], "server.log")
    if os.path.exists(path) or not os.path.exists(path + ".xz"):
        return path
    dst = os.path.join(tmp, f"server_{a.key}.log")
    with lzma.open(path + ".xz", "rb") as src, open(dst, "wb") as f:
        shutil.copyfileobj(src, f)
    return dst


# ----------------------------------------------------------------------------- loading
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
            if not m or "Avg prompt throughput" not in m[6]:   # Engine 000's boot lines carry no stats
                continue
            stamp = dt.datetime(year, int(m[1]), int(m[2]), int(m[3]), int(m[4]), int(m[5]), tzinfo=dt.timezone.utc).timestamp()
            row = {"t": stamp - t_start}
            for k, rx in FIELDS.items():
                v = rx.search(m[6])
                row[k] = float(v[1]) if v else None
            rows.append(row)
    return rows


EMPTY_SERVER = dict(batches=[], d2h=[], h2d=[], h2s={}, s2h={}, evict_device=[], evict_host=[], load_back_init=[], s2h_staged={}, ntp=[],
                    s2h_reads=[])
VLLM_VERSION = re.compile(r"(?:vLLM API server version|\u2588 +version) (\d+)\.(\d+)\.(\d+)")   # 0.10.2's line, or the logo line


def counts_cached_prompts(path):
    """Whether this vLLM server's "Avg prompt throughput" counts cached prompt tokens too. vLLM 0.10.2 (Continuum's
    fork) adds each request's whole prompt at its first token (v1/metrics/stats.py, num_prompt_tokens += prompt_len);
    0.22 (TokenCake) and 0.33 count the tokens they computed (prompt_token_stats.computed)."""
    with open(path, errors="replace") as f:
        for line in f:
            if "APIServer" in line:
                m = VLLM_VERSION.search(line)
                if m:
                    return tuple(int(x) for x in m.groups()) < (0, 11, 0)
    return False


def computed_prompt_rate(raw_path, bin_s=10.0):
    """[(t, prompt tokens computed a second)] from the client's records: each answered request's prompt less its
    cached tokens, at its first token, in bins of bin_s, for a server whose own prompt throughput counts cached ones."""
    by = collections.Counter()
    for r in rec.read_raw(raw_path)["reqs"]:
        if rec.answered(r):
            by[int((r["t_send"] + r["ttft"]) // bin_s)] += (r.get("prompt_tokens") or 0) - (r.get("cached_tokens") or 0)
    return [((b + 0.5) * bin_s, by[b] / bin_s) for b in range(min(by, default=0), max(by, default=-1) + 1)]


def load(a, out, owners, tmp):
    """Everything one arm's figures need: timeline.py's client and server views, metrics, vLLM stats, every request
    sent (c30_records.complete_requests), and the users in session still waiting for their first token."""
    cl = tl.parse_client(adapted_client(a, out), "prompt")
    raw = rec.read_raw(raw_client(a))
    cl["caps"] = rec.exact_waiting(raw)
    log = server_log(a, tmp)
    if a.engine == "sglang":
        sv = tl.parse_server(log, cl["t_start"], {t["rid"]: t["t0"] for t in cl["turns"]})
        stats = None
    else:
        sv, stats = EMPTY_SERVER, vllm_stats(log, cl["t_start"])
        computed = computed_prompt_rate(raw_client(a)) if counts_cached_prompts(log) else None
        if a.tiers == "offload":
            for t in cl["turns"]:
                if t["tier"] == "device":
                    t["tier"] = UNKNOWN
    if log.startswith(tmp):
        os.remove(log)
    m = tl.arm_metrics(a.name, cl, sv)
    m["hits_cached_tier_not_reported"] = sum(1 for t in cl["turns"] if tl.is_returning(t) and t["tier"] == UNKNOWN)
    if stats is not None:
        m["peak_queue"] = int(max((s["waiting"] or 0 for s in stats), default=0))
    sent, notes = rec.complete_requests(raw_client(a), run_dir=os.path.join(RES, RUNS[a.key][0]), owners=owners)
    if any(s.status == "in_flight_at_stop" and s.t_send < CUT for s in sent):
        raise ValueError(f"{a.key}: requests sent before the cut with no record and no server log to place them")
    before = {(s.play, s.stream, s.k): s for s in sent if s.t_send < CUT}
    if None in {k[0] for k in before} | {k[1] for k in before}:
        raise ValueError(f"{a.key}: a request sent before the cut has no user or stream")
    return dict(cl=cl, sv=sv, m=m, stats=stats, sent=sent, before=before, notes=notes, raw=raw,
                computed_prompt=computed if a.engine != "sglang" else None,
                pending=rec.first_token_pending(raw), stop=rec.stop_time(raw))


def common_keys(loaded):
    """The requests every arm sent before the cut, by (play, stream, k): the same work in every arm. Users are let in
    in arrival order, so they come from the users every arm let in before the cut."""
    return set.intersection(*(set(loaded[a.key]["before"]) for a in ARMS))


def complete_columns(sent):
    """compare.csv's columns on every request sent; the TTFT ones over those sent before the cut."""
    before = [s for s in sent if s.t_send < CUT]
    first = [s.ttft for s in before if s.k == 0]
    ret = [s.ttft for s in before if s.k is not None and s.k > 0]
    by = collections.Counter(s.status for s in sent)
    return dict(requests_sent=len(sent), no_record_at_stop=sum(by[k] for k in NOT_SENT_BOUND),
                never_admitted_at_stop=by["cancelled_waiting"] if by["cancelled_waiting"] or by["cancelled_running"] else "",
                timeout_resent=by["timeout_resent"], timeout_error=by["timeout_error"], sent_before_cut=len(before),
                lower_bounds_before_cut=sum(s.bound for s in before), ttft_mean_before_cut=round(st.mean(s.ttft for s in before), 3),
                first_ttft_p50_before_cut=round(st.median(first), 2) if first else "",
                ret_ttft_mean_before_cut=round(st.mean(ret), 3) if ret else "")


# ----------------------------------------------------------------------------- compare.png and ttft_over_time_60s.png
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
    tl.style(ax, "where each arm's own answered returning turns (whole run) found their prefix", None)
    labels = {"cold": tl.COLD_LABEL["prompt"], UNKNOWN: UNKNOWN_LABEL}
    ax.legend(handles=[Patch(color=tl.TIER_COLOR[k], label=labels.get(k, k)) for k in ("device", "host", "storage", UNKNOWN, "cold")],
              fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=5)


def draw_ecdfs(a_cdf, a_cdf0, loaded, colors, common):
    """TTFT ECDFs over the same requests in every arm (common_keys), the unanswered ones at their lower bounds."""
    notes = {a_cdf: [], a_cdf0: []}
    n_first = sum(1 for k in common if k[2] == 0)
    for a in ARMS:
        before = loaded[a.key]["before"]
        for ax, first in ((a_cdf, False), (a_cdf0, True)):
            vals = [before[k] for k in common if (k[2] == 0) == first]
            xs = sorted(max(0.01, s.ttft) for s in vals)
            ax.plot(xs, [(i + 1) / len(xs) for i in range(len(xs))], color=colors[a.name], linewidth=1.8, label=a.name,
                    drawstyle="steps-post", linestyle=tl.ARM_DASH.get(a.name, "-"))
            bounds = sum(s.bound for s in vals)
            if bounds >= 0.01 * len(vals):   # fewer cannot move an ECDF visibly (GPU-only Continuum: 2 of 4,623 returning)
                notes[ax].append(f"{a.name} {bounds} of {len(vals):,}")
    for ax in (a_cdf, a_cdf0):
        ax.set_xscale("log")
        ax.set_xlabel("seconds (log)", fontsize=8, color=tl.MUTED)
        if notes[ax]:   # below the x label: the curves fill the panel
            note = ("Not answered when the client stopped, counted until the stop or the first admission, or at the "
                    f"client's {rec.SOCK_READ_S:,.0f} s read timeout where it gave up (lower bounds; the true curve lies at or "
                    "right of the drawn one): " + "; ".join(notes[ax]))
            ax.text(0.0, -0.13, "\n".join(textwrap.wrap(note, 120)), transform=ax.transAxes, ha="left", va="top", fontsize=7.5,
                    color=tl.MUTED)
    tl.style(a_cdf, f"TTFT of the {len(common) - n_first:,} returning requests every arm sent{CUT_LABEL} (ECDF)",
             "fraction of requests")
    tl.style(a_cdf0, f"TTFT of the {n_first:,} first requests every arm sent{CUT_LABEL} (ECDF; a user's or a "
                     "subagent stream's first)", "fraction of requests")


def draw_compare(results, loaded, common, out_png):
    """timeline.draw_compare's figure: requests done over time, the ECDFs (draw_ecdfs), then tier_panel; one legend."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    fig.patch.set_facecolor("#fcfcfb")
    a_done, a_cdf, a_cdf0, a_tier = axes.flatten()
    colors = tl.arm_colors([r[0] for r in results])
    for arm, cl, _, _ in results:
        ends = sorted(t["t0"] + t["lat"] for t in cl["turns"])
        a_done.plot(ends, range(1, len(ends) + 1), color=colors[arm], linewidth=1.8, label=arm, drawstyle="steps-post",
                    linestyle=tl.ARM_DASH.get(arm, "-"))
    tl.style(a_done, "turns completed over time (all conversations)", "turns done")
    a_done.set_xlabel("seconds since the client started", fontsize=8, color=tl.MUTED)
    draw_ecdfs(a_cdf, a_cdf0, loaded, colors, common)
    tier_panel(a_tier, results)
    handles, labels = a_done.get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.035, 1.0), ncol=3, frameon=False, fontsize=9.5, handlelength=2.6,
               columnspacing=2.0)
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)


def table(path, rows, fields=None):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def per_window(sent, window_s, end_s=None):
    """By send time: {bin: [TTFT or bound]} of the requests with one, {bin: lower bounds}, {bin: requests sent},
    {bin: requests in flight at the stop with an unknown TTFT}."""
    vals, bounds, n_sent, unknown = (collections.defaultdict(list), collections.Counter(), collections.Counter(),
                                     collections.Counter())
    for s in sent:
        if end_s is not None and s.t_send >= end_s:
            continue
        b = int(s.t_send // window_s)
        n_sent[b] += 1
        if math.isnan(s.ttft):
            unknown[b] += 1
        else:
            vals[b].append(s.ttft)
            bounds[b] += s.bound
    return vals, bounds, n_sent, unknown


def shade_after_cut(ax, scale_min):
    ax.axvspan(CUT / 60 * scale_min, DURATION / 60 * scale_min, color=SHADE, lw=0, zorder=0)


def draw_ttft_over_time(loaded, out_png, window_s=60.0):
    """timeline.draw_ttft_over_time's figure on every request sent, plus the users in session still waiting for their
    first token. Returns the CSV rows: the recorded requests' columns as timeline.py wrote them, then every request's."""
    fig, axes = plt.subplots(4, 1, figsize=(14, 11.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.2, 1.2, 1.2]})
    fig.patch.set_facecolor("#fcfcfb")
    a_ttft, a_n, a_wait, a_pend = axes
    shade_after_cut(a_ttft, 1)
    rows = []
    for a in ARMS:
        d = loaded[a.key]
        recd = collections.defaultdict(list)
        for t in d["cl"]["turns"]:
            recd[int(t["t0"] // window_s)].append(t["ttft"])
        vals, bounds, n_sent, unknown = per_window(d["sent"], window_s)
        idx = range(max(list(recd) + list(n_sent)) + 1)
        mean = {i: st.mean(vals[i]) if vals[i] else float("nan") for i in idx}
        shown = [i for i in idx if (i + 1) * window_s <= CUT]
        mid = lambda ii: [(i + 0.5) * window_s / 60 for i in ii]
        a_ttft.plot(mid(shown), [mean[i] for i in shown], color=a.color, linewidth=1.3, label=a.name, linestyle=a.dash)
        marks = [i for i in shown if bounds[i]]
        a_ttft.plot(mid(marks), [mean[i] for i in marks], ls="", marker="^", ms=3.6, mec=a.color, mfc=jv.SURFACE, mew=0.9)
        sent_idx = [i for i in idx if i * window_s < DURATION]
        a_n.plot(mid(sent_idx), [n_sent[i] * 60 / window_s for i in sent_idx], color=a.color, linewidth=1.1, linestyle=a.dash)
        caps = d["cl"]["caps"]
        a_wait.plot([c["t"] / 60 for c in caps], [c["waiting"] for c in caps], color=a.color, linewidth=1.3,
                    drawstyle="steps-post", linestyle=a.dash)
        a_pend.plot([p["t"] / 60 for p in d["pending"]], [p["pending"] for p in d["pending"]], color=a.color, linewidth=1.3,
                    drawstyle="steps-post", linestyle=a.dash)
        rows += [dict(arm=a.key, t_from_s=round(i * window_s, 1), turns=len(recd[i]),
                      ttft_mean_s=round(st.mean(recd[i]), 3) if recd[i] else "", requests_sent=n_sent[i],
                      in_flight_at_stop=unknown[i], lower_bounds=bounds[i],
                      ttft_mean_all_sent_s=round(mean[i], 3) if vals[i] else "") for i in idx]
    tl.style(a_ttft, "mean TTFT of every request sent in each 1-min window (△ lower bound: holds requests not answered "
                     "when the client stopped; shaded: after the 110-minute cut)", "seconds")
    tl.style(a_n, "requests sent per minute (recorded, or in flight at the stop)", "requests")
    tl.style(a_wait, "users waiting for admission under the client's cap (not in TTFT)", "users")
    tl.style(a_pend, "users in session still waiting for their first token", "users")
    a_pend.set_xlabel("minutes since the client started (send time; the users panels by the client's 60-s records)",
                      fontsize=8, color=tl.MUTED)
    for ax in axes:
        ax.set_ylim(bottom=0)
        ax.grid(True, axis="y", color="#e6e5e0", linewidth=0.8)
    handles, labels = a_ttft.get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.035, 1.0), ncol=3, frameon=False, fontsize=9.5,
               handlelength=2.6, columnspacing=2.0)
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return rows


def comparison(loaded, common, out):
    for a in ARMS:
        tl.ARM_COLOR[a.name] = a.color
        if a.dash != "-":
            tl.ARM_DASH[a.name] = a.dash
    shown = [(a.name, loaded[a.key]["cl"], loaded[a.key]["sv"], loaded[a.key]["m"]) for a in ARMS]
    draw_compare(shown, loaded, common, os.path.join(out, "compare.png"))
    table(os.path.join(out, "compare.csv"), [dict(loaded[a.key]["m"], arm=a.key, **complete_columns(loaded[a.key]["sent"]))
                                             for a in ARMS])
    rows = draw_ttft_over_time(loaded, os.path.join(out, "ttft_over_time_60s.png"))
    table(os.path.join(out, "ttft_over_time_60s.csv"), rows)
    print("wrote compare.png and ttft_over_time_60s.png", flush=True)


# ----------------------------------------------------------------------------- common_requests.png
BOX_WHIS = (1, 99)   # whiskers at these percentiles (interpolated), so a long tail shows
BOX_CSV = (1, 5, 25, 50, 75, 95, 99)   # percentiles common_requests.csv gives
# bxp takes orientation from matplotlib 3.10 and deprecates vert from 3.11 (the box's TokenCake venv has 3.11.2)
HORIZONTAL = (dict(orientation="horizontal") if "orientation" in inspect.signature(matplotlib.axes.Axes.bxp).parameters
              else dict(vert=False))
GPU_ONLY = {"continuum", "sglang_vanilla", "vllm_vanilla"}   # hatched in common_requests.png


def common_stats(loaded, common):
    """Per arm, over the same requests (common_keys): the mean TTFT with a 95 % interval over users, the first and the
    returning requests' TTFTs, the lower bounds among them, B - the four rules on them, the median send minute, and
    the users' wait for a session slot (their first request is sent when they are let in)."""
    users = sorted({k[0] for k in common})
    if any((p, 0, 0) not in common for p in users):
        raise ValueError("a user's first request is missing from the requests every arm sent")
    ours = {k: loaded[ARMS[0].key]["before"][k].ttft for k in common}
    out = {}
    for a in ARMS:
        before = loaded[a.key]["before"]
        vals = {k: before[k].ttft for k in common}
        arrivals = rec.arrival_times(loaded[a.key]["raw"])
        lo, hi = rec.user_interval(vals, random.Random(0))
        out[a.key] = dict(mean=st.mean(vals.values()), lo=lo, hi=hi, n=len(vals), users=len(users),
                          first=[v for k, v in vals.items() if k[2] == 0], ret=[v for k, v in vals.items() if k[2] > 0],
                          bounds_first=sum(before[k].bound for k in common if k[2] == 0),
                          bounds_ret=sum(before[k].bound for k in common if k[2] > 0),
                          gave_up=collections.Counter(k[2] == 0 for k in common if before[k].status == "timeout_error"),
                          paired=rec.paired(ours, vals, random.Random(0)) if a is not ARMS[0] else None,
                          send_minute=st.median(before[k].t_send for k in common) / 60,
                          slot=st.mean(before[(p, 0, 0)].t_send - arrivals[p] for p in users))
    return out


def draw_common_boxes(ax, stats, key, title):
    data = [stats[a.key][key] for a in ARMS]
    boxes = matplotlib.cbook.boxplot_stats(data, whis=BOX_WHIS)
    for b, d in zip(boxes, data):   # boxplot_stats ends a whisker at the last request inside the percentile
        b["whislo"], b["whishi"] = np.percentile(d, BOX_WHIS)
    art = ax.bxp(boxes, positions=range(len(ARMS)), **HORIZONTAL, widths=0.55, patch_artist=True, showfliers=False,
                 showmeans=True, medianprops=dict(color=jv.INK, lw=1.4),
                 meanprops=dict(marker="D", markersize=4.5, markerfacecolor=jv.INK, markeredgecolor=jv.INK),
                 whiskerprops=dict(color=jv.INK2, lw=1), capprops=dict(color=jv.INK2, lw=1))
    for box, a in zip(art["boxes"], ARMS):
        box.set_facecolor(to_rgba(a.color, 0.45))
        box.set_edgecolor(a.color)
        if a.key in GPU_ONLY:
            box.set_hatch("////")
    for i, a in enumerate(ARMS):
        if stats[a.key][f"bounds_{key}"]:   # the counts are in the footnote
            ax.text(boxes[i]["whishi"] * 1.25, i, "≥", va="center", fontsize=11, color=jv.INK)
    ax.set_xscale("log")
    ax.set_xlim(min(b["whislo"] for b in boxes) / 2, max(b["whishi"] for b in boxes) * 4)
    jv.style(ax, title, None)
    ax.grid(axis="x", color=jv.GRID, lw=0.6)
    ax.set_xlabel("seconds (log)")
    return boxes


def draw_common(loaded, common, out):
    """Every arm on the same requests (common_keys): mean TTFT with a 95 % interval over users, box plots of the first
    and the returning requests, and the slot wait TTFT leaves out. Writes common_requests.png and .csv."""
    stats = common_stats(loaded, common)
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": jv.AXIS, "xtick.color": jv.INK2, "ytick.color": jv.INK2, "axes.labelcolor": jv.INK2})
    fig, axes = plt.subplots(1, 4, figsize=(17, 6.8), sharey=True, facecolor=jv.SURFACE,
                             gridspec_kw=dict(width_ratios=[1.15, 1.2, 1.2, 0.85], wspace=0.12))
    a_mean, a_first, a_ret, a_slot = axes
    n_first = sum(1 for k in common if k[2] == 0)
    for i, a in enumerate(ARMS):
        s = stats[a.key]
        for ax, v in ((a_mean, s["mean"]), (a_slot, s["slot"])):
            ax.barh(i, v, height=0.6, color=to_rgba(a.color, 0.85), edgecolor=jv.SURFACE, hatch="////" if a.key in GPU_ONLY else None)
        a_mean.errorbar(s["mean"], i, xerr=[[s["mean"] - s["lo"]], [s["hi"] - s["mean"]]], fmt="none", ecolor=jv.INK, capsize=3, lw=1)
        ge = "≥" + NBSP if s["bounds_first"] + s["bounds_ret"] else ""
        a_mean.text(s["hi"] + 2, i, f"{ge}{s['mean']:.2f}{NBSP}s", va="center", fontsize=8.5, color=jv.INK)
        a_slot.text(s["slot"] + 10, i, f"{s['slot']:.0f}{NBSP}s", va="center", fontsize=8.5, color=jv.INK)
    jv.style(a_mean, f"Mean TTFT, all {len(common):,} requests\n(95 % interval over users)", None)
    a_mean.set_xlabel("seconds")
    a_mean.set_xlim(0, max(s["hi"] for s in stats.values()) * 1.3)
    draw_common_boxes(a_first, stats, "first", f"TTFT of the {n_first:,} first requests\n(a user's or a "
                                                              "subagent stream's first)")
    draw_common_boxes(a_ret, stats, "ret", f"TTFT of the {len(common) - n_first:,} returning requests\n")
    jv.style(a_slot, f"Wait for a session slot of\nthese {stats[ARMS[0].key]['users']} users (not in TTFT)", None)
    a_slot.set_xlabel("seconds, mean")
    a_slot.set_xlim(0, max(s["slot"] for s in stats.values()) * 1.35)
    a_mean.set_yticks(range(len(ARMS)))
    a_mean.set_yticklabels([a.short for a in ARMS])
    a_mean.invert_yaxis()
    for ax in (a_mean, a_slot):
        ax.grid(axis="x", color=jv.GRID, lw=0.6)
    lines = common_footnote(stats, common)
    fig.text(0.01, 0.985, f"FreeInference, at most {SETTINGS['CAP']} users in session, {SETTINGS['HOST_GB']} GB: every arm on "
             f"the same requests, those every arm sent before minute {CUT // 60}", fontsize=12, color=jv.INK, va="top",
             weight="semibold")
    jv.footnote(fig, 0.01, "\n".join(lines))
    fig.subplots_adjust(top=0.85, bottom=0.11 + 0.028 * len(lines), left=0.105, right=0.99)
    fig.savefig(os.path.join(out, "common_requests.png"), dpi=150, facecolor=jv.SURFACE)
    plt.close(fig)
    write_common_csv(stats, out)


def bound_sentence(a, s):
    """How an arm's requests with no answer at the stop count: lower bounds, by where the bound comes from."""
    gave_first, gave_ret = s["gave_up"][True], s["gave_up"][False]
    out = (f"{a.short}'s {s['bounds_first'] - gave_first} first and {s['bounds_ret'] - gave_ret} returning requests not "
           "answered when the client stopped count with their wait until the stop, or until Continuum first admitted them")
    gave = [f"{n} {kind} request{'s' if n > 1 else ''}" for n, kind in ((gave_first, "first"), (gave_ret, "returning")) if n]
    if gave:
        out += (f"; {' and '.join(gave)} the client gave up on after its {rec.SOCK_READ_S:,.0f} s read timeout "
                f"count{'s' if gave_first + gave_ret == 1 else ''} at {rec.SOCK_READ_S:,.0f} s")
    return out + " (≥: lower bounds)."


def common_footnote(stats, common):
    users = stats[ARMS[0].key]["users"]
    signed = lambda v: f"{v:+.2f}".replace("-", "−")
    ge = lambda a: "≥" + NBSP if stats[a.key]["bounds_first"] + stats[a.key]["bounds_ret"] else ""
    pairs = "; ".join(f"{a.short} {ge(a)}{signed(stats[a.key]['paired']['diff'])}{NBSP}s [{signed(stats[a.key]['paired']['lo'])}, "
                      f"{signed(stats[a.key]['paired']['hi'])}]" for a in ARMS[1:])
    late = max(ARMS, key=lambda a: stats[a.key]["send_minute"])
    bounded = [a for a in ARMS if stats[a.key]["bounds_first"] + stats[a.key]["bounds_ret"]]
    note = [f"The {len(common):,} requests every arm sent before minute {CUT // 60}, from the {users} users every arm let in by "
            f"then (users are let in in arrival order): the same prompts and outputs in every arm. Mean with a 95 % interval "
            f"from resampling users (2,000 draws); boxes span the 25th to 75th percentiles around the median, whiskers the "
            f"{BOX_WHIS[0]}st to {BOX_WHIS[1]}th, ◆ the mean; hatched: GPU only. "
            + " ".join(bound_sentence(a, stats[a.key]) for a in bounded)
            + f" Each arm minus the four rules on these requests: {pairs}. One run per arm, and the intervals cover users "
            "only; the vLLM-based systems ran on a third H200 unit, whose mean cold prefill was 13 to 16 % higher, the "
            "unified design on another unit, where the four rules repeat within 0.01 s, and TokenCake (rerun on 2026-12-01 "
            "on Triton MoE) on yet another, whose speed was not compared.",
            f"The faster arms sent these requests early (the four rules: median minute {stats[ARMS[0].key]['send_minute']:.0f}, "
            f"under light load) and went on to serve many more; the slower ones reached them later ({late.short}: median "
            f"minute {stats[late.key]['send_minute']:.0f}). Each arm's own requests of the whole window are in "
            "baselines_vs_ours.png."]
    return [line for part in note for line in textwrap.wrap(part, 262)]


def write_common_csv(stats, out):
    with open(os.path.join(out, "common_requests.csv"), "w", newline="") as f:
        w = csv.writer(f)
        cols = ("n", "mean", *(f"p{q}" for q in BOX_CSV), "lower_bounds")
        w.writerow(["arm", "label", "requests", "users", "ttft_mean_s", "ci_lo_s", "ci_hi_s",
                    *(f"first_{c}" for c in cols), *(f"returning_{c}" for c in cols),
                    "minus_four_rules_s", "minus_ci_lo_s", "minus_ci_hi_s", "send_minute_p50", "slot_wait_mean_s"])
        for a in ARMS:
            s, p = stats[a.key], stats[a.key]["paired"]
            box = lambda v, bounds: (len(v), round(st.mean(v), 3), *(round(float(x), 3) for x in np.percentile(v, BOX_CSV)),
                                     bounds)
            w.writerow([a.key, a.label, s["n"], s["users"], round(s["mean"], 4), round(s["lo"], 4), round(s["hi"], 4),
                        *box(s["first"], s["bounds_first"]), *box(s["ret"], s["bounds_ret"]),
                        *((round(p["diff"], 4), round(p["lo"], 4), round(p["hi"], 4)) if p else ("", "", "")),
                        round(s["send_minute"], 2), round(s["slot"], 2)])


# ----------------------------------------------------------------------------- timelines
def missing_segments(sent, stop):
    """(x0, x1, conv, thick) for each request a Continuum client never recorded, as its scheduler placed it: thick
    until the server first admitted it (or the stop), thin from that admission to the stop; a first attempt the client
    gave up on after SOCK_READ_S is thick for that long (the re-send's record draws the re-send)."""
    out = []
    for s in sent:
        if s.conv is None or s.status == "answered":
            continue
        if s.status == "cancelled_running":   # its bound is the first admission
            out += [(s.t_send, s.t_send + s.ttft, s.conv, True), (s.t_send + s.ttft, stop, s.conv, False)]
        elif s.status == "cancelled_waiting":
            out.append((s.t_send, stop, s.conv, True))
        else:
            out.append((s.t_send, s.t_send + rec.SOCK_READ_S, s.conv, True))
    return out


def draw_request_lanes(ax, fig, turns, missing):
    """The lanes of draw_vllm_timeline: one per stream, recorded requests by tier, missing ones in red."""
    convs = sorted({t["conv"] for t in turns} | {m[2] for m in missing})
    row = {c: i for i, c in enumerate(convs)}
    pitch = ax.get_position().height * fig.get_figheight() * 72 / max(1, len(convs))
    scale = min(1.0, pitch / 2.0)
    segs, colors, widths = [], [], []
    for t in turns:
        y, c = row[t["conv"]], tl.TIER_COLOR[t["tier"]]
        segs += [[(t["t0"], y), (t["t0"] + t["ttft"], y)], [(t["t0"] + t["ttft"], y), (t["t0"] + t["lat"], y)]]
        colors += [to_rgba(c), to_rgba(c, 0.7)]
        widths += [4 * scale, 1.2 * scale]
    for x0, x1, conv, thick in missing:
        segs.append([(x0, row[conv]), (x1, row[conv])])
        colors.append(to_rgba(MISSING_COLOR, 1.0 if thick else 0.7))
        widths.append((4 if thick else 1.2) * scale)
    ax.add_collection(LineCollection(segs, colors=colors, linewidths=widths, capstyle="butt"))
    ax.autoscale_view()
    step = max(1, len(convs) // 32)
    ax.set_yticks(range(0, len(convs), step))
    ax.set_yticklabels([f"c{c}" for c in convs[::step]], fontsize=7)
    ax.invert_yaxis()


MISSING_NOTE = ("red = no client record: requests cancelled at the client's stop, and first attempts the client gave up on "
                "after 3,600 s (placed from Continuum's scheduler log)")
MISSING_LABEL = "no record: thick = not yet admitted, thin = admitted, first token not logged"


def draw_vllm_timeline(title, cl, stats, out_png, missing=(), stop=None, missing_note=MISSING_NOTE,
                       missing_label=MISSING_LABEL, computed_prompt=None):
    """timeline.draw_timeline's request lanes over the stats vLLM logs every 10 s (its tier events are SGLang's), plus
    the requests the client never recorded (missing_segments), each on its stream's lane. The red lanes' title note
    and legend default to campaign 30's clients (3,600 s read timeout, no first-token records)."""
    turns = cl["turns"]
    t_end = max([t["t0"] + t["lat"] for t in turns] + [1.0] + ([stop] if missing else []))
    n_lanes = len({t["conv"] for t in turns} | {m[2] for m in missing})
    lane = 4.2 * min(2.0, max(1.0, n_lanes / 128))
    ratios = [lane, 1.2, 1.2, 1.2, 1.2]
    fig, axes = plt.subplots(len(ratios), 1, figsize=(16, sum(ratios) * 14 / 10.4), sharex=True,
                             gridspec_kw=dict(height_ratios=ratios, hspace=0.28))
    fig.patch.set_facecolor("#fcfcfb")
    a_req, a_pool, a_hit, a_queue, a_tps = axes
    draw_request_lanes(a_req, fig, turns, missing)
    head = f"{title}: requests per user stream (thick = send to first token, thin = decode); color = whether the prefix was found"
    if missing:
        head += "\n" + missing_note
    tl.style(a_req, head, "users")
    present = [k for k in ("cold", "device", UNKNOWN) if any(t["tier"] == k for t in turns)]
    labels = {"cold": tl.COLD_LABEL["prompt"], "device": "device (GPU)", UNKNOWN: UNKNOWN_LABEL}
    handles = [Patch(color=tl.TIER_COLOR[k], label=labels[k]) for k in present]
    if missing:
        handles.append(Patch(color=MISSING_COLOR, label=missing_label))
    a_req.legend(handles=handles, loc="upper right", fontsize=8, frameon=False, ncol=len(handles))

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

    if computed_prompt is None:
        a_tps.plot(ts, [(s["prompt_tps"] or 0) / 1000 for s in stats], color=tl.BLUE, linewidth=1.2, label="prompt tokens computed")
    else:   # the server's own prompt throughput counts cached tokens too (counts_cached_prompts)
        a_tps.plot([t for t, _ in computed_prompt], [v / 1000 for _, v in computed_prompt], color=tl.BLUE, linewidth=1.2,
                   label="prompt tokens computed (client: prompt - cached, at the first token)")
    a_tps.plot(ts, [(s["gen_tps"] or 0) / 1000 for s in stats], color=tl.ORANGE, linewidth=1.2, label="tokens generated")
    a_tps.set_ylim(bottom=0)
    if computed_prompt is not None:   # headroom for the legend above the client's spikier line
        a_tps.set_ylim(top=1.35 * max([v / 1000 for _, v in computed_prompt] + [(s["gen_tps"] or 0) / 1000 for s in stats] + [1]))
    tl.style(a_tps, "throughput (10-s averages, vLLM stats)" if computed_prompt is None else
             "throughput (10-s averages; prompt tokens from the client, since this vLLM's own count includes cached "
             "tokens; generated tokens from vLLM stats)", "K tokens/s")
    a_tps.legend(loc="upper right", fontsize=8, frameon=False, ncol=2)
    a_tps.set_xlabel("seconds since the client started", fontsize=8, color=tl.MUTED)
    a_tps.set_xlim(0, t_end * 1.02)
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)


def timelines(loaded, out):
    trace = "FreeInference"
    for a in ARMS:
        d = loaded[a.key]
        cl, sv, m, stats = d["cl"], d["sv"], d["m"], d["stats"]
        out_png = os.path.join(out, f"timeline_{a.key}.png")
        if a.engine == "sglang":
            tl.draw_timeline(f"{a.name}, {trace}", cl, sv, out_png)
            if a.campaign != 34:
                tl.write_csvs(a.key, cl, sv, out)
        else:
            # the 3,600 s clause only where the client gave up on a first attempt (GPU-only Continuum)
            note = MISSING_NOTE if d["notes"].get("timeouts") else \
                "red = no client record: requests cancelled at the client's stop (placed from Continuum's scheduler log)"
            label = MISSING_LABEL if d["notes"].get("timeouts") else \
                "no record: thick = not yet admitted, thin = admitted, first token not logged"
            draw_vllm_timeline(f"{a.name}, {trace}", cl, stats, out_png, missing_segments(d["sent"], d["stop"]), d["stop"],
                               missing_note=note, missing_label=label, computed_prompt=d["computed_prompt"])
            table(os.path.join(out, f"turns_{a.key}.csv"), cl["turns"])
            table(os.path.join(out, f"stats_{a.key}.csv"), stats)
        print(f"{a.key}: {m['turns']} requests / {m['conversations']} streams recorded, {len(d['sent'])} sent; returning TTFT "
              f"mean {m['ret_ttft_mean']} p50 {m['ret_ttft_p50']} p90 {m['ret_ttft_p90']} s; device/host/storage/cached-unreported/"
              f"recompute {m['hits_device']}/{m['hits_host']}/{m['hits_storage']}/{m['hits_cached_tier_not_reported']}/{m['cold_returns']}",
              flush=True)


# ----------------------------------------------------------------------------- baselines_vs_ours.png
PANELS = {"ttft_all_sent": ("Mean time to first token (log scale; every request sent)", "seconds"),
          "tps": ("Requests completed per second", "requests/s"),
          "recomputed": ("History recomputed per answered returning request", "tokens"),
          "waiting": ("Users waiting for a session slot (not in TTFT)", "users"),
          "pending": ("Users in session still waiting for their first token", "users")}


def binned(a, d):
    """Per 5-minute bin: mean TTFT by send time as the box's figure had it (recorded requests) and over every request
    sent (lower bounds included; in-flight requests of unknown TTFT left out), requests completed per second by
    completion time, history recomputed per answered returning request, and the means of the client's 60-s records of
    users waiting for a slot and users in session with no first token."""
    done, recomp, recorded = collections.Counter(), collections.defaultdict(list), collections.defaultdict(list)
    for r in d["raw"]["reqs"]:
        if r.get("ttft") is None or r.get("error") or r["t_send"] >= DURATION:
            continue
        b = int(r["t_send"] // BIN_S)
        recorded[b].append(r["ttft"])
        done[int((r["t_send"] + r["latency"]) // BIN_S)] += 1
        if r["k"] > 0 and r["phase"] != "warmup":
            details = r.get("cached_details") or {}
            cached = sum(int(details.get(k) or 0) for k in ("device", "host", "storage")) if details else int(r.get("cached_tokens") or 0)
            recomp[b].append(max(0, r["ideal_cached"] - cached))
    vals, bounds, n_sent, unknown = per_window(d["sent"], BIN_S, end_s=DURATION)
    lanes = collections.defaultdict(list)
    for c, p in zip(d["cl"]["caps"], d["pending"]):
        lanes[int(c["t"] // BIN_S)].append((c["waiting"], p["pending"]))
    nan, bins = float("nan"), range(DURATION // BIN_S)
    mean = lambda v: st.mean(v) if v else nan
    return dict(ttft=[mean(recorded[b]) for b in bins], ttft_all_sent=[mean(vals[b]) for b in bins],
                bound=[bounds[b] for b in bins], sent=[n_sent[b] for b in bins], in_flight=[unknown[b] for b in bins],
                tps=[done[b] / BIN_S if recorded[b] else nan for b in bins], recomputed=[mean(recomp[b]) for b in bins],
                waiting=[mean([w for w, _ in lanes[b]]) for b in bins], pending=[mean([p for _, p in lanes[b]]) for b in bins])


def own_and_paired(loaded):
    """compare_arms.py's numbers on the recorded requests sent before the cut, and the same on every request sent
    (unanswered ones at their lower bounds): each arm's mean, and B - ours on the requests both sent."""
    out, ours = {}, {}
    for a in ARMS:
        recorded = rec.load_arm(raw_client(a), CUT)
        before = [s for s in loaded[a.key]["sent"] if s.t_send < CUT]
        complete = {(s.play, s.stream, s.k): s.ttft for s in before if s.play is not None and s.stream is not None}
        if len(complete) != len(before):
            raise ValueError(f"{a.key}: {len(before) - len(complete)} requests sent before the cut have no user or stream")
        bounds = sum(s.bound for s in before)
        if a is ARMS[0]:
            if bounds:
                raise ValueError("the reference arm has lower bounds before the cut: its paired differences are not bounds")
            ours = dict(recorded=recorded, complete=complete)
        out[a.key] = dict(requests=len(recorded), mean=st.mean(recorded.values()), sent=len(before),
                          sent_mean=st.mean(s.ttft for s in before), bounds=bounds,
                          paired=rec.paired(ours["recorded"], recorded, random.Random(0)) if a is not ARMS[0] else None,
                          paired_sent=rec.paired(ours["complete"], complete, random.Random(0)) if a is not ARMS[0] else None)
    return out


def starved_users(raw):
    """(users let in after STARVED_FROM_S, of them those whose first request had no answer when the client stopped)."""
    lanes = raw["lanes"]
    before = min(lanes, key=lambda ln: abs(ln["t"] - STARVED_FROM_S))["plays"]
    answered = {r["play"] for r in raw["reqs"] if rec.answered(r) and r["stream"] == 0 and r["k"] == 0}
    late = range(before, lanes[-1]["plays"])
    return len(late), sum(1 for p in late if p not in answered)


def footnote_lines(nums, loaded):
    ge = lambda a: f"≥{NBSP}" if nums[a.key]["bounds"] else ""
    signed = lambda v: f"{v:+.2f}".replace("-", "−")
    own = "; ".join(f"{a.short} {ge(a)}{nums[a.key]['sent_mean']:.2f}{NBSP}s{NBSP}({nums[a.key]['sent']:,})" for a in ARMS)
    slower = "; ".join(f"{a.short} {ge(a)}{signed(nums[a.key]['paired_sent']['diff'])}{NBSP}s" for a in ARMS[1:])
    bounded = [a for a in ARMS if nums[a.key]["bounds"]]
    starved = " and ".join("{} {} of {}".format(a.short, *reversed(starved_users(loaded[a.key]["raw"]))) for a in bounded)
    recorded = " and ".join(f"{a.short} {nums[a.key]['mean']:.2f}{NBSP}s" for a in bounded)
    resent = [f"{loaded[a.key]['notes']['timeout_resent']} of {a.short}'s requests" for a in ARMS
              if loaded[a.key]["notes"].get("timeout_resent")]
    gave_up = [f"{loaded[a.key]['notes']['timeout_error']} of {a.short}'s" for a in ARMS
               if loaded[a.key]["notes"].get("timeout_error")]
    gave_up = (f", and one the client gave up on after its 3,600{NBSP}s read timeout ({' and '.join(gave_up)}) counts at "
               f"3,600{NBSP}s" if gave_up else "")
    foot = [f"Mean TTFT over each arm's requests sent before minute {CUT // 60} (requests; ≥: a lower bound, see below): "
            f"{own}. Each arm minus the four rules on the requests both sent (paired by user, stream and request): {slower}.",
            f"Recorded waits at x{SETTINGS['GAP']}, one run per arm. {SETTINGS['RATE']} users arrive a second and at most {SETTINGS['CAP']} are in "
            f"session; the others wait for a slot, a wait TTFT leaves out. Prompts are synthetic token ids of the recorded lengths and outputs have "
            f"the recorded length; sessions with a request over {int(SETTINGS['MAX_CONTEXT']):,} tokens are left out. Every server has the same "
            f"{GPU_POOL_TOKENS:,}-token GPU pool; host-memory tiers hold {SETTINGS['HOST_GB']} GB (TokenCake 120 GiB, no disk), and our two "
            "designs, SGLang + HiCache and the two LMCache systems also use the SSD. Every system runs FlashAttention 3 and Triton fused MoE. The unified design "
            "(Fetch, Retain, Preempt and Price on all tiers, and the load hold) ran three days after the four rules on another H200 unit, "
            "where the four rules repeat within 0.01 s (10.97 against 10.96 s); the vLLM-based systems ran on a third unit, whose mean cold "
            "prefill was 13 to 16 % higher, and TokenCake's rerun of 2026-12-01 on yet another, whose speed was not compared.",
            "Continuum serves the streams it has started before any new one: of the users it let in after minute "
            f"{STARVED_FROM_S // 60}, {starved} got no answer to their first request before the client stopped (bottom panel). A client "
            "records a request only when it ends, so such a request counts with its wait until the stop, or until Continuum first "
            f"admitted it (its scheduler log has every request){gave_up}: △ marks bins with these lower bounds. On recorded "
            "requests alone: "
            f"{recorded}. {' and '.join(resent)}, re-sent after the client's 3,600{NBSP}s read timeout, count from their first "
            "send. After minute 110 (shaded) every arm had requests in flight at the stop, so the TTFT lines end there."]
    return [line for part in foot for line in textwrap.wrap(part, WRAP - 10)]   # these lines hold many digits, wider than the average character


def row_major(items, ncol):
    """matplotlib fills a legend column by column; this order makes its rows read in the arms' order."""
    rows = -(-len(items) // ncol)
    return [items[r * ncol + c] for c in range(ncol) for r in range(rows) if r * ncol + c < len(items)]


X_MINUTES = [b * BIN_S / 60 + BIN_S / 120 for b in range(DURATION // BIN_S)]


def draw_overview_panel(ax, key, series):
    jv.style(ax, *PANELS[key])
    for a in ARMS:
        ys = series[a.key][key]
        if key == "ttft_all_sent":   # every arm still had requests in flight at the stop after the cut
            n = CUT // BIN_S
            ax.plot(X_MINUTES[:n], ys[:n], color=a.color, lw=1.8, ls=a.dash, label=a.label, solid_capstyle="round")
            marks = [(x, y) for x, y, b in zip(X_MINUTES[:n], ys[:n], series[a.key]["bound"][:n]) if b]
            ax.plot([x for x, _ in marks], [y for _, y in marks], ls="", marker="^", ms=5, mec=a.color, mfc=jv.SURFACE, mew=1.1)
        else:
            ax.plot(X_MINUTES, ys, color=a.color, lw=1.8, ls=a.dash, label=a.label, solid_capstyle="round")
    if key == "ttft_all_sent":
        shade_after_cut(ax, 1)
        ax.set_yscale("log")
        values = [v for s in series.values() for v in s[key][:CUT // BIN_S] if v == v]
        ticks = [t for t in (0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000) if min(values) / 2 <= t <= max(values) * 1.5]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t:g}" for t in ticks])
        ax.yaxis.set_minor_locator(NullLocator())
        proxy = Line2D([], [], ls="", marker="^", ms=5, mec=jv.INK2, mfc=jv.SURFACE, mew=1.1, label=BOUND_NOTE)
        ax.legend(handles=[proxy], loc="lower right", frameon=False, fontsize=7.5, handletextpad=0.3, labelcolor=jv.INK2)
    else:
        ax.set_ylim(bottom=0)
    if key == "recomputed":
        jv.kilo(ax)


def overview(loaded, out):
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": jv.AXIS, "xtick.color": jv.INK2, "ytick.color": jv.INK2, "axes.labelcolor": jv.INK2})
    series = {a.key: binned(a, loaded[a.key]) for a in ARMS}
    nums = own_and_paired(loaded)
    lines = footnote_lines(nums, loaded)
    ncol = 3
    legend_rows = -(-len(ARMS) // ncol)
    top_in, bottom_in = 0.85 + 0.22 * legend_rows, 0.62 + 0.165 * len(lines)
    height = PANEL_IN * len(PANELS) + top_in + bottom_in
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(WIDTH_IN, height), sharex=True, facecolor=jv.SURFACE, squeeze=False)
    axes = axes[:, 0]
    for ax, key in zip(axes, PANELS):
        draw_overview_panel(ax, key, series)
    axes[-1].set_xlabel("minutes since the client started (5-minute bins: TTFT by send time, completions by completion time)")
    axes[-1].set_xlim(0, DURATION // 60)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.text(LEFT, 1 - 0.14 / height, f"FreeInference, {SETTINGS['CAP']} users, {SETTINGS['HOST_GB']} GB: the baselines against our two designs",
             fontsize=12, color=jv.INK, va="top", weight="semibold")
    fig.legend(row_major(handles, ncol), row_major(labels, ncol), loc="upper left", bbox_to_anchor=(LEFT, 1 - 0.42 / height), ncol=ncol,
               labelcolor=jv.INK, **LEGEND)
    jv.footnote(fig, LEFT, "\n".join(lines))
    fig.subplots_adjust(top=1 - top_in / height, bottom=bottom_in / height, left=LEFT, right=0.97, hspace=0.42)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"baselines_vs_ours.{ext}"), dpi=DPI, facecolor=jv.SURFACE)
    plt.close(fig)
    write_overview_csvs(series, nums, out)
    print("\n".join(lines))


def write_overview_csvs(series, nums, out):
    cols = ("ttft", "tps", "recomputed", "waiting", "ttft_all_sent", "sent", "in_flight", "bound", "pending")
    names = dict(sent="requests_sent", in_flight="in_flight_at_stop", bound="lower_bounds", pending="in_session_no_first_token")
    with open(os.path.join(out, "baselines_vs_ours.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "label", "minute", *(names.get(c, c) for c in cols)])
        for a in ARMS:
            for b in range(DURATION // BIN_S):
                w.writerow([a.key, a.label, b * BIN_S // 60, *(round(series[a.key][c][b], 4) for c in cols)])
    with open(os.path.join(out, "paired_with_ours.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "requests_before_cut", "ttft_mean_s", "pairs", "paired_diff_s", "ci_lo_s", "ci_hi_s",
                    "sent_before_cut", "lower_bounds", "ttft_mean_all_sent_s", "pairs_all_sent", "paired_diff_all_sent_s",
                    "ci_lo_all_sent_s", "ci_hi_all_sent_s"])
        for a in ARMS:
            n = nums[a.key]
            p, q = n["paired"], n["paired_sent"]
            w.writerow([a.key, n["requests"], round(n["mean"], 4),
                        *((p["n"], round(p["diff"], 4), round(p["lo"], 4), round(p["hi"], 4)) if p else ("", "", "", "")),
                        n["sent"], n["bounds"], round(n["sent_mean"], 4),
                        *((q["n"], round(q["diff"], 4), round(q["lo"], 4), round(q["hi"], 4)) if q else ("", "", "", ""))])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(RES, "compare_c30_baselines"), help="folder to write (default: the figure set's)")
    out = ap.parse_args().out
    os.makedirs(out, exist_ok=True)
    owners = rec.conv_owners([os.path.join(RES, run, programs, "client.jsonl")
                              for c in (30, 34, 40) for run, programs in manifest(c).values()])
    loaded = {}
    with tempfile.TemporaryDirectory(prefix="c30_logs_") as tmp:
        for a in ARMS:
            loaded[a.key] = load(a, out, owners, tmp)
            print(f"loaded {a.key}: {dict((k, v) for k, v in loaded[a.key]['notes'].items() if k != 'timeouts')}", flush=True)
    common = common_keys(loaded)
    timelines(loaded, out)
    comparison(loaded, common, out)
    draw_common(loaded, common, out)
    overview(loaded, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
