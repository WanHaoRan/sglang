"""Prefill and decode by arrival rate (EVAL_PLAN.md section 4.15): the number of prompt tokens each run's server
computed over the window and the output tokens it generated a second there, read from the server's own logs, one line
per method. CPU only. It needs matplotlib, which the sglang_hicache container has (run it there as the host user, so
the figures stay yours):

    docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl -w /sgl-workspace/sglang/agent_cache sglang_hicache \
        python3 -B evaluations/scripts/plot_rate_prefill_decode.py [--seed 0] [--partial] [--window-lo 900] \
        [--window-hi 3000] [--out <folder>] [--cell 14B_FreeInference] [--cap 48]

--cell and --cap name another sweep under evaluations/rate/r*/<cell>/points/n<cap>_s<seed>. --out is by default its
folder, evaluations/rate/figures/<cell> (plot_rate_sweep.figures_dir), and the file names start with the cell.

Left panel (log scale): the number of prompt tokens computed in the window, in millions, those a prefill ran through
the model; a token found cached (on the GPU, in host memory, on SSD or in LMCache) is not computed and not counted. It
is work done, not a speed: a higher line computed more tokens. Right panel: output tokens generated a second, the rate
a run achieved, not an engine's peak speed. Below saturation both follow the offered load.
None of the five logs a batch's compute time, so a peak prefill speed cannot be read from these logs.
Sources, each logged interval spread evenly over the time it covers and its share inside the window [lo, hi) kept:
  unified, sglang_hicache (SGLang): a "Prefill batch" line per prefill batch, whose #new-token are the prompt tokens it
    computed (logged once its forward's result is processed: python/sglang/srt/managers/scheduler_components/
    batch_result_processor.py:489); a "Decode batch" line every 40 decode steps, whose gen throughput times the time
    since the previous decode line gives the tokens generated in between. A prefill line's "input throughput" is not
    used: it divides the batch's tokens by the time since the previous prefill line (metrics_reporter.py:689-696 there),
    not by the batch's compute time. The frozen engines the runs used have the same lines (agent_cache/frozen/
    engine_main1f68_20261201 for unified, engine_fa3fix_20261122 for sglang_hicache).
  vllm_lmcache (vLLM 0.33) and tokencake (vLLM 0.22): a line every 10 s with the Avg prompt throughput, the prompt
    tokens computed (counted at a request's first token; baselines/vllm_lmcache/.venv/lib/python3.12/site-packages/
    vllm/v1/metrics/loggers.py:163-164, baselines/tokencake/src/TokenCake/vllm/v1/metrics/loggers.py:144-145), and the
    Avg generation throughput, over the time since the previous interval's end, about 10 s. An interval without
    tokens that follows another prints no line, so a gap longer than VL_MAX_GAP_S after a line without tokens counts
    as one interval; after a line with tokens the next interval always prints, and its line covers the whole gap.
  continuum_lmcache (vLLM 0.10.2): the same line, but its prompt throughput counts whole prompts, cached tokens
    included (baselines/continuum/src/vllm-continuum/vllm/v1/metrics/stats.py:118). Its prompt tokens computed come
    from its scheduler's record, scheduler_timestamps, instead: each request's prompt length minus the tokens found
    cached on the GPU or in LMCache when it was first scheduled (vllm/v1/core/sched/scheduler.py:543-544 and 674 of
    that tree), counted then.
A prefill run again after a preemption is in none of the vLLM family's counts: by Continuum's scheduler record (its
prompt length minus the tokens found cached at each resumption), up to 4.5% of its first prefills in the window (the
14B at 0.075, by 2026-12-07). SGLang's would count one, but no SGLang run of the sweep logged a retraction ("KV cache
pool is full. Retract requests.") by then.
Checks: each run's two values are counted again from its client records (the prompt minus the cached tokens the server
reported, at the first token; the output tokens spread from the first token to the last), and Continuum's logged whole
prompts against the client's. A CHECK line names a run where the two counts differ by more than CHECK_TOL; a STOP ends
the script where one differs by more than STOP_TOL (the log's clock or format is not what this script reads).
Writes <out>/prefill_decode_vs_rate_s<seed>.png, .pdf and .csv, and prints the CSV's rows (a row per run drawn): the two
values drawn (the CSV has the prompt tokens computed as the window's count, prefill_tokens, and a second,
prefill_tok_per_s); the prompt tokens a second with the cached ones and the cached share, from the client; the means
over the window of the requests running and waiting and of the GPU KV cache in use, from the same log lines (each
weighted by the time it covers); and the log-to-client ratios.
The points and runs are plot_rate_sweep.py's (sweep_points): a point counts once every method of its queue is in its
manifest; --partial also takes a point with fewer finished methods.
"""
import argparse
import csv
import datetime as dt
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_closed_loop as pcl  # noqa: E402
import plot_rate_session_time as prst  # noqa: E402
import plot_rate_sweep as prs  # noqa: E402  (imports the style helpers, selects the Agg backend)
import plot_rate_ttft as prt  # noqa: E402

cs, jv, plt, pto, ss = prs.cs, prs.jv, prs.plt, prs.pto, prs.ss
# Each method's log: SGLang's lines, or the vLLM family's with prompt tokens computed or whole prompts counted.
LOG_KIND = {"unified": "sglang", "sglang_hicache": "sglang", "vllm_lmcache": "computed", "tokencake": "computed",
            "continuum_lmcache": "whole"}
VL_INTERVAL_S = 10.0   # VLLM_LOG_STATS_INTERVAL's default, the vLLM family's logging interval
VL_MAX_GAP_S = 12.5    # arbitrary: after a line without tokens, a longer gap skipped intervals without tokens
# Arbitrary. Of the 47 runs finished on 2026-12-07, all ratios were within 0.007 but Continuum's prefill on the 14B at
# 0.125 (0.988): a request scheduled at 789 s got its first token at 929 s, on the other side of the window's start.
CHECK_TOL, STOP_TOL = 0.02, 0.10
WIDTH_IN, PLOT_IN, LEFT = 12.0, 4.8, 0.06   # plot_rate_session_time.py's two panels and footnote
LOG_PANEL = "prefill_tokens_m"   # the left panel: the window's count, in millions (not a CSV column)
PANELS = ((LOG_PANEL, "Prefill: prompt tokens computed in the window (log scale)", "million tokens"),
          ("decode_tok_per_s", "Decode: output tokens generated per second", "tokens/s"))
ANSI = re.compile(r"\x1b\[[0-9;]*m")
# At TP > 1 the batch lines come from rank 0 alone, tagged " TP0" (the 70B at TP 4).
SG_LINE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3})(?: TP0)?\] (Prefill|Decode) batch")
SG_FIELDS = {"new": re.compile(r"#new-token: (\d+)"), "running": re.compile(r"#running-req: (\d+)"),
             "waiting": re.compile(r"#queue-req: (\d+)"), "usage": re.compile(r"token usage: ([\d.]+)"),
             "gen": re.compile(r"gen throughput \(token/s\): ([\d.]+)")}
# vLLM 0.33 adds fields between Waiting and GPU KV cache usage on some lines ("Deferred: ...", "KV fetch: ...").
VL_LINE = re.compile(r"INFO (\d\d)-(\d\d) (\d\d):(\d\d):(\d\d) \[loggers\.py:\d+\] Engine 000: Avg prompt throughput: "
                     r"([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, "
                     r"Waiting: (\d+) reqs, .*?GPU KV cache usage: ([\d.]+)%")
COLUMNS = ("seed", "rate", "arrivals_per_s", "K", "method", "window_from_s", "window_to_s", "prefill_tokens",
           "prefill_tok_per_s", "decode_tok_per_s", "prompt_tok_per_s", "cached_share", "running_mean", "waiting_mean",
           "kv_used_pct_mean", "prefill_vs_client", "decode_vs_client", "whole_prompts_vs_client", "run")


def overlap(a: float, b: float, lo: float, hi: float) -> float:
    return max(0.0, min(b, hi) - max(a, lo))


def spread(n: float, a: float, b: float, lo: float, hi: float) -> float:
    """The share of n tokens, made evenly over [a, b], made inside [lo, hi)."""
    if b <= a:
        return n if lo <= a < hi else 0.0
    return n * overlap(a=a, b=b, lo=lo, hi=hi) / (b - a)


def weighted_means(samples: list) -> dict:
    """Means of the requests running and waiting and of the KV cache in use (%), from (weight, running, waiting,
    KV) snapshots, each weighted by the time its log line covers inside the window."""
    total = sum(s[0] for s in samples)
    m = [round(sum(s[0] * s[i] for s in samples) / total, 2) if total else "" for i in (1, 2, 3)]
    return dict(running_mean=m[0], waiting_mean=m[1], kv_used_pct_mean=m[2])


def client_counts(path: str, lo: float, hi: float) -> dict:
    """The run's start (epoch seconds), and from its answered requests the window's prompt tokens and cached ones
    (counted at the first token) and its output tokens (spread from the first token to the last)."""
    t0, prompt, cached, out = None, 0, 0, 0.0
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("kind") == "run":
                t0 = r["t_start"]
            elif r.get("kind") == "req" and r.get("ttft") is not None and r.get("completion_tokens") is not None:
                first, last = r["t_send"] + r["ttft"], r["t_send"] + r["latency"]
                if lo <= first < hi:
                    prompt, cached = prompt + r["prompt_tokens"], cached + (r.get("cached_tokens") or 0)
                out += spread(n=r["completion_tokens"], a=first, b=last, lo=lo, hi=hi)
    if t0 is None:
        sys.exit(f"STOP: {path} has no run record")
    return dict(t0=t0, prompt=prompt, cached=cached, out=out)


def sg_field(key: str, line: str, path: str) -> str:
    m = SG_FIELDS[key].search(line)
    if not m:
        sys.exit(f"STOP: {path}: no {SG_FIELDS[key].pattern} in a line this script reads: {line.strip()[:160]}")
    return m.group(1)


def sglang_log(path: str, t0: float, lo: float, hi: float) -> dict:
    """Prompt tokens computed (the prefill lines in the window) and tokens generated (each decode line's gen throughput
    times the time since the previous one), with the decode lines' running, waiting and KV in use."""
    computed, out, prev, samples = 0, 0.0, None, []
    with open(path, errors="replace") as fh:
        for line in fh:
            m = SG_LINE.match(line)
            if not m:
                continue
            t = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f").replace(
                tzinfo=dt.timezone.utc).timestamp() - t0
            if m.group(2) == "Prefill":
                computed += int(sg_field(key="new", line=line, path=path)) if lo <= t < hi else 0
                continue
            if prev is not None:
                out += spread(n=float(sg_field(key="gen", line=line, path=path)) * (t - prev), a=prev, b=t, lo=lo,
                              hi=hi)
                samples.append((overlap(a=prev, b=t, lo=lo, hi=hi), int(sg_field(key="running", line=line, path=path)),
                                int(sg_field(key="waiting", line=line, path=path)),
                                100.0 * float(sg_field(key="usage", line=line, path=path))))
            prev = t
    return dict(prompt=computed, out=out, **weighted_means(samples))


def vllm_log(path: str, t0: float, lo: float, hi: float) -> dict:
    """The prompt tokens and tokens generated that the 10-second lines count, with their running, waiting and KV in
    use. The lines carry no year: the client's start gives it."""
    year = dt.datetime.fromtimestamp(t0, dt.timezone.utc).year
    prompt = out = 0.0
    prev, prev_busy, unread, samples = None, False, 0, []
    with open(path, errors="replace") as fh:
        for line in fh:
            if "Avg prompt throughput" not in line:
                continue
            m = VL_LINE.search(ANSI.sub("", line))
            if not m:
                unread += 1
                continue
            mo, d, h, mi, s = map(int, m.groups()[:5])
            t = dt.datetime(year, mo, d, h, mi, s, tzinfo=dt.timezone.utc).timestamp() - t0
            p, g = float(m.group(6)), float(m.group(7))
            skipped = prev is None or (not prev_busy and t - prev > VL_MAX_GAP_S)
            span = VL_INTERVAL_S if skipped else t - prev
            prompt += spread(n=p * span, a=t - span, b=t, lo=lo, hi=hi)
            out += spread(n=g * span, a=t - span, b=t, lo=lo, hi=hi)
            samples.append((overlap(a=t - span, b=t, lo=lo, hi=hi), int(m.group(8)), int(m.group(9)),
                            float(m.group(10))))
            prev, prev_busy = t, p > 0 or g > 0
    if unread:
        sys.exit(f"STOP: {path}: {unread} throughput lines this script cannot read (VL_LINE)")
    return dict(prompt=prompt, out=out, **weighted_means(samples))


def continuum_computed(path: str, t0: float, lo: float, hi: float) -> int:
    """The prompt tokens Continuum computed in the window, from its scheduler_timestamps: per request first scheduled
    then, its prompt length minus the tokens it found cached (on the GPU or in LMCache)."""
    if not os.path.exists(path):
        sys.exit(f"STOP: no {path}: Continuum's log counts whole prompts, and its prompt tokens computed come from it")
    with open(path) as fh:
        jobs = json.load(fh)
    return sum(e["prompt_length"] - e["hit_length"] for events in jobs.values() for e in events
               if "waiting_to_running" in e and lo <= e["waiting_to_running"] - t0 < hi)


def ratio(log: float, client: float, what: str, run: str, checks: list) -> float:
    """log / client; a STOP past STOP_TOL, a CHECK line (added to checks) past CHECK_TOL."""
    r = log / client if client else (1.0 if not log else float("inf"))
    if abs(r - 1) > STOP_TOL:
        sys.exit(f"STOP: {run}: {what} from the log is {r:.3f} times the client's; is the log's clock UTC and its "
                 f"format the one this script reads?")
    if abs(r - 1) > CHECK_TOL:
        checks.append(f"CHECK: {run}: {what} from the log is {r:.3f} times the client's")
    return round(r, 4)


def run_values(path: str, method: str, lo: float, hi: float, checks: list) -> dict:
    """One run's values: the two drawn, from its server's logs, and the client's counts beside them."""
    server = os.path.dirname(os.path.dirname(path))   # <method>/n<cap>_s<seed>, over the client's programs_* folder
    run = os.path.relpath(os.path.dirname(path), cs.AC)
    c = client_counts(path=path, lo=lo, hi=hi)
    kind = LOG_KIND[method]
    read = sglang_log if kind == "sglang" else vllm_log
    v = read(path=os.path.join(server, "server.log"), t0=c["t0"], lo=lo, hi=hi)
    whole = ""
    if kind == "whole":
        whole = ratio(log=v["prompt"], client=c["prompt"], what="whole prompts", run=run, checks=checks)
        v["prompt"] = continuum_computed(path=os.path.join(server, "scheduler_timestamps"), t0=c["t0"], lo=lo, hi=hi)
    w = hi - lo
    return dict(prefill_tokens=round(v["prompt"]), prefill_tokens_m=v["prompt"] / 1e6,
                prefill_tok_per_s=round(v["prompt"] / w, 1), decode_tok_per_s=round(v["out"] / w, 1),
                prompt_tok_per_s=round(c["prompt"] / w, 1),
                cached_share=round(c["cached"] / c["prompt"], 4) if c["prompt"] else "",
                running_mean=v["running_mean"], waiting_mean=v["waiting_mean"],
                kv_used_pct_mean=v["kv_used_pct_mean"],
                prefill_vs_client=ratio(log=v["prompt"], client=c["prompt"] - c["cached"], what="prompt tokens computed",
                                        run=run, checks=checks),
                decode_vs_client=ratio(log=v["out"], client=c["out"], what="output tokens", run=run, checks=checks),
                whole_prompts_vs_client=whole)


def sweep_rows(points: list, lo: float, hi: float, checks: list) -> tuple:
    """(a row per rate drawn, a row per finished run); a point with no finished run is not drawn."""
    rates, rows = [], []
    for p in (p for p in points if p["runs"]):
        s = p["s"]
        arr = ss.arrivals(seed=int(s["SEED"]), rate=float(s["RATE"]), k=p["k"])
        rate = dict(seed=int(s["SEED"]), rate=p["rate"], K=p["k"],
                    arrivals_per_s=round(sum(lo <= t < hi for t in arr) / (hi - lo), 4), window_from_s=lo,
                    window_to_s=hi)
        rates.append(dict(rate, s=s))
        for m in (m[0] for m in pto.METHODS if m[0] in p["runs"]):
            path = p["runs"][m]
            prst.check_run(path=path, k=p["k"], s=s)
            rows.append(dict(rate, method=m, **run_values(path=path, method=m, lo=lo, hi=hi, checks=checks),
                             run=os.path.relpath(os.path.dirname(path), cs.AC)))
    return rates, rows


def draw(rates: list, rows: list, titles: list, foot: list, base: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, PLOT_IN), facecolor=jv.SURFACE)
    prs.legend_entries(ax=axes[0], rows=rows)
    keys = [r["rate"] for r in rates]
    for ax, (key, title, unit) in zip(axes, PANELS):
        jv.style(ax=ax, title=title, unit=unit)
        values = prs.method_lines(ax=ax, rows=rows, rates=keys, x_key="rate", y_key=key)
        if key == LOG_PANEL:
            pto.log_axis(ax, values)
        else:
            top = 1.08 * max(values)
            ax.set_ylim(-pcl.BELOW_ZERO * top, top)
        prt.rate_axis(ax=ax, rates=keys)
    fig.align_xlabels(axes)
    pto.header(fig=fig, ax=axes[0], titles=titles, x=LEFT)
    lines = pto.footnote(fig=fig, x=LEFT, paragraphs=foot)
    edges = prs.fit_height(fig=fig, ax=axes[0], width=WIDTH_IN, plot_in=PLOT_IN, below_in=0.55, lines=lines)
    fig.subplots_adjust(**edges, left=LEFT, right=0.985, wspace=0.2)
    prs.save(fig=fig, base=base)


def print_table(rows: list, checks: list) -> None:
    def f(v, spec: str, width: int) -> str:
        return f"{v:{width}{spec}}" if v != "" else f"{'-':>{width}}"

    print(f"\n{'rate':>5} {'method':17} {'prefill M':>9} {'prefill/s':>9} {'decode/s':>8} {'prompt/s':>9} "
          f"{'cached':>6} {'running':>7} {'waiting':>7} {'KV %':>5} {'prefill log/client':>18} "
          f"{'decode log/client':>17}")
    for r in rows:
        print(f"{r['rate']:5.3f} {r['method']:17} {r[LOG_PANEL]:9.2f} {r['prefill_tok_per_s']:9,.0f} "
              f"{r['decode_tok_per_s']:8,.0f} {r['prompt_tok_per_s']:9,.0f} {f(r['cached_share'], '.3f', 6)} "
              f"{f(r['running_mean'], '.1f', 7)} {f(r['waiting_mean'], '.1f', 7)} "
              f"{f(r['kv_used_pct_mean'], '.1f', 5)} {r['prefill_vs_client']:18.4f} {r['decode_vs_client']:17.4f}")
    for line in checks:
        print(line)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--partial", action="store_true", help="also take points with fewer finished methods")
    ap.add_argument("--window-lo", type=float, default=900.0, help="the window's start, seconds since the client began")
    ap.add_argument("--window-hi", type=float, default=3000.0, help="the window's end")
    ap.add_argument("--out", default=None, help="the output folder, absolute or relative to agent_cache/; by default "
                    "evaluations/rate/figures/<cell>")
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
    if not 0 <= lo < hi <= min(float(p["s"]["DURATION"]) for p in points):
        sys.exit(f"STOP: the window {lo:g}-{hi:g} s is not inside every point's wall cap")
    unknown = sorted({m for p in points for m in p["runs"]} - set(LOG_KIND))
    if unknown:
        sys.exit(f"STOP: no log reader for {unknown}; add them to LOG_KIND (and a colour to plot_ttft_over_time.METHODS)")
    checks = []
    rates, rows = sweep_rows(points=points, lo=lo, hi=hi, checks=checks)
    print_table(rows=rows, checks=checks)

    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": jv.AXIS, "xtick.color": jv.INK2, "ytick.color": jv.INK2,
                         "axes.labelcolor": jv.INK2, "pdf.fonttype": 42})
    s = rates[0]["s"]
    model = pto.env(os.path.join(cs.AC, s["MODEL_PROFILE"]))["MODEL"].split("/")[-1]
    bench = pto.BENCHMARKS.get(os.path.basename(s["TRACE"]).split(".")[0], s["TRACE"])
    # Over the points, not the rates drawn: a point with no finished run is not drawn but still leaves the sweep interim.
    note = " (interim)" if any(p["missing"] for p in points) else ""
    what = f"prefill and decode by arrival rate{note}"
    span = f"{lo:,.0f}-{hi:,.0f}{pto.NB}s"
    foot = [f"Over {span} of each run, from each server's own log. Left: the number of prompt tokens prefill computed, "
            f"in millions; a token found cached (on the GPU, in host memory, on SSD or in LMCache) is not counted, so "
            f"a higher line is more work, not more speed. Continuum's log counts whole prompts, so its value comes "
            f"from its scheduler's record of the tokens found cached. Right: output tokens generated a second, a rate "
            f"achieved, not a peak speed. Below saturation both follow the offered load."]
    os.makedirs(out, exist_ok=True)
    base = os.path.join(out, prs.figure_name(a.cell, f"prefill_decode_vs_rate_s{a.seed}"))
    draw(rates=rates, rows=rows, foot=foot, base=base,
         titles=[f"{model}, {bench}, {s['CAP']} slots: {what}", f"{model}, {bench}: {what}", f"{model}, {bench}{note}"])
    with open(f"{base}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nrates {pto.listing([r['s']['RATE'] for r in rates])}, {len(rows)} runs; wrote {base}.png, .pdf and .csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
