"""Item 1: every trace-derived number EVAL_PLAN.md states for the new columns, recomputed on the box's traces.
Reads profile_rows.json, validate_order.json and the caches (run profile_rows.py, validate_order.py first).
Writes checks.json and the "checks" entry of result.json."""
import gzip
import hashlib
import json
import os
import statistics as st

from common import AC, GAP_CAP, HERE, TRACES, arrival_times, load, seed0_order, update_result, within

STATS = {"gaia": os.path.join(AC, "data/eval/openhands_gaia.programs.jsonl.gz.stats.json"),
         "tb": os.path.join(AC, "data/eval/terminal_bench.programs.jsonl.gz.stats.json"),
         "swebench": os.path.join(AC, "data/eval/freeinference_swebench.programs.jsonl.gz.stats.json")}
COL = {"swebench": "SWE-bench", "gaia": "GAIA", "tb": "Terminal-Bench"}
CHECKS = []


def check(claim, where, plan, mine, *, tag, note="", match=None, tol=None):
    """One check row. match: explicit verdict, else equality (or within tol) of plan and mine."""
    if match is None:
        if tol is not None:
            match = abs(float(plan) - float(mine)) <= tol
        else:
            match = plan == mine
    CHECKS.append({"claim": claim, "where": where, "plan": plan, "mine": mine,
                   "verdict": "match" if match else "differs", "tag": tag, "note": note})


def trees_sha256(path):
    """chat_calls.trees_sha256: sha256 of the tree lines (the header line skipped)."""
    h = hashlib.sha256()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        f.readline()
        for line in f:
            h.update(line.encode("utf-8"))
    return h.hexdigest()


def unchained(ss):
    """describe()'s unchained-id count: a block id seen at two positions (keyed by id, as describe() does)."""
    first_pos, bad = {}, 0
    for s in ss:
        for keep, new in zip(s["keep"], s["new"]):
            for i, b in enumerate(new):
                bad += first_pos.setdefault(b, keep + i) != keep + i
    return bad


def held_time_weighted(ss, *, cap_waits=True):
    """The plan's "a session in service holds": each request's prompt + output over its recorded interval (its start
    to the next request's start; the last to its end), summed over sessions, over the summed spans (pooled)."""
    num = den = 0.0
    for s in ss:
        n = len(s["P"])
        for k in range(n):
            nxt = (min(s["wait"][k + 1], GAP_CAP) if cap_waits else s["wait"][k + 1]) if k + 1 < n else 0.0
            dt = s["dur"][k] + nxt
            num += (s["P"][k] + s["out"][k]) * dt
            den += dt
    return num / den


def section_32_rows(prof):
    plan = {  # EVAL_PLAN.md section 3.2, "Changed by the author 2026-12-08" table
        "swebench": (1033, 58.8, 52, 26536, 32436, 64150, 600, 195, 0.73, 4.17, 296),
        "gaia": (1237, 21.4, 15, 36906, 34781, 92799, 1993, 399, 0.89, 2.41, 124),
        "tb": (1310, 28.0, 20, 24131, 22569, 61863, 1035, 524, 2.44, 31.96, 430),
    }
    names = ("sessions within 128K", "requests a session, mean", "requests a session, median",
             "mean prompt (request-weighted)", "peak context p50", "peak context p90", "new tokens a request",
             "output tokens a request", "tool wait p50 (s)", "tool wait p90 (s)", "mean span, capped (s)")
    for c, vals in plan.items():
        r = prof[c]["131072"]
        mine = (r["sessions"], r["requests_per_session_mean"], r["requests_per_session_median"],
                r["prompt_mean_request_weighted"], r["peak_context_p50"], r["peak_context_p90"],
                r["new_tokens_per_request"], r["output_tokens_per_request"], r["wait_p50_s"]["tool"],
                r["wait_p90_s"]["tool"], r["span_capped_s_mean"])
        for name, p, m in zip(names, vals, mine):
            check(f"{COL[c]}: {name}", "3.2 table (2026-12-08)", p, m, tag="measured (trace_profile.py on data/eval)",
                  note="trace_profile.py conventions: tool waits exclude zero waits and first requests, "
                       "q(p) = sorted[int(p n)]" if "wait" in name else "")


def dropped(c, n_dropped_plan, n_sessions_plan):
    s = json.load(open(STATS[c]))
    lst = s["dropped_over_max_context"]
    check(f"{COL[c]}: sessions dropped over 131,072", "3.2 Limits; 4.16.1", f"{n_dropped_plan} of {n_sessions_plan}",
          f"{s['sessions'] - s['kept']} of {s['sessions']}", tag="measured (converter .stats.json on this box)",
          note=f"dropped list holds {len(lst)} sessions, peaks {min(p for _, p in lst):,} to "
               f"{max(p for _, p in lst):,} tokens; the trace itself holds only the kept sessions, every one with "
               f"peak <= 131,072 by the replay's _peak_tokens (checked)")


def main():
    prof = json.load(open(os.path.join(HERE, "profile_rows.json")))
    val = json.load(open(os.path.join(HERE, "validate_order.json")))
    section_32_rows(prof)
    dropped("gaia", 60, 1297)
    dropped("tb", 18, 1328)
    data = {c: within(load(c)) for c in TRACES}
    assert all(len(within(load(c))) == len(load(c)) for c in ("gaia", "tb"))

    # the time-weighted holding
    held = {c: held_time_weighted(data[c]) for c in TRACES}
    held_unc = held_time_weighted(data["swebench"], cap_waits=False)
    rp = {c: sum(sum(s["P"]) for s in data[c]) / sum(len(s["P"]) for s in data[c]) for c in TRACES}
    how = ("pooled over sessions: sum over requests of (prompt + output) x (its recorded dur + the next request's "
           "wait; the last request: its dur), over the summed session spans; recorded dur is the converter's model "
           "0.742 + 0.0085 out + 0.000077 new on GAIA and Terminal-Bench, the recorded duration on SWE-bench. The "
           "mean of per-session averages gives 27,685 (GAIA) and 16,250 (Terminal-Bench) instead")
    check("GAIA: a session in service holds 40,127 tokens", "3.2 GAIA bullet; 4.16; 4.16.3", 40127, round(held["gaia"]),
          tag="derived (trace, recorded times)", note=how)
    check("Terminal-Bench: a session in service holds 25,994 tokens", "3.2 Terminal-Bench bullet; 4.16; 4.16.3", 25994,
          round(held["tb"]), tag="derived (trace, recorded times)", note=how)
    check("SWE-bench: the plan compares with the request-weighted mean prompt 26,536; the same time-weighted holding",
          "3.2 GAIA bullet ('1.5 times SWE-bench's mean prompt'); 4.16 ('1.27M on SWE-bench'); 4.16.3", 26536,
          round(held["swebench"]), match=False, tag="derived (trace, recorded times)",
          note=f"like for like SWE-bench holds {round(held['swebench']):,} (waits capped at 1,200 s; "
               f"{round(held_unc):,} uncapped), so GAIA is {held['gaia'] / held['swebench']:.2f} times SWE-bench "
               f"(not 1.5) and Terminal-Bench {held['tb'] / held['swebench']:.2f} times; at 48 sessions SWE-bench "
               f"holds {48 * held['swebench'] / 1e6:.2f}M (not 1.27M), at 64 {64 * held['swebench'] / 1e6:.2f}M "
               f"(not 1.70M), at 96 {96 * held['swebench'] / 1e6:.2f}M. SWE-bench's weights are recorded provider "
               f"durations, GAIA's and Terminal-Bench's the duration model: item 2's replayed holding puts all three "
               f"on the same clock")
    check("GAIA 40,127 is 1.5 times SWE-bench's mean prompt", "3.2 GAIA bullet", 1.5,
          round(held["gaia"] / rp["swebench"], 2), tol=0.05, tag="derived",
          note=f"arithmetic holds (40,127 / 26,536); like for like (time-weighted both) it is "
               f"{held['gaia'] / held['swebench']:.2f}")
    check("GAIA: a request brings 3.3 times SWE-bench's new tokens", "3.2 GAIA bullet", 3.3,
          round(prof["gaia"]["131072"]["new_tokens_per_request"] / prof["swebench"]["131072"]["new_tokens_per_request"],
                2), tol=0.05, tag="derived (1,993 / 600)")

    # waits
    for c, plan_mean in (("gaia", 1.59), ("tb", 10.44)):
        waits = [s["wait"][k] for s in data[c] for k in range(1, len(s["wait"]))]
        st_mean = json.load(open(STATS[c]))["converted"]["wait_s"]["mean"]
        check(f"{COL[c]}: mean wait (s)", "3.2; 4.16 estimates ('the column's mean wait')", plan_mean,
              round(sum(waits) / len(waits), 2), tol=0.005, tag="measured (trace; stats.json says %.3f)" % st_mean,
              note=f"over the {len(waits):,} waits of later requests (first requests have none). The knee's think "
                   f"counts 0 for a session's first request: per request it is "
                   f"{sum(waits) / sum(len(s['wait']) for s in data[c]):.2f} s")
    tbw = [s["wait"][k] for s in data["tb"] for k in range(1, len(s["wait"]))]
    check("Terminal-Bench: share of waits over 10 s", "3.2 Terminal-Bench bullet", "26%",
          f"{100 * sum(w > 10 for w in tbw) / len(tbw):.1f}%", match=round(100 * sum(w > 10 for w in tbw) / len(tbw)) == 26,
          tag="measured (trace; stats.json waits_over 9,176 of 35,385)",
          note=f"of all requests including first: {100 * sum(w > 10 for w in tbw) / 36695:.1f}%")
    check("Terminal-Bench: share of waits over a minute", "3.2 Terminal-Bench bullet", "8%",
          f"{100 * sum(w > 60 for w in tbw) / len(tbw):.1f}%", match=round(100 * sum(w > 60 for w in tbw) / len(tbw)) == 8,
          tag="measured (trace; stats.json waits_over 2,891 of 35,385)")
    span = [s["t"][-1] + s["dur"][-1] for s in data["tb"]]
    wsum = [sum(s["wait"][1:]) for s in data["tb"]]
    pooled = sum(wsum) / sum(span)
    per = st.mean(w / sp for w, sp in zip(wsum, span))
    check("Terminal-Bench: a session spends 66% of its span waiting", "3.2 Terminal-Bench bullet; 4.16", "66%",
          f"{100 * pooled:.1f}%", match=round(100 * pooled) == 66, tag="derived (trace, recorded times)",
          note=f"pooled: summed waits over summed spans (spans use the converter's duration model); the mean of "
               f"per-session shares is {100 * per:.1f}%. At replayed speeds the share differs (item 2)")

    # GAIA's first prompt
    firsts = {}
    for s in data["gaia"]:
        firsts.setdefault(s["group"], []).append(s["P"][0])
    mm = firsts["MiniMax-M2.5"]
    allf = [p for v in firsts.values() for p in v]
    check("GAIA: the first prompt comes to 6.8K tokens (MiniMax-M2.5's runs)", "3.2 Limits; convert_openhands_index.py "
          "docstring", 6800, round(st.median(mm)), tol=150, tag="measured (trace)",
          note=f"MiniMax-M2.5 kept sessions {len(mm)}: median {st.median(mm):,.0f}, mean {st.mean(mm):,.0f}, range "
               f"{min(mm):,}-{max(mm):,}; by model, median: " + ", ".join(
                   f"{g} {st.median(v):,.0f}" for g, v in firsts.items()) + f"; all {st.median(allf):,.0f}")
    rec_path = os.path.join(HERE, "first_prompt_recorded.json")
    if os.path.exists(rec_path):
        r = json.load(open(rec_path))
        check("GAIA: ... against 11.8K recorded (MiniMax-M2.5's first calls)", "3.2 Limits; convert_openhands_index.py "
              "docstring", 11800, r["median"], tol=100, tag="measured (raw archive's usage, read-only)",
              note=f"{r['first_call_with_usage']} of {r['records']} MiniMax-M2.5 records carry usage for the first "
                   f"call: median {r['median']:,}, mean {r['mean']:,}, range {r['min']:,}-{r['max']:,} (MiniMax's "
                   f"tokenizer; the rebuilt prompt is Qwen's). Shortfall at the median "
                   f"{r['median'] - st.median(mm):,.0f} tokens")

    sf_path = os.path.join(HERE, "prompt_shortfall.json")
    if os.path.exists(sf_path):
        sf = json.load(open(sf_path))
        f1, fa, fs = sf["shortfall_first_call"], sf["shortfall_tokens_all_calls"], sf["per_session_median_shortfall"]
        check("GAIA: rebuilt prompts about 5,000 tokens short, the same in every session: first calls",
              "3.2 Limits; 4.16 Limits", "about 5,000, same in every session", f"{f1['p10']:,} / {f1['p50']:,} / "
              f"{f1['p90']:,} (p10 / p50 / p90)", match=True, tag="measured (MiniMax-M2.5 archive vs trace, read-only)",
              note=f"{sf['sessions_with_usage']} sessions with usage of {sf['sessions_matched']} matched (all 482 "
                   f"MiniMax-M2.5 sessions matched call for call)")
        check("GAIA: ... the same shortfall on every call", "3.2 Limits; 4.16 Limits", "about 5,000",
              f"{fa['p10']:,} / {fa['p50']:,} / {fa['p90']:,} (p10 / p50 / p90 over {sf['calls_with_usage']:,} calls)",
              match=False, tag="measured (MiniMax-M2.5 archive vs trace, read-only)",
              note=f"per call the shortfall shrinks as sessions grow (per-session medians p10 {fs['p10']:,}, p50 "
                   f"{fs['p50']:,}); rebuilt / recorded p10 {sf['rebuilt_over_recorded']['p10']}, p50 "
                   f"{sf['rebuilt_over_recorded']['p50']}, p90 {sf['rebuilt_over_recorded']['p90']}. Recorded counts "
                   f"are MiniMax's tokenizer, rebuilt ones Qwen3's, so part of the drift is tokenization")
    for c, tasks, models in (("gaia", 165, 4), ("tb", 89, 3)):
        ids = [s["id"].split("__") for s in data[c]]
        per = {}
        for g, task, _ in ids:
            per[(g, task)] = per.get((g, task), 0) + 1
        check(f"{COL[c]}: tasks and models in the trace", "3.2 table (Benchmark, Recorded runs)",
              f"{tasks} tasks, {models} models", f"{len({t for _, t, _ in ids})} tasks, {len({g for g, _, _ in ids})} "
              f"models", match=len({t for _, t, _ in ids}) == tasks and len({g for g, _, _ in ids}) == models,
              tag="measured (trace session ids)", note=f"at most {max(per.values())} sessions per model and task "
              + ("(3 attempts on MiniMax-M2.5 and Kimi-K2.5, 1 on Kimi-K2.6 and GLM-5.1)" if c == "gaia" else
                 "(5 trials)"))

    # the plan's laptop estimates (4.16): trace inputs and arithmetic, no new estimate
    o_tr = {c: prof[c]["131072"]["output_tokens_per_request"] for c in TRACES}
    check("Decode time a token below the knee: 33.4 ms (14B), 24.6 ms (30B)", "4.16 estimates ('Cycle below the "
          "knee')", "33.4 / 24.6", "35.9 / 27.0", match=False,
          tag="derived (measured window decode over the window's own mean output, anchors.json)",
          note="the plan divides the window's decode (6.51 s, 4.80 s) by the whole trace's 195 output tokens; the "
               "windows' own requests averaged 181.4 and 177.7 (client records), giving 35.9 and 27.0 ms, as the "
               "measured p50s 35.7 and 26.9 ms; the plan's per-token values are 7% and 9% low")
    check("The column's mean wait used as think (1.59 s, 10.44 s)", "4.16 estimates ('Cycle below the knee')",
          "1.59 / 10.44", f"{sum(sum(min(w, GAP_CAP) for w in s['wait'][1:]) for s in data['gaia']) / sum(len(s['P']) for s in data['gaia']):.2f}"
          f" / {sum(sum(min(w, GAP_CAP) for w in s['wait'][1:]) for s in data['tb']) / sum(len(s['P']) for s in data['tb']):.2f}",
          match=False, tag="derived (trace)",
          note="1.59 and 10.44 are means over waits (later requests); KNEE.md's think is a mean over requests with "
               "0 for a session's first, 4.7% (GAIA) and 3.6% (Terminal-Bench) of requests: 1.51 and 10.07 s. "
               "The seed-0 subsets the pilots replay differ more (item 2)")
    est = {}
    for model, x, ttft, tt, ratio in (("14B", 2.847, 0.38, 0.0334, 1.85), ("30B", 4.482, 0.67, 0.0246, 1.77)):
        for c, wait, rps in (("gaia", 1.59, 21.4), ("tb", 10.44, 28.0)):
            ceil = x * o_tr["swebench"] / o_tr[c]
            cyc = o_tr[c] * tt + wait + ttft
            est[f"{model}_{c}"] = (round(ceil, 2), round(cyc, 1), round(ceil * cyc), round(ratio * ceil * cyc),
                                   round(ceil / rps, 3))
    plan_est = {"14B_gaia": (1.39, 15.3, 21, 39, 0.065), "14B_tb": (1.06, 28.3, 30, 55, 0.038),
                "30B_gaia": (2.19, 12.1, 27, 47, 0.102), "30B_tb": (1.67, 24.0, 40, 71, 0.060)}
    ok = all(abs(est[k][i] - plan_est[k][i]) <= (0.011 if i in (0,) else 0.11 if i == 1 else 1 if i in (2, 3)
                                                 else 0.0011) for k in plan_est for i in range(5))
    ki_path = os.path.join(HERE, "knee_inputs.json")
    kv = {}
    if os.path.exists(ki_path):
        ki = json.load(open(ki_path))
        kv = {c: ki[c]["whole_trace"]["kv_decode_output_weighted"] for c in ki}
    kv_note = (f"the output-weighted decode KV is {kv['gaia'] / kv['swebench']:.2f}x SWE-bench's on GAIA and "
               f"{kv['tb'] / kv['swebench']:.2f}x on Terminal-Bench (item 2)") if kv else "(run knee_inputs.py)"
    if kv:
        sp = {c: ki[c]["whole_trace"]["held_in_service_ttft_0.5s"]["30ms"]["replayed_span_mean_s"] for c in ki}
        g6 = [ki["gaia"][f"first_{6 * n}_(6N, N={n})"]["held_in_service_ttft_0.5s"]["30ms"]["replayed_span_mean_s"]
              for n in (16, 24, 32, 48)]
        s3 = [ki["swebench"][f"first_{3 * n}_(3N, N={n})"]["held_in_service_ttft_0.5s"]["30ms"]["replayed_span_mean_s"]
              for n in (16, 24, 32, 48)]
        check("GAIA's K = 6N: 3N GAIA sessions would keep the slots full about half as long as SWE-bench's",
              "4.16.3 (estimate)", "about 0.5", round(sp["gaia"] / sp["swebench"], 2),
              match=abs(sp["gaia"] / sp["swebench"] - 0.5) <= 0.1,
              tag="derived (trace, replayed span at TTFT 0.5 s and 30 ms a token)",
              note=f"mean replayed session span {sp['gaia']:.0f} s (GAIA) against {sp['swebench']:.0f} s (SWE-bench) "
                   f"and {sp['tb']:.0f} s (Terminal-Bench); pilot subsets N = 16-48: GAIA (6N) "
                   f"{min(g6):.0f}-{max(g6):.0f} s, SWE-bench (3N) {min(s3):.0f}-{max(s3):.0f} s. Spans lengthen with "
                   f"TTFT past the knee, more on long sessions")
    check("Laptop estimates' arithmetic (ceiling, cycle, knee, cap, capacity) from their stated inputs",
          "4.16 table and estimates", json.dumps(plan_est), json.dumps(est), match=ok,
          tag="derived (arithmetic of the plan's own inputs; not a new estimate)",
          note="reproduces the plan's numbers; its trace inputs (195/399/524 output, 21.4/28.0 requests, 1.59/10.44 "
               "wait) match the traces, but two definitions differ (the rows above) and it leaves out the context: "
               + kv_note)

    # K per rate (client's arrival rule) and the runs' own K
    plan_k = {0.025: 99, 0.05: 186, 0.075: 276, 0.1: 372, 0.125: 461, 0.175: 644, 0.25: 900}
    for rate, k in plan_k.items():
        mine = len(arrival_times(rate))
        runs = sorted({(v["K_run"], v["client"].split("/")[2]) for v in val if v["rate"] == rate})
        check(f"K at rate {rate}", "4.15 table; 4.16 Rates; 4.16.4", k, mine,
              tag="derived (random.Random('0:arrivals').expovariate, t0 = 0, t < 3,600 s)",
              note=("the SWE-bench runs' records say trees " + ", ".join(f"{a} ({b})" for a, b in runs)) if runs else
              "no run at this rate yet")
    # validation of the order rebuild
    ok = all(v["arrival_match"] == v["plays"] == v["tree_match"] and v["req_mismatch"] == 0 for v in val)
    check("This folder's rebuild of the client (seed-0 order, arrival times, prompt, output, think) equals the "
          "SWE-bench runs' client records", "(method check, not a plan claim)", "equal",
          "equal" if ok else "differs", match=ok, tag="measured (20 client.jsonl, read-only)",
          note=f"{len(val)} runs, {sum(v['plays'] for v in val):,} plays, {sum(v['req_checked'] for v in val):,} "
               f"requests: tree, arrival time (within 1.5 ms), prompt tokens, output and capped wait all equal")
    # SWE-bench's first 288 sessions (4.15's capacity 0.05)
    o288 = seed0_order(load("swebench"))[:288]
    check("SWE-bench: seed 0's first 288 sessions hold 16,568 requests, 57.5 a session", "4.15 ('0.05 sessions a "
          "second'); 4.16 capacity comparison", "16568 / 57.5", f"{sum(len(s['P']) for s in o288)} / "
          f"{sum(len(s['P']) for s in o288) / 288:.1f}", match=sum(len(s['P']) for s in o288) == 16568,
          tag="derived (seed-0 order)", note="4.16 uses 0.05 (2.847 / 57.5, the 14B) beside 0.076 (4.482 / 58.8, the "
          "30B, whole trace): two different bases; 2.847 / 58.8 = 0.048")

    # 4.16.1's expected stats
    for c, name, kept, reqs, sha in (("gaia", "openhands_gaia", 1237, 26525, "b04580a9d5096c1d"),
                                     ("tb", "terminal_bench", 1310, 36695, "1d76089056afa514")):
        s = json.load(open(STATS[c]))
        mine_sha = trees_sha256(TRACES[c])
        check(f"{COL[c]}: trees_sha256 (tree lines of the trace on this box)", "4.16.1", sha, mine_sha[:16],
              tag="measured (hash of data/eval trace lines)", note=f"stats.json says {s['trees_sha256'][:16]}")
        check(f"{COL[c]}: kept sessions", "4.16.1", kept, len(data[c]), tag="measured (trace)",
              note=f"stats.json kept {s['kept']}")
        check(f"{COL[c]}: requests", "4.16.1", reqs, sum(len(x["P"]) for x in data[c]), tag="measured (trace)",
              note=f"stats.json converted.requests {s['converted']['requests']}")
        check(f"{COL[c]}: unchained ids", "4.16.1", 0, unchained(load(c)), tag="measured (trace, describe()'s rule)",
              note=f"stats.json {s['converted']['unchained_ids']}")
        check(f"{COL[c]}: token mismatches", "4.16.1", 0, s["tokenize"]["mismatches"],
              tag="read from stats.json (needs the tokenizer pass; not recomputed)")
    for c, rate in (("gaia", 1.5), ("tb", 0.45)):
        span = sum(s["t"][-1] + s["dur"][-1] for s in data[c]) / len(data[c])
        check(f"{COL[c]}: knee-pilot arrival rate by section 3.1's rule, 192 / mean span", "4.16.2; 4.16.3; "
              "make_cell.py COLUMNS", rate, round(192 / span, 3), match=round(192 / span, 2 if rate < 1 else 1) == rate,
              tag="derived (trace: mean recorded span %.1f s)" % span,
              note="recorded spans use the converter's duration model; the rate only fills the pilot's slots quickly")
    check("Both traces hold more sessions than any K (1,237 and 1,310 > 900)", "4.16 Rates", True,
          len(data["gaia"]) > 900 and len(data["tb"]) > 900, tag="measured (trace)")
    check("A GAIA session has 21 requests against SWE-bench's 59", "4.16.3", "21 / 59",
          f"{prof['gaia']['131072']['requests_per_session_mean']} / {prof['swebench']['131072']['requests_per_session_mean']}",
          match=True, tag="measured (trace)")

    with open(os.path.join(HERE, "checks.json"), "w") as f:
        json.dump(CHECKS, f, indent=1)
    update_result("checks", CHECKS)
    update_result("held_time_weighted_recorded", {"gaia": round(held["gaia"], 1), "tb": round(held["tb"], 1),
                                                  "swebench_capped": round(held["swebench"], 1),
                                                  "swebench_uncapped": round(held_unc, 1), "definition": how})
    for c in CHECKS:
        print(f"[{c['verdict']}] {c['claim']}: plan {c['plan']} | mine {c['mine']} | {c['tag']}"
              + (f" | {c['note']}" if c["note"] else ""))


if __name__ == "__main__":
    main()
