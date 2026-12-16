"""Item 2: the trace inputs a knee model needs, per column, over the whole trace within 128K and over the sessions the
runs replay (seed 0's order: the first 3N on SWE-bench and Terminal-Bench, 6N on GAIA, N in 16..96; the first K of each
rate's run, 461 at 0.125). CPU only; writes knee_inputs.json and the "knee_inputs" entry of result.json.

Definitions (k: a request's position in its session; P prompt tokens, o output tokens, as the client sends them):
  n_own        uncached tokens with a perfect prefix cache of the session's own earlier requests: len(new) x 16 + tail
               (the replayed replies are synthetic, so the recorded reply inside the next prompt is new)
  n_own_page64 the same with the cached prefix rounded down to SGLang's 64-token page: P - floor(16 keep / 64) x 64
  shared_first a first request's blocks that at least one other session's first request in the same set (same scope)
               also starts with, x 16: the part a radix cache keeps once
  n_first_once the set's distinct first-request blocks x 16 plus their tails, over the sessions: a first request's
               mean prefill when each shared prefix is prefilled once
  n_cross      uncached tokens with an infinite cache holding the own session's earlier requests and every request of
               the sessions earlier in seed 0's order (the client's ideal_cached, ignoring that sessions overlap in time)
  kv_decode    output-weighted KV a request holds while decoding: sum o (P + o/2) / sum o
  think        the replay's wait before a request: recorded wait capped at 1,200 s, 0 for a session's first request
  held(t_tok)  tokens a session holds in service at a replayed decode time a token t_tok and TTFT 0.5 s: each request's
               P + o weighted by TTFT + o t_tok + the wait after it (what the session holds then; the plan's
               40,127 / 25,994 rule with replayed instead of recorded durations), pooled over sessions; held_own_wait
               weights by the wait before it instead (the task's literal wording); held_piecewise holds P during TTFT,
               P + o/2 while decoding and P + o in the wait after
"""
import json
import os

from common import CAPS, GAP_CAP, HERE, KN, TRACES, arrival_times, load, seed0_order, update_result

T_TOK = (0.025, 0.030, 0.037)
TTFT = 0.5
RATES = (0.025, 0.05, 0.075, 0.1, 0.125)


def q(xs, p):
    """program_trace.quantiles' rule: sorted[int(p (n - 1) + 0.5)]."""
    ys = sorted(xs)
    return ys[min(len(ys) - 1, int(p * (len(ys) - 1) + 0.5))] if ys else None


def per_session(order):
    """Per-session sums in seed 0's order, with the cross-session cache computed once (a prefix of the order sees
    exactly the sessions before each of its members)."""
    seen = set()
    rows = []
    for s in order:
        sc = s["scope"]
        n = len(s["P"])
        L = [0] * n
        for k in range(n):
            new = s["new"][k]
            b = s["base"][k]
            keep = s["keep"][k]
            if b >= 0 and L[b] < keep:
                L[k] = L[b]
                continue
            lead = 0
            for x in new:
                if (sc, x) in seen:
                    lead += 1
                else:
                    break
            L[k] = (keep if b >= 0 else 0) + lead
        P, o, tail = s["P"], s["out"], s["tail"]
        th = [0.0] + [min(w, GAP_CAP) for w in s["wait"][1:]]
        th_next = th[1:] + [0.0]
        n_own = [s["nnew"][k] * 16 + tail[k] for k in range(n)]
        n_pg = [P[k] - (16 * s["keep"][k] // 64) * 64 for k in range(n)]
        n_cross = [P[k] - 16 * max(s["keep"][k], L[k]) for k in range(n)]
        v = [P[k] + o[k] for k in range(n)]
        rows.append({
            "R": n, "P": P, "o": o, "think": th,
            "first_blocks": [(sc, x) for x in s["new"][0]], "first_tail": tail[0], "P_first": P[0],
            "n_own": n_own, "n_pg": n_pg, "n_cross": n_cross, "L_first": L[0],
            "kv_num": sum(o[k] * (P[k] + o[k] / 2) for k in range(n)),
            "A1": sum(v), "A2": sum(v[k] * o[k] for k in range(n)), "A3n": sum(v[k] * th_next[k] for k in range(n)),
            "A3o": sum(v[k] * th[k] for k in range(n)), "B1": sum(P), "B2": sum(o[k] * (P[k] + o[k] / 2) for k in range(n)),
            "cross_refs": sum(L), "block_refs": sum(s["keep"][k] + s["nnew"][k] for k in range(n)),
        })
        for blocks in s["new"]:
            seen.update((sc, x) for x in blocks)
    return rows


def summarize(rows):
    S = len(rows)
    R = sum(r["R"] for r in rows)
    P = [p for r in rows for p in r["P"]]
    o = [x for r in rows for x in r["o"]]
    th = [x for r in rows for x in r["think"]]
    th_later = [x for r in rows for x in r["think"][1:]]
    n_own = [x for r in rows for x in r["n_own"]]
    n_pg = [x for r in rows for x in r["n_pg"]]
    n_cross = [x for r in rows for x in r["n_cross"]]
    first_own = [r["n_own"][0] for r in rows]
    later_own = [x for r in rows for x in r["n_own"][1:]]
    first_cross = [r["n_cross"][0] for r in rows]
    later_cross = [x for r in rows for x in r["n_cross"][1:]]
    first_pg = [r["n_pg"][0] for r in rows]
    later_pg = [x for r in rows for x in r["n_pg"][1:]]
    # sharing among the set's first requests
    count = {}
    for r in rows:
        for b in r["first_blocks"]:
            count[b] = count.get(b, 0) + 1
    shared = [16 * sum(count[b] >= 2 for b in r["first_blocks"]) for r in rows]
    once = (16 * len(count) + sum(r["first_tail"] for r in rows)) / S
    sum_o = sum(o)
    A1, A2 = sum(r["A1"] for r in rows), sum(r["A2"] for r in rows)
    A3n, A3o = sum(r["A3n"] for r in rows), sum(r["A3o"] for r in rows)
    B1, B2 = sum(r["B1"] for r in rows), sum(r["B2"] for r in rows)
    D3 = sum(th)
    held = {}
    for t in T_TOK:
        den = TTFT * R + t * sum_o + D3
        held[f"{round(t * 1000)}ms"] = {
            "held": round((TTFT * A1 + t * A2 + A3n) / den),
            "held_own_wait": round((TTFT * A1 + t * A2 + A3o) / den),
            "held_piecewise": round((TTFT * B1 + t * B2 + A3n) / den),
            "replayed_span_mean_s": round(den / S, 1),
            "waiting_share_of_span": round(D3 / den, 3)}
    reqs = sorted(r["R"] for r in rows)
    mean = lambda xs: round(sum(xs) / len(xs), 1) if xs else None  # noqa: E731
    return {
        "sessions": S, "requests": R, "requests_a_session_mean": round(R / S, 2),
        "requests_a_session_median": reqs[len(reqs) // 2] if S % 2 else (reqs[S // 2 - 1] + reqs[S // 2]) / 2,
        "P_mean_request_weighted": mean(P), "P_p50": q(P, 0.5), "P_p90": q(P, 0.9),
        "P_first_mean": mean([r["P_first"] for r in rows]),
        "o_mean": mean(o),
        "n_own": {"all": mean(n_own), "first": mean(first_own), "later": mean(later_own)},
        "n_own_page64": {"all": mean(n_pg), "first": mean(first_pg), "later": mean(later_pg)},
        "first_request_shared_with_other_firsts_mean": mean(shared),
        "first_request_shared_share": round(sum(shared) / sum(first_own), 3),
        "n_first_once": round(once, 1),
        "n_cross": {"all": mean(n_cross), "first": mean(first_cross), "later": mean(later_cross)},
        "kv_decode_output_weighted": round(sum(r["kv_num"] for r in rows) / sum_o),
        "think_mean_per_request": round(D3 / R, 3),
        "think_all_requests": {"p50": round(q(th, 0.5), 3), "p90": round(q(th, 0.9), 3), "p99": round(q(th, 0.99), 3),
                               "share_over_10s": round(sum(x > 10 for x in th) / R, 4),
                               "share_over_60s": round(sum(x > 60 for x in th) / R, 4)},
        "think_later_requests": {"mean": round(sum(th_later) / len(th_later), 3), "p50": round(q(th_later, 0.5), 3),
                                 "p90": round(q(th_later, 0.9), 3), "p99": round(q(th_later, 0.99), 3),
                                 "share_over_10s": round(sum(x > 10 for x in th_later) / len(th_later), 4),
                                 "share_over_60s": round(sum(x > 60 for x in th_later) / len(th_later), 4)},
        "held_in_service_ttft_0.5s": held,
        "held_components": {"R": R, "sum_o": sum_o, "sum_think": round(D3, 3), "A1_sum_P+o": A1,
                            "A2_sum_(P+o)o": A2, "A3_sum_(P+o)think_after": round(A3n, 1),
                            "A3_sum_(P+o)think_before": round(A3o, 1), "B1_sum_P": B1, "B2_sum_o(P+o/2)": round(B2, 1),
                            "rule": "held = (TTFT A1 + t A2 + A3) / (TTFT R + t sum_o + sum_think)"},
    }


def main():
    out = {}
    for name in TRACES:
        order = seed0_order(load(name))
        rows = per_session(order)
        res = {"order": "seed 0 (load_trees' shuffle of the sessions within 131,072)",
               "whole_trace": summarize(rows),
               "cross_share_seed0_order": round(sum(r["cross_refs"] for r in rows) / sum(r["block_refs"] for r in rows), 4)}
        for cap in CAPS:
            K = KN[name] * cap
            res[f"first_{K}_({KN[name]}N, N={cap})"] = summarize(rows[:K])
        for rate in RATES:
            K = len(arrival_times(rate))
            res[f"first_{K}_(rate {rate})"] = summarize(rows[:K])
        # describe()'s prompt_share_held_by_earlier_sessions, in file order, to validate the cross-session pass
        rows_file = per_session([s for s in load(name) if s["peak"] <= 131072])
        res["cross_share_file_order"] = round(sum(r["cross_refs"] for r in rows_file) /
                                              sum(r["block_refs"] for r in rows_file), 4)
        out[name] = res
        w = res["whole_trace"]
        print(name, "whole:", json.dumps({k: w[k] for k in ("sessions", "requests_a_session_mean", "P_mean_request_weighted",
                                                             "o_mean", "n_own", "n_cross", "n_first_once",
                                                             "kv_decode_output_weighted", "think_mean_per_request")}),
              "cross share file order", res["cross_share_file_order"], flush=True)
        update_result("knee_inputs", out)
    with open(os.path.join(HERE, "knee_inputs.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
