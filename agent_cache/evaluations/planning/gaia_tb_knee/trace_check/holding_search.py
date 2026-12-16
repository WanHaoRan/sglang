"""Find how the plan's "a session in service holds 40,127 tokens" (GAIA) and "25,994" (Terminal-Bench) were computed:
candidate definitions of prompt plus output weighted by time over each session's span, on the trace's recorded
times (t, dur from the converter's duration model, wait). Prints every candidate for the three traces."""
import json

from common import GAP_CAP, load, within

TARGET = {"gaia": 40127, "tb": 25994, "swebench": None}


def candidates(s):
    """{name: (numerator token-seconds, denominator seconds)} for one session."""
    P, o, d, w, t = s["P"], s["out"], s["dur"], s["wait"], s["t"]
    n = len(P)
    wc = [min(x, GAP_CAP) if k else 0.0 for k, x in enumerate(w)]
    span = t[-1] + d[-1]                                   # end_of(last): trace_profile's span
    span_c = sum(wc[k] + d[k] for k in range(n))           # trace_profile's span_capped (root stream)
    v = [P[k] + o[k] for k in range(n)]
    nxt = [wc[k + 1] if k + 1 < n else 0.0 for k in range(n)]
    out = {}
    # A: P+o over [start_k, start_{k+1}): own duration plus the following wait
    out["A_v=P+o_w=dur+next_wait"] = (sum(v[k] * (d[k] + nxt[k]) for k in range(n)), sum(d[k] + nxt[k] for k in range(n)))
    # B: P+o over own preceding wait plus own duration
    out["B_v=P+o_w=wait+dur"] = (sum(v[k] * (wc[k] + d[k]) for k in range(n)), span_c)
    # C: P+o over own duration only
    out["C_v=P+o_w=dur"] = (sum(v[k] * d[k] for k in range(n)), sum(d))
    # D: piecewise exact: during k's run P+o/2, during the wait after it P+o
    out["D_run=P+o/2_wait=P+o"] = (sum((P[k] + o[k] / 2) * d[k] + v[k] * nxt[k] for k in range(n)), span_c)
    # E: during k's run P+o, during the wait before k the previous request's P+o
    out["E_run=P+o_prevwait=prev"] = (sum(v[k] * d[k] + (v[k - 1] * wc[k] if k else 0.0) for k in range(n)), span_c)
    # F: P only, weighted as A
    out["F_v=P_w=dur+next_wait"] = (sum(P[k] * (d[k] + nxt[k]) for k in range(n)), sum(d[k] + nxt[k] for k in range(n)))
    # G: P only weighted as B
    out["G_v=P_w=wait+dur"] = (sum(P[k] * (wc[k] + d[k]) for k in range(n)), span_c)
    # H: P+o with recorded t: from t_k to t_{k+1}
    out["H_v=P+o_w=t_next-t"] = (sum(v[k] * ((t[k + 1] if k + 1 < n else span) - t[k]) for k in range(n)), span)
    return out


def main():
    res = {}
    for name in ("gaia", "tb", "swebench"):
        ss = within(load(name))
        agg_num, agg_den, per = {}, {}, {}
        for s in ss:
            for key, (num, den) in candidates(s).items():
                agg_num[key] = agg_num.get(key, 0.0) + num
                agg_den[key] = agg_den.get(key, 0.0) + den
                per.setdefault(key, []).append(num / den if den > 0 else 0.0)
        out = {}
        for key in agg_num:
            pooled = agg_num[key] / agg_den[key]
            mean_s = sum(per[key]) / len(per[key])
            out[key] = {"pooled": round(pooled, 1), "mean_over_sessions": round(mean_s, 1)}
        # simple references
        P = [p for s in ss for p in s["P"]]
        o = [x for s in ss for x in s["out"]]
        out["ref_request_weighted_P"] = round(sum(P) / len(P), 1)
        out["ref_request_weighted_P+o"] = round((sum(P) + sum(o)) / len(P), 1)
        out["ref_session_mean_of_mean_P+o"] = round(sum(sum(a + b for a, b in zip(s["P"], s["out"])) / len(s["P"])
                                                        for s in ss) / len(ss), 1)
        res[name] = out
        print(name, "target", TARGET[name])
        for key, val in out.items():
            hit = ""
            if TARGET[name] and isinstance(val, dict):
                hit = " <== pooled" if round(val["pooled"]) == TARGET[name] else ""
                hit += " <== mean" if round(val["mean_over_sessions"]) == TARGET[name] else ""
            print(f"  {key}: {val}{hit}")
    with open("holding_search.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
