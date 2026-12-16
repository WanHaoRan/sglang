"""The compact hand-off (handoff.json): the checks, the whole-trace knee inputs, the seed-0 subsets with their ratios to
the whole trace, the summary paragraph and the caveats. Also stored as result.json's "handoff"."""
import json
import os

from common import HERE, update_result

SUBSETS = {"swebench": ["first_48_(3N, N=16)", "first_72_(3N, N=24)", "first_96_(3N, N=32)", "first_144_(3N, N=48)",
                        "first_192_(3N, N=64)", "first_288_(3N, N=96)", "first_461_(rate 0.125)"],
           "gaia": ["first_96_(6N, N=16)", "first_144_(6N, N=24)", "first_192_(6N, N=32)", "first_288_(6N, N=48)",
                    "first_384_(6N, N=64)", "first_576_(6N, N=96)", "first_461_(rate 0.125)"],
           "tb": ["first_48_(3N, N=16)", "first_72_(3N, N=24)", "first_96_(3N, N=32)", "first_144_(3N, N=48)",
                  "first_192_(3N, N=64)", "first_288_(3N, N=96)", "first_461_(rate 0.125)"]}


def compact(s, *, full):
    t = s["think_per_request"]
    h = s["held_in_service_ttft_0.5s"]
    out = {"S": s["sessions"], "R": s["requests"], "req_a_session_mean_median": [s["requests_a_session"]["mean"],
                                                                                s["requests_a_session"]["median"]],
           "P": s["P_request_weighted_mean"], "o": s["o_mean"],
           "n_own_all_first_later": [s["n_uncached_own_prefix"][k] for k in ("all", "first", "later")],
           "n_own_page64_all": s["n_uncached_own_prefix_page64"]["all"],
           "first_shared_tokens_share": [s["first_request_shared_with_other_first_requests"]["tokens_mean"],
                                         s["first_request_shared_with_other_first_requests"]["share"]],
           "n_first_shared_once": s["first_request_shared_with_other_first_requests"][
               "n_first_if_shared_prefix_prefilled_once"],
           "n_cross_all_first_later": [s["n_uncached_with_earlier_sessions_cached"][k] for k in ("all", "first", "later")],
           "kv_decode": s["kv_decode_output_weighted"],
           "think_mean_p50_p90_p99": [t["mean"], t["p50"], t["p90"], t["p99"]],
           "think_share_over_10s_60s": [t["share_over_10s"], t["share_over_60s"]],
           "held_25_30_37ms": [h[k]["held_wait_after"] for k in ("25ms", "30ms", "37ms")],
           "replayed_span_s_30ms": h["30ms"]["replayed_span_mean_s"]}
    if full:
        tl = s["think_later_requests_only"]
        out.update({"P_p50_p90": s["P_p50_p90"],
                    "n_own_page64_all_first_later": [s["n_uncached_own_prefix_page64"][k] for k in ("all", "first", "later")],
                    "think_later_only_mean_p50_p90_p99": [tl["mean"], tl["p50"], tl["p90"], tl["p99"]],
                    "think_later_only_share_over_10s_60s": [tl["share_over_10s"], tl["share_over_60s"]],
                    "held_30ms_wait_before_and_piecewise": [h["30ms"]["held_wait_before"], h["30ms"]["held_piecewise"]],
                    "waiting_share_of_replayed_span_30ms": h["30ms"]["waiting_share"]})
    return out


def main():
    final = json.load(open(os.path.join(HERE, "final.json")))
    checks = json.load(open(os.path.join(HERE, "checks.json")))
    ki = json.load(open(os.path.join(HERE, "knee_inputs.json")))
    sens = json.load(open(os.path.join(HERE, "sensitivity.json")))
    knee = {}
    for c, w in final["knee_inputs"].items():
        knee[c] = {"column": w["column"], **compact(w, full=True),
                   "held_components": ki[c]["whole_trace"]["held_components"]}
    knee["tags"] = {"all": final["knee_inputs"]["gaia"]["tag"], "held": final["knee_inputs"]["gaia"]["tag_held"]}
    knee["anchors_decode_batch"] = [{k: a[k] for k in ("model", "cap", "decoding_at_once", "window_kv_decode",
                                                       "decoding_kv_over_pool")} for a in sens["anchors_decode_batch"]]
    subs = {}
    for c, keys in SUBSETS.items():
        subs[c] = {}
        for key in keys:
            s = final["seed0_subsets"][c][key]
            r = s["ratio_to_whole_trace"]
            subs[c][key] = {**compact(s, full=False),
                            "ratio_to_whole": {k: r[k] for k in ("requests_a_session", "P", "o", "n_own_all",
                                                                 "kv_decode", "think", "held_30ms")}}
    out = {"checks": [{k: v for k, v in ch.items()} for ch in checks], "knee_inputs": knee, "seed0_subsets": subs}
    with open(os.path.join(HERE, "handoff.json"), "w") as f:
        json.dump(out, f, indent=1)
    update_result("handoff", out)
    print(len(json.dumps(out)), "bytes")


if __name__ == "__main__":
    main()
