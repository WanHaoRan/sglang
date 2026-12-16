"""Condense knee_inputs.json into the hand-off tables (final.json and result.json's "final"): per column the whole
trace within 128K, then each seed-0 subset with its ratios to the whole trace (representativeness)."""
import json
import os

from common import HERE, update_result

COL = {"swebench": "SWE-bench (FreeInference, 128K)", "gaia": "GAIA (OpenHands)", "tb": "Terminal-Bench 2.0 (Terminus-2)"}
TAG = ("derived: data/eval traces on this box; seed-0 order rebuilt with replay_programs.load_trees' rule and checked "
       "against 20 SWE-bench client records (validate_order.json)")
TAG_HELD = "derived: trace with an assumed replay clock (TTFT 0.5 s, t_tok 25 / 30 / 37 ms), not measured"


def condense(w):
    h = w["held_in_service_ttft_0.5s"]
    return {
        "sessions": w["sessions"], "requests": w["requests"],
        "requests_a_session": {"mean": w["requests_a_session_mean"], "median": w["requests_a_session_median"]},
        "P_request_weighted_mean": round(w["P_mean_request_weighted"]), "P_p50_p90": [w["P_p50"], w["P_p90"]],
        "o_mean": w["o_mean"],
        "n_uncached_own_prefix": w["n_own"], "n_uncached_own_prefix_page64": w["n_own_page64"],
        "first_request_shared_with_other_first_requests": {
            "tokens_mean": w["first_request_shared_with_other_firsts_mean"], "share": w["first_request_shared_share"],
            "n_first_if_shared_prefix_prefilled_once": w["n_first_once"]},
        "n_uncached_with_earlier_sessions_cached": w["n_cross"],
        "kv_decode_output_weighted": w["kv_decode_output_weighted"],
        "think_per_request": {"mean": w["think_mean_per_request"], **w["think_all_requests"]},
        "think_later_requests_only": w["think_later_requests"],
        "held_in_service_ttft_0.5s": {t: {"held_wait_after": v["held"], "held_wait_before": v["held_own_wait"],
                                          "held_piecewise": v["held_piecewise"],
                                          "replayed_span_mean_s": v["replayed_span_mean_s"],
                                          "waiting_share": v["waiting_share_of_span"]} for t, v in h.items()},
    }


def ratios(s, w):
    f = lambda a, b: round(a / b, 3) if b else None  # noqa: E731
    return {"requests_a_session": f(s["requests_a_session_mean"], w["requests_a_session_mean"]),
            "P": f(s["P_mean_request_weighted"], w["P_mean_request_weighted"]), "o": f(s["o_mean"], w["o_mean"]),
            "n_own_all": f(s["n_own"]["all"], w["n_own"]["all"]),
            "kv_decode": f(s["kv_decode_output_weighted"], w["kv_decode_output_weighted"]),
            "think": f(s["think_mean_per_request"], w["think_mean_per_request"]),
            "think_share_over_10s": f(s["think_all_requests"]["share_over_10s"], w["think_all_requests"]["share_over_10s"]),
            "held_30ms": f(s["held_in_service_ttft_0.5s"]["30ms"]["held"], w["held_in_service_ttft_0.5s"]["30ms"]["held"])}


def main():
    ki = json.load(open(os.path.join(HERE, "knee_inputs.json")))
    whole, subsets = {}, {}
    for c, res in ki.items():
        w = res["whole_trace"]
        whole[c] = {"column": COL[c], "tag": TAG, "tag_held": TAG_HELD, **condense(w)}
        subsets[c] = {"tag": TAG, "order": res["order"]}
        for key, s in res.items():
            if key.startswith("first_"):
                subsets[c][key] = {**condense(s), "ratio_to_whole_trace": ratios(s, w)}
    final = {"knee_inputs": whole, "seed0_subsets": subsets}
    with open(os.path.join(HERE, "final.json"), "w") as f:
        json.dump(final, f, indent=1)
    update_result("final", final)
    for c, sub in subsets.items():
        for key, s in sub.items():
            if key.startswith("first_"):
                print(c, key, json.dumps(s["ratio_to_whole_trace"]))


if __name__ == "__main__":
    main()
