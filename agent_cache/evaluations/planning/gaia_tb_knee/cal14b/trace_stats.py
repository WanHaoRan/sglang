"""Recipe inputs computed from the traces themselves (no run data): per request P (prompt), n (new tokens at ideal
caching: the blocks not shared with the base request, x16, plus the tail), o (output), the wait before it (the replay
sends it after min(wait, 1200 s) x 1; 0 for a session's first request). Sessions whose peak context (prompt + output)
passes 131,072 are dropped, as the replay does at --max-context 131072 (trace_profile.py's rule).
Outputs per trace: request-weighted means of P, n, o, wait; E[n (P - n/2)] (attention pairs a request at ideal
caching); kappa = sum o (P + o/2) / sum o, the KV a running request holds averaged over decode steps (each request sits
in the batch for o steps); mean chunks a request ceil(n/8192)."""
import sys

sys.path.insert(0, "/home/wanhr/sglang/agent_cache/scripts")
from program_trace import iter_trees, read_header  # noqa: E402

from common import save_result  # noqa: E402

TRACES = {"swe-bench": "/home/wanhr/sglang/agent_cache/data/eval/freeinference_swebench.programs.jsonl.gz",
          "gaia": "/home/wanhr/sglang/agent_cache/data/eval/openhands_gaia.programs.jsonl.gz",
          "terminal-bench": "/home/wanhr/sglang/agent_cache/data/eval/terminal_bench.programs.jsonl.gz"}
LIMIT, GAP_CAP, CHUNK = 131072, 1200.0, 8192


def stats(path):
    hdr = read_header(path)
    B = hdr["block_tokens"]
    n_sess = n_req = 0
    S = dict(P=0.0, n=0.0, o=0.0, w=0.0, pairs=0.0, kap_num=0.0, kap_den=0.0, kap1_num=0.0, kap1_den=0.0,
             chunks=0.0, P2=0.0, nP=0.0, first=0, nfirst=0.0, nlater=0.0, Plater=0.0)
    for tree in iter_trees(path):
        reqs = [r for s in tree["streams"] for r in s["requests"]]
        P = [(r["keep"] + len(r["new"])) * B + int(r.get("tail") or 0) for r in reqs]
        N = [len(r["new"]) * B + int(r.get("tail") or 0) for r in reqs]
        O = [int(r["out"]) for r in reqs]
        if max(p + o for p, o in zip(P, O)) > LIMIT:
            continue
        n_sess += 1
        for i, (p, nn, o, r) in enumerate(zip(P, N, O, reqs)):
            n_req += 1
            w = 0.0 if i == 0 else min(float(r.get("wait") or 0.0), GAP_CAP)
            S["P"] += p; S["n"] += nn; S["o"] += o; S["w"] += w
            S["pairs"] += nn * (p - nn / 2.0)
            S["kap_num"] += o * (p + o / 2.0); S["kap_den"] += o
            S["kap1_num"] += (o - 1) * (p + o / 2.0); S["kap1_den"] += max(o - 1, 0)
            S["chunks"] += -(-nn // CHUNK) if nn > 0 else 0
            S["nP"] += nn * p
            if i == 0:
                S["first"] += 1; S["nfirst"] += nn
            else:
                S["nlater"] += nn; S["Plater"] += p
    m = lambda k: S[k] / n_req  # noqa: E731
    nl = n_req - S["first"]
    return {"sessions": n_sess, "requests": n_req, "requests_per_session": round(n_req / n_sess, 2),
            "P_mean": round(m("P")), "n_mean": round(m("n")), "o_mean": round(m("o"), 1), "think_mean_s": round(m("w"), 3),
            "pairs_per_request_E[n(P-n/2)]": round(m("pairs")),
            "pairs_from_means_n(P-n/2)": round(m("n") * (m("P") - m("n") / 2)),
            "kappa_output_weighted": round(S["kap_num"] / S["kap_den"]),
            "kappa_decode_weighted_o_minus_1": round(S["kap1_num"] / S["kap1_den"]),
            "P_plus_half_o_request_weighted": round(m("P") + m("o") / 2),
            "chunks_per_request_ceil(n/8192)": round(m("chunks"), 3),
            "n_first_request_mean": round(S["nfirst"] / max(S["first"], 1)),
            "n_later_request_mean": round(S["nlater"] / max(nl, 1)), "P_later_mean": round(S["Plater"] / max(nl, 1))}


out = {"source": "the trace files under /home/wanhr/sglang/agent_cache/data/eval/, 128K limit, waits x1 capped at 1200 s; "
                 "derived from the traces (no run data)"}
for name, path in TRACES.items():
    out[name] = stats(path)
    print(name, out[name])
save_result("trace_inputs", out)
