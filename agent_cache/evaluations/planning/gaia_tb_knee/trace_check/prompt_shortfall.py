"""GAIA's rebuilt prompts against the recorded ones, call by call, on MiniMax-M2.5's archive (read-only): the plan's
"about 5,000 tokens short of the recorded ones ... the same in every session". A session's calls are found as
convert_openhands_index.session_calls finds them (a new llm_response_id on an ActionEvent or a non-user MessageEvent
opens a call; a condensation event drops the session); call k is the trace's request k of session
MiniMax-M2.5__<instance_id>__a<attempt>. The recorded prompt is the usage entry of the call's response id (MiniMax's
tokenizer); the rebuilt one is the trace's prompt (Qwen3's)."""
import json
import os
import re
import statistics as st
import tarfile

from common import AC, HERE, load

ARCHIVE = os.path.join(AC, "data/raw/openhands_index_gaia/MiniMax-M2.5.tar.gz")
ATTEMPT_FILE = re.compile(r"(?:^|/)output\.critic_attempt_(\d+)\.jsonl$")
REWRITES = ("Condensation", "CondensationRequest", "CondensationSummaryEvent")


def calls_of(events):
    ids, reply = [], None
    for e in events:
        kind = e.get("kind")
        if kind in REWRITES:
            return None
        if kind == "MessageEvent" and e.get("source") == "user":
            continue
        if kind in ("ActionEvent", "MessageEvent") and e.get("llm_response_id"):
            if e["llm_response_id"] != reply:
                reply = e["llm_response_id"]
                ids.append(reply)
    return ids


def q(xs, p):
    ys = sorted(xs)
    return ys[min(len(ys) - 1, int(p * (len(ys) - 1) + 0.5))]


def main():
    trace = {s["id"]: s for s in load("gaia") if s["group"] == "MiniMax-M2.5"}
    with tarfile.open(ARCHIVE, "r:*") as tar:
        names = sorted((m.name for m in tar if m.isfile() and ATTEMPT_FILE.search(m.name)),
                       key=lambda n: int(ATTEMPT_FILE.search(n).group(1)))
    short, ratio, per_session, first_short, mismatch, matched = [], [], [], [], 0, 0
    with tarfile.open(ARCHIVE, "r:*") as tar:
        for name in names:
            attempt = int(ATTEMPT_FILE.search(name).group(1))
            with tar.extractfile(name) as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    s = trace.get(f"MiniMax-M2.5__{r['instance_id']}__a{attempt}")
                    if s is None:
                        continue
                    ids = calls_of(r.get("history") or [])
                    if ids is None or len(ids) != len(s["P"]):
                        mismatch += 1
                        continue
                    matched += 1
                    usage = {u["response_id"]: u for u in (r.get("metrics") or {}).get("token_usages") or []}
                    mine = []
                    for k, rid in enumerate(ids):
                        rec = int((usage.get(rid) or {}).get("prompt_tokens") or 0)
                        if rec:
                            short.append(rec - s["P"][k])
                            ratio.append(s["P"][k] / rec)
                            mine.append(rec - s["P"][k])
                            if k == 0:
                                first_short.append(rec - s["P"][0])
                    if mine:
                        per_session.append(st.median(mine))
    out = {"sessions_in_trace": len(trace), "sessions_matched": matched, "sessions_call_count_mismatch": mismatch,
           "sessions_with_usage": len(per_session), "calls_with_usage": len(short),
           "shortfall_tokens_all_calls": {p: q(short, x) for p, x in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))},
           "shortfall_first_call": {p: q(first_short, x) for p, x in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))},
           "per_session_median_shortfall": {p: q(per_session, x) for p, x in (("p10", 0.1), ("p50", 0.5),
                                                                                  ("p90", 0.9))},
           "rebuilt_over_recorded": {p: round(q(ratio, x), 3) for p, x in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))}}
    print(json.dumps(out))
    with open(os.path.join(HERE, "prompt_shortfall.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
