"""Convert the GitHub Copilot coding agent traces 2026 (Azure Public Dataset, CC BY 4.0) to a program trace.

  python3 -I convert_copilot2026.py --input DIR --output copilot2026.programs.jsonl.gz [--sessions 2000] [--seed 0]
      [--max-context 131072] [--min-turns 2] [--prefix lengths|warm] [--workers 8]

Input: release ghcp-coding-agent-2026 (https://github.com/Azure/AzurePublicDataset/releases/tag/ghcp-coding-agent-2026)
with its daily archives extracted under DIR: date=2026-06-0X/shard-NNNN.jsonl.gz, one session per line (schema.json:
user turns of llm_calls and tool_batches; lengths and timings, no text). Visual Studio's Copilot agent mode, 301,026
sessions, June 1-7 2026.

One tree per session, one stream, content "lengths" (TraceLab's model, program_trace.py):
  requests  the main LLM calls that carry tokens, in start order. Dropped: "tool-model" calls (the instant-apply helper,
            whose time sits inside an edit tool batch) and calls whose tokens are null (failed or cancelled).
  t, dur    a call's timestamp marks its END (the research notes test this; the authors' trace_loader.py reads it as
            the start), so start = timestamp - duration_ms. t counts from the session's first start; dur = duration_ms.
  deps      the previous request; wait = its end to this start (clamped at 0).
  out       the completion tokens.
  prefix    --prefix lengths (default): min(prompt, previous prompt + previous output), the stream's context (the
            previous prompt and its reply) as far as the prompt reaches, so prompts grow append-only.
            --prefix warm: the provider's cached count, capped the same way, where its cache was warm (same model,
            wait under 300 s, a hit above 0); the lengths rule elsewhere. append = prompt - prefix; prefix 0 first.
  cached    extra, unused by the replay: the provider's cached prompt tokens.
  gap       "user" when the request opens a user turn (initiator_type "user", or the first kept call of a later turn
            whose user call was dropped), "tool" otherwise.
  key       the tool batches between this request and the next: the name of the function call that ran longest.
Selection: sessions with kept requests in at least --min-turns user turns (so they carry think time), no call starting
over --overlap-s before its predecessor ends, and every request's prompt + output within --max-context. Of those, the
--sessions with the smallest blake2b("seed|date|session_id"): a uniform sample fixed by the seed. Trees are written in
that order, so any prefix of the file is a uniform sample too. Waits are the recorded ones, not rescaled.

Writes the trace and <output>.stats.json: drop counts, the sample against every eligible session, and the prefix rules
against the provider's cached counts. Reads the shards in --workers processes; never overwrites a trace.
"""
from __future__ import annotations

import argparse
import calendar
import glob
import gzip
import hashlib
import json
import os
import sys
import time
from bisect import bisect_right
from collections import Counter
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python3 -I leaves the script's folder off sys.path
from program_trace import (check_tree, end_of, hint_key, iter_trees, make_header, quantiles, request,  # noqa: E402
                           write_trace)

SOURCE = "copilot2026"
HARNESS = "copilot-vs"
RELEASE = "ghcp-coding-agent-2026"
TOOL_MODEL = "tool-model"
GAP_CAP = 1200.0    # the replay's longest wait in every campaign, as trace_profile.py's span_capped
WARM_S = 300.0      # the provider's prompt cache lifetime: cached falls to 0 after about 5 minutes idle
RATIO_BINS = 200    # cached / prefix histogram: bins of 0.01 up to 2.0, then one overflow bin
PREFIX_RULES = ("lengths", "warm")
# New tokens per request under each rule the stats compare: the two above, the warm rule counting zero hits as hits
# (the research notes' literal rule), and the provider's count at every boundary (convert_tracelab.py's rule).
RULES_COMPARED = ("lengths", "warm", "warm_with_zero_hits", "cached")


def epoch(ts: str) -> float:
    """Seconds since the epoch of an RFC 3339 UTC time such as "2026-06-06T07:41:40.660000000Z"."""
    if len(ts) < 20 or ts[-1] != "Z" or ts[4] != "-" or ts[10] != "T":
        raise ValueError(f"timestamp {ts!r}")
    base = calendar.timegm((int(ts[0:4]), int(ts[5:7]), int(ts[8:10]), int(ts[11:13]), int(ts[14:16]), int(ts[17:19])))
    frac = ts[19:-1]
    return base + (float(frac) if len(frac) > 1 else 0.0)


def select_key(seed: int, date: str, sid: str) -> int:
    return int.from_bytes(hashlib.blake2b(f"{seed}|{date}|{sid}".encode(), digest_size=8).digest(), "big")


# ===== One session =====

def session_calls(session: dict, counts: Counter) -> tuple:
    """(kept calls in start order, tool batches as (start, longest call ms, its name) in start order)."""
    calls, batches = [], []
    for ti, turn in enumerate(session.get("turns") or []):
        for c in turn.get("llm_calls") or []:
            counts["calls"] += 1
            if c.get("model") == TOOL_MODEL:
                counts["dropped_tool_model"] += 1
                continue
            tok = c.get("tokens") or {}
            if not tok.get("prompt") or tok.get("completion") is None:
                counts[f"dropped_null_tokens:{c.get('result')}"] += 1
                continue
            end = epoch(c["timestamp"])
            calls.append({"start": end - max(0.0, float(c.get("duration_ms") or 0.0)) / 1000.0, "end": end,
                          "turn": ti, "prompt": int(tok["prompt"]), "out": max(1, int(tok["completion"])),
                          "cached": int(tok.get("cached") or 0), "init": c.get("initiator_type") or "",
                          "model": c.get("model") or "?", "whole_s": c["timestamp"][19:-1].strip(".0") == "",
                          "meta": c.get("message_metadata")})
        for b in turn.get("tool_batches") or []:
            fcs = b.get("function_calls") or []
            if not fcs:
                continue
            i = max(range(len(fcs)), key=lambda j: (float(fcs[j].get("duration_ms") or 0.0), -j))   # first on ties
            end = epoch(b["timestamp"])
            batches.append((end - max(0.0, float(b.get("duration_ms") or 0.0)) / 1000.0,
                            float(fcs[i].get("duration_ms") or 0.0), fcs[i].get("name")))
    calls.sort(key=lambda c: (c["start"], c["end"]))
    batches.sort(key=lambda b: b[0])
    return calls, batches


def batch_keys(calls: list, batches: list) -> dict:
    """{request index: key}: each batch belongs to the latest kept call that started before it; a request's key is
    the longest function call over its batches (the earliest batch on ties)."""
    starts = [c["start"] for c in calls]
    best: dict = {}
    for order, (b_start, ms, name) in enumerate(batches):
        k = bisect_right(starts, b_start) - 1
        if k < 0 or not name:
            continue
        cand = (ms, -order, name)
        if k not in best or cand > best[k]:
            best[k] = cand
    return {k: hint_key(v[2], None) for k, v in best.items()}


def check_session(calls: list, *, min_turns: int, overlap_s: float, max_context: int) -> str:
    """"ok", or the first reason the session is not eligible."""
    if not calls:
        return "no_requests"
    for a, b in zip(calls, calls[1:]):
        if b["start"] < a["end"] - overlap_s:
            return "overlap"
        if b["turn"] < a["turn"]:
            return "turn_order"
    if len({c["turn"] for c in calls}) < min_turns:
        return "single_turn"
    if max(c["prompt"] + c["out"] for c in calls) > max_context:
        return "over_context"
    return "ok"


def is_warm(p: dict, c: dict) -> bool:
    """Whether the provider's cache could still hold p's prompt when c was sent."""
    return c["model"] == p["model"] and c["start"] - p["end"] < WARM_S


def prefix_of(p: dict | None, c: dict, rule: str) -> int:
    """Tokens of the stream's context (p's prompt and reply) that request c starts with, under a rule."""
    if p is None:
        return 0
    ctx = min(c["prompt"], p["prompt"] + p["out"])
    if rule == "lengths":
        return ctx
    if rule == "cached" or (is_warm(p, c) and (c["cached"] > 0 or rule == "warm_with_zero_hits")):
        return min(c["cached"], ctx)
    return ctx


def build_tree(session: dict, *, calls: list, batches: list, rule: str) -> dict:
    keys = batch_keys(calls, batches)
    t0 = calls[0]["start"]
    reqs = []
    for k, c in enumerate(calls):
        p = calls[k - 1] if k else None
        prefix = prefix_of(p, c, rule)
        if p is None:
            wait, deps, gap = 0.0, [], None
        else:
            wait, deps = c["start"] - p["end"], [[0, k - 1]]
            gap = "user" if (c["init"] == "user" or c["turn"] != p["turn"]) else "tool"
        reqs.append(request(t=c["start"] - t0, dur=c["end"] - c["start"], deps=deps, wait=wait, out=c["out"], gap=gap,
                            key=keys.get(k), prefix=prefix, append=c["prompt"] - prefix, cached=c["cached"]))
    models = Counter(c["model"] for c in calls)
    model = models.most_common(1)[0][0]
    meta = calls[0]["meta"]
    resumed = None if meta is None else any(m.get("type") == "History" and (m.get("token_len") or 0) > 0 for m in meta)
    return {"kind": "tree", "tree": session["session_id"], "source": SOURCE, "system": [HARNESS, model],
            "harness": HARNESS, "date": session.get("date"),
            "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)), "turns": len({c["turn"] for c in calls}),
            "n_models": len(models), "resumed": resumed, "first_init": calls[0]["init"], "scope": session["session_id"],
            "streams": [{"name": "main", "role": "main", "model": model, "requests": reqs}]}


def check_prefix(calls: list, acc: dict) -> dict:
    """Shapes of consecutive prompts and the provider's warm hits against the lengths prefix (into acc); returns the
    session's new tokens under each of RULES_COMPARED."""
    cnt, hist = acc["prefix"], acc["ratio_hist"]
    new = {r: sum(c["prompt"] - prefix_of(p, c, r) for p, c in zip([None] + calls, calls)) for r in RULES_COMPARED}
    for p, c in zip(calls, calls[1:]):
        ctx = p["prompt"] + p["out"]
        where = "within_turn" if c["turn"] == p["turn"] else "across_turns"
        if c["prompt"] >= ctx:
            shape = "holds_context"                # the previous prompt and reply fit inside it (append-only)
        elif c["prompt"] >= p["prompt"]:
            shape = "between_prompt_and_context"   # longer than the previous prompt, shorter than it plus the reply
        elif 2 * c["prompt"] >= p["prompt"]:
            shape = "shrinks"
        else:
            shape = "compaction"                   # under half the previous prompt (split_programs' compaction test)
        cnt[f"{where}:{shape}"] += 1
        if is_warm(p, c):
            cnt["warm_pairs"] += 1
            cnt[f"warm_pairs:{where}"] += 1
            cnt["warm_cached_zero"] += c["cached"] == 0
            cnt["warm_cached_over_context"] += c["cached"] > ctx
            hist[min(RATIO_BINS, int(100 * c["cached"] / prefix_of(p, c, "lengths")))] += 1
    return new


# ===== Shards =====

def scan_shard(job: tuple) -> dict:
    """Read one shard: drop counts, a row per eligible session, and the trees of eligible sessions whose selection key
    falls under the prefilter threshold (only those can be among the smallest --sessions keys)."""
    path, rel, cfg = job
    with open(path, "rb") as f:
        raw = f.read()
    counts, reasons = Counter(), Counter()
    acc = {"prefix": Counter(), "ratio_hist": [0] * (RATIO_BINS + 1)}
    rows, cands, ids = [], [], []
    for line in gzip.decompress(raw).decode("utf-8").splitlines():
        if not line.strip():
            continue
        session = json.loads(line)
        sid, date = session.get("session_id"), session.get("date")
        ids.append(sid)
        try:
            calls, batches = session_calls(session, counts)
            reason = check_session(calls, min_turns=cfg["min_turns"], overlap_s=cfg["overlap_s"],
                                   max_context=cfg["max_context"])
        except (KeyError, TypeError, ValueError):
            reason = "malformed"
        reasons[reason] += 1
        if reason != "ok":
            continue
        tree = build_tree(session, calls=calls, batches=batches, rule=cfg["prefix"])
        count_boundaries(calls, counts)
        row = tree_row(tree)
        row["id"], row["new_by_rule"] = (date, sid), check_prefix(calls, acc)
        rows.append(row)
        key = select_key(cfg["seed"], date, sid)
        if key < cfg["threshold"]:
            cands.append((key, date, sid, json.dumps(tree, separators=(",", ":"))))
    return {"rel": rel, "sha256": hashlib.sha256(raw).hexdigest(), "counts": counts, "reasons": reasons,
            "prefix": acc["prefix"], "ratio_hist": acc["ratio_hist"], "rows": rows, "cands": cands, "ids": ids}


def count_boundaries(calls: list, counts: Counter) -> None:
    for a, b in zip(calls, calls[1:]):
        counts["waits_negative_clamped"] += b["start"] < a["end"]
        if b["turn"] != a["turn"]:
            counts["turn_starts"] += 1
            counts[f"turn_starts_init:{b['init'] or '?'}"] += 1
            counts["turn_starts_whole_second"] += b["whole_s"]
        elif b["init"] == "user":
            counts["user_calls_inside_a_turn"] += 1
    counts["first_calls"] += 1
    counts["first_calls_whole_second"] += calls[0]["whole_s"]


# ===== Statistics =====

def tree_row(tree: dict) -> dict:
    """What the stats compare between the sample and every eligible session (trace_profile.py's definitions)."""
    reqs = tree["streams"][0]["requests"]
    waits: dict = {"user": [], "tool": []}
    for r in reqs[1:]:
        waits[r["gap"]].append(r["wait"])
    return {"date": tree["date"], "model": tree["streams"][0]["model"], "requests": len(reqs), "turns": tree["turns"],
            "peak": max(r["prefix"] + r["append"] + r["out"] for r in reqs),
            "prompt": sum(r["prefix"] + r["append"] for r in reqs), "append": sum(r["append"] for r in reqs),
            "out": sum(r["out"] for r in reqs), "span": max(end_of(r) for r in reqs),
            "span_capped": sum(min(r["wait"], GAP_CAP) + r["dur"] for r in reqs), "waits": waits,
            "resumed": tree["resumed"], "first_agent": tree["first_init"] != "user",
            "multi_model": tree["n_models"] > 1}


def summarize(rows: list) -> dict:
    n = max(1, len(rows))
    reqs = sum(r["requests"] for r in rows) or 1
    user = [w for r in rows for w in r["waits"]["user"]]
    tool = [w for r in rows for w in r["waits"]["tool"]]
    waits = user + tool
    span_c = [r["span_capped"] for r in rows]
    models = Counter(r["model"] for r in rows)
    return {
        "sessions": len(rows),
        "requests_per_session_mean": round(reqs / n, 1),
        "requests_per_session": quantiles([r["requests"] for r in rows], (0.1, 0.5, 0.9)),
        "turns_per_session_mean": round(sum(r["turns"] for r in rows) / n, 2),
        "turns_per_session": quantiles([r["turns"] for r in rows], (0.1, 0.5, 0.9)),
        "peak_context": quantiles([r["peak"] for r in rows], (0.1, 0.5, 0.9)),
        "prompt_mean_request_weighted": round(sum(r["prompt"] for r in rows) / reqs),
        "new_tokens_per_request": round(sum(r["append"] for r in rows) / reqs),
        "new_tokens_per_request_by_rule": {k: round(sum(r["new_by_rule"][k] for r in rows) / reqs)
                                           for k in RULES_COMPARED},
        "output_tokens_per_request": round(sum(r["out"] for r in rows) / reqs),
        "span_capped_s_mean": round(sum(span_c) / n, 1),
        "span_capped_s": {k: round(v) for k, v in quantiles(span_c, (0.1, 0.5, 0.9, 0.99)).items()},
        "span_capped_s_max": round(max(span_c, default=0)),
        "span_capped_over": {f"{x}s": round(sum(s > x for s in span_c) / n, 4) for x in (3600, 7200, 10800)},
        "span_s": {k: round(v) for k, v in quantiles([r["span"] for r in rows], (0.1, 0.5, 0.9)).items()},
        "wait_share_user": round(len(user) / max(1, len(waits)), 3),
        "wait_user_s": {k: round(v, 2) for k, v in quantiles(user, (0.1, 0.5, 0.9, 0.99)).items()},
        "wait_tool_s": {k: round(v, 2) for k, v in quantiles(tool, (0.1, 0.5, 0.9, 0.99)).items()},
        "waits_over": {f"{x}s": round(sum(w > x for w in waits) / max(1, len(waits)), 4)
                       for x in (60, 300, 1200, 1800)},
        "resumed_share": round(sum(bool(r["resumed"]) for r in rows) / n, 3),
        "first_call_not_user_share": round(sum(r["first_agent"] for r in rows) / n, 3),
        "multi_model_share": round(sum(r["multi_model"] for r in rows) / n, 3),
        "main_model_top5": {m: round(c / n, 3) for m, c in models.most_common(5)},
        "by_date": {d: round(c / n, 4) for d, c in sorted(Counter(r["date"] for r in rows).items())},
    }


def ratio_quantiles(hist: list) -> dict:
    total = sum(hist)
    out = {}
    for p in (0.1, 0.25, 0.5, 0.9):
        run, target = 0, p * total
        for i, h in enumerate(hist):
            run += h
            if run >= target and h:
                out[f"p{round(p * 100)}"] = "over 2.0" if i == RATIO_BINS else round(i / 100, 2)
                break
    out["share_at_least_0.9"] = round(sum(hist[90:]) / max(1, total), 3)
    out["share_under_0.5"] = round(sum(hist[:50]) / max(1, total), 3)
    return out


def describe(path: str, *, max_context: int) -> dict:
    """Read the written trace back: format checks and the numbers of the trace itself."""
    out = {"trees": 0, "requests": 0, "prompt_tokens": 0, "new_tokens": 0, "output_tokens": 0, "zero_append": 0,
           "over_max_context": 0, "duplicate_ids": 0, "keys": 0}
    waits, ids = [], set()
    for tree in iter_trees(path):
        check_tree(tree, content="lengths")
        reqs = tree["streams"][0]["requests"]
        out["trees"] += 1
        out["requests"] += len(reqs)
        out["prompt_tokens"] += sum(r["prefix"] + r["append"] for r in reqs)
        out["new_tokens"] += sum(r["append"] for r in reqs)
        out["output_tokens"] += sum(r["out"] for r in reqs)
        out["zero_append"] += sum(r["append"] == 0 for r in reqs)
        out["keys"] += sum(r["key"] is not None for r in reqs)
        out["over_max_context"] += max(r["prefix"] + r["append"] + r["out"] for r in reqs) > max_context
        out["duplicate_ids"] += tree["tree"] in ids
        ids.add(tree["tree"])
        waits += [r["wait"] for r in reqs[1:]]
    out["wait_s"] = quantiles(waits)
    out["waits_over"] = {f"{x}s": round(sum(w > x for w in waits) / max(1, len(waits)), 4) for x in (60, 300, 1800)}
    return out


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ===== Main =====

def scan(args: argparse.Namespace, paths: list) -> dict:
    """Every shard, merged: counts, eligible rows, candidate trees sorted by key, ids seen, shard digests."""
    cfg = {"seed": args.seed, "min_turns": args.min_turns, "overlap_s": args.overlap_s, "max_context": args.max_context,
           "prefix": args.prefix, "threshold": int(args.prefilter * (1 << 64))}
    jobs = [(p, os.path.relpath(p, args.input), cfg) for p in paths]
    if args.workers > 1:
        with Pool(args.workers) as pool:
            parts = list(pool.imap(scan_shard, jobs, chunksize=1))
    else:
        parts = [scan_shard(j) for j in jobs]
    out = {"counts": Counter(), "reasons": Counter(), "prefix": Counter(), "hist": [0] * (RATIO_BINS + 1),
           "rows": [], "cands": [], "ids": Counter(), "sums": []}
    for part in parts:
        for k in ("counts", "reasons", "prefix"):
            out[k].update(part[k])
        out["hist"] = [a + b for a, b in zip(out["hist"], part["ratio_hist"])]
        out["rows"] += part["rows"]
        out["cands"] += part["cands"]
        out["ids"].update(part["ids"])
        out["sums"].append(f"{part['rel']}\t{part['sha256']}\n")
    out["cands"].sort()
    return out


def convert(args: argparse.Namespace) -> dict:
    paths = sorted(glob.glob(os.path.join(args.input, "date=*", "shard-*.jsonl.gz")))
    if not paths:
        sys.exit(f"STOP: no date=*/shard-*.jsonl.gz under {args.input}")
    s = scan(args, paths)
    eligible, cands = s["reasons"]["ok"], s["cands"]
    if len(cands) < min(args.sessions, eligible):
        sys.exit(f"STOP: {len(cands)} eligible sessions under the prefilter, fewer than --sessions {args.sessions}; "
                 f"raise --prefilter (now {args.prefilter})")
    picked = cands[: args.sessions]
    dup = {sid for sid, n in s["ids"].items() if n > 1}
    trees = []
    for _, date, sid, text in picked:
        tree = json.loads(text)
        if sid in dup:   # the same id in two date partitions: keep tree ids unique (the replay seeds tokens by id)
            tree["tree"] = tree["scope"] = f"{sid}@{date}"
        trees.append(tree)
    settings = {k: getattr(args, k) for k in ("sessions", "seed", "max_context", "min_turns", "overlap_s", "prefix")}
    header = make_header(source=SOURCE, content="lengths", block_tokens=None,
                         converter={"script": os.path.basename(__file__), "release": RELEASE, **settings,
                                    "selection": "smallest blake2b(seed|date|session_id) among eligible sessions",
                                    "created": time.strftime("%Y-%m-%d")})
    # open_text gzips by suffix, so the temporary name keeps ".gz" last
    tmp = f"{args.output[:-3]}.part.gz" if args.output.endswith(".gz") else f"{args.output}.part"
    write_trace(tmp, header=header, trees=trees)
    os.replace(tmp, args.output)
    picked_ids = {(date, sid) for _, date, sid, _ in picked}
    return {
        "release": RELEASE, "input": os.path.abspath(args.input), "shards": len(paths),
        "shards_by_date": dict(Counter(os.path.basename(os.path.dirname(p)).split("=", 1)[1] for p in paths)),
        "shards_sha256": hashlib.sha256("".join(sorted(s["sums"])).encode()).hexdigest(),
        "settings": {**settings, "prefilter": args.prefilter},
        "counts": dict(sorted(s["counts"].items())),
        "sessions": {"read": sum(s["reasons"].values()), "ids_seen_twice_or_more": len(dup),
                     "not_eligible": {k: v for k, v in sorted(s["reasons"].items()) if k != "ok"},
                     "eligible": eligible, "candidates_under_prefilter": len(cands), "selected": len(picked),
                     "last_selected_key": f"{picked[-1][0]:016x}" if picked else None},
        "eligible": summarize(s["rows"]),
        "sample": summarize([r for r in s["rows"] if r["id"] in picked_ids]),
        "prefix_check": {"pairs": dict(sorted(s["prefix"].items())),
                         "warm_cached_over_lengths_prefix": ratio_quantiles(s["hist"])},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="folder holding the extracted date=YYYY-MM-DD/ partitions")
    ap.add_argument("--output", required=True, help="program trace to write (.jsonl or .jsonl.gz); never overwritten")
    ap.add_argument("--sessions", type=int, default=2000, help="sessions in the sample")
    ap.add_argument("--seed", type=int, default=0, help="selection seed")
    ap.add_argument("--max-context", type=int, default=131072, help="largest prompt + output of any request")
    ap.add_argument("--min-turns", type=int, default=2, help="user turns with kept requests (2: think time)")
    ap.add_argument("--overlap-s", type=float, default=1.0,
                    help="drop a session where a call starts this long before its predecessor ends")
    ap.add_argument("--prefix", choices=PREFIX_RULES, default="lengths", help="the prefix rule (see above)")
    ap.add_argument("--prefilter", type=float, default=0.05,
                    help="share of the key space whose trees the workers return; must hold --sessions eligible ones")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if os.path.exists(args.output):
        sys.exit(f"STOP: {args.output} exists; converted traces are inputs that runs pin, so they are never "
                 "overwritten")
    stats = convert(args)
    stats["converted"] = describe(args.output, max_context=args.max_context)
    stats["converted"]["sha256"] = sha256_file(args.output)
    with open(args.output + ".stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps({k: stats[k] for k in ("sessions", "converted")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
