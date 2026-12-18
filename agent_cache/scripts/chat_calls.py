"""Recorded chat calls as a blocks program trace, for convert_openhands_index.py and convert_terminal_bench.py.

A reader yields sessions in recorded order. A session is a dict: "id", "group" (the run it comes from), "harness" (the
benchmark, which trace_profile.py groups by), "agent", "model", and "calls". A call is a dict: "messages" (the whole
message list sent, role and string content, with OpenAI tool_calls where the reply made calls), "out" (output tokens),
"wait" (seconds from the previous reply's end to this call being sent; 0 on the first), "key" (the hint key of the
call's own reply, null without a tool call) and "rec_prompt" (the prompt tokens the source recorded, 0 when unknown;
only the stats read it, as the ratio of the rebuilt length to it).

One tree per session with one stream, each call depending on the one before. The messages are rendered with the chat
template of --tokenizer and cut into 16-token blocks with chained ids under one scope, exactly as
convert_lmcache_programs.py does (its ChatTokens and BlockIds are used), so a prefix that sessions share, such as an
agent's system prompt, reappears on the wire. gap is "tool": these are benchmark runs with nobody in the loop.

The sources record durations for some calls or under a provider's load. "dur" is a + b x out + c x new tokens, the model
convert_lmcache_programs.py fits to the SWE-bench column's recorded durations (--dur-fit) or takes from --dur-model,
so every column's spans are in the same seconds; "t" follows from waits and durations. Only the profile reads them.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python3 -I leaves the script's folder off sys.path
from convert_lmcache_programs import (BLOCK_TOKENS, DUR_FIT, DUR_FIT_MAX_CONTEXT, LIMITS, RECENT,  # noqa: E402
                                      BlockIds, ChatTokens, common_tokens, content_sha256, describe, fit_dur_model,
                                      sha256)
from program_trace import delta, make_header, open_text, quantiles, request, write_trace  # noqa: E402


def add_arguments(ap: argparse.ArgumentParser) -> None:
    """The options every chat-call converter takes."""
    ap.add_argument("--tokenizer", required=True, help="model folder with tokenizer.json and the chat template")
    ap.add_argument("--output", required=True, help="program trace (.jsonl or .jsonl.gz); never overwritten")
    ap.add_argument("--max-context", type=int, default=131072, help="drop sessions with a call over this many tokens "
                                                                     "(prompt + output), as the replay's --max-context")
    ap.add_argument("--dur-fit", default=DUR_FIT, help="blocks trace whose recorded durations the dur model is fit to")
    ap.add_argument("--dur-model", default=None, help="A,B,C: dur = A + B x out + C x new tokens, instead of a fit")
    ap.add_argument("--verify-every", type=int, default=10, help="encode every Nth call whole too (0 = never)")
    ap.add_argument("--limit", type=int, default=0, help="convert the first N sessions only (0 = all)")


def new_stats() -> dict:
    return {"sessions": 0, "kept": 0, "dropped_over_max_context": [], "peak": {}, "calls": 0,
            "pairs": collections.Counter(), "groups": collections.Counter(), "models": collections.Counter(),
            "keys": collections.Counter(), "wait_s": [], "rebuilt_over_recorded": []}


def build_tree(session: dict, *, tokenize, blocks: BlockIds, dur_model: tuple, scope: str, stats: dict) -> dict:
    """One session as a one-stream blocks tree; tokenize maps a message list to token ids."""
    a, b, c = dur_model
    reqs, past, prev_tokens, t, peak = [], [], [], 0.0, 0   # past: ([0, k], block digests) of the calls so far
    for k, call in enumerate(session["calls"]):
        tokens = tokenize(call["messages"])
        shared = common_tokens(prev_tokens, tokens)
        digests = BlockIds.digests(tokens, reuse=past[-1][1] if past else [], reuse_tokens=shared)
        base, keep, new = delta(digests, past[-1:] + past[-RECENT - 1:-1])
        tail = len(tokens) - BLOCK_TOKENS * len(digests)
        wait = max(0.0, float(call["wait"])) if k else 0.0
        if k:
            t += reqs[-1]["dur"] + wait
            _pair_stats(stats, short=len(prev_tokens) - shared, wait=wait)
        out = max(1, int(call["out"]))
        reqs.append(request(t=t, dur=a + b * out + c * (BLOCK_TOKENS * len(new) + tail), deps=[[0, k - 1]] if k else [],
                            wait=wait, out=out, gap="tool" if k else None, key=call["key"], base=base, keep=keep,
                            new=blocks.ids(new), tail=tail))
        stats["keys"]["with_key" if call["key"] else "no_key"] += 1
        if call["rec_prompt"]:
            stats["rebuilt_over_recorded"].append(len(tokens) / call["rec_prompt"])
        past.append(([0, k], digests))
        prev_tokens = tokens
        peak = max(peak, len(tokens) + out)
    stats["peak"][session["id"]] = peak
    stats["calls"] += len(reqs)
    # system keys the replay's online wait tables (replay_programs.py, replay_baseline.py): one table per agent and
    # source run (model), as convert_freeinference.py keys by harness and model.
    return {"kind": "tree", "tree": session["id"], "source": scope, "system": [session["agent"], session["group"]],
            "harness": session["harness"], "agent": session["agent"], "group": session["group"], "scope": scope,
            "setup": 0, "midrun_start": False,
            "streams": [{"name": "main", "role": "main", "model": session["model"], "requests": reqs}]}


def _pair_stats(stats: dict, *, short: int, wait: float) -> None:
    """Counts per consecutive pair; short is how many of the predecessor's tokens the call does not repeat."""
    p = stats["pairs"]
    p["token_prefix_full" if short == 0 else ("token_prefix_short_le_4" if short <= 4 else
                                              "token_prefix_short_gt_4")] += 1
    stats["wait_s"].append(wait)


def dur_model_of(args: argparse.Namespace) -> dict:
    if args.dur_model:
        a, b, c = (float(x) for x in args.dur_model.split(","))
        return {"a": a, "b_per_out": b, "c_per_new": c, "fit_trace": None}
    return fit_dur_model(args.dur_fit, max_context=DUR_FIT_MAX_CONTEXT)


def convert(args: argparse.Namespace, *, tokenize: ChatTokens, sessions, scope: str, converter: dict, dur_model: dict,
            stats: dict) -> dict:
    """Write the trace of the sessions (an iterable); stats gains the conversion's counts."""
    blocks = BlockIds()
    coef = (dur_model["a"], dur_model["b_per_out"], dur_model["c_per_new"])

    def trees():
        for session in sessions:
            if args.limit and stats["sessions"] >= args.limit:
                return
            stats["sessions"] += 1
            tokenize.new_session()
            tree = build_tree(session, tokenize=tokenize, blocks=blocks, dur_model=coef, scope=scope, stats=stats)
            if stats["peak"][session["id"]] > args.max_context:
                stats["dropped_over_max_context"].append([session["id"], stats["peak"][session["id"]]])
                continue
            stats["kept"] += 1
            stats["groups"][session["group"]] += 1
            stats["models"][session["model"]] += 1
            yield tree

    tok_json = os.path.join(args.tokenizer, "tokenizer.json")
    header = make_header(source=scope, content="blocks", block_tokens=BLOCK_TOKENS, converter={
        **converter, "tokenizer": args.tokenizer,
        "tokenizer_json_sha256": sha256(tok_json) if os.path.exists(tok_json) else None,
        "chat_template_sha256": tokenize.template_sha256, "max_context": args.max_context, "limit": args.limit,
        "dur_model": dict(dur_model), "created": time.strftime("%Y-%m-%d")})
    tmp = args.output[:-3] + ".part.gz" if args.output.endswith(".gz") else args.output + ".part"
    write_trace(tmp, header=header, trees=trees())
    os.replace(tmp, args.output)
    stats["tokenize"] = {"calls": tokenize.calls, "verified_whole": tokenize.verified,
                         "mismatches": tokenize.mismatches, "unique_blocks": len(blocks)}
    peaks = list(stats.pop("peak").values())
    stats["peak_within"] = {str(lim): sum(p <= lim for p in peaks) for lim in LIMITS}
    stats["peak_tokens"] = {"max": max(peaks, default=0), **quantiles(peaks)}
    waits, ratios = stats.pop("wait_s"), stats.pop("rebuilt_over_recorded")
    stats["recorded_wait_s"] = {**quantiles(waits), "max": max(waits, default=0.0)}
    stats["prompt_rebuilt_over_recorded"] = {"calls": len(ratios),
                                             **{k: round(v, 3) for k, v in quantiles(ratios).items()}}
    return stats


def trees_sha256(path: str) -> str:
    """sha256 of the trace's tree lines. The header names the tokenizer's folder and the date, so the file's own
    hash differs between machines; this one does not."""
    h = hashlib.sha256()
    with open_text(path, "r") as f:
        f.readline()
        for line in f:
            h.update(line.encode("utf-8"))
    return h.hexdigest()


def check_output(path: str) -> None:
    if os.path.exists(path):
        raise SystemExit(f"STOP: {path} exists; converted traces are inputs that runs pin, never overwritten")


def run(args: argparse.Namespace, *, tokenize: ChatTokens, sessions, scope: str, converter: dict, stats: dict) -> int:
    """Convert, describe the result and write <output>.stats.json; the exit code."""
    check_output(args.output)
    dur_model = dur_model_of(args)
    t0 = time.time()
    convert(args, tokenize=tokenize, sessions=sessions, scope=scope, converter=converter, dur_model=dur_model,
            stats=stats)
    stats["dur_model"] = dur_model
    stats["converted"] = describe(args.output)
    stats["out_sha256"], stats["out_content_sha256"] = sha256(args.output), content_sha256(args.output)
    stats["trees_sha256"] = trees_sha256(args.output)
    stats["seconds"] = round(time.time() - t0)
    with open(args.output + ".stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))
    if stats["tokenize"]["mismatches"] or stats["converted"]["unchained_ids"]:
        print("STOP: piecewise tokens differ from whole-text tokens, or a block id sits at two positions",
              file=sys.stderr)
        return 1
    return 0
