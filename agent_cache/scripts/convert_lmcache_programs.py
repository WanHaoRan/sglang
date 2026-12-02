"""Convert LMCache's agentic traces (OpenHands on SWE-bench Verified, GAIA, WildClaw) to a program trace with blocks.

  python3 -I convert_lmcache_programs.py --input DIR --tokenizer DIR --output lmcache.programs.jsonl.gz
      [--max-context 131072] [--dur-fit TRACE | --dur-model A,B,C] [--verify-every 10] [--limit N]

Input: sammshen/lmcache-agentic-traces (CC BY 4.0): the parquet shards under DIR, one row per LLM call (session_id,
model, input: the whole OpenAI-format message list sent, output_length, pre_gap: seconds from the previous reply's end
to this call). A session's rows are contiguous. Needs pyarrow and transformers, no GPU; nothing from the parquet is
executed. convert_lmcache.py reads the same rows for replay_agentic.py.

One tree per session id, with one stream: the calls in recorded order, each depending on the one before. Each call's
messages are rendered with the chat template of --tokenizer and tokenized. Qwen3-30B-A3B-Instruct-2507's template keeps
message content verbatim, as the harness sent it (Qwen3-14B's strips the <think> blocks of assistant turns before the
last user message, which shortens every MiniMax history). The tokens are cut into 16-token blocks with
chained ids (equal ids at a position mean equal tokens up to it), numbered in order of first appearance under one scope,
so prefixes that sessions share, such as the OpenHands system prompt, reappear on the wire; "tail" keeps the partial
last block. A request is a delta of the earlier call sharing the longest prefix: its predecessor, except where the
WildClaw session that interleaves two contexts switches between them.

wait is pre_gap, except a gap of 300 s or more that ends within 15 s past a multiple of 300 s: an API timeout and retry
counted into pre_gap (how pre_gap was captured is undocumented). Its multiples of 300 s are dropped from the wait and
kept as "timeout_s". gap is "tool" (no human waits), out is output_length. key is the reply's first tool call (the tool
and the first word of its command, as gap_hints.reply_key), read from the first later call that extends this one; a
call the harness rejected keeps the tool its error message names; null for a reply without a call and the last call.

The dataset records no durations. "dur" is a + b x out + c x new tokens, fit by least squares to the recorded durations
of --dur-fit (the FreeInference SWE-bench column), and "t" follows from waits and durations. Only the profile reads
them (trace_profile.py's span); the arrival-mode replay waits on dependencies and "wait" alone.
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import hashlib
import json
import os
import re
import sys
import time
from array import array

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python3 -I leaves the script's folder off sys.path
from gap_hints import command_word, text_call, tool_category  # noqa: E402
from program_trace import (delta, hint_key, iter_trees, make_header, materialize_blocks, quantiles,  # noqa: E402
                           read_header, request, tree_summary, write_trace)

BLOCK_TOKENS = 16
SCOPE = "lmcache"
COLUMNS = ["session_id", "model", "input", "output_length", "pre_gap"]
TIMEOUT_S = 300.0
# Arbitrary bound above the largest residual past a multiple of 300 s in the dataset (11.4 s, the 1,511 s gap).
TIMEOUT_RESIDUAL_S = 15.0
RECENT = 8   # earlier calls tried as a base besides the predecessor, as convert_freeinference.py
LIMITS = (40960, 65536, 131072)
AC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DUR_FIT = os.path.join(AC, "data", "eval", "freeinference_swebench.programs.jsonl.gz")
DUR_FIT_MAX_CONTEXT = 65536   # the SWE-bench column's --max-context (evaluations/scripts/make_cell.py)


# ===== Input =====

def read_sessions(root: str, stats: dict):
    """(session id, rows) in file order; a session whose rows are not contiguous stops the conversion."""
    import pyarrow.parquet as pq

    files = sorted(glob.glob(os.path.join(root, "*.parquet")))
    if not files:
        raise SystemExit(f"STOP: no *.parquet under {root}")
    seen, sid, rows = set(), None, []
    for path in files:
        stats["files"][os.path.basename(path)] = {"bytes": os.path.getsize(path), "sha256": sha256(path)}
        pf = pq.ParquetFile(path)
        for g in range(pf.metadata.num_row_groups):
            for row in pf.read_row_group(g, columns=COLUMNS).to_pylist():
                stats["rows"] += 1
                if row["session_id"] != sid:
                    if rows:
                        yield sid, rows
                    sid, rows = row["session_id"], []
                    if sid in seen:
                        raise SystemExit(f"STOP: the rows of session {sid} are not contiguous")
                    seen.add(sid)
                rows.append(row)
    if rows:
        yield sid, rows


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ===== Tokens and blocks =====

class ChatTokens:
    """Token ids of a message list as the chat template renders it, generation prompt included. The tokenizer matches
    its added tokens before anything else, so the text is split at them and each piece between them is encoded once
    per session (a call repeats its session's history); every verify_every-th call is encoded whole as a check."""

    def __init__(self, path: str, *, verify_every: int) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(path)
        self.backend = self.tok.backend_tokenizer
        self.added = {t.content: i for i, t in self.tok.added_tokens_decoder.items()}
        # Longest first: re takes the first alternative that matches, the tokenizer the longest.
        self.split = re.compile("(" + "|".join(map(re.escape, sorted(self.added, key=len, reverse=True))) + ")")
        self.template_sha256 = hashlib.sha256(self.tok.chat_template.encode()).hexdigest()
        self.verify_every = verify_every
        self.calls = self.verified = self.mismatches = 0
        self._pieces: dict = {}

    def new_session(self) -> None:
        self._pieces = {}

    def __call__(self, messages: list) -> list:
        text = self.tok.apply_chat_template([_clean(m) for m in messages], tokenize=False, add_generation_prompt=True)
        ids: list = []
        for i, piece in enumerate(self.split.split(text)):
            if i % 2:
                ids.append(self.added[piece])
            elif piece:
                got = self._pieces.get(piece)
                if got is None:
                    got = self._pieces[piece] = self.backend.encode(piece, add_special_tokens=False).ids
                ids.extend(got)
        if self.verify_every and self.calls % self.verify_every == 0:
            self.verified += 1
            self.mismatches += self.backend.encode(text, add_special_tokens=False).ids != ids
        self.calls += 1
        return ids


def _clean(message: dict) -> dict:
    return {k: v for k, v in message.items() if v is not None}


class BlockIds:
    """Chained block ids: a block's digest covers every token up to the block's end, and ids number the digests in
    order of first appearance, so equal ids mean equal prefixes across the whole trace."""

    def __init__(self) -> None:
        self._ids: dict = {}

    def __len__(self) -> int:
        return len(self._ids)

    @staticmethod
    def digests(tokens: list, *, reuse: list, reuse_tokens: int) -> list:
        """Digests of the full blocks of tokens; the first reuse_tokens // BLOCK_TOKENS are taken from reuse."""
        n = min(reuse_tokens // BLOCK_TOKENS, len(reuse))
        out = reuse[:n]
        prev = out[-1] if out else b""
        for i in range(n, len(tokens) // BLOCK_TOKENS):
            chunk = array("I", tokens[i * BLOCK_TOKENS:(i + 1) * BLOCK_TOKENS]).tobytes()
            prev = hashlib.blake2b(prev + chunk, digest_size=16).digest()
            out.append(prev)
        return out

    def ids(self, digests: list) -> list:
        return [self._ids.setdefault(d, len(self._ids)) for d in digests]


def common_tokens(a: list, b: list) -> int:
    """Length of the common prefix of two token lists."""
    n, i, step = min(len(a), len(b)), 0, 4096
    while i < n:
        j = min(n, i + step)
        if a[i:j] != b[i:j]:
            while a[i] == b[i]:
                i += 1
            return i
        i = j
    return n


# ===== Sessions =====

def message_parents(inputs: list) -> list:
    """Per call, the earlier call whose message list is the longest strict prefix of its own (the latest on ties)."""
    out = []
    for j, inp in enumerate(inputs):
        order = sorted(range(j), key=lambda i: (-len(inputs[i]), -i))
        out.append(next((i for i in order if len(inputs[i]) < len(inp) and inp[:len(inputs[i])] == inputs[i]), None))
    return out


def reply_keys(inputs: list, parents: list, *, stats: dict) -> list:
    """Per call, the key of its recorded reply, read from the new messages of its first child (null without one)."""
    keys: list = [None] * len(inputs)
    read = set()
    for j, i in enumerate(parents):
        if i is None or i in read:
            continue
        read.add(i)
        keys[i] = delta_key(inputs[j][len(inputs[i]):], stats=stats)
    stats["keys"]["no_child"] += len(inputs) - len(read)
    return keys


def delta_key(new_messages: list, *, stats: dict) -> str | None:
    """The key of the reply that opens new_messages; a rejected reply (absent) keeps the tool its error names."""
    replies = [m for m in new_messages if m["role"] == "assistant"]
    stats["keys"]["several_replies"] += len(replies) > 1
    if replies:
        call = recorded_call(replies[-1])
        if call is None:
            stats["keys"]["no_call"] += 1
            return None
        tool, args = call
        stats["keys"]["native_call" if replies[-1].get("tool_calls") else "text_call"] += 1
        command = args.get("command", args.get("cmd"))
        return hint_key(tool, command_word(command) if isinstance(command, str) else None)
    category = tool_category({"messages": new_messages})
    named = category.startswith("error/")
    stats["keys"]["rejected_tool_named" if named else f"rejected_{category}"] += 1
    return hint_key(category.split("/", 1)[1], None) if named else None


def recorded_call(message: dict) -> tuple | None:
    """(tool, args) of an assistant message's first tool call, native or written as text (as reply_keys.py)."""
    calls = message.get("tool_calls") or []
    if not calls:
        return text_call(message.get("content") or "")
    function = calls[0]["function"]
    try:
        args = json.loads(function["arguments"]) if function["arguments"] else {}
    except (json.JSONDecodeError, TypeError):
        args = {}
    return function["name"], args if isinstance(args, dict) else {}


def clean_wait(pre_gap: float) -> tuple:
    """(wait, timeout_s): a gap that ends within TIMEOUT_RESIDUAL_S past a multiple of TIMEOUT_S loses the multiple."""
    k = int(pre_gap // TIMEOUT_S)
    residual = pre_gap - k * TIMEOUT_S
    if k >= 1 and residual <= TIMEOUT_RESIDUAL_S:
        return residual, k * TIMEOUT_S
    return pre_gap, 0.0


def build_tree(session_id: str, rows: list, *, tokenize, blocks: BlockIds, dur_model: tuple, stats: dict) -> dict:
    """One session as a one-stream blocks tree; tokenize maps a message list to token ids."""
    inputs = [r["input"] for r in rows]
    parents = message_parents(inputs)
    keys = reply_keys(inputs, parents, stats=stats)
    a, b, c = dur_model
    reqs, past, prev_tokens, t, peak = [], [], [], 0.0, 0   # past: ([0, k], block digests) of the calls so far
    for k, row in enumerate(rows):
        tokens = tokenize(row["input"])
        shared = common_tokens(prev_tokens, tokens)
        digests = BlockIds.digests(tokens, reuse=past[-1][1] if past else [], reuse_tokens=shared)
        cands = past[-1:] + past[-RECENT - 1:-1] + ([past[parents[k]]] if parents[k] is not None else [])
        base, keep, new = delta(digests, cands)
        tail = len(tokens) - BLOCK_TOKENS * len(digests)
        wait, timeout = clean_wait(float(row["pre_gap"])) if k else (0.0, 0.0)
        if k:
            t += reqs[-1]["dur"] + wait
        out = max(1, int(row["output_length"]))
        extra = {"timeout_s": round(timeout, 3)} if timeout else {}
        reqs.append(request(t=t, dur=a + b * out + c * (BLOCK_TOKENS * len(new) + tail), deps=[[0, k - 1]] if k else [],
                            wait=wait, out=out, gap="tool" if k else None, key=keys[k], base=base, keep=keep,
                            new=blocks.ids(new), tail=tail, **extra))
        _pair_stats(stats, k=k, parent=parents[k], short=len(prev_tokens) - shared, timeout=timeout,
                    pre_gap=float(row["pre_gap"]))
        past.append(([0, k], digests))
        prev_tokens = tokens
        peak = max(peak, len(tokens) + out)
    stats["peak"][session_id] = peak
    source = session_id.split("__", 1)[0]
    models = sorted({r["model"] for r in rows})
    stats["sessions_with_several_models"] += len(models) > 1
    stats["sessions_with_restarts"] += any(p is None for p in parents[1:])
    midrun = any(m["role"] == "assistant" for m in inputs[0])
    stats["midrun_starts"] += midrun
    return {"kind": "tree", "tree": session_id, "source": SCOPE, "system": [source, rows[0]["model"]],
            "harness": source, "scope": SCOPE, "setup": 0, "midrun_start": midrun,
            "streams": [{"name": "main", "role": "main", "model": rows[0]["model"], "requests": reqs}]}


def _pair_stats(stats: dict, *, k: int, parent: int | None, short: int, timeout: float, pre_gap: float) -> None:
    """Counts per consecutive pair; short is how many of the predecessor's tokens the call does not repeat."""
    if not k:
        return
    p = stats["pairs"]
    if parent == k - 1:
        p["extends_predecessor"] += 1
        p["token_prefix_full" if short == 0 else ("token_prefix_short_le_4" if short <= 4 else
                                                  "token_prefix_short_gt_4")] += 1
    elif parent is None:
        p["restarts"] += 1
    else:
        p["extends_earlier_call"] += 1
    p["zero_gaps"] += pre_gap == 0.0
    if timeout:
        stats["timeouts"]["requests"] += 1
        stats["timeouts"]["seconds_removed"] += timeout
        stats["timeouts"]["by_removed_s"][str(int(timeout))] += 1


# ===== Durations =====

def fit_dur_model(path: str, *, max_context: int) -> dict:
    """Least squares of dur on (1, out, new tokens) over the requests of a blocks trace's trees within max_context."""
    B = read_header(path)["block_tokens"]
    xtx = [[0.0] * 3 for _ in range(3)]
    xty = [0.0] * 3
    n, sy, syy = 0, 0.0, 0.0
    for tree in iter_trees(path):
        reqs = [r for st in tree["streams"] for r in st["requests"]]
        if max(((r["keep"] + len(r["new"])) * B + int(r.get("tail") or 0) + r["out"]) for r in reqs) > max_context:
            continue
        for r in reqs:
            x, y = (1.0, float(r["out"]), float(len(r["new"]) * B + int(r.get("tail") or 0))), float(r["dur"])
            for i in range(3):
                xty[i] += x[i] * y
                for j in range(3):
                    xtx[i][j] += x[i] * x[j]
            n, sy, syy = n + 1, sy + y, syy + y * y
    coef = _solve(xtx, xty)
    sse = syy - 2 * sum(c * v for c, v in zip(coef, xty)) + sum(coef[i] * xtx[i][j] * coef[j]
                                                                  for i in range(3) for j in range(3))
    return {"a": coef[0], "b_per_out": coef[1], "c_per_new": coef[2], "r2": round(1 - sse / (syy - sy * sy / n), 4),
            "requests": n, "fit_trace": path, "fit_trace_sha256": sha256(path), "fit_max_context": max_context}


def _solve(m: list, v: list) -> list:
    """x with m x = v (Gaussian elimination with partial pivoting)."""
    n = len(v)
    a = [list(row) + [v[i]] for i, row in enumerate(m)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(a[r][c]))
        a[c], a[p] = a[p], a[c]
        for r in range(c + 1, n):
            f = a[r][c] / a[c][c]
            a[r] = [x - f * y for x, y in zip(a[r], a[c])]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (a[r][n] - sum(a[r][j] * x[j] for j in range(r + 1, n))) / a[r][r]
    return x


# ===== Conversion =====

def new_stats() -> dict:
    return {"files": {}, "rows": 0, "sessions": 0, "kept": 0, "dropped_over_max_context": [], "midrun_starts": 0,
            "sessions_with_restarts": 0, "sessions_with_several_models": 0, "peak": {},
            "pairs": collections.Counter(), "keys": collections.Counter(),
            "timeouts": {"requests": 0, "seconds_removed": 0.0, "by_removed_s": collections.Counter()},
            "subsets": collections.Counter(), "models": collections.Counter()}


def convert(args: argparse.Namespace, *, dur_model: dict) -> dict:
    stats = new_stats()
    tokenize = ChatTokens(args.tokenizer, verify_every=args.verify_every)
    blocks = BlockIds()
    coef = (dur_model["a"], dur_model["b_per_out"], dur_model["c_per_new"])

    def trees():
        for sid, rows in read_sessions(args.input, stats):
            if args.limit and stats["sessions"] >= args.limit:
                return
            stats["sessions"] += 1
            tokenize.new_session()
            tree = build_tree(sid, rows, tokenize=tokenize, blocks=blocks, dur_model=coef, stats=stats)
            if stats["peak"][sid] > args.max_context:
                stats["dropped_over_max_context"].append([sid, stats["peak"][sid]])
                continue
            stats["kept"] += 1
            stats["subsets"][tree["harness"]] += 1
            stats["models"][tree["system"][1]] += 1
            yield tree

    tok_json = os.path.join(args.tokenizer, "tokenizer.json")
    header = make_header(source=SCOPE, content="blocks", block_tokens=BLOCK_TOKENS, converter={
        "script": os.path.basename(__file__), "dataset": "huggingface.co/datasets/sammshen/lmcache-agentic-traces",
        "tokenizer": args.tokenizer, "tokenizer_json_sha256": sha256(tok_json) if os.path.exists(tok_json) else None,
        "chat_template_sha256": tokenize.template_sha256, "max_context": args.max_context, "limit": args.limit,
        "timeout": {"multiple_s": TIMEOUT_S, "residual_max_s": TIMEOUT_RESIDUAL_S, "rule": "dropped from the wait"},
        "dur_model": {k: v for k, v in dur_model.items()}, "created": time.strftime("%Y-%m-%d")})
    tmp = args.output[:-3] + ".part.gz" if args.output.endswith(".gz") else args.output + ".part"
    write_trace(tmp, header=header, trees=trees())
    os.replace(tmp, args.output)
    stats["tokenize"] = {"calls": tokenize.calls, "verified_whole": tokenize.verified,
                         "mismatches": tokenize.mismatches, "unique_blocks": len(blocks)}
    peaks = list(stats.pop("peak").values())
    stats["peak_within"] = {str(lim): sum(p <= lim for p in peaks) for lim in LIMITS}
    stats["peak_tokens"] = {"max": max(peaks, default=0), **quantiles(peaks)}
    return stats


def describe(path: str) -> dict:
    """Shape of the converted trace: sizes, waits, chained ids, and the prompt share earlier sessions already hold."""
    out = {"trees": 0, "requests": 0, "prompt_tokens": 0, "new_tokens": 0, "output_tokens": 0}
    waits, spans, timeouts = [], [], 0
    first_pos: dict = {}
    unchained = block_refs = cross_refs = 0
    before: set = set()
    for tree in iter_trees(path):
        s = tree_summary(tree, content="blocks", block_tokens=BLOCK_TOKENS)
        out["trees"] += 1
        for key in ("requests", "prompt_tokens", "output_tokens"):
            out[key] += s[key]
        spans.append(s["span_s"])
        reqs = tree["streams"][0]["requests"]
        for r in reqs:
            out["new_tokens"] += BLOCK_TOKENS * len(r["new"]) + r["tail"]
            unchained += sum(first_pos.setdefault(b, r["keep"] + i) != r["keep"] + i for i, b in enumerate(r["new"]))
            timeouts += "timeout_s" in r
        waits += [r["wait"] for r in reqs[1:]]
        for blocks in materialize_blocks(tree).values():
            block_refs += len(blocks)
            lo, hi = 0, len(blocks)
            while lo < hi:   # longest prefix whose last block an earlier session held (ids are chained)
                mid = (lo + hi + 1) // 2
                if blocks[mid - 1] in before:
                    lo = mid
                else:
                    hi = mid - 1
            cross_refs += lo
        before.update(b for r in reqs for b in r["new"])
    out["unchained_ids"] = unchained
    out["requests_with_timeout_removed"] = timeouts
    out["wait_s"] = {**quantiles(waits), "mean": round(sum(waits) / max(1, len(waits)), 3),
                     "max": max(waits, default=0.0)}
    out["waits_over"] = {f"{x}s": sum(w > x for w in waits) for x in (10, 60, 300)}
    out["span_s"] = {**quantiles(spans), "mean": round(sum(spans) / max(1, len(spans)), 1)}
    out["prompt_share_held_by_earlier_sessions"] = round(cross_refs / max(1, block_refs), 4)
    return out


def content_sha256(path: str) -> str:
    h = hashlib.sha256()
    with gzip.open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input", required=True, help="folder with the dataset's parquet shards")
    ap.add_argument("--tokenizer", required=True, help="model folder with tokenizer.json and the chat template")
    ap.add_argument("--output", required=True, help="program trace (.jsonl or .jsonl.gz); never overwritten")
    ap.add_argument("--max-context", type=int, default=131072, help="drop sessions with a call over this many tokens "
                                                                     "(prompt + output), as the replay's --max-context")
    ap.add_argument("--dur-fit", default=DUR_FIT, help="blocks trace whose recorded durations the dur model is fit to")
    ap.add_argument("--dur-model", default=None, help="A,B,C: dur = A + B x out + C x new tokens, instead of a fit")
    ap.add_argument("--verify-every", type=int, default=10, help="encode every Nth call whole too (0 = never)")
    ap.add_argument("--limit", type=int, default=0, help="convert the first N sessions only (0 = all)")
    args = ap.parse_args()
    if os.path.exists(args.output):
        raise SystemExit(f"STOP: {args.output} exists; converted traces are inputs that runs pin, never overwritten")
    if args.dur_model:
        a, b, c = (float(x) for x in args.dur_model.split(","))
        dur_model = {"a": a, "b_per_out": b, "c_per_new": c, "fit_trace": None}
    else:
        dur_model = fit_dur_model(args.dur_fit, max_context=DUR_FIT_MAX_CONTEXT)
    t0 = time.time()
    stats = convert(args, dur_model=dur_model)
    stats["dur_model"] = dur_model
    stats["converted"] = describe(args.output)
    stats["out_sha256"], stats["out_content_sha256"] = sha256(args.output), content_sha256(args.output)
    stats["seconds"] = round(time.time() - t0)
    with open(args.output + ".stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))
    if stats["tokenize"]["mismatches"] or stats["converted"]["unchained_ids"]:
        print("STOP: piecewise tokens differ from whole-text tokens, or a block id sits at two positions",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
