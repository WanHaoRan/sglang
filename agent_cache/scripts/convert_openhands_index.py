"""Convert OpenHands Index run archives (OpenHands on GAIA and its other benchmarks) to a program trace with blocks.

  python3 -I convert_openhands_index.py --archive LABEL=results.tar.gz [--archive ...] --benchmark gaia \
      --tokenizer DIR --output openhands_gaia.programs.jsonl.gz [--max-context 131072]
      [--dur-fit TRACE | --dur-model A,B,C] [--verify-every 10] [--limit N]

Input: the "full_archive" of a run in github.com/OpenHands/openhands-index-results (results/<model>/scores.json), e.g.
https://results.eval.all-hands.dev/gaia/<run>/results.tar.gz; LABEL names the model in session ids. No licence is
stated on the archives. Each output.critic_attempt_N.jsonl in an archive is a fresh run of every task (output.jsonl
repeats the last one and is read only when there are none); a line is one session with its events. Nothing from an
archive is extracted or executed. Needs transformers, no GPU.

A session's calls are rebuilt from its events as the OpenHands SDK sends them: the system prompt, the task, then per
model reply an assistant message (its text and tool calls) and a tool message per result or error. A reply is the
events that share an llm_response_id. What the events do not hold, or the served model would not see:
- tool parameter schemas are not recorded, so the system message ends with the tools' names and descriptions only
  (on MiniMax-M2.5's GAIA runs the first prompt comes to 6.8K tokens against 11.8K recorded);
- a tool result over 50,000 characters is clipped to its head and tail around the SDK's notice, as the SDK does
  (Message._maybe_truncate_tool_text; the event keeps the full text);
- reasoning is not resent (the recorded prompts of MiniMax-M2.5 grow without it, and Qwen3's template drops it);
- images are dropped, as the SDK does for a model without vision.

wait is the time from a reply's first event to the last result or message before the next reply (the request is sent
0.08 s later at the median, where a latency is recorded). out is the recorded completion tokens; a run records usage
for part of its sessions only (a third of MiniMax-M2.5's on GAIA), and elsewhere it is the token count of the reply's
reasoning, text and tool calls (ratio to the recorded count there: median 1.00, p10 0.90, p90 1.13). key is the
reply's first tool call: the tool and the first word of its command, as gap_hints.reply_key. chat_calls.py turns the
calls into the trace.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import re
import sys
import tarfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python3 -I leaves the script's folder off sys.path
import chat_calls  # noqa: E402
from convert_lmcache_programs import ChatTokens, sha256  # noqa: E402
from gap_hints import command_word  # noqa: E402
from program_trace import hint_key  # noqa: E402

AGENT = "openhands"
ATTEMPT_FILE = re.compile(r"(?:^|/)output\.critic_attempt_(\d+)\.jsonl$")
LAST_FILE = re.compile(r"(?:^|/)output\.jsonl$")
# openhands-sdk utils/truncate.py: DEFAULT_TEXT_CONTENT_LIMIT and DEFAULT_TRUNCATE_NOTICE (v1.11.3 and main agree).
TOOL_TEXT_LIMIT = 50_000
TRUNCATE_NOTICE = ("<response clipped><NOTE>Due to the max output limit, only part of the full "
                   "response has been shown to you.</NOTE>")
REWRITES = ("Condensation", "CondensationRequest", "CondensationSummaryEvent")   # events that rewrite the context
IGNORED = ("ConversationStateUpdateEvent", "PauseEvent")


# ===== Input =====

def parse_archives(specs: list) -> list:
    """[(label, path)] from LABEL=PATH arguments."""
    out = []
    for spec in specs:
        label, sep, path = spec.partition("=")
        if not sep or not label or not os.path.exists(path):
            raise SystemExit(f"STOP: --archive {spec}: expected LABEL=PATH with an existing file")
        out.append((label, path))
    if len({label for label, _ in out}) != len(out):
        raise SystemExit("STOP: --archive labels must differ; they lead the session ids")
    return out


def record_files(path: str) -> list:
    """The member names of an archive to read, in order: every attempt file, or output.jsonl without any."""
    with tarfile.open(path, "r:*") as tar:
        names = [m.name for m in tar if m.isfile()]
    attempts = sorted((n for n in names if ATTEMPT_FILE.search(n)), key=lambda n: int(ATTEMPT_FILE.search(n).group(1)))
    return attempts or sorted(n for n in names if LAST_FILE.search(n))


def read_records(path: str, *, stats: dict):
    """(attempt number, record) of every session line of an archive, or of a plain .jsonl file."""
    if path.endswith(".jsonl"):
        with open(path, "rb") as f:
            for line in f:
                if line.strip():
                    yield 0, json.loads(line)
        return
    members = record_files(path)
    stats["members"] = members
    if not members:
        raise SystemExit(f"STOP: {path} holds no output.critic_attempt_N.jsonl and no output.jsonl")
    with tarfile.open(path, "r:*") as tar:
        for name in members:
            m = ATTEMPT_FILE.search(name)
            with tar.extractfile(name) as f:
                for line in f:
                    if line.strip():
                        yield int(m.group(1)) if m else 0, json.loads(line)


# ===== Events to calls =====

def _ts(stamp: str) -> float:
    return dt.datetime.fromisoformat(stamp.replace("Z", "+00:00")).replace(tzinfo=dt.timezone.utc).timestamp()


def content_text(content: list | None, *, stats: dict) -> str:
    """The text items of an event's content, joined as the SDK's string serializer does; images are dropped."""
    items = content or []
    stats["images_dropped"] += sum(c.get("type") == "image" for c in items)
    return "\n".join(c.get("text") or "" for c in items if c.get("type") == "text")


def clip_tool_text(text: str, *, stats: dict) -> str:
    """openhands-sdk maybe_truncate(text, 50_000): the head and the tail around the notice."""
    if len(text) <= TOOL_TEXT_LIMIT:
        return text
    stats["tool_results_clipped"] += 1
    room = TOOL_TEXT_LIMIT - len(TRUNCATE_NOTICE)
    head = room // 2 + room % 2
    tail = room - head
    return text[:head] + TRUNCATE_NOTICE + text[-tail:]


def system_message(event: dict) -> dict:
    """The system prompt followed by the tools' names and descriptions (their parameter schemas are not recorded)."""
    tools = "\n".join(json.dumps({"type": "function", "function": {"name": t.get("title") or t.get("name"),
                                                                    "description": t.get("description")}},
                                 ensure_ascii=False) for t in event.get("tools") or [])
    return {"role": "system", "content": f"{event['system_prompt']['text']}\n\n# Tools\n<tools>\n{tools}\n</tools>"}


def reply_parts(event: dict, *, stats: dict) -> tuple:
    """(text, reasoning, tool call or None) of an ActionEvent or an agent MessageEvent."""
    if event["kind"] == "ActionEvent":
        call = event["tool_call"]
        return (content_text(event.get("thought"), stats=stats), event.get("reasoning_content") or "",
                {"type": "function", "function": {"name": call["name"], "arguments": call["arguments"]}})
    message = event["llm_message"]
    return content_text(message.get("content"), stats=stats), message.get("reasoning_content") or "", None


def call_key(call: dict | None) -> str | None:
    """The hint key of a recorded tool call: the tool and the first word of its command."""
    if call is None:
        return None
    try:
        args = json.loads(call["function"]["arguments"] or "{}")
    except (json.JSONDecodeError, TypeError):
        args = {}
    command = args.get("command", args.get("cmd")) if isinstance(args, dict) else None
    return hint_key(call["function"]["name"], command_word(command) if isinstance(command, str) else None)


def session_calls(events: list, *, usage: dict, count_tokens, stats: dict) -> list | None:
    """The model calls of one session, or None when an event rewrites its context (a condensation)."""
    messages, calls, reply_id, ready = [], [], None, None   # ready: when the last prompt input landed
    for e in events:
        kind = e.get("kind")
        if kind in REWRITES:
            return None
        if kind == "SystemPromptEvent":
            messages.append(system_message(e))
        elif kind == "MessageEvent" and e.get("source") == "user":
            text = content_text(e["llm_message"].get("content"), stats=stats)
            extended = content_text(e.get("extended_content"), stats=stats)
            messages.append({"role": "user", "content": f"{text}\n{extended}" if extended else text})
            ready = _ts(e["timestamp"])
        elif kind in ("ActionEvent", "MessageEvent") and e.get("llm_response_id"):
            text, reasoning, call = reply_parts(e, stats=stats)
            if e["llm_response_id"] != reply_id:
                reply_id = e["llm_response_id"]
                calls.append(_new_call(messages, calls=calls, event=e, ready=ready, call=call))
                calls[-1]["reply_text"] = (f"<think>\n{reasoning}\n</think>\n\n" if reasoning else "") + text
                messages.append({"role": "assistant", "content": text, "tool_calls": [call] if call else None})
            elif call:   # a further tool call of the same reply
                reply = next(m for m in reversed(messages) if m["role"] == "assistant")
                reply["tool_calls"] = (reply["tool_calls"] or []) + [call]
            if call:
                calls[-1]["reply_text"] += json.dumps(call["function"], ensure_ascii=False)
        elif kind in ("ObservationEvent", "AgentErrorEvent"):
            text = (content_text((e.get("observation") or {}).get("content"), stats=stats)
                    if kind == "ObservationEvent" else e.get("error") or "")
            messages.append({"role": "tool", "content": clip_tool_text(text, stats=stats),
                             "tool_call_id": e.get("tool_call_id")})
            ready = _ts(e["timestamp"])
        elif kind not in IGNORED:
            stats["other_event_kinds"][str(kind)] += 1
    return [_finish_call(c, usage=usage, count_tokens=count_tokens, stats=stats) for c in calls]


def _new_call(messages: list, *, calls: list, event: dict, ready: float | None, call: dict | None) -> dict:
    """The call whose reply opens with event: its prompt is the messages so far."""
    replied = _ts(event["timestamp"])
    wait = max(0.0, ready - calls[-1]["replied"]) if calls and ready is not None else 0.0
    return {"messages": list(messages), "wait": wait, "key": call_key(call), "replied": replied,
            "reply_id": event["llm_response_id"]}


def _finish_call(call: dict, *, usage: dict, count_tokens, stats: dict) -> dict:
    """The call as chat_calls takes it: out from the usage when it has the reply, else from the reply's text."""
    used = usage.get(call["reply_id"]) or {}
    recorded = int(used.get("completion_tokens") or 0)
    stats["out_recorded" if recorded else "out_from_text"] += 1
    return {"messages": call["messages"], "wait": call["wait"], "key": call["key"],
            "out": recorded or count_tokens(call["reply_text"]), "rec_prompt": int(used.get("prompt_tokens") or 0)}


def sessions_of(archives: list, *, benchmark: str, count_tokens, stats: dict):
    """The sessions of the archives, in the order given; stats gains the per-archive counts."""
    for label, path in archives:
        mine = stats["archives"][label] = {"path": path, "bytes": os.path.getsize(path), "sha256": sha256(path),
                                            **{k: 0 for k in ("records", "no_reply", "context_rewritten", "kept")}}
        for attempt, record in read_records(path, stats=mine):
            mine["records"] += 1
            usage = {u["response_id"]: u for u in (record.get("metrics") or {}).get("token_usages") or []}
            calls = session_calls(record.get("history") or [], usage=usage, count_tokens=count_tokens, stats=stats)
            if not calls:
                mine["context_rewritten" if calls is None else "no_reply"] += 1
                continue
            mine["kept"] += 1
            yield {"id": f"{label}__{record['instance_id']}__a{attempt}", "group": label, "harness": benchmark,
                   "agent": AGENT, "model": label, "calls": calls}


def new_stats() -> dict:
    return {**chat_calls.new_stats(), "archives": {}, "images_dropped": 0, "tool_results_clipped": 0,
            "out_recorded": 0, "out_from_text": 0, "other_event_kinds": collections.Counter()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--archive", action="append", required=True, metavar="LABEL=PATH",
                    help="a run's results.tar.gz (or one of its .jsonl files); LABEL names the model in session ids")
    ap.add_argument("--benchmark", default="gaia", help="the benchmark the archives ran: the trees' harness")
    chat_calls.add_arguments(ap)
    args = ap.parse_args()
    archives = parse_archives(args.archive)
    stats = new_stats()
    tokenize = ChatTokens(args.tokenizer, verify_every=args.verify_every)

    def count_tokens(text: str) -> int:
        return len(tokenize.backend.encode(text, add_special_tokens=False).ids)

    converter = {"script": os.path.basename(__file__), "dataset": "github.com/OpenHands/openhands-index-results",
                 "benchmark": args.benchmark, "agent": AGENT, "archives": [label for label, _ in archives],
                 "tool_text_limit_chars": TOOL_TEXT_LIMIT}
    sessions = sessions_of(archives, benchmark=args.benchmark, count_tokens=count_tokens, stats=stats)
    return chat_calls.run(args, tokenize=tokenize, sessions=sessions, scope=f"{AGENT}-{args.benchmark}",
                          converter=converter, stats=stats)


if __name__ == "__main__":
    sys.exit(main())
