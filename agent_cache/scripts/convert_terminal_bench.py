"""Convert Terminal-Bench 2.0 leaderboard runs of the Terminus-2 agent to a program trace with blocks.

  python3 -I convert_terminal_bench.py --run LABEL=DIR [--run ...] --tokenizer DIR \
      --output terminal_bench.programs.jsonl.gz [--max-context 131072] [--dur-fit TRACE | --dur-model A,B,C]
      [--verify-every 10] [--limit N]

Input: huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard (Apache-2.0). DIR is a submission's job
folder, submissions/terminal-bench/2.0/Terminus2__<model>/<job>/, holding per trial agent/trajectory.json (the steps,
ATIF v1.5) and result.json, the only two files read; LABEL names the model in session ids. A submission is 89 tasks
x 5 trials. Needs transformers, no GPU.

Terminus-2 keeps one chat: the task prompt, then per model reply the reply and the terminal output as the next user
message. A step holds the reply parsed ("Analysis: ...\\nPlan: ..." and the commands as tool calls) and that next
message, so a call's messages are rebuilt: the reply is written back as the JSON object the agent asks for (analysis,
plan, commands, task_complete), or kept as recorded where it did not parse. Reasoning is not resent (the agent's
default, and Qwen3's template drops it).

Terminus-2 stamps a step once its commands have run and the screen is read, and result.json lists each call's latency,
so a step's timestamp minus its call's latency minus the previous step's timestamp (the task prompt's for the first) is
its commands' run time, including the wait the model asked for. That run time is the wait between the step's reply and
the next call, so it is the next call's wait: the first call waits 0, and the last step's run time, after which the
session ends, is dropped. A trial cut at the time limit has one latency more than steps, the unrecorded last reply's.
out is the recorded completion tokens. key is the reply's first command: bash_command and the first word of its
keystrokes. Dropped, and counted: a trial whose files are missing or broken, one that summarized its context (the chat
restarts), one whose latencies do not match its steps, and one with a negative run time. chat_calls.py turns the calls
into the trace.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python3 -I leaves the script's folder off sys.path
import chat_calls  # noqa: E402
from convert_lmcache_programs import ChatTokens  # noqa: E402
from gap_hints import command_word  # noqa: E402
from program_trace import hint_key  # noqa: E402

AGENT = "terminus-2"
SCOPE = "terminal-bench"
COMMAND, COMPLETE = "bash_command", "mark_task_complete"
# Arbitrary: clock noise between a step's timestamp and its latency; a wait below it marks a misaligned trial.
NEGATIVE_WAIT_S = -0.5
DROPS = ("unreadable", "no_reply", "other_step_sources", "summarized", "latency_count", "negative_wait")


# ===== Input =====

def parse_runs(specs: list) -> list:
    """[(label, folder)] from LABEL=DIR arguments."""
    out = []
    for spec in specs:
        label, sep, path = spec.partition("=")
        if not sep or not label or not os.path.isdir(path):
            raise SystemExit(f"STOP: --run {spec}: expected LABEL=DIR with an existing folder")
        out.append((label, path))
    if len({label for label, _ in out}) != len(out):
        raise SystemExit("STOP: --run labels must differ; they lead the session ids")
    return out


def trial_folders(root: str) -> list:
    """The trial folders under root that hold agent/trajectory.json, by name."""
    found = glob.glob(os.path.join(root, "**", "agent", "trajectory.json"), recursive=True)
    return sorted((os.path.dirname(os.path.dirname(p)) for p in found), key=os.path.basename)


def _load(path: str, *, digest) -> dict | None:
    """The JSON object of a file, or None when it is missing or is not one (a partial download); digest takes its
    name and bytes, so a run's files_sha256 says whether two machines read the same files."""
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError:
        return None
    digest.update(os.path.join(*path.split(os.sep)[-3:]).encode() + b"\0" + hashlib.sha256(raw).digest())
    try:
        data = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


# ===== Steps to calls =====

def _ts(stamp: str) -> float:
    return dt.datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


def reply_text(step: dict) -> str:
    """The reply as the chat holds it: the JSON object of a parsed step, the recorded text of one that did not parse."""
    calls = step.get("tool_calls") or []
    message = step.get("message") or ""
    if not calls:
        return message
    head, sep, plan = message.partition("\nPlan: ")
    body: dict = {}
    if head.startswith("Analysis: "):
        body["analysis"] = head[len("Analysis: "):]
    elif head.startswith("Plan: "):
        body["plan"] = head[len("Plan: "):]
    if sep:
        body["plan"] = plan
    body["commands"] = [{"keystrokes": c["arguments"].get("keystrokes"), "duration": c["arguments"].get("duration")}
                        for c in calls if c["function_name"] == COMMAND]
    if any(c["function_name"] == COMPLETE for c in calls):
        body["task_complete"] = True
    return json.dumps(body, indent=2, ensure_ascii=False)


def step_key(step: dict) -> str | None:
    """The hint key of a step's first tool call: bash_command and the first word of its keystrokes."""
    calls = step.get("tool_calls") or []
    if not calls:
        return None
    keystrokes = calls[0]["arguments"].get("keystrokes")
    return hint_key(calls[0]["function_name"], command_word(keystrokes) if isinstance(keystrokes, str) else None)


def waits_of(steps: list, *, start_s: float, latencies_s: list) -> list | None:
    """Per agent step the wait before its call: 0 for the first, then the previous step's command run time; None when
    a run time is negative. start_s is the task prompt's timestamp, when the first call was sent."""
    stamps = [_ts(s["timestamp"]) for s in steps]
    runs = [stamps[i] - latencies_s[i] - (stamps[i - 1] if i else start_s) for i in range(len(steps))]
    return None if min(runs) < NEGATIVE_WAIT_S else [0.0] + [max(0.0, r) for r in runs[:-1]]


def trial_calls(*, trajectory: dict, result: dict, count_tokens, stats: dict) -> tuple:
    """(calls, None) of one trial, or (None, the reason it is dropped)."""
    steps = trajectory["steps"]
    agent = steps[1:]
    if not agent:
        return None, "no_reply"
    if steps[0].get("source") != "user" or any(s.get("source") != "agent" for s in agent):
        return None, "other_step_sources"
    meta = (result.get("agent_result") or {}).get("metadata") or {}
    if meta.get("summarization_count"):
        return None, "summarized"
    latencies_s = [x / 1000.0 for x in meta.get("api_request_times_msec") or []]
    if len(latencies_s) not in (len(agent), len(agent) + 1):
        return None, "latency_count"
    waits = waits_of(agent, start_s=_ts(steps[0]["timestamp"]), latencies_s=latencies_s)
    if waits is None:
        return None, "negative_wait"
    recorded = [int((s.get("metrics") or {}).get("prompt_tokens") or 0) for s in agent]
    usable = all(b >= a > 0 for a, b in zip(recorded, recorded[1:]))   # some providers report partial prompt counts
    messages, calls = [{"role": "user", "content": steps[0].get("message") or ""}], []
    for step, wait, rec in zip(agent, waits, recorded):
        text = reply_text(step)
        out = int((step.get("metrics") or {}).get("completion_tokens") or 0)
        stats["out_recorded" if out else "out_from_text"] += 1
        calls.append({"messages": list(messages), "wait": wait, "key": step_key(step),
                      "out": out or count_tokens((step.get("reasoning_content") or "") + text),
                      "rec_prompt": rec if usable else 0})
        results = (step.get("observation") or {}).get("results") or []
        messages += [{"role": "assistant", "content": text},
                     {"role": "user", "content": "\n".join(r.get("content") or "" for r in results)}]
    return calls, None


def sessions_of(runs: list, *, count_tokens, stats: dict):
    """The sessions of the runs, in the order given; stats gains the per-run counts."""
    for label, root in runs:
        mine = stats["runs"][label] = {"path": root, "trials": 0, "kept": 0, **{k: 0 for k in DROPS}}
        digest = hashlib.sha256()
        for folder in trial_folders(root):
            mine["trials"] += 1
            trajectory = _load(os.path.join(folder, "agent", "trajectory.json"), digest=digest)
            result = _load(os.path.join(folder, "result.json"), digest=digest)
            calls, dropped = (None, "unreadable") if trajectory is None or result is None else trial_calls(
                trajectory=trajectory, result=result, count_tokens=count_tokens, stats=stats)
            if calls is None:
                mine[dropped] += 1
                continue
            mine["kept"] += 1
            yield {"id": f"{label}__{os.path.basename(folder)}", "group": label, "harness": SCOPE, "agent": AGENT,
                   "model": label, "calls": calls}
        mine["files_sha256"] = digest.hexdigest()


def new_stats() -> dict:
    return {**chat_calls.new_stats(), "runs": {}, "out_recorded": 0, "out_from_text": 0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=DIR",
                    help="a submission's job folder with <trial>/agent/trajectory.json and <trial>/result.json; "
                         "LABEL names the model in session ids")
    chat_calls.add_arguments(ap)
    args = ap.parse_args()
    runs = parse_runs(args.run)
    stats = new_stats()
    tokenize = ChatTokens(args.tokenizer, verify_every=args.verify_every)

    def count_tokens(text: str) -> int:
        return len(tokenize.backend.encode(text, add_special_tokens=False).ids)

    converter = {"script": os.path.basename(__file__),
                 "dataset": "huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard",
                 "benchmark": "terminal-bench 2.0", "agent": AGENT, "runs": [label for label, _ in runs]}
    sessions = sessions_of(runs, count_tokens=count_tokens, stats=stats)
    return chat_calls.run(args, tokenize=tokenize, sessions=sessions, scope=SCOPE, converter=converter, stats=stats)


if __name__ == "__main__":
    sys.exit(main())
