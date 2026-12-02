"""Tests of convert_copilot2026.py on synthetic sessions in the release's schema; no dataset, no GPU.

  cd agent_cache/scripts && python3 -m unittest test_convert_copilot2026 -v
"""
from __future__ import annotations

import calendar
import gzip
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from collections import Counter

import convert_copilot2026 as cc
import program_trace as pt

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "convert_copilot2026.py")
BASE = calendar.timegm((2026, 6, 3, 10, 0, 0))


def ts(sec: float) -> str:
    """The release's end-time format, sec seconds after 2026-06-03T10:00:00Z."""
    whole = int(sec)
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(BASE + whole)) + f".{round((sec - whole) * 1e9):09d}Z"


def call(start, dur, prompt, out, *, init="agent", cached=0, model="Model A", result="Success", history=0):
    """One llm_calls record; the timestamp is the call's END, as in the release."""
    tok = ({"total": prompt + out, "prompt": prompt, "completion": out, "cached": cached,
            "cached_pct": 100.0 * cached / prompt} if prompt is not None else
           {"total": None, "prompt": None, "completion": None, "cached": None, "cached_pct": None})
    meta = [{"type": "System", "role": "system", "sequenceId": 0, "token_len": 10},
            {"type": "History", "role": "user", "sequenceId": 1, "token_len": history}]
    return {"message_id": "m", "timestamp": ts(start + dur), "duration_ms": dur * 1000.0, "initiator_type": init,
            "model": model, "result": result, "status_code": "OK", "tokens": tok, "message_metadata": meta}


def batch(start, dur, calls):
    return {"timestamp": ts(start + dur), "duration_ms": dur * 1000.0, "auto_continue": True, "result": "Success",
            "request_id": "m",
            "function_calls": [{"name": n, "status": 1, "duration_ms": d * 1000.0} for n, d in calls]}


def session_a(sid="a" * 32):
    """Three user turns: a tool loop, think time, a cancelled call, a turn whose user call failed."""
    turn0 = {"turn_id": "t0", "llm_calls": [
        call(0.0, 10.0, 1000, 50, init="user"),
        call(10.6, 0.3, None, None, model=cc.TOOL_MODEL),                       # instant apply inside the batch
        call(11.2, 4.0, 1100, 30, cached=1000),
        call(15.5, 0.5, None, None, result="UserCancel"),
    ], "tool_batches": [batch(10.5, 0.5, [("get_file", 0.2), ("run_build", 0.4)])]}
    turn1 = {"turn_id": "t1", "llm_calls": [
        call(75.2, 5.0, 1200, 40, init="user", cached=1024),                    # 60 s of think time, warm
        call(81.5, 2.0, 1150, 20, cached=0),                                    # shrinks; a warm miss
    ], "tool_batches": [batch(80.5, 0.5, [("get_errors", 0.5)])]}
    turn2 = {"turn_id": "t2", "llm_calls": [
        call(490.0, 1.0, None, None, init="user", result="Failure"),
        call(500.0, 3.0, 1300, 60, cached=1200),                                # cold: over 300 s
    ], "tool_batches": []}
    return {"session_id": sid, "date": "2026-06-03", "turns": [turn0, turn1, turn2]}


def two_turns(sid, *, prompt=500, overlap=False):
    t1_start = 5.0 if overlap else 40.0   # the overlap case starts 7 s before the first call ends
    return {"session_id": sid, "date": "2026-06-03", "turns": [
        {"turn_id": "x", "llm_calls": [call(0.0, 12.0, prompt, 10, init="user")], "tool_batches": []},
        {"turn_id": "y", "llm_calls": [call(t1_start, 2.0, prompt + 100, 10, init="user")], "tool_batches": []}]}


def convert_one(session, rule="lengths"):
    counts = Counter()
    calls, batches = cc.session_calls(session, counts)
    reason = cc.check_session(calls, min_turns=2, overlap_s=1.0, max_context=131072)
    tree = cc.build_tree(session, calls=calls, batches=batches, rule=rule) if reason == "ok" else None
    return tree, reason, counts


class SessionTest(unittest.TestCase):
    def test_end_timestamps_waits_drops_and_gaps(self):
        tree, reason, counts = convert_one(session_a())
        self.assertEqual(reason, "ok")
        pt.check_tree(tree, content="lengths")
        reqs = tree["streams"][0]["requests"]
        self.assertEqual(len(reqs), 5)   # the tool-model call and the two null-token calls are dropped
        self.assertEqual(counts["dropped_tool_model"], 1)
        self.assertEqual(counts["dropped_null_tokens:UserCancel"] + counts["dropped_null_tokens:Failure"], 2)
        self.assertEqual([r["t"] for r in reqs], [0.0, 11.2, 75.2, 81.5, 500.0])
        self.assertEqual([r["dur"] for r in reqs], [10.0, 4.0, 5.0, 2.0, 3.0])
        self.assertEqual([r["wait"] for r in reqs], [0.0, 1.2, 60.0, 1.3, 416.5])
        self.assertEqual([r["deps"] for r in reqs], [[], [[0, 0]], [[0, 1]], [[0, 2]], [[0, 3]]])
        # the last turn's user call failed: its first kept call is agent-initiated but still opens a user turn
        self.assertEqual([r["gap"] for r in reqs], [None, "tool", "user", "tool", "user"])
        self.assertEqual([r["out"] for r in reqs], [50, 30, 40, 20, 60])
        self.assertEqual([r["cached"] for r in reqs], [0, 1000, 1024, 0, 1200])
        self.assertEqual((tree["turns"], tree["resumed"], tree["first_init"]), (3, False, "user"))
        self.assertEqual(tree["system"], [cc.HARNESS, "Model A"])

    def test_lengths_prefix_is_the_context_as_far_as_the_prompt_reaches(self):
        reqs = convert_one(session_a())[0]["streams"][0]["requests"]
        self.assertEqual([r["prefix"] for r in reqs], [0, 1050, 1130, 1150, 1170])
        self.assertEqual([r["prefix"] + r["append"] for r in reqs], [1000, 1100, 1200, 1150, 1300])

    def test_warm_prefix_takes_warm_hits_only(self):
        reqs = convert_one(session_a(), rule="warm")[0]["streams"][0]["requests"]
        # request 1: warm hit 1000; 2: warm hit 1024; 3: a warm miss keeps the lengths rule; 4: cold, lengths
        self.assertEqual([r["prefix"] for r in reqs], [0, 1000, 1024, 1150, 1170])
        self.assertEqual([r["prefix"] + r["append"] for r in reqs], [1000, 1100, 1200, 1150, 1300])

    def test_key_is_the_longest_function_call_before_the_next_request(self):
        reqs = convert_one(session_a())[0]["streams"][0]["requests"]
        self.assertEqual([r["key"] for r in reqs], ["run_build", None, "get_errors", None, None])

    def test_eligibility(self):
        self.assertEqual(convert_one(two_turns("b" * 32))[1], "ok")
        self.assertEqual(convert_one(two_turns("c" * 32, overlap=True))[1], "overlap")
        self.assertEqual(convert_one(two_turns("d" * 32, prompt=131000))[1], "over_context")
        single = two_turns("e" * 32)
        single["turns"] = single["turns"][:1]
        self.assertEqual(convert_one(single)[1], "single_turn")
        empty = two_turns("f" * 32)
        for t in empty["turns"]:
            t["llm_calls"] = [call(0.0, 1.0, None, None, result="Failure")]
        self.assertEqual(convert_one(empty)[1], "no_requests")

    def test_resumed_and_timestamps(self):
        s = two_turns("g" * 32)
        s["turns"][0]["llm_calls"][0]["message_metadata"][1]["token_len"] = 4000
        self.assertTrue(convert_one(s)[0]["resumed"])
        self.assertEqual(cc.epoch("2026-06-03T10:00:01.250000000Z") - cc.epoch("2026-06-03T10:00:00Z"), 1.25)
        with self.assertRaises(ValueError):
            cc.epoch("2026-06-03 10:00:00")

    def test_length_prompts_rebuild_the_recorded_prompts(self):
        tree = convert_one(session_a())[0]
        prompts = pt.LengthPrompts(tree, synth=pt.TokenSynth(), play_tag="0")
        for k, r in enumerate(tree["streams"][0]["requests"]):
            if k:
                self.assertEqual(prompts.held(0, r), r["prefix"])   # the context always reaches the prefix
            _, n, _, _ = prompts.prompt(0, k)
            self.assertEqual(n, r["prefix"] + r["append"])
            prompts.commit(0, list(range(r["out"])))


class EndToEndTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        part = os.path.join(self.tmp.name, "in", "date=2026-06-03")
        os.makedirs(part)
        self.eligible = [f"{i:032x}" for i in range(40)]
        sessions = [two_turns(sid) for sid in self.eligible]
        sessions += [two_turns("c" * 32, overlap=True), two_turns("d" * 32, prompt=131000)]
        single = two_turns("e" * 32)
        single["turns"] = single["turns"][:1]
        sessions.append(single)
        with gzip.open(os.path.join(part, "shard-0000.jsonl.gz"), "wt") as f:
            for s in sessions:
                f.write(json.dumps(s) + "\n")

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, out, *extra):
        cmd = [sys.executable, "-I", SCRIPT, "--input", os.path.join(self.tmp.name, "in"), "--output", out,
               "--sessions", "10", "--prefilter", "1", "--workers", "1", *extra]
        return subprocess.run(cmd, capture_output=True, text=True)

    def test_seeded_uniform_selection_and_no_overwrite(self):
        out = os.path.join(self.tmp.name, "a.programs.jsonl.gz")
        res = self.run_cli(out)
        self.assertEqual(res.returncode, 0, res.stderr)
        with open(out + ".stats.json") as f:
            stats = json.load(f)
        self.assertEqual(stats["sessions"]["eligible"], 40)
        self.assertEqual(stats["sessions"]["not_eligible"], {"over_context": 1, "overlap": 1, "single_turn": 1})
        self.assertEqual(pt.read_header(out)["source"], cc.SOURCE)
        ids = [t["tree"] for t in pt.iter_trees(out)]
        want = sorted(self.eligible, key=lambda sid: cc.select_key(0, "2026-06-03", sid))[:10]
        self.assertEqual(ids, want)   # the 10 smallest keys, in key order
        self.assertEqual(stats["converted"]["trees"], 10)
        again = os.path.join(self.tmp.name, "b.programs.jsonl.gz")
        self.assertEqual(self.run_cli(again).returncode, 0)
        self.assertEqual([t for t in pt.iter_trees(again)], [t for t in pt.iter_trees(out)])
        other = os.path.join(self.tmp.name, "c.programs.jsonl.gz")
        self.assertEqual(self.run_cli(other, "--seed", "1").returncode, 0)
        self.assertNotEqual({t["tree"] for t in pt.iter_trees(other)}, set(ids))
        res = self.run_cli(out)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("never overwritten", res.stdout + res.stderr)


if __name__ == "__main__":
    unittest.main()
