"""Tests of convert_terminal_bench.py on synthetic trials; no GPU, no dataset, no tokenizer.

  cd agent_cache/scripts && python3 -m unittest test_convert_terminal_bench -v
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest

import convert_terminal_bench as ctb


def stamp(seconds: float) -> str:
    return f"2026-02-17T19:{int(seconds // 60):02d}:{seconds % 60:09.6f}+00:00"


def step(at: float, *, analysis: str = "a", plan: str = "p", commands: list | None = None, complete: bool = False,
         screen: str = "New Terminal Output:\n$", prompt_tokens: int = 0, out: int = 9, message: str | None = None,
         reasoning: str | None = None) -> dict:
    """An agent step stamped at `at`, once its commands have run; commands are (keystrokes, duration) pairs."""
    calls = [{"tool_call_id": f"c{i}", "function_name": "bash_command",
              "arguments": {"keystrokes": k, "duration": d}} for i, (k, d) in enumerate(commands or [])]
    if complete:
        calls.append({"tool_call_id": "done", "function_name": "mark_task_complete", "arguments": {}})
    rec = {"step_id": 0, "timestamp": stamp(at), "source": "agent", "model_name": "m",
           "message": f"Analysis: {analysis}\nPlan: {plan}" if message is None else message,
           "observation": {"results": [{"content": screen}]},
           "metrics": {"prompt_tokens": prompt_tokens, "completion_tokens": out}}
    if calls:
        rec["tool_calls"] = calls
    if reasoning is not None:
        rec["reasoning_content"] = reasoning
    return rec


def trial(steps: list, *, latencies_s: list, summarizations: int = 0) -> tuple:
    first = {"step_id": 1, "timestamp": stamp(0.0), "source": "user", "message": "solve the task"}
    result = {"agent_result": {"metadata": {"api_request_times_msec": [x * 1000 for x in latencies_s],
                                            "summarization_count": summarizations}}}
    return {"schema_version": "ATIF-v1.5", "steps": [first] + steps}, result


def calls_of(steps: list, *, latencies_s: list, stats: dict | None = None, **kw) -> tuple:
    trajectory, result = trial(steps, latencies_s=latencies_s, **kw)
    return ctb.trial_calls(trajectory=trajectory, result=result, count_tokens=len,
                           stats=ctb.new_stats() if stats is None else stats)


def three_steps() -> list:
    """The task prompt at 0 s; calls of 4, 3 and 10 s whose commands then ran 60.4, 30.5 and 0.2 s, so the steps are
    stamped at 64.4, 97.9 and 108.1 s."""
    return [step(64.4, commands=[("apt-get update && apt-get install -y r-base\n", 60)], prompt_tokens=100),
            step(97.9, commands=[("cd /app && make\n", 30), ("ls\n", 0.1)], prompt_tokens=300),
            step(108.1, complete=True, prompt_tokens=700)]


class TrialCallsTest(unittest.TestCase):
    def test_wait_is_the_previous_steps_command_run_time(self):
        calls, dropped = calls_of(three_steps(), latencies_s=[4.0, 3.0, 10.0])
        self.assertIsNone(dropped)
        self.assertEqual([round(c["wait"], 3) for c in calls], [0.0, 60.4, 30.5])

    def test_the_first_run_time_starts_at_the_task_prompt(self):
        calls, _ = calls_of([step(5.0, commands=[("ls\n", 1)]), step(9.0, complete=True)], latencies_s=[4.0, 1.0])
        self.assertEqual([round(c["wait"], 3) for c in calls], [0.0, 1.0])
        self.assertEqual(calls_of([step(3.0, commands=[("ls\n", 1)]), step(9.0, complete=True)],
                                  latencies_s=[4.0, 1.0]), (None, "negative_wait"))

    def test_a_trial_cut_at_the_time_limit_has_one_more_latency(self):
        calls, _ = calls_of(three_steps(), latencies_s=[4.0, 3.0, 10.0, 7.0])
        self.assertEqual([round(c["wait"], 3) for c in calls], [0.0, 60.4, 30.5])

    def test_messages_are_the_chat_the_agent_keeps(self):
        calls, _ = calls_of(three_steps(), latencies_s=[4.0, 3.0, 10.0])
        self.assertEqual([[m["role"] for m in c["messages"]] for c in calls],
                         [["user"], ["user", "assistant", "user"], ["user", "assistant", "user", "assistant", "user"]])
        self.assertEqual(calls[0]["messages"][0]["content"], "solve the task")
        self.assertEqual(calls[1]["messages"][2]["content"], "New Terminal Output:\n$")
        reply = json.loads(calls[2]["messages"][3]["content"])
        self.assertEqual(reply, {"analysis": "a", "plan": "p",
                                 "commands": [{"keystrokes": "cd /app && make\n", "duration": 30},
                                              {"keystrokes": "ls\n", "duration": 0.1}]})

    def test_key_out_and_the_recorded_prompt(self):
        calls, _ = calls_of(three_steps(), latencies_s=[4.0, 3.0, 10.0])
        self.assertEqual([c["key"] for c in calls], ["bash_command/apt-get", "bash_command/make", "mark_task_complete"])
        self.assertEqual([c["out"] for c in calls], [9, 9, 9])
        self.assertEqual([c["rec_prompt"] for c in calls], [100, 300, 700])

    def test_recorded_prompts_that_fall_are_left_out_of_the_ratio(self):
        steps = three_steps()
        steps[1]["metrics"]["prompt_tokens"] = 50
        calls, _ = calls_of(steps, latencies_s=[4.0, 3.0, 10.0])
        self.assertEqual([c["rec_prompt"] for c in calls], [0, 0, 0])

    def test_out_without_a_recorded_count_is_the_reasoning_and_the_reply(self):
        stats = ctb.new_stats()
        steps = [step(5.0, commands=[("ls\n", 1)], out=0, reasoning="think"), step(9.0, complete=True)]
        calls, _ = calls_of(steps, latencies_s=[4.0, 1.0], stats=stats)
        self.assertEqual(calls[0]["out"], len("think" + ctb.reply_text(steps[0])))
        self.assertEqual((stats["out_recorded"], stats["out_from_text"]), (1, 1))

    def test_dropped_trials_name_their_reason(self):
        self.assertEqual(calls_of([], latencies_s=[]), (None, "no_reply"))
        self.assertEqual(calls_of(three_steps(), latencies_s=[4.0, 3.0, 10.0], summarizations=1), (None, "summarized"))
        self.assertEqual(calls_of(three_steps(), latencies_s=[4.0, 3.0]), (None, "latency_count"))
        self.assertEqual(calls_of(three_steps(), latencies_s=[4.0, 40.0, 10.0]), (None, "negative_wait"))
        handoff = three_steps()
        handoff[1]["source"] = "user"
        self.assertEqual(calls_of(handoff, latencies_s=[4.0, 3.0, 10.0]), (None, "other_step_sources"))

    def test_clock_noise_is_clamped_not_dropped(self):
        calls, dropped = calls_of(three_steps(), latencies_s=[4.0, 33.8, 10.0])
        self.assertIsNone(dropped)
        self.assertEqual(calls[2]["wait"], 0.0)


class ReplyTextTest(unittest.TestCase):
    def test_a_parsed_reply_is_written_back_as_json(self):
        got = json.loads(ctb.reply_text(step(1.0, analysis="x\nPlan: not this", plan="y", commands=[("ls\n", 1)],
                                             complete=True)))
        self.assertEqual(got["commands"], [{"keystrokes": "ls\n", "duration": 1}])
        self.assertEqual(got["task_complete"], True)
        self.assertEqual(got["analysis"] + "\nPlan: " + got["plan"], "x\nPlan: not this\nPlan: y")

    def test_plan_only_and_no_text(self):
        self.assertEqual(json.loads(ctb.reply_text(step(1.0, message="Plan: go", commands=[("ls\n", 1)]))),
                         {"plan": "go", "commands": [{"keystrokes": "ls\n", "duration": 1}]})
        self.assertEqual(json.loads(ctb.reply_text(step(1.0, message="", complete=True))),
                         {"commands": [], "task_complete": True})

    def test_a_reply_that_did_not_parse_stays_as_recorded(self):
        raw = '{"analysis": "half'
        self.assertEqual(ctb.reply_text(step(1.0, message=raw)), raw)
        self.assertIsNone(ctb.step_key(step(1.0, message=raw)))


class FoldersTest(unittest.TestCase):
    def _write(self, root: str, name: str, *, trajectory, result) -> None:
        os.makedirs(os.path.join(root, name, "agent"))
        for path, data in ((os.path.join(root, name, "agent", "trajectory.json"), trajectory),
                           (os.path.join(root, name, "result.json"), result)):
            with open(path, "w") as f:
                f.write(data if isinstance(data, str) else json.dumps(data))

    def test_trials_are_read_by_name_and_broken_ones_counted(self):
        trajectory, result = trial(three_steps(), latencies_s=[4.0, 3.0, 10.0])
        with tempfile.TemporaryDirectory() as tmp:
            job = os.path.join(tmp, "Terminus2__M", "2026-02-18__13-31-00")
            self._write(job, "task-b__x", trajectory=trajectory, result=result)
            self._write(job, "task-a__y", trajectory=trajectory, result=result)
            self._write(job, "task-c__z", trajectory="Entry not found", result=result)
            os.makedirs(os.path.join(job, "task-d__w"))   # no step log: not a trial folder
            self.assertEqual([os.path.basename(p) for p in ctb.trial_folders(tmp)],
                             ["task-a__y", "task-b__x", "task-c__z"])
            stats = ctb.new_stats()
            got = list(ctb.sessions_of([("M", tmp)], count_tokens=len, stats=stats))
        self.assertEqual([s["id"] for s in got], ["M__task-a__y", "M__task-b__x"])
        self.assertEqual((got[0]["harness"], got[0]["agent"], got[0]["model"], len(got[0]["calls"])),
                         ("terminal-bench", "terminus-2", "M", 3))
        mine = stats["runs"]["M"]
        self.assertEqual((mine["trials"], mine["kept"], mine["unreadable"]), (3, 2, 1))


if __name__ == "__main__":
    unittest.main()
