"""Tests of convert_openhands_index.py and chat_calls.py on synthetic sessions; no GPU, no archive, no tokenizer.

  cd agent_cache/scripts && python3 -m unittest test_convert_openhands_index -v

A character tokenizer stands in for the chat template, as in test_convert_lmcache_programs.py.
"""
from __future__ import annotations

import io
import json
import os
import tarfile
import tempfile
import unittest

import chat_calls
import convert_openhands_index as coi
import program_trace as pt
from convert_lmcache_programs import BlockIds

IM_START, IM_END = 1, 2


def char_tokens(messages: list) -> list:
    """One id per character, the role markers as single ids, and the generation prompt: the template's shape."""
    ids: list = []
    for m in messages:
        calls = "".join(json.dumps(c["function"]) for c in m.get("tool_calls") or [])
        ids += [IM_START] + [ord(c) for c in m["role"] + "\n" + (m.get("content") or "") + calls] + [IM_END, ord("\n")]
    return ids + [IM_START] + [ord(c) for c in "assistant\n"]


def stamp(seconds: float) -> str:
    return f"2026-02-11T04:{int(seconds // 60):02d}:{seconds % 60:09.6f}"


def text(s: str) -> list:
    return [{"type": "text", "text": s, "cache_prompt": False}]


def system(at: float = 0.0) -> dict:
    return {"kind": "SystemPromptEvent", "timestamp": stamp(at), "source": "agent",
            "system_prompt": {"type": "text", "text": "You are OpenHands agent."},
            "tools": [{"title": "terminal", "description": "Run a command.", "kind": "TerminalTool"}]}


def user(s: str, at: float) -> dict:
    return {"kind": "MessageEvent", "timestamp": stamp(at), "source": "user", "llm_response_id": None,
            "llm_message": {"role": "user", "content": text(s)}, "extended_content": []}


def action(rid: str, at: float, *, thought: str = "", tool: str = "terminal", args: dict | None = None,
           reasoning: str = "") -> dict:
    call = {"id": f"call_{rid}_{at}", "name": tool, "arguments": json.dumps(args or {})}
    return {"kind": "ActionEvent", "timestamp": stamp(at), "source": "agent", "llm_response_id": rid,
            "thought": text(thought) if thought else [], "reasoning_content": reasoning, "tool_name": tool,
            "tool_call_id": call["id"], "tool_call": call}


def observe(s: str, at: float, *, content: list | None = None) -> dict:
    return {"kind": "ObservationEvent", "timestamp": stamp(at), "source": "environment", "tool_name": "terminal",
            "tool_call_id": "c", "observation": {"content": text(s) if content is None else content}}


def agent_says(rid: str, s: str, at: float) -> dict:
    return {"kind": "MessageEvent", "timestamp": stamp(at), "source": "agent", "llm_response_id": rid,
            "llm_message": {"role": "assistant", "content": text(s), "reasoning_content": None}}


def calls_of(events: list, *, usage: dict | None = None, stats: dict | None = None) -> list | None:
    return coi.session_calls(events, usage=usage or {}, count_tokens=len,
                             stats=coi.new_stats() if stats is None else stats)


def three_replies() -> list:
    """A task, two tool calls answered 0.5 s and 2.0 s later, and a final call."""
    return [system(), user("find the bug", 1.0),
            action("r1", 5.0, thought="look", args={"command": "cd /w && git status"}), observe("clean", 5.5),
            action("r2", 9.0, thought="test", args={"command": "pytest -q"}), observe("1 failed", 11.0),
            action("r3", 14.0, tool="finish", args={"message": "done"}), observe("ok", 14.1)]


class SessionCallsTest(unittest.TestCase):
    def test_each_reply_is_a_call_with_the_messages_before_it(self):
        calls = calls_of(three_replies())
        self.assertEqual([[m["role"] for m in c["messages"]] for c in calls],
                         [["system", "user"], ["system", "user", "assistant", "tool"],
                          ["system", "user", "assistant", "tool", "assistant", "tool"]])
        self.assertEqual(calls[1]["messages"][2]["content"], "look")
        self.assertEqual(calls[1]["messages"][3]["content"], "clean")
        self.assertIn("<tools>", calls[0]["messages"][0]["content"])
        self.assertIn('"name": "terminal"', calls[0]["messages"][0]["content"])

    def test_wait_runs_from_a_reply_to_its_last_result(self):
        calls = calls_of(three_replies())
        self.assertEqual([round(c["wait"], 3) for c in calls], [0.0, 0.5, 2.0])

    def test_key_is_the_tool_and_the_first_word_of_its_command(self):
        calls = calls_of(three_replies())
        self.assertEqual([c["key"] for c in calls], ["terminal/git", "terminal/pytest", "finish"])

    def test_out_is_the_recorded_count_or_the_reply_text(self):
        stats = coi.new_stats()
        usage = {"r1": {"completion_tokens": 77, "prompt_tokens": 500}}
        calls = calls_of(three_replies(), usage=usage, stats=stats)
        self.assertEqual((calls[0]["out"], calls[0]["rec_prompt"]), (77, 500))
        self.assertEqual(calls[1]["out"], len("test" + json.dumps({"name": "terminal",
                                                                   "arguments": json.dumps({"command": "pytest -q"})})))
        self.assertEqual(calls[1]["rec_prompt"], 0)
        self.assertEqual((stats["out_recorded"], stats["out_from_text"]), (1, 2))

    def test_reasoning_counts_toward_out_but_is_not_resent(self):
        events = [system(), user("t", 1.0), action("r1", 2.0, thought="go", reasoning="hmm" * 10, args={}),
                  observe("x", 2.5), action("r2", 3.0, tool="finish")]
        calls = calls_of(events)
        self.assertGreater(calls[0]["out"], 30)
        self.assertEqual(calls[1]["messages"][2]["content"], "go")
        self.assertNotIn("hmm", json.dumps(calls[1]["messages"]))

    def test_parallel_tool_calls_are_one_reply(self):
        events = [system(), user("t", 1.0), action("r1", 2.0, thought="both", args={"command": "ls"}),
                  action("r1", 2.0, args={"command": "pwd"}), observe("a", 2.3), observe("b", 2.9),
                  action("r2", 4.0, tool="finish")]
        calls = calls_of(events)
        self.assertEqual(len(calls), 2)
        reply = calls[1]["messages"][2]
        self.assertEqual([json.loads(c["function"]["arguments"])["command"] for c in reply["tool_calls"]],
                         ["ls", "pwd"])
        self.assertEqual([m["role"] for m in calls[1]["messages"]], ["system", "user", "assistant", "tool", "tool"])
        self.assertAlmostEqual(calls[1]["wait"], 0.9, places=3)

    def test_a_reply_without_a_tool_call_and_the_follow_up(self):
        events = [system(), user("t", 1.0), agent_says("r1", "the answer is 4", 3.0),
                  user("Please continue working on the task", 3.2), action("r2", 6.0, tool="finish")]
        calls = calls_of(events)
        self.assertEqual(calls[0]["key"], None)
        self.assertEqual([m["role"] for m in calls[1]["messages"]], ["system", "user", "assistant", "user"])
        self.assertAlmostEqual(calls[1]["wait"], 0.2, places=3)

    def test_an_agent_error_is_a_tool_message(self):
        error = {"kind": "AgentErrorEvent", "timestamp": stamp(2.4), "source": "agent", "tool_name": "terminal",
                 "tool_call_id": "c", "error": "Error validating args"}
        calls = calls_of([system(), user("t", 1.0), action("r1", 2.0), error, action("r2", 3.0, tool="finish")])
        self.assertEqual(calls[1]["messages"][-1], {"role": "tool", "content": "Error validating args",
                                                    "tool_call_id": "c"})

    def test_a_long_tool_result_keeps_its_head_and_tail(self):
        stats = coi.new_stats()
        long = "a" * 30_000 + "b" * 40_000
        calls = calls_of([system(), user("t", 1.0), action("r1", 2.0), observe(long, 2.5),
                          action("r2", 3.0, tool="finish")], stats=stats)
        got = calls[1]["messages"][-1]["content"]
        room = coi.TOOL_TEXT_LIMIT - len(coi.TRUNCATE_NOTICE)
        self.assertEqual(len(got), coi.TOOL_TEXT_LIMIT)
        self.assertEqual(got, long[:room // 2 + room % 2] + coi.TRUNCATE_NOTICE + long[-(room // 2):])
        self.assertEqual(stats["tool_results_clipped"], 1)
        self.assertEqual(coi.clip_tool_text("x" * coi.TOOL_TEXT_LIMIT, stats=stats), "x" * coi.TOOL_TEXT_LIMIT)

    def test_images_are_dropped(self):
        stats = coi.new_stats()
        content = text("see") + [{"type": "image", "image_urls": ["data:image/png;base64,AAAA"]}]
        calls = calls_of([system(), user("t", 1.0), action("r1", 2.0), observe("", 2.5, content=content),
                          action("r2", 3.0, tool="finish")], stats=stats)
        self.assertEqual(calls[1]["messages"][-1]["content"], "see")
        self.assertEqual(stats["images_dropped"], 1)

    def test_a_condensation_drops_the_session(self):
        events = three_replies()[:4] + [{"kind": "Condensation", "timestamp": stamp(6.0)}] + three_replies()[4:]
        self.assertIsNone(calls_of(events))

    def test_no_reply_gives_no_calls_and_other_kinds_are_counted(self):
        stats = coi.new_stats()
        self.assertEqual(calls_of([system(), user("t", 1.0), {"kind": "Mystery", "timestamp": stamp(2.0)},
                                   {"kind": "ConversationStateUpdateEvent", "timestamp": stamp(2.0)}], stats=stats), [])
        self.assertEqual(dict(stats["other_event_kinds"]), {"Mystery": 1})


class ArchiveTest(unittest.TestCase):
    def _tar(self, tmp: str, files: dict) -> str:
        path = os.path.join(tmp, "results.tar.gz")
        with tarfile.open(path, "w:gz") as tar:
            for name, records in files.items():
                data = "".join(json.dumps(r) + "\n" for r in records).encode()
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        return path

    def test_attempt_files_are_read_in_order_and_the_copy_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._tar(tmp, {"run/output.jsonl": [{"instance_id": "copy"}],
                                   "run/output.critic_attempt_2.jsonl": [{"instance_id": "b"}],
                                   "run/output.critic_attempt_1.jsonl": [{"instance_id": "a"}],
                                   "run/logs/x.output.log": [{"instance_id": "log"}]})
            stats: dict = {}
            got = [(n, r["instance_id"]) for n, r in coi.read_records(path, stats=stats)]
        self.assertEqual(got, [(1, "a"), (2, "b")])
        self.assertEqual(stats["members"], ["run/output.critic_attempt_1.jsonl", "run/output.critic_attempt_2.jsonl"])

    def test_output_jsonl_is_read_when_there_are_no_attempt_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._tar(tmp, {"run/output.jsonl": [{"instance_id": "only"}]})
            self.assertEqual([(n, r["instance_id"]) for n, r in coi.read_records(path, stats={})], [(0, "only")])

    def test_sessions_carry_the_label_the_task_and_the_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._tar(tmp, {"run/output.critic_attempt_1.jsonl": [
                {"instance_id": "task-1", "history": three_replies(), "metrics": None},
                {"instance_id": "task-2", "history": [system(), user("t", 1.0)], "metrics": {"token_usages": []}}]})
            stats = coi.new_stats()
            got = list(coi.sessions_of([("M", path)], benchmark="gaia", count_tokens=len, stats=stats))
        self.assertEqual([s["id"] for s in got], ["M__task-1__a1"])
        self.assertEqual((got[0]["harness"], got[0]["agent"], got[0]["model"], len(got[0]["calls"])),
                         ("gaia", "openhands", "M", 3))
        mine = stats["archives"]["M"]
        self.assertEqual((mine["records"], mine["kept"], mine["no_reply"]), (2, 1, 1))


class BuildTreeTest(unittest.TestCase):
    def _tree(self, calls: list, *, blocks: BlockIds | None = None, sid: str = "M__t__a1") -> tuple:
        stats = chat_calls.new_stats()
        session = {"id": sid, "group": "M", "harness": "gaia", "agent": "openhands", "model": "M", "calls": calls}
        tree = chat_calls.build_tree(session, tokenize=char_tokens, blocks=BlockIds() if blocks is None else blocks,
                                     dur_model=(1.0, 0.1, 0.0), scope="openhands-gaia", stats=stats)
        pt.check_tree(tree, content="blocks")
        return tree, stats

    def test_a_session_is_a_chain_of_deltas(self):
        tree, stats = self._tree(calls_of(three_replies()))
        reqs = tree["streams"][0]["requests"]
        self.assertEqual([r["deps"] for r in reqs], [[], [[0, 0]], [[0, 1]]])
        self.assertEqual([r["base"] for r in reqs], [None, [0, 0], [0, 1]])
        self.assertEqual([r["gap"] for r in reqs], [None, "tool", "tool"])
        self.assertEqual([r["wait"] for r in reqs], [0.0, 0.5, 2.0])
        self.assertEqual([r["key"] for r in reqs], ["terminal/git", "terminal/pytest", "finish"])
        prompts = [len(char_tokens(c["messages"])) for c in calls_of(three_replies())]
        self.assertEqual([(r["keep"] + len(r["new"])) * 16 + r["tail"] for r in reqs], prompts)
        self.assertTrue(all(r["keep"] > 0 for r in reqs[1:]))
        self.assertEqual((tree["harness"], tree["system"], tree["scope"]),
                         ("gaia", ["openhands", "M"], "openhands-gaia"))
        self.assertEqual(stats["calls"], 3)
        # dur = 1 + 0.1 x out, and t follows from durs and waits
        self.assertAlmostEqual(reqs[1]["t"], reqs[0]["dur"] + 0.5, places=3)

    def test_sessions_share_the_blocks_of_a_common_prefix(self):
        blocks = BlockIds()
        first, _ = self._tree(calls_of(three_replies()), blocks=blocks)
        other = [system(), user("find the bug", 1.0), action("q1", 2.0, thought="other", args={"command": "ls"})]
        second, _ = self._tree(calls_of(other), blocks=blocks, sid="M__u__a1")
        a, b = first["streams"][0]["requests"][0]["new"], second["streams"][0]["requests"][0]["new"]
        self.assertEqual(a, b)   # the same system prompt and task: the same chained ids

    def test_the_recorded_prompt_feeds_only_the_ratio(self):
        calls = calls_of(three_replies(), usage={"r2": {"completion_tokens": 5, "prompt_tokens": 1000}})
        _, stats = self._tree(calls)
        self.assertEqual(stats["rebuilt_over_recorded"], [len(char_tokens(calls[1]["messages"])) / 1000])


if __name__ == "__main__":
    unittest.main()
