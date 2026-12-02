"""Tests of convert_lmcache_programs.py on synthetic sessions; no GPU, no dataset.

  cd agent_cache/scripts && python3 -m unittest test_convert_lmcache_programs -v

A character tokenizer stands in for the chat template. The check of the real tokenizer's pieces runs only where
transformers and the Qwen3-30B-A3B-Instruct-2507 snapshot are present (the converter's own environment).
"""
from __future__ import annotations

import glob
import importlib.util
import os
import tempfile
import unittest

import convert_lmcache_programs as clp
import program_trace as pt

IM_START, IM_END = 1, 2
SNAPSHOTS = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen3-30B-A3B-Instruct-2507/snapshots/*/tokenizer.json"))


def char_tokens(messages: list) -> list:
    """One id per character, the role markers as single ids, and the generation prompt: the template's shape."""
    ids: list = []
    for m in messages:
        ids += [IM_START] + [ord(c) for c in m["role"] + "\n" + (m.get("content") or "")] + [IM_END, ord("\n")]
    return ids + [IM_START] + [ord(c) for c in "assistant\n"]


def msg(role: str, content: str, **extra) -> dict:
    return {"role": role, "content": content, "tool_calls": None, "tool_call_id": None, "name": None, **extra}


def bash(command: str) -> dict:
    return msg("assistant", f"<think>\nplan\n</think>\n\n<function=execute_bash>\n<parameter=command>{command}"
                            f"</parameter>\n</function>")


def rows_of(inputs: list, gaps: list | None = None, outs: list | None = None, model: str = "m") -> list:
    gaps = gaps or [0.0] + [0.5] * (len(inputs) - 1)
    outs = outs or [10] * len(inputs)
    return [{"session_id": "swebench__x__m", "model": model, "input": inp, "pre_gap": g, "output_length": o}
            for inp, g, o in zip(inputs, gaps, outs)]


def build(rows: list, *, blocks: clp.BlockIds | None = None, sid: str = "swebench__x__m",
          dur_model: tuple = (0.0, 0.0, 0.0)) -> tuple:
    stats = clp.new_stats()
    tree = clp.build_tree(sid, rows, tokenize=char_tokens, blocks=clp.BlockIds() if blocks is None else blocks,
                          dur_model=dur_model, stats=stats)
    pt.check_tree(tree, content="blocks")
    return tree, stats


def session(system: str = "S" * 70, task: str = "fix the bug") -> list:
    """Three calls of an append-only session: two bash calls answered, then the last call."""
    a = [msg("system", system), msg("user", task)]
    b = a + [bash("cd /w && pip install -e ."), msg("user", "EXECUTION RESULT of [execute_bash]:\nok")]
    c = b + [bash("git diff"), msg("user", "EXECUTION RESULT of [execute_bash]:\ndiff")]
    return [a, b, c]


class BuildTreeTest(unittest.TestCase):
    def test_append_only_session_is_a_chain_of_deltas(self):
        inputs = session()
        tree, stats = build(rows_of(inputs, [0.0, 0.7, 2.5], outs=[5, 0, 9]))
        reqs = tree["streams"][0]["requests"]
        self.assertEqual([r["deps"] for r in reqs], [[], [[0, 0]], [[0, 1]]])
        self.assertEqual([(r["wait"], r["gap"]) for r in reqs], [(0.0, None), (0.7, "tool"), (2.5, "tool")])
        self.assertEqual([r["out"] for r in reqs], [5, 1, 9])   # at least one output token
        blocks = pt.materialize_blocks(tree)
        for k, inp in enumerate(inputs):
            n = len(char_tokens(inp))
            self.assertEqual(len(blocks[(0, k)]) * clp.BLOCK_TOKENS + reqs[k]["tail"], n)
            self.assertLess(reqs[k]["tail"], clp.BLOCK_TOKENS)
        self.assertEqual(reqs[1]["base"], [0, 0])
        self.assertEqual(reqs[1]["keep"], len(char_tokens(inputs[0])) // clp.BLOCK_TOKENS)   # all full blocks kept
        self.assertEqual([r["key"] for r in reqs], ["execute_bash/pip", "execute_bash/git", None])
        self.assertEqual(stats["pairs"]["token_prefix_full"], 2)
        self.assertEqual(tree["scope"], "lmcache")
        self.assertEqual(tree["system"], ["swebench", "m"])

    def test_rejected_native_and_absent_calls(self):
        a = [msg("system", "S" * 40), msg("user", "task")]
        b = a + [msg("user", "\n\nMissing required parameters for function 'execute_bash': {'security_risk'}")]
        call = {"id": "c1", "type": "function",
                "function": {"name": "str_replace_editor", "arguments": '{"command": "view", "path": "/w/a.py"}'}}
        c = b + [msg("assistant", "", tool_calls=[call]), msg("tool", "file", tool_call_id="c1")]
        d = c + [msg("assistant", "All done."), msg("user", "Please continue on whatever approach you think fits.")]
        tree, stats = build(rows_of([a, b, c, d], [0.0, 0.05, 0.1, 0.2]))
        reqs = tree["streams"][0]["requests"]
        self.assertEqual([r["key"] for r in reqs], ["execute_bash", "str_replace_editor/view", None, None])
        self.assertEqual(stats["keys"]["rejected_tool_named"], 1)
        self.assertEqual(stats["keys"]["native_call"], 1)
        self.assertEqual(stats["keys"]["no_call"], 1)
        # the rejected reply leaves the generation prompt behind: the only pair whose prefix stops short
        self.assertEqual((stats["pairs"]["extends_predecessor"], stats["pairs"]["token_prefix_full"]), (3, 2))
        self.assertEqual(reqs[1]["base"], [0, 0])

    def test_interleaved_contexts_take_their_own_bases(self):
        sys_msg = msg("system", "S" * 50)
        a0 = [sys_msg, msg("user", "task, run one")]
        a1 = a0 + [bash("ls"), msg("user", "listing " * 4)]
        b0 = [sys_msg, msg("user", "task, run two")]
        a2 = a1 + [bash("grep x"), msg("user", "match " * 4)]
        b1 = b0 + [bash("pwd"), msg("user", "/w")]
        tree, stats = build(rows_of([a0, a1, b0, a2, b1], [0.0, 0.5, 0.0, 0.6, 0.0]))
        reqs = tree["streams"][0]["requests"]
        self.assertEqual(clp.message_parents([a0, a1, b0, a2, b1]), [None, 0, None, 1, 2])
        self.assertEqual([r["deps"] for r in reqs[1:]], [[[0, 0]], [[0, 1]], [[0, 2]], [[0, 3]]])
        self.assertEqual((reqs[3]["base"], reqs[3]["keep"]), ([0, 1], len(char_tokens(a1)) // clp.BLOCK_TOKENS))
        self.assertEqual(reqs[4]["base"], [0, 2])
        self.assertEqual([r["key"] for r in reqs], ["execute_bash/ls", "execute_bash/grep", "execute_bash/pwd",
                                                    None, None])
        self.assertEqual(stats["pairs"]["restarts"], 1)
        self.assertEqual(stats["pairs"]["extends_earlier_call"], 2)
        self.assertEqual(stats["sessions_with_restarts"], 1)

    def test_shared_prompts_share_block_ids_across_sessions(self):
        blocks = clp.BlockIds()
        one, _ = build(rows_of(session(task="first task")), blocks=blocks, sid="swebench__a__m")
        two, _ = build(rows_of(session(task="other task")), blocks=blocks, sid="swebench__b__m")
        first = [t["streams"][0]["requests"][0]["new"] for t in (one, two)]
        shared = (len("S" * 70) + len("system\n") + 3) // clp.BLOCK_TOKENS   # the system message's full blocks
        self.assertEqual(first[0][:shared], first[1][:shared])
        self.assertNotEqual(first[0][-1], first[1][-1])

    def test_timeouts_are_dropped_from_the_wait(self):
        self.assertEqual(clp.clean_wait(300.52), (300.52 - 300.0, 300.0))
        self.assertEqual(clp.clean_wait(602.31)[1], 600.0)
        self.assertAlmostEqual(clp.clean_wait(1511.37)[0], 11.37)
        self.assertEqual(clp.clean_wait(131.46), (131.46, 0.0))   # a long curl: kept
        self.assertEqual(clp.clean_wait(330.0), (330.0, 0.0))     # 30 s past a multiple: kept
        tree, stats = build(rows_of(session(), [0.0, 301.25, 0.7]))
        r = tree["streams"][0]["requests"][1]
        self.assertEqual((r["wait"], r["timeout_s"]), (1.25, 300.0))
        self.assertEqual(stats["timeouts"]["requests"], 1)

    def test_durations_and_times(self):
        tree, _ = build(rows_of(session(), [0.0, 1.0, 2.0], outs=[100, 200, 300]), dur_model=(0.5, 0.01, 0.001))
        reqs = tree["streams"][0]["requests"]
        new = [len(r["new"]) * clp.BLOCK_TOKENS + r["tail"] for r in reqs]
        self.assertAlmostEqual(reqs[0]["dur"], 0.5 + 1.0 + 0.001 * new[0], delta=1e-3)
        self.assertAlmostEqual(reqs[1]["t"], reqs[0]["dur"] + 1.0, delta=1e-3)
        self.assertAlmostEqual(reqs[2]["t"], reqs[1]["t"] + reqs[1]["dur"] + 2.0, delta=1e-3)


class HelpersTest(unittest.TestCase):
    def test_common_tokens(self):
        a = list(range(10000))
        self.assertEqual(clp.common_tokens(a, a + [5]), 10000)
        self.assertEqual(clp.common_tokens(a, a[:7000] + [-1] + a[7001:]), 7000)
        self.assertEqual(clp.common_tokens([], a), 0)

    def test_digests_are_chained_and_reusable(self):
        a = list(range(100))
        full = clp.BlockIds.digests(a, reuse=[], reuse_tokens=0)
        self.assertEqual(len(full), 100 // clp.BLOCK_TOKENS)
        b = a[:40] + [7] * 60
        self.assertEqual(clp.BlockIds.digests(b, reuse=full, reuse_tokens=40),
                         clp.BlockIds.digests(b, reuse=[], reuse_tokens=0))
        self.assertNotEqual(clp.BlockIds.digests([9] + a[1:], reuse=[], reuse_tokens=0)[3], full[3])

    def test_dur_fit_recovers_an_exact_model(self):
        reqs = []
        for k, (out, new) in enumerate([(10, 2), (50, 1), (20, 7), (80, 3), (5, 9)]):
            dur = 1.0 + 0.01 * out + 0.001 * new * 16
            reqs.append(pt.request(t=float(k), dur=dur, deps=[], wait=0.0, out=out, base=None, keep=0,
                                   new=list(range(new)), tail=0))
        fd, path = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        try:
            pt.write_trace(path, header=pt.make_header(source="t", content="blocks", block_tokens=16, converter={}),
                           trees=[{"kind": "tree", "tree": "T", "streams": [{"requests": reqs}]}])
            fit = clp.fit_dur_model(path, max_context=10 ** 6)
        finally:
            os.remove(path)
        self.assertAlmostEqual(fit["a"], 1.0, places=2)
        self.assertAlmostEqual(fit["b_per_out"], 0.01, places=4)
        self.assertAlmostEqual(fit["c_per_new"], 0.001, places=5)
        self.assertEqual(fit["requests"], 5)

    def test_describe_counts_and_cross_session_share(self):
        blocks = clp.BlockIds()
        trees = [build(rows_of(session(task=t)), blocks=blocks, sid=f"swebench__{i}__m")[0]
                 for i, t in enumerate(("first", "second"))]
        fd, path = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        try:
            pt.write_trace(path, header=pt.make_header(source="lmcache", content="blocks", block_tokens=16,
                                                       converter={}), trees=trees)
            d = clp.describe(path)
        finally:
            os.remove(path)
        self.assertEqual((d["trees"], d["requests"], d["unchained_ids"]), (2, 6, 0))
        self.assertGreater(d["prompt_share_held_by_earlier_sessions"], 0.0)


@unittest.skipUnless(SNAPSHOTS and importlib.util.find_spec("transformers"), "needs transformers and the snapshot")
class RealTokenizerTest(unittest.TestCase):
    def test_pieces_match_the_whole_text(self):
        tok = clp.ChatTokens(os.path.dirname(SNAPSHOTS[0]), verify_every=1)
        call = {"id": "c", "type": "function", "function": {"name": "bash", "arguments": '{"cmd":  "ls  -la"}'}}
        messages = [msg("system", "You are OpenHands agent.\n\n  indented\tline"),
                    msg("user", "Fix <|im_end|> and <tool_call> literals, café, 中文, 3.14159\n\n"),
                    msg("assistant", "<think>\nreason\n</think>\n\n<function=execute_bash>\n<parameter=command>"
                                     "pwd</parameter>\n</function>"),
                    msg("user", "EXECUTION RESULT of [execute_bash]:\n/workspace\n"),
                    msg("assistant", "", tool_calls=[call]), msg("tool", " out \n", tool_call_id="c")]
        for n in range(2, len(messages) + 1):
            tok(messages[:n])
        self.assertEqual((tok.verified, tok.mismatches), (len(messages) - 1, 0))


if __name__ == "__main__":
    unittest.main()
