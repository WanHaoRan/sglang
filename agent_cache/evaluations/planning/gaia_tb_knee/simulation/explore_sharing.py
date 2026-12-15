"""Cross-session prefix sharing in the three traces: how much of each request's prompt is shared with other sessions,
and the structure of the shared heads (first requests). CPU only."""
import argparse, sys, types, collections
sys.modules.setdefault("aiohttp", types.ModuleType("aiohttp"))
sys.path.insert(0, "/home/wanhr/sglang/agent_cache/scripts")
import replay_programs as rp
from program_trace import materialize_blocks

AC = "/home/wanhr/sglang/agent_cache/data/eval/"
for name in ("freeinference_swebench", "openhands_gaia", "terminal_bench"):
    a = argparse.Namespace(trace=AC + name + ".programs.jsonl.gz", wait_field="wait", split_idle=None,
                           split_compaction=False, max_context=131072, sample="shuffle", seed=0, trees=0)
    header, trees, dropped = rp.load_trees(a)
    trees = trees[:400]
    owner = {}          # block id -> set of session indices (capped at 2)
    blocks = []
    for si, t in enumerate(trees):
        bl = materialize_blocks(t)
        seq = [bl[(0, k)] for k in range(len(t["streams"][0]["requests"]))]
        blocks.append(seq)
        for s in seq:
            for b in s:
                o = owner.setdefault(b, set())
                if len(o) < 2:
                    o.add(si)
    tot_p = tot_shared = 0
    first_head = []
    beyond_first = 0
    nreq = 0
    for si, seq in enumerate(blocks):
        for k, s in enumerate(seq):
            # longest prefix of s whose blocks are also in another session (chained ids: prefix-monotone)
            lo = 0
            while lo < len(s) and len(owner[s[lo]]) > 1:
                lo += 1
            tot_p += len(s); tot_shared += lo; nreq += 1
            if k == 0:
                first_head.append(lo)
            elif lo > first_head[-1]:
                beyond_first += 1
    # distinct heads: the first-request heads as tuples of their last shared block id
    heads = collections.Counter(seq[0][h - 1] if h else None for seq, h in zip(blocks, first_head))
    print(f"{name}: requests {nreq}, mean prompt blocks {tot_p/nreq:.0f} ({16*tot_p/nreq:.0f} tok), shared with another "
          f"session {16*tot_shared/nreq:.0f} tok ({100*tot_shared/tot_p:.1f}%); first-request head mean {16*sum(first_head)/len(first_head):.0f} tok; "
          f"requests sharing beyond the first-request head: {beyond_first}; distinct head end blocks: {len(heads)}, top 5 counts {[c for _, c in heads.most_common(5)]}")
