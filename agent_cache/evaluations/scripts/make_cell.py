"""Write one evaluation point: the five methods on one model, benchmark column, cap N and seed (EVAL_PLAN.md section
3), as a folder that baselines/common/run_baselines.sh runs.

    python3 -B make_cell.py --model qwen3_14b --column swe-bench --cap 24 --seed 0 [--study headline]
        [--sessions K] [--wall-s 10800] [--systems unified,sglang_hicache,...] [--order random|fixed] [--force]

Layout, under agent_cache/evaluations/<study>/<model>_<benchmark>/ (e.g. headline/14B_FreeInference/):
  points/n<N>_s<seed>/   the point: settings.env, queue.txt; the runner adds inputs.sha256, manifest.txt, launcher.log
                         and one driver log per method
  <method>/n<N>_s<seed>/ each method's run: the server's folder (server.log, run.txt, ...) with the replay client's
                         programs_<UTC>_<method>/ inside (client.jsonl, summary.txt)
The methods: unified (our design), sglang_hicache, vllm_lmcache, continuum_lmcache, tokencake.

Nothing about a method is retyped here. Ours is campaign 46's validated unified_load line
(results/campaign46/queue.txt, engine frozen/engine_main1f68_20261201) with its switches in
evaluations/systems/unified.env; the baselines are baselines/frozen_queue.txt's lines. Only three things change:
  - the GPU pool of SGLang lines, --max-total-tokens, becomes the model profile's GPU_KV_TOKENS (the vLLM lines take it
    from the profile through run_baselines.sh);
  - the client flags gain --trees K (K = 3N unless --sessions) and --read-timeout 14400 (4 h, above the wall cap);
  - settings.env names the model profile, the column's trace, rate and context limit, the cap, the seed, the wall cap
    (DURATION: no request is sent after it) and RUNS/POINT, which place each method's run as above.
The method order is shuffled with the point's name as seed unless --order fixed (EVAL_PLAN.md section 3.5).
"""
import argparse
import os
import random
import sys

AC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
CAC = "/sgl-workspace/sglang/agent_cache"

# Columns (EVAL_PLAN.md section 3.2, D4): the folder name, the trace as the container sees it, lambda_b (section 3.1),
# the context limit.
COLUMNS = {
    # the author chose 128K on 2026-12-02 (1,033 of 1,035 sessions fit; 942 fit 64K); the rate rule then gives
    # 192 / 295.78 s = 0.65 (it gave 0.75 over the 942 sessions within 64K)
    "swe-bench": {"name": "FreeInference", "trace": "data/eval/freeinference_swebench.programs.jsonl.gz", "rate": 0.65,
                  "max_context": 131072},
    # LMCache's agentic traces: scripts/convert_lmcache_programs.py, verified sound 2026-12-02 (evaluations/columns/lmcache.md)
    "lmcache": {"name": "LMCache", "trace": "data/eval/lmcache_agentic.programs.jsonl.gz", "rate": 1.6,
                "max_context": 131072},
    # GitHub Copilot 2026, as the author decided 2026-12-02 (evaluations/columns/copilot.md, section 8): sessions with a
    # capped span of at most 1.5 h (1,836 of 2,000), the lengths prefix rule, one system for the hint tables
    "copilot": {"name": "Copilot", "trace": "data/eval/copilot2026_span90m_vs.programs.jsonl.gz", "rate": 0.119,
                "max_context": 131072},
    # The author's columns 2 and 3 since 2026-12-08 (EVAL_PLAN.md section 3.2, D4; the traces: section 4.16.1): GAIA as
    # OpenHands ran it and Terminal-Bench 2.0 as Terminus-2 ran it. Rates by section 3.1's rule over the sessions within
    # 128K: 192 / 124.3 s and 192 / 429.8 s. A rate-sweep point sets its own RATE after this generator (section 4.16.4).
    # Both traces key each session's system as [agent, group] (filter_trace.py --system-by-group, the author's choice
    # of 2026-12-18): one online wait table per source run, as FreeInference keys by harness and model. Their sources,
    # openhands_gaia.programs.jsonl.gz and terminal_bench_v2.programs.jsonl.gz (one table per agent), stay as the
    # inputs the 14B and 30B GAIA and Terminal-Bench records pin.
    "gaia": {"name": "GAIA", "trace": "data/eval/openhands_gaia_bymodel.programs.jsonl.gz", "rate": 1.5,
             "max_context": 131072},
    # terminal_bench.programs.jsonl.gz (v1) played each command's run time one request early (rate/README.md, "The
    # Terminal-Bench trace fix"); it stays only as the record of the 50 runs made with it.
    "terminal-bench": {"name": "TerminalBench", "trace": "data/eval/terminal_bench_v2_bymodel.programs.jsonl.gz",
                       "rate": 0.45, "max_context": 131072},
}
# Folder names of the paper's three models (D3), by model profile (evaluations/models/<profile>.env).
MODEL_NAMES = {"qwen3_14b": "14B", "qwen3_30b_a3b": "30B", "llama3_3_70b": "70B"}
# The five methods (EVAL_PLAN.md section 3.5) and the line each one runs: ours from campaign 46, the rest frozen.
METHODS = ["unified", "sglang_hicache", "vllm_lmcache", "continuum_lmcache", "tokencake"]
FROZEN_KEYS = {"sglang_hicache": "hicache", "vllm_lmcache": "vllm_lmcache", "continuum_lmcache": "continuum_lmcache",
               "tokencake": "tokencake"}
OURS_SOURCE = ("results/campaign46/queue.txt", "unified_load")
SWITCHES = "evaluations/systems/unified.env"
READ_TIMEOUT = 14400
# replay_programs.py flags that add, recycle, split or mid-start sessions. The author's rule (2026-12-04) is that the
# replay follows the trace strictly; run_baselines.sh sets RECIPE=none and arrival mode itself.
TRACE_EDITING_FLAGS = ("--recipe", "--lanes", "--start-window", "--warmup", "--split-idle", "--split-compaction",
                       "--cache-bust", "--plays")


def profile(name: str) -> dict:
    path = os.path.join(AC, "evaluations", "models", f"{name}.env")
    if not os.path.exists(path):
        sys.exit(f"STOP: no model profile {path}")
    out = {"path": os.path.relpath(path, AC)}
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k] = v.strip("'")
    for k in ("MODEL", "GPU_KV_TOKENS", "CTX"):
        if not out.get(k):
            sys.exit(f"STOP: {path} sets no {k}")
    return out


def lines_of(path: str) -> dict:
    out = {}
    for line in open(os.path.join(AC, path)):
        if line.strip() and not line.startswith("#"):
            out[line.split()[0]] = line.split()
    return out


def set_pool(flags: list, pool: str) -> list:
    if "--max-total-tokens" not in flags:
        sys.exit("STOP: an SGLang line without --max-total-tokens")
    i = flags.index("--max-total-tokens")
    return flags[:i + 1] + [pool] + flags[i + 2:]


def method_lines(prof: dict, cf: str) -> dict:
    pool = prof["GPU_KV_TOKENS"]
    frozen = lines_of("baselines/frozen_queue.txt")
    # campaign 46's line, run_campaigns.sh format: <label> <server arm> <hints> <client flags> <engine> [server flags]
    src = lines_of(OURS_SOURCE[0]).get(OURS_SOURCE[1]) or sys.exit(f"STOP: no {OURS_SOURCE[1]} in {OURS_SOURCE[0]}")
    _, arm, hints, ours_cf, engine, *flags = src
    out = {"unified": ["unified", "sglang", hints, f"{ours_cf},{cf}", arm, engine, f"SWITCHES={SWITCHES}"]
           + set_pool(flags, pool)}
    for label, key in FROZEN_KEYS.items():
        f = frozen.get(key) or sys.exit(f"STOP: no {key} in baselines/frozen_queue.txt")
        _, system, h, fcf, *args = f
        if fcf != "-":
            sys.exit(f"STOP: frozen line {key} has client flags {fcf}; this generator expects none")
        if system == "sglang":
            args = args[:2] + set_pool(args[2:], pool)
        out[label] = [label, system, h, cf] + args
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(MODEL_NAMES), help="a profile under evaluations/models/")
    ap.add_argument("--column", required=True, choices=sorted(COLUMNS))
    ap.add_argument("--cap", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--study", default="headline", help="the folder under evaluations/ (headline, ablation, ...)")
    ap.add_argument("--sessions", type=int, default=0, help="K; default 3N")
    ap.add_argument("--wall-s", type=int, default=10800, help="DURATION: no request is sent after it")
    ap.add_argument("--systems", default=",".join(METHODS))
    ap.add_argument("--order", choices=["random", "fixed"], default="random")
    ap.add_argument("--force", action="store_true", help="rewrite a point that has not launched yet")
    a = ap.parse_args()
    prof = profile(a.model)
    col = COLUMNS[a.column]
    k = a.sessions or 3 * a.cap
    runs = os.path.join("evaluations", a.study, f"{MODEL_NAMES[a.model]}_{col['name']}")
    point = f"n{a.cap}_s{a.seed}"
    pd = os.path.join(AC, runs, "points", point)
    if os.path.exists(os.path.join(pd, "launcher.log")):
        sys.exit(f"STOP: {pd} has launched (launcher.log); a launched point is a record")
    if os.path.exists(os.path.join(pd, "queue.txt")) and not a.force:
        sys.exit(f"STOP: {pd}/queue.txt exists (--force rewrites a point that has not launched)")
    if not os.path.exists(os.path.join(AC, col["trace"])):
        sys.exit(f"STOP: no trace {col['trace']} (evaluations/scripts/cut_trace.py)")
    systems = a.systems.split(",")
    unknown = [s for s in systems if s not in METHODS]
    if unknown:
        sys.exit(f"STOP: unknown methods {unknown} (the five: {METHODS})")
    lines = method_lines(prof, f"--trees,{k},--read-timeout,{READ_TIMEOUT}")
    for s, line in lines.items():
        editing = [f for f in line[3].split(",") if f.split("=")[0] in TRACE_EDITING_FLAGS]
        if editing:
            sys.exit(f"STOP: {s}'s client flags {editing} would change the trace's sessions; the replay follows the "
                     f"trace strictly")
    if a.order == "random":
        random.Random(f"{runs}/{point}").shuffle(systems)
    for s in systems:  # the host makes the method folders; a run dir inside them may be made by the container (root)
        os.makedirs(os.path.join(AC, runs, s), exist_ok=True)
    os.makedirs(pd, exist_ok=True)
    with open(os.path.join(pd, "settings.env"), "w") as f:
        f.write(f"# Evaluation point {runs}/points/{point}: {prof['MODEL']} x {a.column}, cap {a.cap}, {k} sessions, seed {a.seed}.\n"
                f"# Written by evaluations/scripts/make_cell.py; run with baselines/common/run_baselines.sh {pd}.\n"
                f"MODEL_PROFILE={prof['path']}\nTRACE={CAC}/{col['trace']}\nRATE={col['rate']}\nCAP={a.cap}\n"
                f"HOST_GB=160\nDURATION={a.wall_s}\nMAX_CONTEXT={col['max_context']}\nGAP=1\nGAP_CAP=1200\nSEED={a.seed}\n"
                f"RUNS={runs}\nPOINT={point}\n")
    with open(os.path.join(pd, "queue.txt"), "w") as f:
        for s in systems:
            f.write(" ".join(lines[s]) + "\n")
    print(f"{pd}: {len(systems)} methods ({', '.join(systems)}), K = {k}, wall cap {a.wall_s} s; runs in "
          f"{os.path.join(AC, runs)}/<method>/{point}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
