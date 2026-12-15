"""Append the three methods a cell's stage-1 pair left (sglang_hicache, vllm_lmcache, tokencake) to its 0.125 and 0.025
points (EVAL_PLAN.md section 4.16.5), as evaluations/rate/README.md did by hand for the 30B (stage2_30b_append.sh).
Stops unless no runner is alive and the pair's last point (0.025) ended with ALL DONE: a running launcher re-reads
every queue.txt after each run. Per point, the two existing lines must equal make_cell.method_lines' byte for byte and
the point's inputs.sha256 must still match; both points pass every check before either queue.txt is written. The
three are appended in the point's seeded order (make_cell's shuffle with the point's runs/point name), after their
method folders are made on the host. Host, CPU only.

    python3 -B evaluations/scripts/append_methods.py --model qwen3_14b --cell 14B_GAIA --cap 32

The defaults do exactly that. --points, --add and --after name other rate points, methods and the point that must end
with ALL DONE first; the Terminal-Bench rerun of 2026-12-14 appended tokencake and sglang_hicache at 0.125 after the
0.125 runs of unified, continuum_lmcache and vllm_lmcache (evaluations/rate/README.md):

    python3 -B evaluations/scripts/append_methods.py --model qwen3_14b --cell 14B_TerminalBench --cap 48 \
        --points r125:461 --add tokencake,sglang_hicache --after r125
"""
import argparse
import os
import random
import subprocess
import sys

AC = "/home/wanhr/sglang/agent_cache"
sys.path.insert(0, os.path.join(AC, "evaluations", "scripts"))
import make_cell as mc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--cell", required=True)
ap.add_argument("--cap", type=int, required=True)
ap.add_argument("--points", default="r125:461,r025:99", help="the rate points to append to, as <tag>:<K>")
ap.add_argument("--add", default="sglang_hicache,vllm_lmcache,tokencake", help="the methods each point must gain")
ap.add_argument("--after", default="r025", help="the rate point whose launcher.log must end with ALL DONE first")
a = ap.parse_args()

if subprocess.run(["pgrep", "-f", "^bash .*[r]un_baselines.sh"], capture_output=True).returncode == 0:
    sys.exit("STOP: a runner is alive; it re-reads queue.txt after each run")
point = f"n{a.cap}_s0"
last = os.path.join(AC, "evaluations/rate", a.after, a.cell, "points", point, "launcher.log")
tail = open(last).read().strip().splitlines()[-1:] if os.path.exists(last) else []
if not tail or not tail[0].startswith("ALL DONE"):
    sys.exit(f"STOP: {last} does not end with ALL DONE")
prof = mc.profile(a.model)
REST = set(a.add.split(","))
plan = []  # both points pass every check before either queue.txt is written
for tag, k in ((t, int(n)) for t, n in (x.split(":") for x in a.points.split(","))):
    runs = os.path.join("evaluations/rate", tag, a.cell)
    pd = os.path.join(AC, runs, "points", point)
    q = os.path.join(pd, "queue.txt")
    have = [ln.rstrip("\n") for ln in open(q) if ln.strip() and not ln.startswith("#")]
    lines = mc.method_lines(prof, f"--trees,{k},--read-timeout,{mc.READ_TIMEOUT}")
    labels = [ln.split()[0] for ln in have]
    for lab, ln in zip(labels, have):
        if ln != " ".join(lines[lab]):
            sys.exit(f"STOP: {q}: the {lab} line differs from make_cell.method_lines'; nothing appended")
    order = list(mc.METHODS)
    random.Random(f"{runs}/{point}").shuffle(order)
    add = [m for m in order if m not in labels]
    if set(add) != REST:
        sys.exit(f"STOP: {q}: would add {add}, expected {sorted(REST)}; nothing appended")
    if subprocess.run(["sha256sum", "--quiet", "-c", os.path.join(pd, "inputs.sha256")], cwd=AC).returncode != 0:
        sys.exit(f"STOP: {pd}/inputs.sha256 no longer matches; nothing appended")
    plan.append((tag, runs, q, labels, add, lines))
for tag, runs, q, labels, add, lines in plan:
    for m in add:
        os.makedirs(os.path.join(AC, runs, m), exist_ok=True)
    with open(q, "a") as f:
        f.writelines(" ".join(lines[m]) + "\n" for m in add)
    print(f"{tag}: appended {', '.join(add)}; queue now {', '.join(labels + add)}; inputs.sha256 OK")
