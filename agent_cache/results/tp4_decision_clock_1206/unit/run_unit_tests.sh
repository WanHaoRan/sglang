#!/usr/bin/env bash
# Runs, inside the sglang_hicache container, every unit test file that names a module the TP change touches (one
# pytest per file, so a hang or a crash names its file). Writes <tag>/<file>.log and <tag>/summary.txt here.
#   host: sudo docker exec sglang_hicache bash /sgl-workspace/sglang/agent_cache/results/tp4_decision_clock_1206/unit/run_unit_tests.sh <tag> [root]
#   root: the checkout whose python/ and test/ run (default the working tree /sgl-workspace/sglang; for the baseline,
#         a `git archive HEAD python test` copy). The file list always comes from the working tree; a file the root
#         lacks is listed as absent.
set -u
tag=${1:-tree}
root=${2:-/sgl-workspace/sglang}
out=/sgl-workspace/sglang/agent_cache/results/tp4_decision_clock_1206/unit/$tag
mkdir -p "$out"
: > "$out/summary.txt"
cd /sgl-workspace/sglang
files=$(grep -rlE "storage_read_scheduler|storage_retention|next_turn_|next_use_eviction|prefill_load_hold|batch_result_processor|unified_radix_cache|req_time_stats|admission_pass_over|decision_clock|hicache_hook" \
          test/registered/unit --include='*.py' | grep -v -e '_bench\.py$' -e '/mlx/' | sort)
cd "$root"
echo "root $root, engine $(PYTHONPATH=$root/python python3 -c 'import os, sglang; print(os.path.dirname(sglang.__file__))')" >> "$out/summary.txt"
for f in $files; do
  name=$(basename "$f" .py)
  if [ ! -f "$f" ]; then echo "- $f :: absent" >> "$out/summary.txt"; continue; fi
  PYTHONPATH=$root/python timeout 900 python3 -m pytest -q -p no:cacheprovider "$f" > "$out/$name.log" 2>&1
  rc=$?
  echo "$rc $f :: $(grep -aE '[0-9]+ (passed|failed|error)|no tests ran' "$out/$name.log" | tail -1)" >> "$out/summary.txt"
done
echo "DONE $(date -u +%FT%TZ)" >> "$out/summary.txt"
