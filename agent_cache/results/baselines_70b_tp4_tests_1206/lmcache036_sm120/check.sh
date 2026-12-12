#!/usr/bin/env bash
# Read-only checks of the rebuilt c_ops against the wheel's (README.md, "The rebuilt LMCache kernels"). CPU only: no
# GPU is visible to the imports. Writes nothing but its output.
#   host: bash /home/wanhr/sglang/agent_cache/results/baselines_70b_tp4_tests_1206/lmcache036_sm120/check.sh \
#           > /home/wanhr/sglang/agent_cache/results/baselines_70b_tp4_tests_1206/lmcache036_sm120/check.txt 2>&1
set -u
O=/home/wanhr/.local/lmcache036_sm120_overlay/lmcache
V=/home/wanhr/sglang/agent_cache/baselines/continuum/.venv
W=$V/lib/python3.12/site-packages/lmcache
SO=c_ops.cpython-312-x86_64-linux-gnu.so
CUOBJDUMP=/usr/local/cuda/bin/cuobjdump
echo "date: $(date -u +%FT%TZ)  cuobjdump: $($CUOBJDUMP --version | tail -1)"
for x in "rebuilt $O/$SO" "wheel $W/$SO"; do
  set -- $x
  echo "$1: $2"
  echo "  sha256 $(sha256sum "$2" | cut -c1-64), $(stat -c %s "$2") B"
  echo "  cubins: $($CUOBJDUMP --list-elf "$2" | grep -o 'sm_[0-9a-z]*' | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
  echo "  ptx: $($CUOBJDUMP --list-ptx "$2" 2>/dev/null | grep -c 'PTX file')"
done
# every other file of the overlay against the venv's package
python3 -I - "$O" "$W" "$SO" <<'PY'
import hashlib, os, sys
o, w, so = sys.argv[1:4]
def h(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
ours = sorted(os.path.relpath(os.path.join(r, f), o) for r, _, fs in os.walk(o) for f in fs)
theirs = {os.path.relpath(os.path.join(r, f), w) for r, _, fs in os.walk(w) for f in fs}
other = [r for r in ours if r != so]
same = [r for r in other if r in theirs and h(os.path.join(o, r)) == h(os.path.join(w, r))]
print(f"overlay files besides c_ops: {len(other)}; byte-identical to the venv's: {len(same)}; "
      f"differing or missing there: {sorted(set(other) - set(same))}")
print(f"venv files the overlay lacks: {len(theirs - set(ours))} "
      f"({len([r for r in theirs - set(ours) if '__pycache__' in r])} under __pycache__)")
PY
# both libraries import beside the venv's torch, no GPU visible
for x in "rebuilt $O/.." "wheel -"; do
  set -- $x
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 "$V/bin/python" -I -c "
import sys
if '$2' != '-':
    sys.path.insert(0, '$2')
import torch, lmcache.c_ops as c
names = sorted(n for n in dir(c) if not n.startswith('_'))
print('$1 import:', c.__file__, len(names), 'functions:', ' '.join(names))
print('  torch', torch.__version__, 'cuda available:', torch.cuda.is_available())"
done
