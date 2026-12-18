#!/usr/bin/env bash
# Copied for the box vast4xb_20261217 from the Vast box's (vast4x_20261216) by new_box_copies.sh, 2026-12-17; B 1600 GiB, settle no.
# LMCache 0.3.6's c_ops rebuilt for sm_120 (CUDA 12.9), as a PYTHONPATH overlay of Continuum's lmcache package, never
# installed into the frozen venv. A copy of results/baselines_70b_tp4_tests_1206/lmcache036_sm120/build.sh (test lmc120
# there) for the 4x RTX PRO 6000 Vast.ai box of 2026-12-16, so its build.log lands here; the Python headers are the
# venv's own (uv's CPython 3.12.14 carries them), where the first box needed an unpacked libpython3.12-dev.
#   host: bash /home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/lmcache036_sm120/build.sh
# Touches: /home/wanhr/.local/lmcache036_sm120_overlay (the overlay, about 19 MB), a temporary build folder. CPU only.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
VENV=/home/wanhr/sglang/agent_cache/baselines/continuum/.venv
O=/home/wanhr/.local/lmcache036_sm120_overlay
H=$("$VENV/bin/python" -I -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
SHA=04c55aacfaf7a5d20d86822d7729c897128d5fd4c1bc4f6aced5d3a198653c94   # PyPI's sha256 of lmcache-0.3.6.tar.gz
D=$(mktemp -d)
url=$(curl -fsS --max-time 30 https://pypi.org/pypi/lmcache/0.3.6/json | python3 -I -c "import json, sys
print([u['url'] for u in json.load(sys.stdin)['urls'] if u['packagetype'] == 'sdist'][0])")
mkdir -p "$D/dl" "$D/src" "$D/build"
curl -fsSL --max-time 120 -o "$D/dl/lmcache-0.3.6.tar.gz" "$url"
[ "$(sha256sum "$D/dl/lmcache-0.3.6.tar.gz" | cut -c1-64)" = "$SHA" ] || { echo "STOP: the sdist does not match PyPI's sha256"; exit 1; }
tar -xzf "$D/dl/lmcache-0.3.6.tar.gz" -C "$D/src"
( cd "$D/build" && CUDA_VISIBLE_DEVICES= TORCH_CUDA_ARCH_LIST=12.0 CUDA_HOME=/home/wanhr/.local/cuda-12.9 \
    PATH=/home/wanhr/.local/cuda-12.9/bin:$VENV/bin:$PATH CPATH=$H MAX_JOBS=16 \
    nice -n 10 ionice -c3 "$VENV/bin/python" -I "$HERE/build_c_ops.py" "$D/src/lmcache-0.3.6" "$D/build" ) > "$HERE/build.log" 2>&1
echo "cubins: $(/usr/local/cuda/bin/cuobjdump --list-elf "$D/build/c_ops.so" | grep -o 'sm_[0-9a-z]*' | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
rm -rf "$O" && mkdir -p "$O" && cp -a "$VENV/lib/python3.12/site-packages/lmcache" "$O/"
find "$O/lmcache" -name __pycache__ -prune -exec rm -rf {} +
cp "$D/build/c_ops.so" "$O/lmcache/c_ops.cpython-312-x86_64-linux-gnu.so"
echo "overlay: $O/lmcache (c_ops sha256 $(sha256sum "$O/lmcache/c_ops.cpython-312-x86_64-linux-gnu.so" | cut -c1-16)); the wheel's: $(sha256sum "$VENV/lib/python3.12/site-packages/lmcache/c_ops.cpython-312-x86_64-linux-gnu.so" | cut -c1-16)"
rm -rf "$D"
