#!/usr/bin/env bash
# Build the environment of vLLM + LMCache: a uv virtual environment with exactly the packages of requirements.lock, the
# 226 versions every evaluation run used, then a check that the environment equals the lock.
#   host: bash /home/wanhr/sglang/agent_cache/baselines/vllm_lmcache/setup.sh
#   host, to resolve the two pins again: RESOLVE=1 bash /home/wanhr/sglang/agent_cache/baselines/vllm_lmcache/setup.sh
# Touches: creates .venv here (about 9 GB, git-ignored). Only RESOLVE=1, or a missing lock, resolves the pins together
# against today's PyPI (LMCache's quickstart: `uv pip install lmcache vllm`) and rewrites requirements.lock.
# Pins: LMCache 0.5.7.post1, the newest LMCache release (2026-11-12), and vLLM 0.33.0, the newest vLLM it runs with:
# with vLLM 0.34.0 neither connector loads (README.md). src/LMCache (optional, git-ignored) is the tag's source.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$HERE/.venv/bin/python
LOCK=$HERE/requirements.lock
VLLM_VERSION=${VLLM_VERSION:-0.33.0}
LMCACHE_VERSION=${LMCACHE_VERSION:-0.5.7.post1}
# uv 0.12.17 and CPython 3.12.14 built the evaluation's venv (.venv/pyvenv.cfg)
[ -x "$PY" ] || uv venv --python 3.12.14 "$HERE/.venv"
if [ "${RESOLVE:-0}" = 1 ] || [ ! -s "$LOCK" ]; then
  uv pip install --python "$PY" "vllm==$VLLM_VERSION" "lmcache==$LMCACHE_VERSION"
  uv pip freeze --python "$PY" > "$LOCK"
else
  uv pip sync --python "$PY" "$LOCK"
fi
uv pip check --python "$PY"
diff <(LC_ALL=C sort "$LOCK") <(uv pip freeze --python "$PY" | LC_ALL=C sort) \
  || { echo "STOP: .venv differs from requirements.lock (< lock, > .venv)"; exit 1; }
"$PY" -c 'import vllm, lmcache, torch; print("vllm", vllm.__version__, "lmcache", lmcache.__version__, "torch", torch.__version__, "cuda available", torch.cuda.is_available())'
