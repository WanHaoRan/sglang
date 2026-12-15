#!/usr/bin/env bash
# Build the environment of stock vLLM: a uv virtual environment with exactly the packages of requirements.lock, then a
# check that the environment equals the lock.
#   host: bash /home/wanhr/sglang/agent_cache/baselines/vllm_vanilla/setup.sh
#   host, to resolve the pin again: RESOLVE=1 bash /home/wanhr/sglang/agent_cache/baselines/vllm_vanilla/setup.sh
# Touches: creates .venv here (about 9 GB, git-ignored). Only RESOLVE=1, or a missing lock, resolves the pin against
# today's PyPI and rewrites requirements.lock.
# The pin is vLLM 0.33.0, the newest release LMCache 0.5.7.post1 runs with (vllm_lmcache/README.md), so the two
# vLLM baselines differ by LMCache alone.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$HERE/.venv/bin/python
LOCK=$HERE/requirements.lock
VLLM_VERSION=${VLLM_VERSION:-0.33.0}
# uv 0.12.17 and CPython 3.12.14 built the frozen venv (.venv/pyvenv.cfg)
[ -x "$PY" ] || uv venv --python 3.12.14 "$HERE/.venv"
if [ "${RESOLVE:-0}" = 1 ] || [ ! -s "$LOCK" ]; then
  uv pip install --python "$PY" "vllm==$VLLM_VERSION"
  uv pip freeze --python "$PY" > "$LOCK"
else
  uv pip sync --python "$PY" "$LOCK"
fi
diff <(LC_ALL=C sort "$LOCK") <(uv pip freeze --python "$PY" | LC_ALL=C sort) \
  || { echo "STOP: .venv differs from requirements.lock (< lock, > .venv)"; exit 1; }
"$PY" -c 'import vllm, torch; print("vllm", vllm.__version__, "torch", torch.__version__, "cuda available", torch.cuda.is_available())'
