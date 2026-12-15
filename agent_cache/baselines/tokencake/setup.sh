#!/usr/bin/env bash
# Build TokenCake: the authors' fork at the pinned commit, installed as its README says (VLLM_USE_PRECOMPILED=1, uv) on
# the kernels of the official vLLM 0.22.0 wheel, which it is based on and whose compiled parts it leaves unchanged
# (csrc/, rust/, cmake/ equal v0.22.0; checked 2026-11-21). Resolved as PyPI stood on its commit day, plus the
# experiment tools' dependencies from tools/tokencake_experiments/README.md, then checked against requirements.lock.
#   host: bash /home/wanhr/sglang/agent_cache/baselines/tokencake/setup.sh
# Touches: src/TokenCake (clone), wheels/ (the 249 MB vLLM wheel), .venv (about 8 GB), all git-ignored. It stops when
# the environment differs from requirements.lock, and it never rewrites the lock.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=https://github.com/pku-lemonade/TokenCake
COMMIT=1901ebf31fdf63590148e61d5c2f65e9fb7ec010      # 2026-09-28, the repository's head on 2026-11-21
WHEEL=vllm-0.22.0-cp38-abi3-manylinux_2_28_x86_64.whl
WHEEL_SHA256=c387a977e35795e8f77b009e019e69722963819c26b55e4a679e09d4279ae35d   # PyPI's digest, checked below
SRC=$HERE/src/TokenCake
PY=$HERE/.venv/bin/python
[ -d "$SRC/.git" ] || git clone --depth 1 "$REPO" "$SRC"
git -C "$SRC" fetch -q --depth 1 origin "$COMMIT" && git -C "$SRC" checkout -q --force "$COMMIT"
mkdir -p "$HERE/wheels"
if [ ! -s "$HERE/wheels/$WHEEL" ]; then
  URL=$(curl -s https://pypi.org/pypi/vllm/0.22.0/json | python3 -c "import json,sys; print([f['url'] for f in json.load(sys.stdin)['urls'] if f['filename']=='$WHEEL'][0])")
  curl -s -L -o "$HERE/wheels/$WHEEL" "$URL"
fi
[ "$(sha256sum "$HERE/wheels/$WHEEL" | cut -d' ' -f1)" = "$WHEEL_SHA256" ] || { echo "STOP: $WHEEL does not match PyPI's digest"; exit 1; }
# uv 0.12.17 and CPython 3.12.14 built the evaluation's venv (.venv/pyvenv.cfg)
[ -x "$PY" ] || uv venv --python 3.12.14 "$HERE/.venv"
# The README's --torch-backend=auto picks the torch build from the host's driver;
# cu130 is what it picked on the H200 box (driver 580.173.02), the +cu130 torch of requirements.lock.
( cd "$SRC" && VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_LOCATION="$HERE/wheels/$WHEEL" SETUPTOOLS_SCM_PRETEND_VERSION=0.22.0 \
    uv pip install --python "$PY" --exclude-newer 2026-09-29T00:00:00Z -e . --torch-backend=cu130 )
uv pip install --python "$PY" --exclude-newer 2026-09-29T00:00:00Z httpx aiohttp psutil prometheus-client pydantic numpy matplotlib
uv pip check --python "$PY"
# the lock's -e line names this checkout's resolved path, so a clone elsewhere differs there
diff <(LC_ALL=C sort "$HERE/requirements.lock") <(uv pip freeze --python "$PY" | LC_ALL=C sort) \
  || { echo "STOP: .venv differs from requirements.lock (< lock, > .venv)"; exit 1; }
"$PY" -c 'import torch, vllm, vllm._C; from vllm.tokencake.config import TokenCakeConfig; print("vllm", vllm.__version__, "torch", torch.__version__, "tokencake ok")'
