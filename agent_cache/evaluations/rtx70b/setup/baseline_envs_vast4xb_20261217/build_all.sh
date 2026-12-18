#!/usr/bin/env bash
# Copied for the box vast4xb_20261217 from the Vast box's (vast4x_20261216) by new_box_copies.sh, 2026-12-17; B 1600 GiB, settle no.
# Build the four vLLM-family venvs with main's setup.sh scripts (uv 0.12.17, CPython 3.12.14), one at a time.
L=$(cd "$(dirname "$0")" && pwd)
export PATH=/home/wanhr/.local/bin:$PATH
# The box exports Vast's uv settings (UV_PYTHON_INSTALL_DIR=/opt/python, root-owned; only-managed; copy) and its
# /opt/sglang venv; main built with uv's defaults, so clear them.
unset HF_HOME UV_PYTHON_INSTALL_DIR UV_PYTHON_PREFERENCE UV_LINK_MODE VIRTUAL_ENV
cd /home/wanhr/sglang/agent_cache/baselines
echo "uv: $(uv --version)"
for s in vllm_lmcache vllm_vanilla tokencake continuum; do
  t=$(date +%s)
  echo "$(date -u +%FT%TZ) $s start"
  bash "$s/setup.sh" > "$L/$s.log" 2>&1
  rc=$?; echo "$(date -u +%FT%TZ) $s rc=$rc in $(( $(date +%s) - t )) s: $(tail -1 "$L/$s.log")"
done
echo "ALL BUILT $(date -u +%FT%TZ)"
