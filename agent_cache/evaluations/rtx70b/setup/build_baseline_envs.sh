#!/usr/bin/env bash
# RTX_70B_HANDOFF.md section 3.6 as one script: the four vLLM-family environments at the frozen versions, plus
# FlashInfer 0.3.0 in Continuum's. The blocks are the handoff's; two streams run side by side (the PyPI pair, then the
# two forks one after the other), each build's full output goes to its own log, and the handoff's lines are printed.
#   host: bash /home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/build_baseline_envs.sh
# Touches: baselines/{vllm_vanilla,vllm_lmcache,tokencake,continuum}/.venv, src/ and wheels/ of the two forks (all
# git-ignored), the forks' requirements.lock (rewritten by their setup.sh; want unchanged), continuum/requirements.lock
# (FlashInfer added: the handoff's recorded deviation); logs in evaluations/rtx70b/setup/baseline_envs/.
# uv: /home/wanhr/.local/bin/uv (0.12.8, copied from the sglang_hicache container; the host had none).
set -uo pipefail
export PATH=/home/wanhr/.local/bin:$PATH
BL=/home/wanhr/sglang/agent_cache/baselines
LOGS=/home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/baseline_envs
mkdir -p "$LOGS"
command -v uv > /dev/null || { echo "STOP: no uv on PATH"; exit 1; }
echo "$(date -u +%FT%TZ) start; $(uv --version)"

pypi_pair() {  # block 1
  cd "$BL" && for s in vllm_vanilla vllm_lmcache; do
    ( cd "$s" && { [ -x .venv/bin/python ] || uv venv -q --python 3.12 .venv; } \
        && uv pip install -q --python .venv/bin/python -r requirements.lock && echo "installed: $s" ) > "$LOGS/$s.log" 2>&1
    echo "$(date -u +%FT%TZ) $(tail -1 "$LOGS/$s.log")"
  done
}

forks() {  # blocks 2 and 3
  cd "$BL" && bash tokencake/setup.sh > "$LOGS/tokencake_setup.log" 2>&1
  echo "$(date -u +%FT%TZ) tokencake setup rc=$?: $(tail -2 "$LOGS/tokencake_setup.log" | tr '\n' ' ')"
  bash continuum/setup.sh > "$LOGS/continuum_setup.log" 2>&1
  echo "$(date -u +%FT%TZ) continuum setup rc=$?: $(tail -2 "$LOGS/continuum_setup.log" | tr '\n' ' ')"
  echo "lock files changed by the rebuild: $(git -C /home/wanhr/sglang status --short -- agent_cache/baselines | grep -c 'requirements.lock')"
  git -C /home/wanhr/sglang diff --stat -- agent_cache/baselines/tokencake/requirements.lock agent_cache/baselines/continuum/requirements.lock
  cd "$BL/continuum" \
    && uv pip install -q --python .venv/bin/python --exclude-newer 2025-09-16T00:00:00Z flashinfer-python==0.3.0 > "$LOGS/continuum_flashinfer.log" 2>&1 \
    && uv pip freeze --python .venv/bin/python > requirements.lock \
    && echo "lock diff: $(git -C /home/wanhr/sglang diff --stat -- agent_cache/baselines/continuum/requirements.lock | tail -1)"
  git -C /home/wanhr/sglang diff -U0 -- agent_cache/baselines/continuum/requirements.lock | grep -E '^[-+][^-+]' > "$LOGS/continuum_lock_added.txt"
  echo "continuum lock: $(grep -c '^+' "$LOGS/continuum_lock_added.txt") lines added, $(grep -c '^-' "$LOGS/continuum_lock_added.txt") removed ($LOGS/continuum_lock_added.txt)"
}

pypi_pair > "$LOGS/stream_pypi.txt" 2>&1 &
A=$!
forks > "$LOGS/stream_forks.txt" 2>&1 &
B=$!
wait "$A"; wait "$B"
cat "$LOGS/stream_pypi.txt" "$LOGS/stream_forks.txt"

# block 4: the versions and the forks' commits
cd "$BL" && for s in vllm_vanilla vllm_lmcache tokencake continuum; do
  echo "$s: $("$s/.venv/bin/python" -c "
import importlib.metadata as m
def v(p):
    try: return m.version(p)
    except Exception: return '-'
print(' '.join(f'{p}={v(p)}' for p in ('vllm', 'torch', 'triton', 'flashinfer-python', 'lmcache')))")"
done
echo "tokencake fork: $(git -C tokencake/src/TokenCake rev-parse --short HEAD); continuum fork: $(git -C continuum/src/vllm-continuum rev-parse --short HEAD)"
echo "$(date -u +%FT%TZ) end"
