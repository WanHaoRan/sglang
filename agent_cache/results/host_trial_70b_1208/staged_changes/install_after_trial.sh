#!/usr/bin/env bash
# Install the staged changes once the host trial is over (README.md here, "After the trial", step 2), for the host
# size H its rule chose. Read-only checks first; then, with a backup of every file it changes:
#  1. after_trial.patch onto the checkout (7 files under agent_cache/, one of them new);
#  2. TokenCake's patch onto its fork (baselines/tokencake/src/TokenCake);
#  3. evaluations/rtx70b/launcher.patch cut again from the checkout (every launcher file the row changes against HEAD),
#     and checked: applied to HEAD's files it gives the checkout's, byte for byte;
#  4. the handoff for H: section 2 (handoff_s2_edits.py), then 0, 1, 5, 6 and 7 (handoff_s5_edits.py);
#  5. chain_after_trial.sh and check_gate.sh copied into the trial's folder (the chain runs from there).
# Stops at the first check that fails, before changing anything, or names the step that failed after.
#   host: bash /home/wanhr/sglang/agent_cache/results/host_trial_70b_1208/staged_changes/install_after_trial.sh <600|800>
set -u
AC=${AC:-/home/wanhr/sglang/agent_cache}
ROOT=$(dirname "$AC")
D=$AC/results/host_trial_70b_1208
SC=$D/staged_changes
TC=$AC/baselines/tokencake/src/TokenCake
TCP=baselines/tokencake/patches/0001-pin-the-cpu-tier-at-its-exact-size.patch
BACKUPS=${BACKUPS:-/home/wanhr/rtx70b_backups}
H=${1:-}
case "$H" in 600|800) ;; *) echo "STOP: name the host size, 600 or 800"; exit 2 ;; esac
cd "$AC" || exit 1

# the launcher files this row changes against HEAD (launcher.patch's set): the 8 of 2026-12-05, TokenCake's setup.sh,
# and its new patch file
LAUNCHER_FILES="scripts/start_server.sh baselines/common/lib.sh baselines/common/run_baselines.sh
baselines/vllm_vanilla/start_server.sh baselines/vllm_lmcache/start_server.sh baselines/tokencake/start_server.sh
baselines/continuum/start_server.sh evaluations/scripts/check_model.sh baselines/tokencake/setup.sh $TCP"

# --- checks (read-only)
others=$(pgrep -f '(^|/)bash .*(run_tests|run_baselines|check_model|run_campaigns|chain_[a-z_]+|sweep_70B)\.sh')
[ -z "$others" ] || { echo "STOP: a driver is running (pids $(echo $others)): the trial is not over"; exit 1; }
for p in h800/70B_FreeInference/points/n48_s0 h600/70B_FreeInference/points/n48_s0 \
         h600/70B_FreeInference/points/n24_s0 h800/70B_FreeInference/points/n24_s0; do
  grep -q '^unified DONE ' "$D/$p/launcher.log" 2> /dev/null || { echo "STOP: $p has no DONE line: the trial is not over"; exit 1; }
done
git apply --check "$SC/after_trial.patch" || { echo "STOP: after_trial.patch does not apply (already installed?)"; exit 1; }
[ -d "$TC/.git" ] || { echo "STOP: no TokenCake fork at $TC"; exit 1; }
[ -z "$(git -C "$TC" status --porcelain --untracked-files=no)" ] \
  || { echo "STOP: TokenCake's fork has local changes (git -C $TC status)"; exit 1; }
for f in chain_after_trial.sh check_gate.sh; do
  [ ! -e "$D/$f" ] || cmp -s "$SC/$f" "$D/$f" || { echo "STOP: $D/$f exists and differs from the staged copy"; exit 1; }
done
for f in handoff_s2_edits.py handoff_s5_edits.py chain_after_trial.sh check_gate.sh; do
  [ -s "$SC/$f" ] || { echo "STOP: $SC/$f is missing"; exit 1; }
done
echo "checks: the trial's four runs DONE, no driver, the patch applies, TokenCake's fork clean"

# --- backups
B=$BACKUPS/install_after_trial_$(date -u +%Y%m%dT%H%MZ)
mkdir -p "$B" || { echo "STOP: cannot write $B"; exit 1; }
tar -C "$AC" -cf "$B/agent_cache_files.tar" $(cd "$AC" && ls -d $LAUNCHER_FILES evaluations/models/llama3_3_70b.env \
  evaluations/rtx70b/launcher.patch evaluations/RTX_70B_HANDOFF.md 2> /dev/null) || { echo "STOP: backup failed"; exit 1; }
git -C "$TC" rev-parse HEAD > "$B/tokencake_head.txt"
git -C "$ROOT" status --short > "$B/git_status_before.txt"
echo "backup: $B"

# --- 1. the patch
git apply "$SC/after_trial.patch" || { echo "STOP: step 1, git apply failed; the backup is in $B"; exit 1; }
echo "1. after_trial.patch applied: $(git apply --numstat "$SC/after_trial.patch" | wc -l) files"
# --- 2. TokenCake's fork
git -C "$TC" apply --check "$AC/$TCP" && git -C "$TC" apply "$AC/$TCP" \
  || { echo "STOP: step 2, TokenCake's patch does not apply to its fork; step 1 is in place; the backup is in $B"; exit 1; }
echo "2. TokenCake's patch applied: $(git -C "$TC" diff --stat | tail -1)"
# --- 3. launcher.patch, cut again and checked
NEWP=$B/launcher.patch.new
: > "$NEWP"
for f in $LAUNCHER_FILES; do
  if git -C "$ROOT" cat-file -e "HEAD:agent_cache/$f" 2> /dev/null; then
    git -C "$ROOT" show "HEAD:agent_cache/$f" | diff -u --label "a/agent_cache/$f" --label "b/agent_cache/$f" - "$f" >> "$NEWP"
  else
    diff -u --label /dev/null --label "b/agent_cache/$f" /dev/null "$f" >> "$NEWP"
  fi
  [ $? -le 1 ] || { echo "STOP: step 3, diff failed on $f; steps 1 and 2 are in place; the backup is in $B"; exit 1; }
done
T=$(mktemp -d)
for f in $LAUNCHER_FILES; do
  mkdir -p "$T/agent_cache/$(dirname "$f")"
  git -C "$ROOT" show "HEAD:agent_cache/$f" > "$T/agent_cache/$f" 2> /dev/null || rm -f "$T/agent_cache/$f"
done
(cd "$T" && git init -q && git apply "$NEWP") || { echo "STOP: step 3, the new launcher.patch does not apply to HEAD's files; steps 1 and 2 are in place"; exit 1; }
for f in $LAUNCHER_FILES; do
  cmp -s "$T/agent_cache/$f" "$f" || { echo "STOP: step 3, the new launcher.patch does not reproduce $f"; exit 1; }
done
rm -rf "$T"
cp "$NEWP" evaluations/rtx70b/launcher.patch
echo "3. launcher.patch cut again: $(grep -c '^+++ ' evaluations/rtx70b/launcher.patch) files, $(wc -l < evaluations/rtx70b/launcher.patch) lines; applied to HEAD's files it reproduces the checkout's"
# --- 4. the handoff: section 2 for H, then sections 0, 1, 5, 6 and 7 for the sweep as main's cells
python3 -B "$SC/handoff_s2_edits.py" "$AC/evaluations/RTX_70B_HANDOFF.md" "$H" \
  || { echo "STOP: step 4, the handoff's section 2 edits failed; steps 1 to 3 are in place"; exit 1; }
python3 -B "$SC/handoff_s5_edits.py" "$AC/evaluations/RTX_70B_HANDOFF.md" "$H" \
  || { echo "STOP: step 4, the handoff's section 5 edits failed; steps 1 to 3 and section 2 are in place"; exit 1; }
echo "4. the handoff edited for H = $H"
# --- 5. the chain and its gate beside the trial
cp "$SC/chain_after_trial.sh" "$SC/check_gate.sh" "$D/" && echo "5. chain_after_trial.sh and check_gate.sh copied to $D"
for f in $LAUNCHER_FILES; do bash -n "$f" 2> /dev/null || case "$f" in *.sh) echo "WARNING: $f does not parse" ;; esac; done
echo "installed for H = $H; tracked files changed now: $(git -C "$ROOT" status --short | grep -c '^ M')"
