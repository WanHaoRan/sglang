#!/usr/bin/env bash
# Freeze the TP engine copy: HEAD's python/ (which must equal commit 1f68567e93's, the tree of
# frozen/engine_main1f68_20261201) plus the working tree's change under python/, into agent_cache/frozen/<name>/python.
# The change goes beside it as tp_change.patch; every changed file is compared with the working tree afterwards.
#   host: bash /home/wanhr/sglang/agent_cache/results/tp4_decision_clock_1206/freeze_engine.sh <name>
# Prints the files the patch changes, the comparison and the copy's tree hash (the handoff's engine hash command).
set -euo pipefail
REPO=/home/wanhr/sglang
NAME=${1:?usage: freeze_engine.sh <name>}
DEST=$REPO/agent_cache/frozen/$NAME
[ -e "$DEST" ] && { echo "STOP: $DEST exists; a frozen copy is never edited, pick a new name"; exit 1; }
[ -z "$(git -C "$REPO" diff --stat 1f68567e93 HEAD -- python/)" ] \
  || { echo "STOP: HEAD's python/ differs from 1f68567e93"; exit 1; }
mkdir -p "$DEST"
git -C "$REPO" archive HEAD python | tar -x -C "$DEST"
PATCH=$DEST/tp_change.patch
git -C "$REPO" diff HEAD -- python/ > "$PATCH"
git -C "$REPO" ls-files --others --exclude-standard python/ | while read -r f; do
  (cd "$REPO" && git diff --no-index -- /dev/null "$f" >> "$PATCH" || true)
done
# patch, not git apply: inside this repository git apply reads the paths from its root and skips them
patch -p1 --quiet --forward --no-backup-if-mismatch -d "$DEST" < "$PATCH"
echo "patched files:"; grep -E '^\+\+\+ b/' "$PATCH" | sed 's|^+++ b/|  |'
bad=0
for f in $(grep -E '^\+\+\+ b/' "$PATCH" | sed 's|^+++ b/||'); do
  cmp -s "$REPO/$f" "$DEST/$f" || { echo "DIFFERS: $f"; bad=$((bad + 1)); }
done
echo "differing from the working tree: $bad (want 0)"
[ "$bad" = 0 ] || { echo "STOP: the copy is not HEAD plus the change; delete $DEST before a retry"; exit 1; }
echo "tree hash: $(cd "$DEST" && find python -type f -name '*.py' | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-16)"
