#!/usr/bin/env bash
# Download the weeks of the FreeInference Agentic Trace (harvardMadsys/freeinference_agentic_trace, CC BY 4.0) that
# data/converted/freeinference_16w.programs.jsonl.gz was built from, skipping files already on disk: each week's
# manifest, checked against the one that build read, then the day files it lists. From the host, in agent_cache/:
#   bash scripts/fetch_freeinference.sh [week ...]    (default: all 16 weeks)
# The converter (scripts/convert_freeinference.py) checks every day file against its manifest entry, so a short or
# changed download stops it there. Writes data/freeinference_agentic/release/ (git-ignored), or OUT when set.
set -uo pipefail
# The build fetched from main on 2026-11-18 and 2026-11-19 and recorded no dataset commit; the manifest hashes below
# pin that release. Setting REV to a commit whose manifests match them pins the download too.
REV=${REV:-main}
BASE=https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace/resolve/$REV/release
OUT=${OUT:-data/freeinference_agentic/release}
declare -A MANIFEST_SHA256=(
  [2026-05-17_2026-05-23]=ee47aab41342750b6dd66388ee43891e4e0b28cdd203435b54ec9742528c5153
  [2026-05-24_2026-05-30]=6abd5d3463f0d1366f14f034595a2f0308647f842aaf55037ed48c4ca0319119
  [2026-05-31_2026-06-06]=96191219dd2602fbc6ae18e051e55bfa1775d6fbca8ff7f5894c17bed1f109be
  [2026-06-07_2026-06-13]=cb568f2be6d718d015ff67886042f86ac43637d73a61995ad6010e64177dcf56
  [2026-06-14_2026-06-20]=47944e2405f869acc1fcc472c93a75dbb33d48bc8ad6bfa23b9c48e9bc2c1b41
  [2026-06-21_2026-06-27]=534f160161e773a39da4305c4876f1dea9c3ead87a95f47e1c392f3f4b48652d
  [2026-06-28_2026-07-04]=cda14bf1036c8b4420db2ed231c288986ea9a3b511b9d7e2e73fc299532f719b
  [2026-07-05_2026-07-11]=e36baf89867d12ee823fd354573c3652ef9a0d6c1646e15707b12a1f00d3fc57
  [2026-07-12_2026-07-18]=7dc8bc2bc0807644a41fb33962d5d61d5aa12fe0fc3c4170720d0d08491829ee
  [2026-07-19_2026-07-25]=c38a60aea9968cfc3c03a05b12c8f5b05f732447e04f7fb688d6497f84224b7d
  [2026-07-26_2026-08-01]=525bf96630938f1e974221292f6ba56a8b5f164e38e6defce3205926e3208c3f
  [2026-08-02_2026-08-08]=997985833fcb79171c36fb82ad1c04b26cc0345bdc8c1fa029a74fab276bcbc2
  [2026-08-09_2026-08-15]=d1991a987cab6051bc96e9a2803144b8ea1624014717a666dbe3f2d43bb1aa0a
  [2026-08-16_2026-08-22]=e98ea4ee454123ade7ef5c7cfe18a87dc5da69c813129664b9462a192c3c3d3d
  [2026-08-23_2026-08-29]=a528a86738a8d4d1b254bea5fbf7fb01d49ae03bc5f76b794a8084eae8547f0a
  [2026-08-30_2026-09-05]=a0db5cf1a9d50315898a54e6c540bc0349ec18c1707883bc132f0b027ff8a554
)
WEEKS=${*:-$(printf '%s\n' "${!MANIFEST_SHA256[@]}" | sort)}
for W in $WEEKS; do
  [ -n "${MANIFEST_SHA256[$W]:-}" ] || { echo "STOP: $W is not a week of the evaluated trace"; exit 1; }
  mkdir -p "$OUT/$W/traces"
  M=$OUT/$W/manifest.json
  # A manifest is moved into place only once it checks, so a changed or cut-short download is fetched again.
  if [ "$(sha256sum "$M" 2>/dev/null | cut -d' ' -f1)" != "${MANIFEST_SHA256[$W]}" ]; then
    curl -sL --fail --max-time 120 -o "$M.part" "$BASE/$W/manifest.json" || echo "FAILED $W manifest"
    [ "$(sha256sum "$M.part" 2>/dev/null | cut -d' ' -f1)" = "${MANIFEST_SHA256[$W]}" ] || {
      echo "STOP: $W/manifest.json at $REV differs from the one the evaluated trace was built from (kept as $M.part);"
      echo "  set REV to a dataset commit that holds it and run again"; exit 1; }
    mv "$M.part" "$M"
  fi
done
failed=0
for W in $WEEKS; do
  n=0; got=0
  for F in $(python3 -I -c 'import json, sys; print(" ".join(json.load(open(sys.argv[1]))["files"]))' "$OUT/$W/manifest.json"); do
    n=$((n + 1))
    [ -s "$OUT/$W/$F.zst" ] && continue
    curl -sL --fail --max-time 1800 -o "$OUT/$W/$F.zst" "$BASE/$W/$F.zst" && got=$((got + 1)) || { echo "FAILED $W $F"; rm -f "$OUT/$W/$F.zst"; failed=$((failed + 1)); }
  done
  echo "$W: $n files listed, $got downloaded now, $(ls "$OUT/$W/traces" | wc -l) on disk"
done
du -sh "$OUT"
# A missing day file would only shrink the converted trace, so a failed download fails the fetch; run it again.
[ "$failed" -eq 0 ] || { echo "STOP: $failed day files failed to download; run again (files on disk are kept)"; exit 1; }
