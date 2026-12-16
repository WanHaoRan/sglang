#!/usr/bin/env bash
# Copies of the Vast box's box-named scripts for a new box (evaluations/RTX_70B_NEW_BOX_HANDOFF.md §4.3), so that the
# new box's logs and records land in folders of its own and the Vast box's (2026-12-16) stay as they are:
#   setup/baseline_envs_<BOX>/build_all.sh   per-venv logs beside it
#   setup/lmcache036_sm120_<BOX>/            build.sh, build_c_ops.py; build.log beside them
#   setup/nccl_bench_<BOX>/                  run_all.sh, run_tune.sh, allreduce_bench.py, allreduce_check.py; logs beside
#   setup/pool_probe_<BOX>/pool_probe.sh     run folders results/pool_probe_70b_<BOX>/<method>_<P>/
#   results/calib_70b_<BOX>/                 chain.sh, check_gate.sh, calib_rule.py: the check at H, the gate, the caps
# B: every disk tier's budget in GiB (chain.sh's B; a multiple of 4: Continuum's is a worker's quarter). SETTLE: whether
# each calibration cap rests the drive before its boot (the handoff's §4.2 decides). Refuses to overwrite a copy.
#   host: bash /home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/new_box_copies.sh <BOX> <B GiB> <yes|no>
set -u
AC=/home/wanhr/sglang/agent_cache
S=evaluations/rtx70b/setup
OLD=vast4x_20261216
BOX=${1:?BOX}; B=${2:?B in GiB}; SETTLE=${3:?yes or no}
[[ "$BOX" =~ ^[a-z0-9_]+$ ]] && [ "$BOX" != "$OLD" ] || { echo "STOP: BOX is lower-case letters, digits and _, not $OLD"; exit 1; }
[[ "$B" =~ ^[0-9]+$ ]] && [ $((B % 4)) = 0 ] || { echo "STOP: B is a whole number of GiB, a multiple of 4 (got $B)"; exit 1; }
case "$SETTLE" in yes|no) ;; *) echo "STOP: SETTLE is yes or no (got $SETTLE)"; exit 1 ;; esac
cd "$AC" || exit 1
CAL=results/calib_70b_$BOX
NEW="$S/baseline_envs_$BOX $S/lmcache036_sm120_$BOX $S/nccl_bench_$BOX $S/pool_probe_$BOX $CAL"
for d in $NEW; do [ ! -e "$d" ] || { echo "STOP: $d exists"; exit 1; }; done
grep -qx 'H=400; R=100; B=1600; TC_GIB=256' results/calib_70b_$OLD/chain.sh \
  && grep -qE '^  make_point "\$D/h\$H" "\$c" 461 3600 unified yes ' results/calib_70b_$OLD/chain.sh \
  || { echo "STOP: results/calib_70b_$OLD/chain.sh is not the one this script edits"; exit 1; }
mkdir -p $NEW
cp -p $S/baseline_envs_$OLD/build_all.sh $S/baseline_envs_$BOX/
cp -p $S/lmcache036_sm120/build.sh $S/lmcache036_sm120/build_c_ops.py $S/lmcache036_sm120_$BOX/
cp -p $S/nccl_bench/run_all.sh $S/nccl_bench/run_tune.sh $S/nccl_bench/allreduce_bench.py $S/nccl_bench/allreduce_check.py \
  $S/nccl_bench_$BOX/
sed -i "s#setup/nccl_bench\$#setup/nccl_bench_$BOX#" $S/nccl_bench_$BOX/run_all.sh $S/nccl_bench_$BOX/run_tune.sh
cp -p $S/pool_probe/pool_probe.sh $S/pool_probe_$BOX/
sed -i "s#pool_probe_70b_$OLD#pool_probe_70b_$BOX#g" $S/pool_probe_$BOX/pool_probe.sh
cp -p results/calib_70b_$OLD/chain.sh results/calib_70b_$OLD/check_gate.sh results/calib_70b_$OLD/calib_rule.py $CAL/
sed -i "s#calib_70b_$OLD#calib_70b_$BOX#g" $CAL/chain.sh $CAL/check_gate.sh $CAL/calib_rule.py
sed -i "s#^H=400; R=100; B=1600; TC_GIB=256\$#H=400; R=100; B=$B; TC_GIB=256#" $CAL/chain.sh
[ "$SETTLE" = yes ] || sed -i -E 's#^(  make_point "\$D/h\$H" "\$c" 461 3600 unified) yes #\1 no #' $CAL/chain.sh
for f in $S/baseline_envs_$BOX/build_all.sh $S/lmcache036_sm120_$BOX/build.sh $S/nccl_bench_$BOX/run_all.sh \
         $S/nccl_bench_$BOX/run_tune.sh $S/pool_probe_$BOX/pool_probe.sh $CAL/chain.sh $CAL/check_gate.sh; do
  sed -i "2i # Copied for the box $BOX from the Vast box's ($OLD) by new_box_copies.sh, $(date -u +%F); B $B GiB, settle $SETTLE." "$f"
done
bad=0
for f in $S/nccl_bench_$BOX/run_all.sh $S/nccl_bench_$BOX/run_tune.sh; do
  [ "$(grep -cE "^C?D=.*setup/nccl_bench_$BOX\$" "$f")" = 2 ] || { echo "  $f: D and CD are not the copy's folder"; bad=1; }
done
for f in $S/pool_probe_$BOX/pool_probe.sh $CAL/check_gate.sh $CAL/calib_rule.py; do
  ! grep -v 'by new_box_copies\.sh' "$f" | grep -q "$OLD" || { echo "  $f still names $OLD"; bad=1; }
done
[ "$(grep -c "calib_70b_$OLD" $CAL/chain.sh)" = 0 ] && grep -qx "H=400; R=100; B=$B; TC_GIB=256" $CAL/chain.sh \
  && grep -qE "^  make_point \"\\\$D/h\\\$H\" \"\\\$c\" 461 3600 unified $SETTLE " $CAL/chain.sh || { echo "  $CAL/chain.sh: folder, B or settle"; bad=1; }
for f in $S/baseline_envs_$BOX/build_all.sh $S/lmcache036_sm120_$BOX/build.sh $S/nccl_bench_$BOX/*.sh \
         $S/pool_probe_$BOX/pool_probe.sh $CAL/chain.sh $CAL/check_gate.sh; do
  bash -n "$f" || { echo "  $f: syntax"; bad=1; }
done
[ "$bad" = 0 ] && echo "copies for $BOX: ok (B $B GiB, settle $SETTLE): $NEW" || { echo "copies for $BOX: NOT ok"; exit 1; }
