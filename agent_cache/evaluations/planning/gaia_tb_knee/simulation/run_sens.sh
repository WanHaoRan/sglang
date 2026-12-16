#!/bin/bash
# all sensitivity variants, five at a time (CPU only, nice 19 via run.sh)
cd /home/wanhr/agent_cache_dev/gaia_tb_knee/simulation
V="distinct_kv decode_only_kv no_pool_sharing no_cross_cache no_hold evict_lru no_overlap seed1 seed2 dec14_two_term dec14_below_knee pre14_direct_chunks fit30_rate_only h2d_slow h2d_fast"
for v in $V; do
  while [ "$(pgrep -fc 'sens.py --variant')" -ge 5 ]; do sleep 5; done
  ./run.sh sens.py --variant $v > sens_$v.log 2>&1 &
  sleep 1
done
wait
echo ALL SENS DONE
