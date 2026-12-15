#!/bin/bash
# usage: run.sh script.py [args]  -- CPU only, capped memory, lowest priority (the GPU stays unused)
ulimit -v ${SIM_VMEM:-4000000}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
cd /home/wanhr/agent_cache_dev/gaia_tb_knee/simulation
exec nice -n 19 ionice -c3 /home/wanhr/agent_cache_dev/venv_lmc/bin/python -B "$@"
