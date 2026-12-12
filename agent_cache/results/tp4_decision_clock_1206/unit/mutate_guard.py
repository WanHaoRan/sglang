"""Run the read-order guard's test against two mutants of the guard; each must fail.

  container: python3 mutate_guard.py <tp_refused | dp_admitted | none>
"""
import sys
import unittest

import sglang.srt.arg_groups.hicache_hook as hook

sys.path.insert(0, "/sgl-workspace/sglang/test/registered/unit/mem_cache")
import test_oracle_v2_flags as t

GUARD = "    if cfg.pp_size != 1 or cfg.enable_dp_attention:\n"
MUTANTS = {
    "none": GUARD,
    # TP > 1 refused again
    "tp_refused": "    if cfg.tp_size != 1 or cfg.pp_size != 1 or cfg.enable_dp_attention:\n",
    # DP attention no longer refused
    "dp_admitted": "    if cfg.pp_size != 1:\n",
}

mutant = sys.argv[1]
source = open(hook.__file__).read()
assert source.count(GUARD) == 1, "the guard line moved: update GUARD"
# Redefines the hook's functions in its own module; handle_hicache finds the mutant by name.
exec(compile(source.replace(GUARD, MUTANTS[mutant]), hook.__file__, "exec"), hook.__dict__)
suite = unittest.TestSuite([t.TestOracleV2Flags("test_deadline_order_prerequisites")])
result = unittest.TextTestRunner(verbosity=0, stream=open("/dev/null", "w")).run(suite)
print(mutant, "PASS" if result.wasSuccessful() else "FAIL")
