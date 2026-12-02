"""The returning requests of the common set (every arm sent them before the cut): the four rules against GPU-only
Continuum, as ../../compare_c30_baselines/README.txt states them (median, mean, where Continuum is lower, tails).
Uses c30_baseline_figures.py's loading and common set; writes nothing but a temporary folder.
  cd agent_cache/scripts && ../baselines/tokencake/.venv/bin/python -B ../results/campaign30/checks/common_returning.py"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, "/home/wanhr/sglang/agent_cache/scripts")
import c30_baseline_figures as f  # noqa: E402
import c30_records as rec  # noqa: E402

owners = rec.conv_owners([os.path.join(f.RES, run, programs, "client.jsonl")
                          for c in (30, 34, 40) for run, programs in f.manifest(c).values()])
loaded = {}
with tempfile.TemporaryDirectory(prefix="c30_common_") as tmp:
    for a in f.ARMS:
        loaded[a.key] = f.load(a, tmp, owners, tmp)
common = f.common_keys(loaded)
ret = sorted(k for k in common if k[2] > 0)
print(f"common set: {len(common):,} requests, {len({k[0] for k in common})} users, "
      f"{sum(1 for k in common if k[2] == 0)} first, {len(ret):,} returning")
ours = np.array([loaded["ec_full"]["before"][k].ttft for k in ret])
cont = np.array([loaded["continuum"]["before"][k].ttft for k in ret])
for name, v in (("ec_full", ours), ("continuum", cont)):
    print(f"{name:10s} returning: median {np.median(v):.2f}, mean {v.mean():.2f}, 95th {np.percentile(v, 95):.1f}, "
          f"99th {np.percentile(v, 99):.1f}, over 100 s {int((v > 100).sum())}, longest {v.max():.0f} s")
lower = [p for p in range(1, 100) if np.percentile(cont, p) < np.percentile(ours, p)]
print(f"percentiles (1 to 99) where continuum is lower: {lower}")
