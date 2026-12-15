"""Build every run's decode-line intervals (intervals.build) into intervals_all.pkl. Recreated 2026-12-08 after the
reboot from the previous attempt's transcript (its heredoc build_all.py)."""
import pickle
import time

import numpy as np

import intervals as iv

OUT = "/home/wanhr/agent_cache_dev/gaia_tb_knee/cal30b/intervals_all.pkl"

if __name__ == "__main__":
    allr = {}
    for tag in iv.TAGS:
        t = time.time()
        o = iv.build(tag)
        allr[tag] = o
        rows = o["rows"]
        busy = [r for r in rows if r["c_min_decoding"] >= 1 and r["B_start"] >= 1 and r["B_end"] >= 1]
        sat = [r for r in busy if r["q_start"] > 0 and r["q_end"] > 0]
        nopre = [r for r in busy if r["n_pre"] == 0]
        print(f"{tag:20s} rows {len(rows):6d} busy {len(busy):6d} sat {len(sat):6d} busy&nopre {len(nopre):6d} | "
              f"npre mean(busy) {np.mean([r['n_pre'] for r in busy]):.2f} | {time.time()-t:.1f}s", flush=True)
    pickle.dump(allr, open(OUT, "wb"))
