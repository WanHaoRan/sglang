"""h2d copy times and load-hold steps from the parsed 14B server logs (cal14b npz). CPU only."""
import numpy as np, glob, os
NPZ = "/home/wanhr/agent_cache_dev/gaia_tb_knee/cal14b/npz/"
for name in ("cap_unified_n24", "cap_unified_n48", "rate_unified_r025", "rate_unified_r100"):
    z = np.load(NPZ + name + ".npz")
    h = z["h2d"]; hold = z["hold"]; dec = z["dec"]; pre = z["pre"]
    tok, ms = h[:, 1], h[:, 2]
    big = tok >= 8192
    print(name, "h2d events", len(h), "tokens p50 %.0f mean %.0f" % (np.median(tok), tok.mean()),
          "| us/token (>=8192 tok): p50 %.2f mean-ratio %.2f" % (np.median(1e3 * ms[big] / tok[big]), 1e3 * ms[big].sum() / tok[big].sum()),
          "| fit ms = a + b tok:", np.round(np.polyfit(tok, ms, 1)[::-1], 4))
    if len(hold):
        st = hold[:, 1]; ld = hold[:, 2]
        print("   holds", len(hold), "steps p50 %.0f mean %.2f max %.0f, landed %.1f%%" % (np.median(st), st.mean(), st.max(), 100 * ld.mean()),
              "| prefill batches", len(pre), "retracts", len(z["retract"]))
