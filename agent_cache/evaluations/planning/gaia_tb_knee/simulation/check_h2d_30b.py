"""h2d copy times (30B parsed logs) and load-hold step counts (30B server logs, read-only). CPU only."""
import json, re, numpy as np
P = "/home/wanhr/agent_cache_dev/gaia_tb_knee/cal30b/parsed/"
for tag in ("knee_n24", "knee_n32", "knee_n96", "r100_unified"):
    d = json.load(open(P + tag + ".json"))
    h = np.array([(x[1], x[3]) for x in d["h2d"]], float)
    tok, ms = h[:, 0], h[:, 1]
    big = tok >= 8192
    steps, landed = [], []
    for line in open(d["folder"] + "/server.log", errors="replace"):
        if "load_hold" in line:
            m = re.search(r"load_hold steps=(\d+) landed=(\d+)", line)
            if m:
                steps.append(int(m[1])); landed.append(int(m[2]))
    steps = np.array(steps); landed = np.array(landed)
    print(tag, "h2d", len(h), "tok mean %.0f" % tok.mean(), "us/tok(>=8192) %.2f" % (1e3 * ms[big].sum() / tok[big].sum()),
          "fit ms=a+b*tok", np.round(np.polyfit(tok, ms, 1)[::-1], 4), "| holds", len(steps),
          "steps mean %.2f p50 %.0f max %d landed %.1f%%" % (steps.mean(), np.median(steps), steps.max(), 100 * landed.mean()) if len(steps) else "")
