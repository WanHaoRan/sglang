"""The host trial's table and its pre-registered rule (results/host_trial_70b_1208/README.md, "The rule").

For each finished run: closed_loop.py's three windows (X /s, TTFT, live), the SSD read dispatches and the share refused
host room (srs_dispatch lines with launched=0), and each node's used memory in numa_memory.tsv over the replay (node 1's growth from the replay's start).
Then the rule: 800 GB when its 900-3000 s X is at least 5 % above 600 GB's at both caps; otherwise 600 GB, unless 600 GB
refuses at least 5 % of the read dispatches host room at a cap where 800 GB refuses under 5 %.
A run counts once the launcher wrote its DONE (client errors at most 1 %, run_baselines.sh); the error count is printed.
The dispatches are counted in srs_dispatch lines, one a rank (4 an event at TP 4); a share over fewer than 25 events
is flagged as small (review of 2026-12-11, ED-6): a flag for the reader, the rule unchanged.
  host: nice -n 19 ionice -c3 python3 -B results/host_trial_70b_1208/staged_changes/trial_rule.py   (from agent_cache/)
"""
import glob
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

AC = "/home/wanhr/sglang/agent_cache"
D = f"{AC}/results/host_trial_70b_1208"
WINDOWS = ["900-3000", "1800-2400", "2400-3000"]


def windows(client: str) -> dict:
    cmd = [sys.executable, "-B", f"{AC}/evaluations/scripts/closed_loop.py", "--client", client]
    for w in WINDOWS:
        cmd += ["--window", w]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    rows = {}
    head = None
    for line in out.splitlines():
        cols = line.split()
        if cols and cols[0] == "method":
            head = line
            continue
        if len(cols) > 4 and cols[2] in WINDOWS:
            # method N window requests X TTFT decode think cycle N/X-(d+t) ms/tok live ...
            rows[cols[2]] = {"X": float(cols[4]), "TTFT": float(cols[5]), "live": float(cols[11])}
    if head is None or len(rows) != len(WINDOWS):
        raise SystemExit(f"STOP: closed_loop.py gave no full table for {client}:\n{out}")
    return rows


def dispatches(server_log: str) -> tuple:
    n = refused = 0
    with open(server_log, errors="replace") as f:
        for line in f:
            if "srs_dispatch" in line:
                n += 1
                refused += "launched=0" in line
    return n, refused


def placement(launcher_log: str, client: str) -> str:
    # a record, not part of the rule. 1) each node's used memory (MemUsed: page cache included) from the client's
    # t_start to the launcher's DONE: node 1's change over the replay and its one-minute peak; it cannot see a tier
    # placed at registration, before READY. 2) where the SGLang tier sits: it is shared memory, node 1's only large
    # user of it, so node 1's shmem from LAUNCH to DONE (numa_shmem.tsv, sampled from 2026-12-11 18:50:59 UTC, run 1's
    # last five minutes on; a pool page migrated at boot stays where it lands, so a later sample still shows it)
    with open(client) as f:
        t0 = datetime.fromtimestamp(json.loads(f.readline())["t_start"], tz=timezone.utc)
    text = open(launcher_log).read()
    t1 = re.search(r"unified DONE (\S+)", text)
    tl = re.findall(r"unified LAUNCH (\S+)", text)
    tsv = f"{D}/numa_memory.tsv"
    if not (t1 and os.path.exists(tsv)):
        return "n/a"
    end = datetime.fromisoformat(t1.group(1).replace("Z", "+00:00"))
    rows = []
    for line in open(tsv).read().splitlines()[1:]:
        cols = line.split("\t")
        t = datetime.fromisoformat(cols[0].replace("Z", "+00:00"))
        if t0 <= t <= end:
            rows.append((t, float(cols[1]), float(cols[2])))
    if not rows:
        return "n/a"
    peak_t, _n0, peak = max(rows, key=lambda r: r[2])
    out = (f"used memory (page cache included): node 0 {rows[0][1]:.1f} GB at the replay's start; node 1 "
           f"{rows[0][2]:.1f} -> {rows[-1][2]:.1f} GB over the replay ({rows[-1][2] - rows[0][2]:+.1f}), its one-minute "
           f"peak {peak:.1f} GB at {peak_t:%H:%M:%S}")
    shm = f"{D}/numa_shmem.tsv"
    if tl and os.path.exists(shm):
        start = datetime.fromisoformat(tl[-1].replace("Z", "+00:00"))
        s1 = []
        for line in open(shm).read().splitlines()[1:]:
            cols = line.split("\t")
            t = datetime.fromisoformat(cols[0].replace("Z", "+00:00"))
            if start <= t <= end:
                s1.append((t, float(cols[3])))
        if s1:
            out += (f"; node 1 shared memory (the SGLang tier is its only large user) max {max(v for _t, v in s1):.1f} "
                    f"GB over {len(s1)} samples {s1[0][0]:%H:%M:%S} to {s1[-1][0]:%H:%M:%S} (LAUNCH {start:%H:%M:%S}; "
                    f"a pool page migrated at boot would still show)")
    return out


def main() -> None:
    res = {}
    for host, cap in [(800, 48), (600, 48), (600, 24), (800, 24)]:
        pt = f"{D}/h{host}/70B_FreeInference/points/n{cap}_s0"
        run = f"{D}/h{host}/70B_FreeInference/unified/n{cap}_s0"
        launcher = f"{pt}/launcher.log"
        done = os.path.exists(launcher) and re.search(r"unified DONE .* errors \d+", open(launcher).read())
        clients = glob.glob(f"{run}/programs_*/client.jsonl")
        if not done or len(clients) != 1:
            print(f"== {host} GB, cap {cap}: not finished (DONE: {bool(done)}, clients {len(clients)})")
            continue
        w = windows(clients[0])
        n, refused = dispatches(f"{run}/server.log")
        share = refused / n if n else 0.0
        res[(host, cap)] = {"X": w["900-3000"]["X"], "refused": share}
        print(f"== {host} GB, cap {cap}: {re.search(r'unified DONE .*', open(launcher).read()).group(0)[:90]}")
        for name in WINDOWS:
            r = w[name]
            print(f"   {name:>9} s: X {r['X']:.3f} /s, TTFT {r['TTFT']:.2f} s, live {r['live']:.1f}")
        small = " (fewer than 25 events: a small count)" if n / 4 < 25 else ""
        print(f"   read dispatches {n} lines = {n / 4:.0f} events over 4 ranks, refused host room {refused} "
              f"({100 * share:.1f} %){small}")
        print(f"   during the replay: {placement(launcher, clients[0])}")
    if len(res) != 4:
        print(f"\nrule: {len(res)} of 4 runs finished; not applied")
        return
    up = {cap: res[(800, cap)]["X"] / res[(600, cap)]["X"] - 1 for cap in (48, 24)}
    print(f"\n800 GB's window X against 600 GB's: cap 48 {100 * up[48]:+.1f} %, cap 24 {100 * up[24]:+.1f} %")
    if all(v >= 0.05 for v in up.values()):
        print("rule 2: 800 GB is at least 5 % above at both caps -> H = 800")
        return
    limited = [cap for cap in (48, 24) if res[(600, cap)]["refused"] >= 0.05 and res[(800, cap)]["refused"] < 0.05]
    if limited:
        print(f"rule 3: 600 GB refuses >= 5 % host room at cap(s) {limited} where 800 GB refuses < 5 % -> H = 800")
    else:
        print("rule 3: no cap where only 600 GB is short of host room -> H = 600")


if __name__ == "__main__":
    main()
