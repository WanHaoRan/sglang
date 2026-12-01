"""Inputs to a fixed-workload rerun of campaign 30's comparison (BASELINES_HANDOFF.md section 5): where each SGLang-based
arm's returning requests found their prefix, on the requests every arm sent (common_requests.png's set) against the rest
of its run; how far into the run each baseline's pairs with the four rules reach; the users' arrival schedule; each
arm's load and finished sessions, with an estimate of the hours to finish 768 users.

Any Python with matplotlib and numpy (it imports c30_baseline_figures); no GPU; about 16 s on the author's laptop. It
finds its inputs from its own path and writes nothing outside a temporary folder. From agent_cache/scripts/:
  python3 -B c30_tiers_and_load.py
"""
import collections
import os
import random
import statistics as st
import tempfile

import c30_baseline_figures as F
import c30_records as rec

USERS = 768   # the workload the rerun would finish (the author's example size)
MINUTE_40 = 2400.0
WINDOWS_MIN = ((0, 20), (20, 40), (40, 60), (60, 80), (80, 100), (100, 120))
TIERS = ("device", "host", "storage", "cold")
OURS = ("ec_full", "unified_load")


def tier(r: dict) -> str:
    """timeline.parse_client's "prompt" rule: under half the prompt cached is cold (recomputed)."""
    cd = r.get("cached_details") or {}
    cached, prompt = int(r.get("cached_tokens") or 0), int(r.get("prompt_tokens") or 0)
    if cached < 0.5 * prompt:
        return "cold"
    return "storage" if int(cd.get("storage") or 0) > 0 else "host" if int(cd.get("host") or 0) > 0 else "device"


def shares(rows: list) -> str:
    c = collections.Counter(tier(r) for r in rows)
    n = max(1, len(rows))
    return f"n={len(rows):>6,}  " + "  ".join(f"{k} {100 * c[k] / n:5.1f}%" for k in TIERS)


def key(r) -> tuple:
    return (r["play"], r["stream"], r["k"])


def load_all() -> tuple:
    owners = rec.conv_owners([os.path.join(F.RES, run, programs, "client.jsonl")
                              for c in (30, 34, 40) for run, programs in F.manifest(c).values()])
    with tempfile.TemporaryDirectory(prefix="c30_tiers_") as tmp:
        loaded = {a.key: F.load(a, tmp, owners, tmp) for a in F.ARMS}
    return loaded, F.common_keys(loaded)


def print_schedule() -> None:
    """The arrival schedule every arm shares (replay_programs.run_arrivals: one exponential draw per user, in order)."""
    rng, t, times = random.Random(f"{F.SETTINGS['SEED']}:arrivals"), 0.0, []
    for _ in range(USERS):
        times.append(t)
        t += rng.expovariate(float(F.SETTINGS["RATE"]))
    print(f"== arrival schedule (seed {F.SETTINGS['SEED']}, {F.SETTINGS['RATE']} users/s) ==")
    print(f"users arriving before the {F.DURATION} s deadline: {sum(1 for x in times if x < F.DURATION)}; "
          f"user {USERS} (index {USERS - 1}) arrives at {times[-1]:.1f} s ({times[-1] / 60:.1f} min); "
          f"the first user at or after minute 40 is index {next(i for i, x in enumerate(times) if x >= MINUTE_40)}")


def load_rows(loaded: dict, users: set) -> dict:
    """Per arm, from its client records. A play record is also written for a session the deadline cut short (its
    remaining requests are skipped), so only sessions that ended before the deadline count as finished."""
    cap = int(F.SETTINGS["CAP"])
    out = {}
    for a in F.ARMS:
        raw = loaded[a.key]["raw"]
        live = [(r["t"], r["live"]) for r in raw["lanes"]]
        plays = list(raw["plays"].values())
        done = [p for p in plays if p["end"] < F.DURATION]
        cut = [p for p in plays if p["end"] >= F.DURATION]
        hour2 = sum(1 for p in done if p["end"] >= 3600)
        answered = sum(1 for r in raw["reqs"] if rec.answered(r))
        out[a.key] = dict(let_in=raw["summary"]["plays"], finished=len(done), cut=len(cut),
                          cap_min=next((t / 60 for t, v in live if v >= cap), None),
                          live_mean=st.mean(v for t, v in live if 1800 <= t < F.CUT), hour2=hour2,
                          hours=2 + (USERS - len(done)) / hour2, answered=answered,
                          skipped=raw["summary"]["skipped"],
                          lengths=sorted(p["end"] - p["start"] for p in done),
                          cut_longest=max((p["end"] - p["start"] for p in cut), default=0.0),
                          cut_early=sorted((p["end"] - p["start"]) / 60 for p in cut if p["start"] < 1200),
                          first_users_done=sum(1 for p in done if p["play"] in users),
                          first_users_over_1h=sum(1 for p in done if p["play"] in users and p["end"] - p["start"] > 3600))
    return out


def print_load(rows: dict) -> None:
    print(f"== load (the client's per-minute users in session) and the estimate for {USERS} users ==")
    print("hours = 2 + (users - sessions finished before the deadline) / sessions finished in the second hour, the "
          "arm's own 2 h run (campaign 30, 34 or 40)")
    print(f"{'arm':18} {'let in':>6} {'finished':>8} {'cut':>4} {'cap reached, min':>16} {'in session, mean m30-110':>24} "
          f"{'finished in hour 2':>18} {'hours':>6}")
    for k, r in rows.items():
        cap = "-" if r["cap_min"] is None else f"{r['cap_min']:.0f}"
        print(f"{k:18} {r['let_in']:>6} {r['finished']:>8} {r['cut']:>4} {cap:>16} {r['live_mean']:>24.1f} "
              f"{r['hour2']:>18} {r['hours']:>6.2f}")
    base = [k for k in rows if k not in OURS]
    gpu_only = [k for k in base if k in F.GPU_ONLY]
    print(f"hours: the {len(base)} baselines {sum(rows[k]['hours'] for k in base):.2f} (the {len(gpu_only)} GPU-only "
          f"ones {sum(rows[k]['hours'] for k in gpu_only):.2f}); all {len(rows)} {sum(r['hours'] for r in rows.values()):.2f}")
    for k in OURS:
        r, n = rows[k], len(rows[k]["lengths"])
        q = lambda p: r["lengths"][min(n - 1, int(p * (n - 1) + 0.5))] / 60
        print(f"{k}: requests per user let in, answered + skipped at the deadline: "
              f"({r['answered']:,} + {r['skipped']:,}) / {r['let_in']} = {(r['answered'] + r['skipped']) / r['let_in']:.1f}; "
              f"finished sessions (start to end) median {q(0.5):.1f} min, 90th percentile {q(0.9):.1f}, longest "
              f"{q(1.0):.1f}; {r['cut']} cut at the deadline, the longest running {r['cut_longest'] / 60:.1f} min; "
              f"those let in before minute 20 had run {', '.join(f'{m:.1f}' for m in r['cut_early'])} min; "
              f"users of the {USERS} not let in by the deadline: {USERS - r['let_in']}; of the common set's users, "
              f"{r['first_users_done']} finished, {r['first_users_over_1h']} of them after more than 60 min")


def print_tiers(loaded: dict, common: set) -> None:
    print()
    print("== where answered returning requests (k > 0) found their prefix (SGLang-based arms; the vLLM-based servers "
          "do not report the tier) ==")
    for a in F.ARMS:
        if a.engine != "sglang":
            continue
        before = loaded[a.key]["before"]
        ret = [r for r in loaded[a.key]["raw"]["reqs"] if rec.answered(r) and r["k"] > 0]
        users = {k[0] for k in common}
        theirs = [r for r in loaded[a.key]["raw"]["reqs"] if rec.answered(r) and r["play"] in users]
        print(f"{a.key}  (the {len(common):,} common requests: send minute median "
              f"{st.median(before[k].t_send for k in common) / 60:.1f}; the common set's {len(users)} users had "
              f"{len(theirs):,} answered requests in this arm's run, {sum(1 for r in theirs if key(r) in common):,} of "
              f"them in the common set)")
        print(f"  whole run        {shares(ret)}")
        print(f"  common set       {shares([r for r in ret if key(r) in common])}")
        print(f"  rest of the run  {shares([r for r in ret if key(r) not in common])}")
        for lo, hi in WINDOWS_MIN:
            w = [r for r in ret if lo * 60 <= r["t_send"] < hi * 60]
            print(f"    sent min {lo:>3}-{hi:<3}  all {shares(w)}   outside the common set "
                  f"{shares([r for r in w if key(r) not in common])}")


def print_pairs(loaded: dict) -> None:
    """How far into the run each arm's pairs with the four rules reach: the requests both sent before the cut."""
    print()
    print("== pairs with the four rules (ec_full): requests both arms sent before the cut, by ec_full's send time ==")
    ours = loaded["ec_full"]["before"]
    tiers = {key(r): tier(r) for r in loaded["ec_full"]["raw"]["reqs"] if rec.answered(r) and r["k"] > 0}
    for a in F.ARMS:
        if a.key == "ec_full":
            continue
        both = set(ours) & set(loaded[a.key]["before"])
        sends = [ours[k].t_send for k in both]
        ret = [tiers[k] for k in both if k in tiers]
        print(f"{a.key:18} pairs {len(both):>6,}  send minute median {st.median(sends) / 60:5.1f}  sent after minute 40 "
              f"{100 * sum(1 for t in sends if t >= MINUTE_40) / len(sends):5.1f}%  the four rules' returning ones on the "
              f"GPU {100 * ret.count('device') / len(ret):5.1f}%")


def main() -> None:
    loaded, common = load_all()
    print(f"common set: {len(common):,} requests from {len({k[0] for k in common})} users (every request sent; the two "
          f"Continuum arms' unanswered ones placed from their scheduler logs)")
    print()
    print_schedule()
    print()
    print_load(load_rows(loaded, {k[0] for k in common}))
    print_tiers(loaded, common)
    print_pairs(loaded)


if __name__ == "__main__":
    main()
