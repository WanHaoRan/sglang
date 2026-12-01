"""The numbers of the 2026-11-30 corrections in ../DECISIONS.md and ../../../BASELINES_HANDOFF.md: each arm's
requests sent before the cut, counted from every request the client sent rather than only the ones it recorded
(scripts/c30_records.py complete_requests; Continuum's server log places the requests unanswered at the stop, as lower
bounds). Rules as compare_arms.py's (checks/report_review/clarity/stats.py reproduces them): the p-th value is
sorted(v)[int(p * (n - 1) + 0.5)], a first request is a user's first (stream 0, index 0), every other request is
returning. Pairs come from c30_records.paired, a new random.Random(0) per pair, so their intervals are not
compare_arms.py's (one stream for all the pairs of a folder).
It finds its inputs from its own path; any host, no GPU, about 7 s (measured 2026-11-30). From this folder:
python3 -B all_sent.py > all_sent.out"""
import collections
import os
import random
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(RES, "..", "scripts"))
import c30_records as rec  # noqa: E402

CUT = 6600.0
ELEVEN = ["ec_exact", "jit_exact", "ec_full", "jit_p50", "hicache", "vllm_lmcache", "continuum_lmcache", "tokencake",
          "sglang_vanilla", "vllm_vanilla", "continuum"]


def manifest(campaign: int) -> dict:
    with open(os.path.join(RES, f"campaign{campaign}", "manifest.txt")) as f:
        return {p[0]: (p[1], p[2]) for p in (line.split() for line in f) if p}


def q(values, p):
    v = sorted(values)
    return v[min(len(v) - 1, int(p * (len(v) - 1) + 0.5))]


def user_first(key) -> bool:
    return key[1] == 0 and key[2] == 0


def table_row(vals: dict) -> str:
    t = list(vals.values())
    first = [v for k, v in vals.items() if user_first(k)]
    ret = [v for k, v in vals.items() if not user_first(k)]
    return (f"{len(t):,} requests, {len({k[0] for k in vals})} users | TTFT mean {st.fmean(t):.2f}, p50 {q(t, .5):.2f}, "
            f"p90 {q(t, .9):.2f}, p99 {q(t, .99):.2f} | users' first requests {st.fmean(first):.2f} (n={len(first)}), "
            f"returning {st.fmean(ret):.2f} (n={len(ret):,})")


def pair_line(name_a: str, name_b: str, a: dict, b: dict) -> str:
    p = rec.paired({k: x.ttft for k, x in a.items()}, {k: x.ttft for k, x in b.items()}, random.Random(0))
    bounds = sum(x.bound for k, x in b.items() if k in a)
    return (f"{name_b} - {name_a}: {p['diff']:+.2f} s [{p['lo']:+.2f}, {p['hi']:+.2f}] on {p['n']:,} pairs "
            f"({bounds} of {name_b}'s at lower bounds)")


def load_all() -> tuple:
    runs = {**manifest(34), **manifest(30), "unified_load": manifest(40)["unified_load"]}
    owners = rec.conv_owners([os.path.join(RES, r, p, "client.jsonl")
                              for c in (30, 34, 40) for r, p in manifest(c).values()])
    sent, raw, every = {}, {}, {}
    for a in ELEVEN + ["unified_load"]:
        r, p = runs[a]
        path = os.path.join(RES, r, p, "client.jsonl")
        s, _ = rec.complete_requests(path, run_dir=os.path.join(RES, r), owners=owners)
        late = [x for x in s if x.status == "in_flight_at_stop" and x.t_send < CUT]
        if late:
            raise ValueError(f"{a}: {len(late)} requests in flight at the stop were sent before the cut")
        sent[a] = {(x.play, x.stream, x.k): x for x in s if x.t_send < CUT}
        every[a] = s
        raw[a] = (rec.read_raw(path), rec.load_arm(path, CUT))
    return sent, raw, every


def own_requests(sent, raw):
    print("== 1. Own requests sent before the cut, the Results table's columns")
    for a in ("continuum", "continuum_lmcache"):
        print(f"{a}, recorded only: {table_row(raw[a][1])}")
        print(f"{a}, every request sent: {table_row({k: x.ttft for k, x in sent[a].items()})}")
        t = [x.ttft for x in sent[a].values()]
        print(f"   lower bounds among them: {sum(x.bound for x in sent[a].values())}; the mean rises by "
              f"{st.fmean(t) - st.fmean(raw[a][1].values()):+.2f} s over the recorded-only mean")


def unanswered(sent):
    print("\n== 2. Requests sent before the cut with no record, or with a record at the re-send")
    for a in ("continuum", "continuum_lmcache"):
        odd = [x for x in sent[a].values() if x.status != "answered"]
        print(f"{a}: {dict(collections.Counter(x.status for x in odd))}; users' first requests among them: "
              f"{dict(collections.Counter(x.status for x in odd if x.stream == 0 and x.k == 0))}")
        cancelled = [x for x in odd if x.status.startswith("cancelled")]
        if cancelled:
            print(f"   cancelled at the stop: {len(cancelled)}, sent in minutes {min(x.t_send for x in cancelled) / 60:.1f} "
                  f"to {max(x.t_send for x in cancelled) / 60:.1f}; bounds under 630 s: "
                  f"{sum(1 for x in cancelled if x.ttft < 630)}")
            print("   admitted (bound = first admission - send, s): "
                  f"{sorted(round(x.ttft, 1) for x in cancelled if x.status == 'cancelled_running')}")
        for x in sorted((x for x in odd if x.status.startswith("timeout")), key=lambda x: x.t_send):
            print(f"   {x.status}: conv {x.conv}, first sent at {x.t_send:.3f} s, TTFT {x.ttft:.3f} s")


def pairs(sent):
    print("\n== 3. Paired, every request sent (B - A, 95 % interval over users)")
    for a, b in (("ec_full", "continuum_lmcache"), ("ec_exact", "continuum_lmcache"), ("ec_full", "continuum"),
                 ("ec_exact", "continuum"), ("vllm_lmcache", "continuum_lmcache"), ("sglang_vanilla", "continuum"),
                 ("vllm_vanilla", "continuum"), ("unified_load", "vllm_lmcache"), ("unified_load", "hicache"),
                 ("unified_load", "continuum_lmcache"), ("unified_load", "continuum")):
        print(pair_line(a, b, sent[a], sent[b]))


def by_send_time(sent):
    print("\n== 4. By send time, every request sent (requests, mean TTFT, lower bounds)")
    for a in ("continuum", "continuum_lmcache"):
        cells = []
        for lo, hi in ((0, 600), (600, 1800), (1800, 3600), (3600, CUT)):
            v = [x for x in sent[a].values() if lo <= x.t_send < hi]
            cells.append(f"{lo // 60:.0f}-{hi // 60:.0f}: {len(v):,}, {st.fmean(x.ttft for x in v):.2f} "
                         f"({sum(x.bound for x in v)})")
        print(f"{a}: " + "; ".join(cells))


def common_set(sent, raw):
    print("\n== 5. The requests every one of the eleven arms sent before the cut")
    common = set.intersection(*(set(sent[a]) for a in ELEVEN))
    print(f"{len(common):,} requests from {len({k[0] for k in common})} users, {sum(1 for k in common if k[2] == 0)} "
          f"first requests (a user's or a subagent stream's); sent in minutes 0 to 30 by ec_exact's clock: "
          f"{sum(1 for k in common if sent['ec_exact'][k].t_send < 1800) / len(common):.1%}")
    for a in ELEVEN:
        v = [sent[a][k].ttft for k in common]
        print(f"   {a:18s} mean, p50, p90: {st.fmean(v):.2f}, {q(v, .5):.2f}, {q(v, .9):.2f}   lower bounds "
              f"{sum(sent[a][k].bound for k in common)}")
    recorded = set.intersection(*(set(raw[a][1]) for a in ELEVEN))
    print(f"the recorded-only intersection (the record's earlier table): {len(recorded):,} requests; on it "
          f"continuum {st.fmean(raw['continuum'][1][k] for k in recorded):.2f}, continuum_lmcache "
          f"{st.fmean(raw['continuum_lmcache'][1][k] for k in recorded):.2f}, ec_exact "
          f"{st.fmean(raw['ec_exact'][1][k] for k in recorded):.2f}")
    left = common - recorded
    print(f"the {len(left)} requests outside it: {sum(1 for k in left if user_first(k))} users' first, "
          f"{sum(1 for k in left if k[2] == 0 and k[1] != 0)} other first, {sum(1 for k in left if k[2] > 0)} returning; "
          "mean TTFT on them: " + ", ".join(f"{a} {st.fmean(sent[a][k].ttft for k in left):.2f}" for a in ELEVEN))


def starved(sent, raw, every):
    print("\n== 6. GPU-only Continuum's users' first requests")
    fr = [x for x in sent["continuum"].values() if x.stream == 0 and x.k == 0 and 3600 <= x.t_send < CUT]
    print(f"sent in minutes 60 to 110: {len(fr)}: {dict(collections.Counter(x.status for x in fr))}")
    for a in ("continuum", "continuum_lmcache"):
        lanes = raw[a][0]["lanes"]
        let_in_55 = min(lanes, key=lambda ln: abs(ln["t"] - 3300))["plays"]
        answered = {x.play for x in every[a] if x.stream == 0 and x.k == 0 and not x.bound}   # any send time
        print(f"{a}: users let in after minute 55 (to the stop): {lanes[-1]['plays'] - let_in_55}; first request not "
              f"answered: {sum(1 for p in range(let_in_55, lanes[-1]['plays']) if p not in answered)}")


def windows(sent, raw):
    print("\n== 7. Continuum by send-time window after minute 10, recorded only / every request sent (n, mean TTFT)")
    kinds = (("users' first", lambda k: k[1] == 0 and k[2] == 0), ("new subagent streams' first", lambda k: k[1] > 0 and k[2] == 0),
             ("returning (k > 0)", lambda k: k[2] > 0))
    for a in ("continuum", "continuum_lmcache"):
        for name, keep in kinds:
            cells = []
            for lo, hi in ((600, 1800), (1800, 3600), (3600, CUT)):
                rec_v = [v for k, v in raw[a][1].items() if keep(k) and lo <= sent[a][k].t_send < hi]
                all_v = [x for k, x in sent[a].items() if keep(k) and lo <= x.t_send < hi]
                cell = f"{lo // 60:.0f}-{hi // 60:.0f}: "
                cell += f"{len(rec_v)}, {st.fmean(rec_v):.1f}" if rec_v else "0"
                cell += f" / {len(all_v)}, {st.fmean(x.ttft for x in all_v):.1f}" if all_v else " / 0"
                cells.append(cell + f" ({sum(x.bound for x in all_v)} bounds)")
            print(f"{a}, {name}: " + "; ".join(cells))


def main():
    sent, raw, every = load_all()
    own_requests(sent, raw)
    unanswered(sent)
    pairs(sent)
    by_send_time(sent)
    common_set(sent, raw)
    starved(sent, raw, every)
    windows(sent, raw)


if __name__ == "__main__":
    main()
