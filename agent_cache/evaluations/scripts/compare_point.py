"""One point's compare.png, drawn as results/compare_c30_baselines/compare.png is. Needs matplotlib, which the
sglang_hicache container has (run it there as the host user, so the figures stay yours):

    docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl sglang_hicache python3 -B \
        /sgl-workspace/sglang/agent_cache/evaluations/scripts/compare_point.py \
        evaluations/headline/14B_FreeInference/points/n128_s0

Writes <cell>/figures/<point>_compare.png and .csv. Four panels, from scripts/c30_baseline_figures.py's draw_compare
(imported unchanged): requests completed over time; TTFT ECDFs of the same returning and first requests in every
method (those every method sent before the cut, from the sessions every method let in by then); and where each
method's own answered returning requests found their prefix. The cut: without one, a method that answered more
requests would be compared on different work. Under a wall cap, requests still in flight when a client stopped have
no record, and only Continuum's scheduler log places them (as lower bounds); so the cut is the deadline minus 10 min
(campaign 30's rule), moved earlier to the minute of the first such request of any other method. When every method
ended before the wall cap, every request was answered and there is no cut. The CSV keeps timeline.py's columns over
each method's recorded requests and c30_baseline_figures.complete_columns over every request sent.
"""
import argparse
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import timeline_point as tp  # noqa: E402  (imports cell_summary, and c30_baseline_figures, c30_records, timeline)

cbf, rec, tl, cs = tp.cbf, tp.rec, tp.tl, tp.cs

# Legend order and colours of plot_ttft_over_time.py (c30_baseline_figures.ARMS' colours for the same systems).
COLORS = {"unified": "#a0307a", "sglang_hicache": "#2a78d6", "vllm_lmcache": "#1baf7a", "continuum_lmcache": "#4a3aa7",
          "tokencake": "#eda100"}


class OneStream(dict):
    """conv -> (play, stream) for traces of one stream a session: a conv no record names is session conv, stream 0."""

    def get(self, conv, default=None):
        return super().get(conv, (conv, 0))


def load(spec, run_dir: str, raw_path: str, owners: dict, tmp: str) -> dict:
    """c30_baseline_figures.load for an evaluation run: timeline.py's client and server views, its metrics, and every
    request sent (c30_records.complete_requests; all of them answered when the run ended before the wall cap)."""
    adapted = rec.adapt_client(raw_path, os.path.join(tmp, f"client_{spec.key}.jsonl"), lambda _t: 0)
    cl = tl.parse_client(adapted, "prompt")
    os.remove(adapted)
    if spec.engine == "sglang":
        sv = tl.parse_server(os.path.join(run_dir, "server.log"), cl["t_start"], {t["rid"]: t["t0"] for t in cl["turns"]})
    else:
        sv = cbf.EMPTY_SERVER
        for t in cl["turns"]:
            if t["tier"] == "device":
                t["tier"] = cbf.UNKNOWN
    m = tl.arm_metrics(spec.name, cl, sv)
    m["hits_cached_tier_not_reported"] = sum(1 for t in cl["turns"] if tl.is_returning(t) and t["tier"] == cbf.UNKNOWN)
    raw = rec.read_raw(raw_path)
    walled = (raw["summary"] or {}).get("elapsed_s", 0) >= float(raw["args"]["duration"]) - 1
    if walled:
        sent, notes = rec.complete_requests(raw_path, run_dir=run_dir, owners=owners)
    else:   # c30_records' in-flight count assumes a run to the deadline; this one had nothing in flight at its end
        sent = [rec.Sent(r["play"], r["stream"], r["k"], r["inst"], r["t_send"], r["ttft"], False, "answered")
                for r in raw["reqs"] if rec.answered(r)]
        notes = {"answered": len(sent)}
    return dict(cl=cl, sv=sv, m=m, sent=sent, notes=notes, walled=walled)


def cut_of(loaded: dict, duration: float) -> float:
    """Campaign 30's cut (the deadline minus 10 min), moved earlier to the minute of the first request any method left
    unrecorded and unplaced; no cut (inf) when every run ended before the wall cap."""
    if not any(d["walled"] for d in loaded.values()):
        return math.inf
    cut = duration - 600
    for d in loaded.values():
        unplaced = [s.t_send for s in d["sent"] if s.status == "in_flight_at_stop"]
        if unplaced:
            cut = min(cut, 60 * math.floor(min(unplaced) / 60))
    return cut


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("point")
    a = ap.parse_args()
    pd = a.point if os.path.isabs(a.point) else os.path.join(cs.AC, a.point)
    s = cs.settings(pd)
    rec.MATCH_TOL_S = 10.0   # timeline_point.py's window for Continuum's scheduler log (sends up to 5.46 s late)
    runs = tp.runs_of(pd)
    unknown = sorted(set(runs) - set(COLORS))
    if unknown:
        sys.exit(f"STOP: no colour for {unknown}; add them to COLORS and timeline_point.METHODS")
    specs = [cbf.ArmSpec(k, None, tp.METHODS[k][0], tp.METHODS[k][0], COLORS[k], "-", tp.METHODS[k][1], "offload")
             for k in COLORS if k in runs]
    owners = rec.conv_owners([raw for _run, raw in runs.values()])
    if all(conv == play and stream == 0 for conv, (play, stream) in owners.items()):
        # one stream a session, numbered as its session (true of every record of the pilot's points): a stream no
        # method recorded, such as a Continuum first request still unanswered at the stop, is still that session's
        owners = OneStream(owners)
    loaded = {}
    with tempfile.TemporaryDirectory() as tmp:
        for spec in specs:
            loaded[spec.key] = load(spec, *runs[spec.key], owners, tmp)
            print(f"loaded {spec.key}: {dict((k, v) for k, v in loaded[spec.key]['notes'].items() if k != 'timeouts')}",
                  flush=True)
    cut = cut_of(loaded, float(s["DURATION"]))
    cbf.ARMS, cbf.CUT = tuple(specs), cut
    cbf.CUT_LABEL = "" if cut == math.inf else f" before minute {cut / 60:g}"
    for spec in specs:
        d = loaded[spec.key]
        d["before"] = {(x.play, x.stream, x.k): x for x in d["sent"] if x.t_send < cut}
        if None in {k[0] for k in d["before"]} | {k[1] for k in d["before"]}:
            sys.exit(f"STOP: {spec.key}: a request sent before the cut has no session or stream")
        tl.ARM_COLOR[spec.name] = spec.color
    common = cbf.common_keys(loaded)
    point = os.path.basename(os.path.normpath(pd))
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.normpath(pd))), "figures")
    os.makedirs(out, exist_ok=True)
    shown = [(spec.name, loaded[spec.key]["cl"], loaded[spec.key]["sv"], loaded[spec.key]["m"]) for spec in specs]
    cbf.draw_compare(shown, loaded, common, os.path.join(out, f"{point}_compare.png"))
    cbf.table(os.path.join(out, f"{point}_compare.csv"),
              [dict(loaded[spec.key]["m"], arm=spec.key, **cbf.complete_columns(loaded[spec.key]["sent"]))
               for spec in specs])
    n_first = sum(1 for k in common if k[2] == 0)
    print(f"cut: {'none' if cut == math.inf else f'minute {cut / 60:g}'}; common requests {len(common):,} "
          f"({n_first:,} first, {len(common) - n_first:,} returning); wrote {out}/{point}_compare.png and .csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
