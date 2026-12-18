"""Per-run timelines of one evaluation point, drawn as results/compare_c30_baselines/timeline_<arm>.png are. Needs
matplotlib, which the sglang_hicache container has (run it there as the host user, so the figures stay yours):

    docker exec -u "$(id -u):$(id -g)" -e MPLCONFIGDIR=/tmp/mpl sglang_hicache python3 -B \
        /sgl-workspace/sglang/agent_cache/evaluations/scripts/timeline_point.py \
        evaluations/headline/14B_FreeInference/points/n24_s0 [--methods unified,tokencake]

One figure a method in the point's manifest, <cell>/figures/<point>_timeline_<method>.png: the request lanes, one per
session stream (thick = send to first token, thin = decode; colour = where the prefix was found), over the server's
own panels. The SGLang methods (unified, sglang_hicache) get scripts/timeline.py's figure: device and host pool use,
queue and running requests, HiCache's tier events and the tokens they moved. The vLLM-based ones get
scripts/c30_baseline_figures.py's: vLLM's 10 s stats (GPU pool use, prefix cache hit rates, waiting and running
requests, throughput); their servers do not say from which tier a hit came ("cached, tier not reported"). Continuum's
also draws in red each request the client never recorded, placed from its scheduler log (scheduler_timestamps):
thick until the server first admitted it, thin from then to the stop. Both scripts are imported unchanged; only the
GPU pool in the vLLM panel's title comes from the point's model profile.
"""
import argparse
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cell_summary as cs  # noqa: E402

sys.path.insert(0, os.path.join(cs.AC, "scripts"))
import c30_baseline_figures as cbf  # noqa: E402  (selects matplotlib's Agg backend through jit_vs_hicache)
import c30_records as rec  # noqa: E402
import timeline as tl  # noqa: E402

# Legend names; the engine decides the figure. Offload: a vLLM server whose hits may come from a tier beside the GPU.
METHODS = {"unified": ("ours: unified design", "sglang"),
           "sglang_hicache": ("SGLang + HiCache", "sglang"),
           "vllm_lmcache": ("vLLM 0.33 + LMCache", "vllm"),
           "continuum_lmcache": ("Continuum + LMCache", "vllm"),
           "tokencake": ("TokenCake, CPU tier", "vllm")}
BENCHMARKS = {"freeinference_swebench": "FreeInference SWE-bench", "lmcache_agentic": "LMCache agentic",
              "copilot2026_span90m_vs": "GitHub Copilot 2026", "openhands_gaia": "GAIA",
              "openhands_gaia_bymodel": "GAIA", "terminal_bench": "Terminal-Bench 2.0",
              "terminal_bench_v2": "Terminal-Bench 2.0", "terminal_bench_v2_bymodel": "Terminal-Bench 2.0"}


def env(path: str) -> dict:
    out = {}
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k] = v.strip("'\"")
    return out


def runs_of(pd: str) -> dict:
    """method -> (run dir, raw client.jsonl), from the point's manifest."""
    out = {}
    for line in open(os.path.join(pd, "manifest.txt")):
        f = line.split()
        if len(f) >= 3:
            out[f[0]] = (os.path.join(cs.RES, f[1]), os.path.join(cs.RES, f[1], f[2], "client.jsonl"))
    return out


def draw(method: str, title: str, run_dir: str, raw_path: str, owners: dict, out_png: str, tmp: str) -> str:
    legend, engine = METHODS[method]
    adapted = rec.adapt_client(raw_path, os.path.join(tmp, f"client_{method}.jsonl"), lambda _t: 0)
    cl = tl.parse_client(adapted, "prompt")
    os.remove(adapted)
    log = os.path.join(run_dir, "server.log")
    name = f"{method} ({legend}), {title}"
    if engine == "sglang":
        sv = tl.parse_server(log, cl["t_start"], {t["rid"]: t["t0"] for t in cl["turns"]})
        tl.draw_timeline(name, cl, sv, out_png)
        return f"{len(cl['turns'])} requests, {len({t['conv'] for t in cl['turns']})} streams"
    stats = cbf.vllm_stats(log, cl["t_start"])
    # Continuum's vLLM 0.10.2 counts cached tokens in its prompt throughput: plot computed tokens from the client
    computed = cbf.computed_prompt_rate(raw_path) if cbf.counts_cached_prompts(log) else None
    for t in cl["turns"]:
        if t["tier"] == "device":
            t["tier"] = cbf.UNKNOWN
    raw = rec.read_raw(raw_path)
    if (raw["summary"] or {}).get("elapsed_s", 0) < float(raw["args"]["duration"]) - 1:
        # every session ended before the wall cap, so no request was left unrecorded (and c30_records' in-flight
        # count, which assumes a run to the deadline, does not apply)
        cbf.draw_vllm_timeline(name, cl, stats, out_png, computed_prompt=computed)
        return f"{len(cl['turns'])} requests, {len({t['conv'] for t in cl['turns']})} streams, ended before the wall cap"
    sent, notes = rec.complete_requests(raw_path, run_dir=run_dir, owners=owners)
    missing = cbf.missing_segments(sent, rec.stop_time(raw))
    # These clients read for up to --read-timeout (4 h here, above the wall cap), so no first attempt was given up on;
    # only requests in flight at the stop have no record (their first tokens are in first_token records).
    cbf.draw_vllm_timeline(name, cl, stats, out_png, missing, rec.stop_time(raw),
                           missing_note="red = no client record: requests still in flight when the client stopped "
                                        "(placed from Continuum's scheduler log)",
                           missing_label="no record: thick = not yet admitted, thin = admitted, unfinished at the stop",
                           computed_prompt=computed)
    return (f"{len(cl['turns'])} requests, {len({t['conv'] for t in cl['turns']} | {m[2] for m in missing})} streams, "
            f"{len(missing)} unrecorded segments drawn; {dict((k, v) for k, v in notes.items() if k != 'timeouts')}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("point")
    ap.add_argument("--methods", help="comma-separated; default every method in the manifest")
    a = ap.parse_args()
    pd = a.point if os.path.isabs(a.point) else os.path.join(cs.AC, a.point)
    s = cs.settings(pd)
    prof = env(os.path.join(cs.AC, s["MODEL_PROFILE"]))
    cbf.GPU_POOL_TOKENS = int(prof["GPU_KV_TOKENS"])   # the vLLM panel's title; c30's own value is campaign 30's pool
    # At cap 128 a send reached Continuum's scheduler up to 5.46 s after the client stamped it (campaign 30: 2.7 s, so
    # c30_records matches within 5 s); within 10 s every record of the pilot matches, and within 30 s the same ones.
    rec.MATCH_TOL_S = 10.0
    runs = runs_of(pd)
    want = a.methods.split(",") if a.methods else list(runs)
    unknown = [m for m in want if m not in METHODS or m not in runs]
    if unknown:
        sys.exit(f"STOP: {unknown} not in {pd}/manifest.txt or has no figure kind here (METHODS)")
    trace = os.path.basename(s["TRACE"]).split(".")[0]
    title = (f"{BENCHMARKS.get(trace, trace)}, {prof.get('MODEL', '').split('/')[-1]}, at most {s['CAP']} sessions at "
             f"once")
    owners = rec.conv_owners([raw for _run, raw in runs.values()])   # a stream with no record still gets its lane
    point = os.path.basename(os.path.normpath(pd))
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.normpath(pd))), "figures")
    os.makedirs(out, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for m in want:
            png = os.path.join(out, f"{point}_timeline_{m}.png")
            what = draw(m, title, *runs[m], owners, png, tmp)
            print(f"wrote {png}: {what}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
