"""Do all engines compute the same model? One fixed token-id prompt per length, the first token's top logprobs saved,
then compared across engines (EVAL_PLAN.md section 5.2: the rope scaling must be set the same way in all five).

    # on a running server (container or host python with aiohttp):
    python3 check_rope.py probe --url http://127.0.0.1:30000 --backend openai|vllm|continuum|tokencake \
        --label ours --out <dir> [--lengths 8000,36000] [--salt rope-check-1]
    # once every engine has a probe file in <dir>:
    python3 check_rope.py compare <dir> [--control <label>]

probe writes <dir>/<label>.json: per prompt length, the first output token's top logprobs (token id -> logprob).
compare prints, per length, every pair's largest logprob difference over the tokens both lists hold and whether the
top token agrees. A control (an engine booted without the rope override) shows how far a missing override moves the
numbers; an engine whose distance to the others is of that size did not apply the override.
The prompts come from check_server.py's synthesizer with a fixed salt, so every engine gets the same ids.
"""
from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
COMMON = os.path.normpath(os.path.join(HERE, "..", "..", "baselines", "common"))
sys.path.insert(0, COMMON)
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "scripts")))


async def probe(a: argparse.Namespace) -> int:
    import aiohttp
    from backends import BACKENDS
    from check_server import ask
    from program_trace import TokenSynth
    import replay_programs as rp

    backend = BACKENDS[a.backend](dict(o.split("=", 1) for o in a.backend_opt))
    synth = TokenSynth(lo=100, hi=30000)
    out = {"label": a.label, "url": a.url, "backend": a.backend, "salt": a.salt, "lengths": {}}
    timeout = aiohttp.ClientTimeout(total=None, sock_read=1800)
    async with aiohttp.ClientSession(timeout=timeout) as http:
        out["model"] = await rp.served_model(http, a.url)
        for n in [int(x) for x in a.lengths.split(",")]:
            ids = synth.ids(f"rope|{a.salt}|{n}", n)
            r = await ask(http, url=a.url, backend=backend, model=out["model"], ids=ids, out=1,
                          rid=f"rope-{a.salt}-{n}-{a.label}", session=f"rope-{a.salt}-{a.label}")
            top = {str(k): round(float(v), 5) for k, v in (r["top"] or {}).items()}
            out["lengths"][str(n)] = {"prompt_tokens": r.get("prompt_tokens"), "cached": r.get("cached"), "top": top}
            print(f"{a.label}: {n} tokens, cached {r.get('cached')}, {len(top)} top logprobs, best "
                  f"{max(top, key=top.get) if top else None}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"{a.label}.json"), "w") as f:
        json.dump(out, f, indent=1)
    missing = [n for n, v in out["lengths"].items() if not v["top"]]
    if missing:
        print(f"FAIL: no top logprobs at {missing}: the backend's body asks for none (backends.py)", file=sys.stderr)
        return 1
    return 0


def distance(a: dict, b: dict) -> tuple:
    shared = set(a) & set(b)
    if not shared:
        return None, False
    worst = max(abs(a[t] - b[t]) for t in shared)
    return round(worst, 4), max(a, key=a.get) == max(b, key=b.get)


def compare(a: argparse.Namespace) -> int:
    runs = {}
    for name in sorted(os.listdir(a.dir)):
        if name.endswith(".json"):
            d = json.load(open(os.path.join(a.dir, name)))
            runs[d["label"]] = d
    engines = [k for k in runs if k != a.control]
    worst_engine = 0.0
    for n in sorted({n for d in runs.values() for n in d["lengths"]}, key=int):
        print(f"prompt {n} tokens: largest logprob difference over shared top tokens (top token agrees?)")
        for x, y in itertools.combinations(sorted(runs), 2):
            tx, ty = runs[x]["lengths"].get(n, {}).get("top"), runs[y]["lengths"].get(n, {}).get("top")
            if not tx or not ty:
                continue
            d, same = distance(tx, ty)
            tag = " (control)" if a.control in (x, y) else ""
            print(f"  {x:>18} vs {y:<18} {d}  {'same top' if same else 'DIFFERENT top'}{tag}")
            if not tag and d is not None:
                worst_engine = max(worst_engine, d)
    print(f"largest difference between engines: {worst_engine}")
    if a.control:
        ctrl = [distance(runs[a.control]["lengths"][n]["top"], runs[e]["lengths"][n]["top"])[0]
                for e in engines for n in runs[a.control]["lengths"] if n in runs[e]["lengths"]]
        ctrl = [c for c in ctrl if c is not None]
        if ctrl:
            print(f"smallest difference from the control: {min(ctrl)}")
            ok = worst_engine < min(ctrl) / 2
            if ok:
                print("PASS: the engines agree with each other at least twice as closely as with the control")
            else:
                print("FAIL: some engine is as far from the others as the control is")
            return 0 if ok else 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--url", default="http://127.0.0.1:30000")
    p.add_argument("--backend", required=True)
    p.add_argument("--backend-opt", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--lengths", default="8000,36000")
    p.add_argument("--salt", default="rope-check-1")
    c = sub.add_parser("compare")
    c.add_argument("dir")
    c.add_argument("--control", default=None)
    a = ap.parse_args()
    return asyncio.run(probe(a)) if a.cmd == "probe" else compare(a)


if __name__ == "__main__":
    sys.exit(main())
