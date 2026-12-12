"""Decode speed of one Continuum boot with many long requests at once (README.md, kernel follow-ups: is FlashAttention 2
level with FlashInfer when the batch is large and the contexts long, as in the sweep).

  container: cd /sgl-workspace/sglang/agent_cache/results/baselines_70b_tp4_tests_1206/kernels \
      && python3 decode_level.py --label FLASH_ATTN2 > decode_FLASH_ATTN2.json

Each level sends C requests of N prompt tokens at once: token ids, distinct per request and the same for every boot,
each streaming up to --max-tokens tokens with ignore_eos. Once the last request has its first token, every request is
decoding and each step gives each of them one token, so the tokens received in the next --window-s seconds (after
--margin-s) give the step time. The level's requests are then dropped, which aborts them in the server, and the next
level waits until the server has no request. Progress lines go to stderr, the record (JSON) to stdout.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time

import aiohttp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "..", "scripts")))
from program_trace import TokenSynth  # noqa: E402

# warm-up levels first: any kernel built at first use (FA2's PTX, FlashInfer's JIT) is built before the measured ones
WARMUP = "2x8000,48x512"
LEVELS = "1x20000,8x20000,24x20000,48x10000,8x56000"
BUSY_METRICS = ("vllm:num_requests_running", "vllm:num_requests_waiting")


def parse_levels(text: str) -> list[tuple[int, int]]:
    out = []
    for item in text.split(","):
        c, n = item.split("x")
        out.append((int(c), int(n)))
    return out


def request_body(*, model: str, ids: list, rid: str, max_tokens: int) -> dict:
    # Continuum's fields as one-request jobs: is_last_step keeps the scheduler from pinning a finished request's KV
    return {"model": model, "prompt": ids, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "ignore_eos": True, "temperature": 0.0,
            "return_token_ids": True, "request_id": rid, "job_id": rid, "is_last_step": True}


async def stream(http: aiohttp.ClientSession, *, url: str, body: dict, rec: dict, t0: float) -> None:
    """Read one streamed completion; rec gets the first token's time and (time, tokens) for every event."""
    try:
        async with http.post(url + "/v1/completions", json=body) as resp:
            if resp.status != 200:
                rec["error"] = f"HTTP {resp.status}: {(await resp.text())[:300]}"
                return
            async for raw in resp.content:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                d = json.loads(line[5:])
                if d.get("error"):
                    rec["error"] = json.dumps(d["error"])[:300]
                    return
                n = sum(len(ch.get("token_ids") or []) for ch in d.get("choices") or [])
                if n:
                    t = time.perf_counter() - t0
                    if rec["first"] is None:
                        rec["first"] = t
                    rec["events"].append((t, n))
        rec["done"] = time.perf_counter() - t0
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001 - recorded, and the level is marked failed
        rec["error"] = f"{type(e).__name__}: {e}"[:300]


async def wait_idle(http: aiohttp.ClientSession, *, url: str, timeout_s: float) -> float | None:
    """Seconds until the server reports no running or waiting request; None on timeout."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        async with http.get(url + "/metrics") as r:
            text = await r.text()
        gauges = [float(line.rsplit(" ", 1)[1]) for line in text.splitlines() if line.startswith(BUSY_METRICS)]
        if not gauges:
            raise RuntimeError(f"no {' or '.join(BUSY_METRICS)} in {url}/metrics")
        if sum(gauges) == 0:
            return time.perf_counter() - t0
        await asyncio.sleep(1.0)
    return None


def window_stats(*, recs: list[dict], c: int, w0: float, w1: float) -> dict:
    """Tokens and per-token gaps of the events inside [w0, w1)."""
    tokens, gaps, active = 0, [], 0
    for r in recs:
        inside = [(t, n) for t, n in r["events"] if w0 <= t < w1]
        tokens += sum(n for _, n in inside)
        active += bool(inside)
        gaps += [(t - tp) / n for (tp, _), (t, n) in zip(inside, inside[1:])]
    rate = tokens / (w1 - w0)
    gaps.sort()
    return {
        "tokens": tokens,
        "streams_with_tokens": active,
        "tokens_per_s": round(rate, 2),
        # one token per decoding request per step
        "step_ms": round(1000 * c / rate, 2) if rate else None,
        "gap_ms_median": round(1000 * statistics.median(gaps), 2) if gaps else None,
        "gap_ms_p90": round(1000 * gaps[int(0.9 * (len(gaps) - 1))], 2) if gaps else None,
        "gap_ms_max": round(1000 * gaps[-1], 2) if gaps else None,
    }


async def run_level(http: aiohttp.ClientSession, *, a, synth: TokenSynth, c: int, n: int, warmup: bool) -> dict:
    tag = f"{c}x{n}"
    recs = [{"first": None, "events": [], "done": None, "error": None} for _ in range(c)]
    bodies = [request_body(model=a.model, ids=synth.ids(seed=f"dec|{a.salt}|{tag}|{i}", n=n),
                           rid=f"dec-{a.label}-{tag}-{i}", max_tokens=a.max_tokens) for i in range(c)]
    t0 = time.perf_counter()
    tasks = [asyncio.create_task(stream(http, url=a.url, body=b, rec=r, t0=t0)) for b, r in zip(bodies, recs)]
    while (time.perf_counter() - t0 < a.first_timeout_s and not any(r["error"] for r in recs)
           and not all(r["first"] is not None or r["done"] is not None for r in recs)):
        await asyncio.sleep(0.05)
    out = {"level": tag, "requests": c, "prompt_tokens": n, "warmup": warmup}
    firsts = [r["first"] for r in recs]
    if any(r["error"] for r in recs) or None in firsts:
        out["error"] = next((r["error"] for r in recs if r["error"]), "no first token for some request")
    else:
        w0 = max(firsts) + a.margin_s
        w1 = w0 + a.window_s
        await asyncio.sleep(max(0.0, t0 + w1 + 0.25 - time.perf_counter()))
        out["ttft_s"] = {"min": round(min(firsts), 3), "median": round(statistics.median(firsts), 3),
                         "max": round(max(firsts), 3)}
        out["window_s"] = [round(w0, 3), round(w1, 3)]
        # a request that ended inside the window stopped decoding there: the step count would be low
        out["ended_before_window_end"] = sum(r["done"] is not None and r["done"] < w1 for r in recs)
        out.update(window_stats(recs=recs, c=c, w0=w0, w1=w1))
        if out["ended_before_window_end"] or out["streams_with_tokens"] < c:
            out["error"] = "not every request decoded through the window: raise --max-tokens"
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    idle = await wait_idle(http, url=a.url, timeout_s=a.idle_timeout_s)
    out["idle_after_s"] = None if idle is None else round(idle, 1)
    return out


async def main_async(a) -> dict:
    synth = TokenSynth(lo=100, hi=30000)
    timeout = aiohttp.ClientTimeout(total=None, sock_read=a.first_timeout_s)
    record = {"label": a.label, "url": a.url, "model": a.model, "max_tokens": a.max_tokens,
              "window_s": a.window_s, "margin_s": a.margin_s, "salt": a.salt,
              "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "levels": []}
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as http:
        idle = await wait_idle(http, url=a.url, timeout_s=a.idle_timeout_s)
        if idle is None:
            record["error"] = "the server never became idle before the first level"
            return record
        plan = [(c, n, True) for c, n in parse_levels(a.warmup)] + [(c, n, False) for c, n in parse_levels(a.levels)]
        for c, n, warm in plan:
            res = await run_level(http, a=a, synth=synth, c=c, n=n, warmup=warm)
            record["levels"].append(res)
            print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} {a.label} {res['level']}{' (warm-up)' if warm else ''}: "
                  + (f"ERROR {res['error']}" if "step_ms" not in res else
                     ("INVALID " if "error" in res else "") + f"step {res['step_ms']} ms ({res['tokens']} tokens in {a.window_s:g} s, "
                     f"{res['streams_with_tokens']}/{c} streams), gap median {res['gap_ms_median']} ms, "
                     f"p90 {res['gap_ms_p90']}, max {res['gap_ms_max']}; TTFT {res['ttft_s']['min']}-"
                     f"{res['ttft_s']['max']} s; ended early {res['ended_before_window_end']}")
                  + f"; idle after {res['idle_after_s']} s", file=sys.stderr, flush=True)
            if "error" in res or res["idle_after_s"] is None:
                break
    record["ended_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return record


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--label", required=True, help="the kernel under test, for request ids and the record")
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default="meta-llama/Llama-3.3-70B-Instruct")
    ap.add_argument("--levels", default=LEVELS, help="CxN,...: C requests of N prompt tokens")
    ap.add_argument("--warmup", default=WARMUP, help="CxN,... run first and marked warmup")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--window-s", type=float, default=10.0)
    ap.add_argument("--margin-s", type=float, default=1.0)
    ap.add_argument("--salt", default="1208", help="the prompts' seed; keep it across the boots compared")
    ap.add_argument("--first-timeout-s", type=float, default=900.0)
    ap.add_argument("--idle-timeout-s", type=float, default=300.0)
    record = asyncio.run(main_async(ap.parse_args()))
    print(json.dumps(record, indent=1))
    return 1 if record.get("error") or any("error" in lv or lv["idle_after_s"] is None for lv in record["levels"]) else 0


if __name__ == "__main__":
    sys.exit(main())
