Campaign 30's baselines beside our two designs and SGLang + HiCache, in the figure style of compare_c34_designs:
campaign 34's ec_full (pricing the room, all four rules) and hicache, and campaign 40's unified_load (the unified design:
Fetch, Retain, Preempt and Price on all tiers, and the load hold; ../design_unified_1126/DESIGN.md). Same users and
requests in every arm: FreeInference sessions as users, 0.1 users/s, at most 128 in session, recorded waits x1, 2 h, the
same 668,096-token GPU pool; record and caveats in ../campaign30/DECISIONS.md, and for the unified design
../campaign35/DECISIONS.md (it ran on another H200 unit, where ec_full repeats within 0.01 s).

Redraw (host, no GPU; the container is not needed, TokenCake's venv has matplotlib), from agent_cache/scripts/:
  ../baselines/tokencake/.venv/bin/python -B c30_baseline_figures.py

Files
  compare.png / .csv                  requests done over time, TTFT ECDFs of returning and first requests, where
                                      returning requests found their prefix (timeline.py's comparison)
  ttft_over_time_60s.png / .csv       mean TTFT per minute of send time, requests sent per minute, users waiting for a slot
  baselines_vs_ours.png / .pdf / .csv 5-minute panels (pricing_vs_jit.png's style): mean TTFT, requests completed per
                                      second, history recomputed per returning request, users waiting for a slot; the
                                      footnote has each arm's mean and its paired difference with the four rules
  paired_with_ours.csv                those numbers with a 95 % interval over users. Counts, means and paired
                                      differences equal the record's tables (compare_arms.py's rules); the intervals
                                      do not, by up to 0.41 s: this script restarts a seed-0 generator for each pair, while
                                      compare_arms.py draws all the pairs of a folder from one stream
  timeline_<arm>.png                  per run. The SGLang runs (ec_full, unified_load, hicache, sglang_vanilla) use timeline.py's
                                      figure. The vLLM-based runs show the same request lanes over the stats line vLLM
                                      logs every 10 s: GPU KV cache usage, prefix cache hit rates (GPU and the offload
                                      connector; Continuum's vLLM 0.10.2 does not log the connector's), running and
                                      waiting requests, throughput
  turns_<arm>.csv, events_<arm>.csv, stats_<arm>.csv
                                      the lanes' requests, SGLang's tier events, the parsed vLLM stats lines (ec_full's
                                      and hicache's CSVs are in ../compare_c34_designs)
  runs/<arm>/client_<arm>/client.jsonl  campaigns 30's and 40's client records in timeline.py's format (adapt_runs.py)

The vLLM-based servers report how many prompt tokens were cached, not from which tier: a returning request served from
cache is "cached, tier not reported" on a server with a tier beside the GPU (vLLM + LMCache, Continuum + LMCache,
TokenCake) and a device hit on a GPU-only one.

Seen in the vLLM stats, not checked further: over minutes 35 to 110, vLLM + LMCache runs 9.7 requests on average with
74 waiting and 45 % of the GPU pool in use; every other vLLM-based arm runs 21 to 23 with 74 to 90 waiting and 95 to
97 % of the pool in use (stats_<arm>.csv). vLLM counts a request waiting for its KV from the connector as waiting, so
its requests may be held by LMCache's loads rather than by the GPU; this bears on the record's open question of why
vLLM + LMCache trails ours by 25 s.

The unified design paired directly with the three best baselines, computed once on 2026-11-30 with compare_arms.py's
load_arm and paired, each pair from a new random.Random(0) (c30_baseline_figures.py pairs only with the four rules and does not
write these): vLLM + LMCache +26.29 s [+23.59, +29.25] on 11,103 requests, SGLang + HiCache
+27.61 s [+24.15, +31.52] on 9,967, Continuum + LMCache +33.86 s [+29.37, +39.00] on 10,082 (baseline minus unified).
