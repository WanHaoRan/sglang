Campaign 30's baselines beside our two designs and SGLang + HiCache, in the figure style of compare_c34_designs:
campaign 34's ec_full (pricing the room, all four rules) and hicache, and campaign 40's unified_load (the unified design:
Fetch, Retain, Preempt and Price on all tiers, and the load hold; ../design_unified_1126/DESIGN.md). Same users and
requests in every arm: FreeInference sessions as users, 0.1 users/s, at most 128 in session, recorded waits x1, 2 h, the
same 668,096-token GPU pool; record and caveats in ../campaign30/DECISIONS.md, and for the unified design
../campaign35/DECISIONS.md (it ran on another H200 unit, where ec_full repeats within 0.01 s).

Redrawn on 2026-11-30 with the corrections below, and on 2026-12-01 with campaign 30's TokenCake rerun on Triton MoE,
which replaced its first run (../campaign30/DECISIONS.md, top): every TokenCake number here is the rerun's, and every
system runs FlashAttention 3 and Triton fused MoE (../../baselines/FROZEN.md). Redraw (any host, no GPU, any python3 with matplotlib), from
agent_cache/scripts/:
  python3 -B c30_baseline_figures.py
It imports scripts/c30_records.py and no longer needs frozen/oracle_scripts_staging: c30_records.adapt_client writes the
adapted files under runs/ byte for byte as the box's adapt_runs did, and its load_arm + paired give the box's
paired_with_ours.csv columns, intervals included. A server log that git holds only as server.log.xz is decompressed
into a temporary folder.

Redrawn on 2026-12-03 after an audit of the set (five auditors recomputing every figure, CSV and number of this README
from the raw records, each finding checked by a second agent). Every number and CSV reproduced; two timeline errors were
fixed in the scripts, and every timeline is now this script's render (scripts/timeline.py and c30_baseline_figures.py
changed; nothing else did):
  - Storage reads (SGLang timelines, compare.csv): timeline.py kept one merged record per request, so a request read
    twice counted only its last read, and reads staged before the request was sent (the oracle's) were left out of the
    cumulative line and of s2h_tokens. It now keeps every prefetch. s2h_tokens and the cumulative "s2h" line count
    every read, staged ones included: ec_full 63,427,072 -> 63,533,760, unified_load 62,820,096 -> 67,434,176 (4,614K
    of it staged), hicache 46,816,448 -> 48,100,928 tokens. The s2h lane draws only reads that moved data; prefetches
    that read nothing (most of the old lane's solid band) have their own gray lane, "s2h: no read". events_unified_load
    .csv has one row per prefetch (s2h rows 17,639 -> 17,992, s2h_staged 464 -> 469; tokens unchanged).
  - Prompt throughput (the two Continuum timelines): Continuum's vLLM 0.10.2 counts each request's whole prompt, cached
    tokens included, in "Avg prompt throughput" (v1/metrics/stats.py), while vLLM 0.22 and 0.33 count computed tokens.
    The old line, labelled "prompt tokens computed", showed about 37.8K tok/s for Continuum + LMCache over minutes 35 to
    110 against 2.3K computed. For a server whose own count includes cached tokens, the line now comes from the client
    (prompt - cached tokens of each answered request, at its first token, in 10 s bins), and the panel says so.
  - Smaller: stats_continuum.csv and stats_continuum_lmcache.csv lose a boot line that the stats pattern had parsed as
    an empty row at t = -65 s; Continuum + LMCache's red-lane note no longer mentions 3,600 s timeouts (only GPU-only
    Continuum had them).
  Checked after the redraw: every other CSV is byte-identical to the 2026-12-02 set, and compare.png,
  common_requests.png, baselines_vs_ours.png, ttft_over_time_60s.png and the three other vLLM-based timelines are
  pixel-identical (only the matplotlib version in their metadata differs).
  Found by the audit and not changed here (the author's call):
  - baselines_vs_ours.png: from minute 70, GPU-only Continuum's TTFT bins are set by the stop. 54 first requests it
    never admitted count at their time left (3,030 s for one sent at minute 70, down to 930 s at minute 105), 76 to
    98 % of each bin's sum, so the line's fall from 119 s to 28 s follows the stop, not Continuum's service.
  - baselines_vs_ours.png: "History recomputed" counts what was not cached at first admission and leaves out the
    re-prefill after a preemption. GPU-only Continuum was preempted 3,537 times (GPU-only vLLM 59); with its scheduler
    log's re-admissions it recomputed at least about 22.8K tokens per answered returning request, more than GPU-only
    SGLang and vLLM (about 18.4K), not the 15.6K plotted.
  - The same-requests comparison below (median 0.10 s against 1.25 s): the four rules sent 99.9 % of those requests
    before reaching 128 users in session (median minute 19), GPU-only Continuum 64 % at its cap (median minute 43); and
    "ours" there is the four rules (the unified design: median 0.106 s, mean 1.234 s).
  - ttft_over_time_60s.csv's ttft_mean_all_sent_s and baselines_vs_ours.csv's rows after minute 110 (not plotted) leave
    out the requests in flight at the stop; common_requests.png names 160 GB for every arm (TokenCake had 120 GiB, no
    disk); the superseded estimate below (75.9 s, +10.1 s) gives 76.2 s, +10.4 s by its own recipe.

Why Continuum's summary figures disagreed with its timeline (found and verified 2026-11-30)
  - A client writes a request's record only when the request ends. Requests still waiting when the client stopped
    (7,200 s deadline + 30 s grace) left no record, and the box's summary figures averaged recorded requests only.
  - Continuum serves the streams it has started before any new one. Of the users GPU-only Continuum let in after
    minute 55, 74 of 92 got no answer to their first request before the stop (Continuum + LMCache: 45 of 196). So its
    5-minute bins from minute 70 held almost only fast returning requests: 1.80 to 11.50 s, the lowest of all arms,
    while timeline_continuum.png shows first requests waiting 1,000 to 3,600 s. Counting every request sent, those
    bins are at least 27.8 to 119.0 s.
  - Four GPU-only Continuum first requests timed out after the client's 3,600 s read timeout and were re-sent. Their
    records hold the re-send's send time (minutes 118 to 120) and TTFT (0.5 to 60 s); their true TTFT from the first
    send is 3,600.5 to 3,660.2 s (minutes 58 to 60). One more first request (continuum-c228-t0) timed out after the
    deadline and has only an error record. The re-sends of continuum-c154-t9 and continuum_lmcache-c153-t5 were
    immediate connection retries sent on schedule: their records are true.
  - The slot-waiting panel counted a user as let in only once one of its requests had a record (or its session had
    ended), so users in session whose first request was still unanswered were drawn as waiting for a slot: up to 73
    too many for GPU-only Continuum (502 instead of 429 at the end), 45 with LMCache, 3 for GPU-only SGLang and vLLM
    in their last minutes. It is now arrivals minus the client's own count of users let in (lanes "plays").
  - The Continuum timelines had no lane for a stream with no answered request: 81 of GPU-only Continuum's 308 streams
    (lanes stopped at c239 and c234 was the last label) and 46 of Continuum + LMCache's 493.

What the corrected figures count
  - Every request sent. For the two Continuum arms the server logged every request it received
    (<run>/scheduler_timestamps): GPU-only Continuum 5,663 sent = 5,565 answered + 4 re-sent after the timeout (at
    their first send, with the true TTFT) + 1 timed out (3,600 s, a lower bound) + 93 not answered at the stop
    (70 never admitted, 23 admitted). Continuum + LMCache 10,885 = 10,832 answered + 53 not answered (20 + 33).
  - A request not answered at the stop counts with its wait until the stop, or until Continuum first admitted it if it
    did (a first token cannot come earlier): a lower bound, marked with an open triangle in the TTFT panels and with
    ">=" in the footnote. A lower bound cannot exceed the time left before the stop, so late bins understate most.
  - The other seven arms have no per-request server log here. Their requests in flight at the stop (ec_full 4,
    unified_load 11, hicache 68, vllm_lmcache 61, tokencake 83, sglang_vanilla 74, vllm_vanilla 68, all sent after
    minute 111; the client's in-flight count places them by minute) count as sent but carry no TTFT: some were already
    decoding (SGLang's logs show all of ec_full's 4 and unified_load's 11 streaming). So every TTFT curve ends at the
    110-minute cut, and the panels shade what comes after.
  - Before the cut (requests sent before minute 110), only the two Continuum arms change: GPU-only Continuum >= 92.81 s
    over 5,350 requests (recorded only: 65.84 s over 5,278), paired with the four rules >= +91.07 s [+75.76, +111.10]
    (recorded only: +64.21 s); Continuum + LMCache >= 39.99 s over 10,103 (37.90 s), >= +35.01 s [+30.34, +40.56]
    (+32.95 s). ../campaign30/DECISIONS.md and ../../BASELINES_HANDOFF.md carry these numbers since 2026-11-30, and
    ../campaign30/checks/all_sent.py prints them; their earlier estimate (at least 75.9 s, +10.1 s) took each request
    unanswered at the stop at 630 s and the five timed-out first requests at 3,600 s, which the scheduler log does not
    support for two GPU-only requests admitted 0.8 and 8.1 s after their send.
  - Each arm's own requests are not the same requests: a slow arm lets fewer users in, and later. GPU-only Continuum
    answers streams it has started before new ones, so its own returning requests were fast while its first requests
    waited, and the faster arms' own requests include the many they sent under heavy load late in the run. So
    Continuum's own returning-request ECDF looked fastest. compare.png's ECDFs and common_requests.png now use the
    same requests in every arm; there ours are faster on returning requests too (median 0.10 s against 1.25 s, mean
    1.38 s against 3.82 s). GPU-only Continuum is lower only between the 85th and 96th percentiles (95th: 6.7 s
    against 7.7 s); above them its tail is much longer (99th percentile 53.6 s against 14.2 s, 28 requests over 100 s
    against none, the longest 879 s against 29 s).

Files
  common_requests.png / .csv          every arm on the same requests: the 4,945 every arm sent before minute 110, from the
                                      288 users every arm let in by then (293 first requests, a user's or a subagent
                                      stream's, and 4,652 returning). Mean TTFT with a 95 % interval from resampling
                                      users (2,000 draws, random.Random(0)); box plots of first and returning requests
                                      (25th to 75th percentile, median, whiskers at the 1st and 99th, diamond = mean);
                                      the users' mean wait for a session slot, which TTFT leaves out. GPU-only
                                      Continuum's 68 requests with no answer at the stop count at their lower bounds
                                      (marked >=): 67 with their wait until the stop or their first admission, 1 the
                                      client gave up on at its 3,600 s read timeout. The footnote gives each arm minus
                                      the four rules on these requests and the one-run and GPU-unit caveats. The CSV
                                      has, per arm, the mean and interval, the 1st, 5th, 25th, 50th, 75th, 95th and 99th
                                      percentiles of first and returning requests (numpy's interpolated percentiles, as
                                      the boxes, not compare_arms.py's nearest rank), the lower bounds, the paired
                                      difference with the four rules, the median send minute and the slot wait. Our
                                      designs sent these requests early (median minute 19), the slow arms later
                                      (GPU-only Continuum: minute 41), so this compares the same work under different
                                      loads; each arm's own window is in baselines_vs_ours.png
  compare.png / .csv                  requests done over time; TTFT ECDFs of the same returning and first requests in
                                      every arm (common_requests.png's 4,652 and 293; GPU-only Continuum's 66 first
                                      requests at their lower bounds, noted under the panel); where each arm's own
                                      answered returning requests of the whole run found their prefix (not the ECDFs'
                                      set). compare.csv keeps timeline.py's columns
                                      (recorded requests; s2h_tokens counts every read since 2026-12-03, top) and
                                      adds requests_sent, no_record_at_stop,
                                      never_admitted_at_stop (Continuum), timeout_resent, timeout_error, and over the
                                      requests sent before the cut sent_before_cut, lower_bounds_before_cut,
                                      ttft_mean_before_cut, first_ttft_p50_before_cut, ret_ttft_mean_before_cut
  ttft_over_time_60s.png / .csv       per minute: mean TTFT by send time over every request sent (to minute 110), requests
                                      sent, users waiting for a slot, users in session still waiting for their first
                                      token. The CSV keeps turns and ttft_mean_s (recorded requests, unchanged) and adds
                                      requests_sent, in_flight_at_stop, lower_bounds and ttft_mean_all_sent_s
  baselines_vs_ours.png / .pdf / .csv 5-minute panels (pricing_vs_jit.png's style): mean TTFT over every request sent (to
                                      minute 110), requests completed per second, history recomputed per answered
                                      returning request, users waiting for a slot, and users in session still waiting
                                      for their first token (GPU-only Continuum 70 to 82 from minute 25, Continuum +
                                      LMCache 47 to 80 from minute 30, every other arm 0 to 6); the footnote has each
                                      arm's mean and its paired difference with the four rules over every request sent
                                      before minute 110. The CSV keeps ttft (recorded requests only, as the box wrote it),
                                      tps and recomputed unchanged, has waiting corrected, and adds ttft_all_sent (the
                                      plotted values), requests_sent, in_flight_at_stop, lower_bounds and
                                      in_session_no_first_token
  paired_with_ours.csv                the box's columns over the recorded requests, unchanged (counts, means and paired
                                      differences equal the record's tables, compare_arms.py's rules; the intervals do
                                      not, by up to 0.41 s: this script restarts a seed-0 generator for each pair, while
                                      compare_arms.py draws all the pairs of a folder from one stream), then the same over
                                      every request sent before the cut (*_all_sent; lower_bounds counts the bounded ones)
  timeline_<arm>.png                  per run. The SGLang runs (ec_full, unified_load, hicache, sglang_vanilla) use timeline.py's
                                      figure. The vLLM-based runs show the request lanes over the stats line vLLM logs every
                                      10 s: GPU KV cache usage, prefix cache hit rates (GPU and the offload connector;
                                      Continuum's vLLM 0.10.2 does not log the connector's), running and waiting requests,
                                      throughput (for Continuum's vLLM 0.10.2, prompt tokens from the client, top).
                                      The two Continuum timelines also draw, in red, every request the client
                                      never recorded, placed from the scheduler log: thick while not yet admitted (a
                                      timed-out first attempt for its 3,600 s), thin once admitted with the first token not
                                      logged. The other timelines draw recorded requests only, so they leave out the
                                      requests in flight at the stop
  turns_<arm>.csv, events_<arm>.csv, stats_<arm>.csv
                                      the lanes' recorded requests, SGLang's tier events (one row per prefetch since
                                      2026-12-03), the parsed vLLM stats lines (ec_full's and hicache's CSVs are in
                                      ../compare_c34_designs, drawn before the fix: one merged prefetch record a request)
  runs/<arm>/client_<arm>/client.jsonl  campaigns 30's and 40's client records in timeline.py's format; unchanged

The vLLM-based servers report how many prompt tokens were cached, not from which tier: a returning request served from
cache is "cached, tier not reported" on a server with a tier beside the GPU (vLLM + LMCache, Continuum + LMCache,
TokenCake) and a device hit on a GPU-only one.

Seen in the vLLM stats, not checked further: over minutes 35 to 110, vLLM + LMCache runs 9.7 requests on average with
74 waiting and 45 % of the GPU pool in use; every other vLLM-based arm runs 21 to 23 with 74 to 90 waiting and 95 to
97 % of the pool in use (stats_<arm>.csv). vLLM counts a request waiting for its KV from the connector as waiting, so
its requests may be held by LMCache's loads rather than by the GPU; this bears on the record's open question of why
vLLM + LMCache trails ours by 25 s.

The unified design paired directly with the three best baselines, each pair from a new random.Random(0) with
compare_arms.py's rules (c30_baseline_figures.py pairs only with the four rules and does not write these), baseline
minus unified: vLLM + LMCache +26.29 s [+23.59, +29.25] on 11,103 requests, SGLang + HiCache +27.61 s [+24.15, +31.52]
on 9,967, Continuum + LMCache +33.86 s [+29.37, +39.00] on 10,082 over its recorded requests and >= +35.93 s
[+31.24, +41.49] on 10,103 over every request sent (computed 2026-11-30 with c30_records.complete_requests).
