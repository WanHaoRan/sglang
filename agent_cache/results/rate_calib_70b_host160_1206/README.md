# Llama-3.3-70B at TP 4: `unified` at caps 12, 24 and 48 with a 160 GB host tier (2026-12-06)

Test results, not the official calibration. These three runs are `RTX_70B_HANDOFF.md` §5.1's calibration as written,
launched in `evaluations/rate_calib/70B_FreeInference/` and moved here after they finished, at the author's request
(2026-12-06). The sweep's host tier will change: 160 GB in total came from the H200 box's memory, this box has about
1.7 TB, and the author proposes 800 GB to 1 TB, more than the GPU pool, with the SSD tier still read. Those settings
are to be discussed before any sweep, and the calibration repeated with them. Paths inside the files (`settings.env`'s
`RUNS`, `launcher.log`, the clients' `summary.txt`) name the location at run time.

They are also the longest runs of our arm at TP 4: their rank comparison is in
`results/tp4_decision_clock_1206/README.md` ("Longer runs at TP 4").

## Settings

- `meta-llama/Llama-3.3-70B-Instruct`, bf16, TP 4 on GPUs 0 to 3 of the 8x RTX PRO 6000 box
  (`evaluations/models/llama3_3_70b.env`: `--tp-size 4 --attention-backend flashinfer`, a GPU pool of 615,808
  tokens). Host tier `--hicache-size 40` a rank: 488,320 tokens, fewer than the GPU pool. FreeInference SWE-bench at a
  131,072-token context limit, seed 0, a 1 h wall cap, sessions offered at 0.125 a second (K = 461), so every slot
  stays in use.
- GPU units 0 to 3: `GPU-55ac0369-b4e0-34c8-955a-cc4d60b83d14`, `GPU-520bb7ac-0ca0-85ef-1dc0-21c78529e9fa`,
  `GPU-987260a7-7081-8712-7b77-cb5fe2c133ed`, `GPU-886e2726-b0cd-7a6e-a2a0-f7ee8fbe8dd4`.
- Our arm on `frozen/engine_tp_20261206` (`evaluations/rtx70b/LOG.md` §4). The points came from §5.1's block
  (`make_cell.py ... --study rate_calib --sessions 461 --wall-s 3600 --systems unified --order fixed`, then
  `RATE=0.125`, `--hicache-size 40` and the engine folder). Before the launch: no runner, every GPU at 0 MiB, the four
  ids above, the SSD (`/dev/vdc`) apart from the root disk (`/dev/vda1`), the container up.

```bash
# host: the launch as it ran (three runs; GPUs 0 to 3 busy 02:08 to 05:18 UTC)
export PATH=/home/wanhr/sglang/agent_cache/evaluations/rtx70b/setup/docker_shim:$PATH
R=/home/wanhr/sglang/agent_cache/evaluations
setsid nohup bash /home/wanhr/sglang/agent_cache/baselines/common/run_baselines.sh \
  $R/rate_calib/70B_FreeInference/points/n24_s0 $R/rate_calib/70B_FreeInference/points/n12_s0 \
  $R/rate_calib/70B_FreeInference/points/n48_s0 >> $R/rate/runner_70B.log 2>&1 < /dev/null &
```

Each server logged `'attention_backend': 'flashinfer'`, `'tp_size': 4`, `max_total_num_tokens=615808`, a host pool of
`488320 tokens, 40.00 GB` and `HiCache decision clock: agreed=1 tp=4` on each of the four ranks, and no switch
ignored. Windows are seconds since the client's start (`evaluations/scripts/closed_loop.py --client ... --window
900-3000 --window 1800-2400 --window 2400-3000`). Read dispatches count every rank's line (`grep -c srs_dispatch`);
rank 0's alone are a quarter.

| Cap | Run |
|---|---|
| 24 | 02:08 to 03:11 UTC, 2,556 requests, 0 errors, SSD 26 % used at the end. `trace_fidelity.py` PASS (59 of 461 started, 35 full, 24 cut by the wall cap, none retried). All 24 slots in use from 300 s to the wall cap. Window 900-3000 s: 0.480 requests a second, mean TTFT 8.25 s, decode 39.7 s (210 ms an output token), prompt 25,322 tokens of which 5,759 uncached. Minutes 30-40: 0.493 (TTFT 8.34 s); minutes 40-50: 0.498 (6.10 s); `live` 24.0 in both. **4,700 of 8,324 SSD read dispatches refused host room (56 %)**, 54 to 59 % in each ten minutes from minute 10, when the first reads came; 536 more of rank 0's reads were cut to a shorter prefix |
| 12 | 03:11 to 04:15 UTC, 3,249 requests, 0 errors, SSD 31 % used. `trace_fidelity.py` PASS (62 started, 51 full, 11 cut, none retried). All 12 slots in use from 180 s (one minute record under 12 after it). Window: 0.890 requests a second, mean TTFT 0.34 s, decode 11.05 s (58 ms an output token), prompt 27,308 tokens of which 637 uncached. Minutes 30-40: 0.957 (0.33 s); minutes 40-50: 0.793 (0.32 s); `live` 12.0 in both. The SSD was hardly read: 12 of 36 dispatches refused host room (rank 0: 3 of 9) |
| 48 | 04:15 to 05:18 UTC, 2,362 requests, 0 errors, SSD 24 % used. `trace_fidelity.py` PASS (73 started, 25 full, 48 cut, none retried). All 48 slots in use from 420 s (one minute record under 48 after it). Window: 0.488 requests a second, mean TTFT 39.1 s, decode 55.6 s (305 ms an output token), prompt 19,005 tokens of which 6,703 uncached. Minutes 30-40: 0.547 (36.5 s); minutes 40-50: 0.388 (57.8 s); `live` 48.0 in both. **20,144 of 26,480 dispatches refused host room (76 %)**; 960 more of rank 0's reads cut |

## What they show

By §5.1's rule no cap keeps its ceiling, which needs `live` at the cap in both late rows, the second row's rate at
least 0.9 of the first, and under 5 % of the read dispatches refused host room:

| Cap | `live` | Minutes 40-50 over 30-40 | Refused host room | Keeps its ceiling |
|---|---|---|---|---|
| 12 | 12.0, 12.0 | 0.793 / 0.957 = 0.83 | 12 of 36 | no |
| 24 | 24.0, 24.0 | 0.498 / 0.493 = 1.01 | 56 % | no |
| 48 | 48.0, 48.0 | 0.388 / 0.547 = 0.71 | 76 % | no |

- At cap 12 TTFT stays at 0.32 to 0.34 s. The lower rate of minutes 40-50 comes from a longer cycle: replies took
  10.4 then 12.2 s, and the recorded think gaps grew from 1.75 to 2.53 s.
- Cap 12 answers 1.85 times cap 24's requests a second, and 1.8 times cap 48's. Above 12 sessions the host tier, smaller
  than the GPU pool, fills with locked write-through copies of the device's pages. At cap 24, rank 0's census at a
  refused read (02:26:38 UTC) shows 474,432 of its 488,320 tokens as copies of device pages, 462,784 of them locked,
  none free, and 119,744 device tokens without a host copy. So reads from the SSD find no room, and their prompts are prefilled again:
  uncached tokens a request are 637 at cap 12, 5,759 at cap 24 and 6,703 at cap 48.
- This is a property of the host tier's size, not of TP. Each rank's 40 GB holds 488,320 tokens of its share of the
  heads, the token count a one-rank engine with 160 GB would hold. The refusals are the same decisions on every rank.

## Files

- `70B_FreeInference/points/n<cap>_s0/`: `settings.env`, `queue.txt` (the line as run), `launcher.log`,
  `manifest.txt`, `inputs.sha256`, the driver log.
- `70B_FreeInference/unified/n<cap>_s0/`: `server.log` (the four ranks), `run.txt`, `server_args.txt`,
  `programs_<time>_unified/` (`client.jsonl`, `client.log`, `summary.txt`, `summary.json`).
- `runner_70B.log`: the runner's `LAUNCH`, `DONE` and `ALL DONE` lines.
