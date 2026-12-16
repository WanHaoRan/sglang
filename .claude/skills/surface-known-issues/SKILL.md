---
name: surface-known-issues
description: 'Before starting, resuming, queueing or rerunning any evaluation, campaign, sweep, pilot, smoke or benchmark run (including after a preemption, and when the user says "start", "continue" or "go ahead"), and before calling results final, check for known issues that would make those runs or results wrong: trace or converter defects, failed or skipped checks, unfixed engine or baseline bugs, inputs that differ from what the plan pins, unfair comparisons. Remind the user of each one before acting, even when they asked to start right away. Also use the moment such an issue is found while runs are queued or running.'
---

# Surface known issues before runs

The user asked for this on 2026-12-14: "Next time, when some issues or errors like
this exist, remind me even I asked to start the evaluation or etc."

## Why

On 2026-12-13 a read-only audit found that the Terminal-Bench trace plays each
command's run time one request too early. `scripts/convert_terminal_bench.py` read
Terminus-2's step timestamps as reply arrivals, but they are taken after the
commands run. The defect was reported once, as one item in a list of open
decisions, while the sweep kept running. The sweep finished on the shifted trace,
and all 50 Terminal-Bench runs had to be redone.

A defect that changes results must reach the user before the next run starts. It
should not sit in a list.

## When

- Before launching, queueing, resuming or rerunning runs, cells, sweeps, campaigns,
  pilots or smoke tests, including relaunches after a preemption.
- Before reporting a number, table or figure as final, or writing it into a record.
- The moment an issue is found while runs are queued or running.

## What counts

An issue counts when it can change the numbers of the runs about to happen, or the
claim those numbers support:

- **The workload is wrong.** For example, a trace or converter defect (timing, tool
  keys, sessions, tokens), or a check that failed or was skipped: `trace_fidelity.py`,
  `evaluations/scripts/check_wait_alignment.py`, a `cell_summary.py` NOT CLEAN or
  CHECK line, or an `inputs.sha256` mismatch.
- **A system differs from what the plan pins.** For example, a known engine or
  baseline bug, a switch in the wrong state, another engine copy, or a pinned input
  edited or left uncommitted.
- **The comparison is unfair.** For example, methods given different information,
  runs on different traces or GPU units, or one method's known limitation (such as
  refused SSD reads) left unstated.
- **The record would be wrong.** For example, numbers that don't match the CSVs, or
  a figure drawn from partial data.

Cosmetic and bookkeeping items don't count. Log them as usual.

## Where to look

Spend a minute on these before the action:

- issues raised earlier in the conversation and never resolved;
- `agent_cache/OPEN_ITEMS.md`;
- `agent_cache/evaluations/EVAL_PLAN.md` §2.1, and the study README's open items;
- the hand-offs' open items: `agent_cache/UNIFIED_DESIGN_HANDOFF.md` §6 and
  `agent_cache/BASELINES_HANDOFF.md` §5;
- the open-item lines in memory;
- the latest checks on the exact inputs the runs will use: the trace checks, and the
  last run of the same cell.

## How to remind

Before acting, write one short block, then either act or ask:

- **Each issue gets four things:** what is wrong in one sentence, which runs or
  results it affects, the evidence (a file:line or a check's output), and the
  options (fix first, or proceed and note it), with your recommendation.
- **If it changes the results of the runs about to start,** ask whether to fix first
  or proceed, even though the user asked to start. Launch only once they answer.
- **If the user already decided on that exact issue,** say so in one line and go
  ahead. Don't ask again.
- **If an issue doesn't touch the requested runs,** give it one line at most, or
  nothing.

While runs are going, report a new issue at once and name the runs it affects. Don't
stop runs for it unless it is an error: the standing rule is to stop requested runs
only for errors. Do say what continuing costs, for example "the next 12 runs would
use the shifted trace", and ask.

## Example

> Before I start the rerun, one known issue affects it: the Terminal-Bench trace
> plays each command's run time one request early (`convert_terminal_bench.py:125`;
> `check_wait_alignment.py` reports SHIFTED). All five methods would replay
> misplaced pauses, and unified, Continuum and TokenCake would learn the wrong
> tool-to-gap pairs. Fix it first (converter fix and rebuild, about 1 h) or run as
> is and note it? I recommend fixing first.
