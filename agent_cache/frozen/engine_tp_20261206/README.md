# engine_tp_20261206

`engine_main1f68_20261201` (commit `1f68567e93`'s `python/`) plus `tp_change.patch`: the decision clock, with which
our arm runs at tensor parallelism (`RTX_70B_HANDOFF.md` §4, gate B). Built 2026-12-06 by
`results/tp4_decision_clock_1206/freeze_engine.sh engine_tp_20261206` (output in that folder's
`freeze_engine_tp_20261206.txt`): `git archive` of HEAD's `python/` (equal to `1f68567e93`'s), the patch applied, each
of its 11 files compared with the working tree it came from (0 differ).

- Tree hash (the handoff's command over `python/**/*.py`): `9d8e40079d68cfc2`.
- At TP 1 it runs the same code at the same points as `engine_main1f68_20261201`: the clock reads time live and its
  ticks return at once.
- What changed, why, and its verification (unit tests, 70B runs at TP 4 with the rank consensus checker, a negative
  control): `results/tp4_decision_clock_1206/README.md`.

A frozen copy is never edited: a further change gets a new folder.
