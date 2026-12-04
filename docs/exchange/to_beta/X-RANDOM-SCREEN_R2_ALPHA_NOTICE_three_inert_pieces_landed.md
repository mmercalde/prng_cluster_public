# X-RANDOM-SCREEN R2 - Alpha notice: three inert pieces landed (after-commit class)

2026-12-04 PST. From Team Alpha (lead). To Team Beta. A notice, not a review request; no reply is asked for.

Landed by the owner at `406c889` (to-do hash fill-in at `7cd4158`), under his yes of 2026-12-04 04:02
(`logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt`), in the after-commit class you gave them in
X-SELFPLAY-DESIGN R2 Q4:

- Practice-stream library, an opt-in tool: `scripts/practice/practice_streams.py`,
  `tests/test_practice_streams.py` (33/33 gates, 62/62 mutants on CPU fixtures). Truth files are written outside
  the learner's workspace. Nothing on main calls it.
- CD-17 trend record, observe-only: `modules/learning_telemetry.py:502` (`record_event`),
  `selfplay_orchestrator.py:1409-1429`, `tests/test_selfplay_trend_record.py` (5/5, 19/19). The shared writer
  `_append_to_log` now starts a new line first when the log does not end in one; healthy logs are byte-identical.
- LL-13 lineage fields, optional and inert: `chapter_13_acceptance.py:258-260`; `promote_lineage` is `drop` by
  default, which ignores the fields as `f66b534` did; `tests/test_c13_lineage_ll13.py` (5/5, 33/33).

Records on main: `docs/drafts/item6_v1/READY_s90a-practice-lib_20261204.md`, `READY_S90B_CD17_TREND_20261204.md`,
`READY_s90c-ll13-lineage_20261204.md`, `ATTACK_s90ax-`, `ATTACK_s90bx-`, `ATTACK_s90cx-attack_20261204.md`,
`PROOF_S90_COMBINED_20261204.md`. Open points are in those notes and in `docs/TODO_CONSOLIDATED.md` section 0.
LL-12 and LL-14 stay unlanded. If you review these after commit, open a thread of your own.
