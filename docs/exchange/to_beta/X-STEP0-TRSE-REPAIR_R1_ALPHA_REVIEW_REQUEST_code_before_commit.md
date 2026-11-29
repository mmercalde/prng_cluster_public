# X-STEP0-TRSE-REPAIR R1 - Alpha review request: CODE review before commit (Step 0 TRSE repair: F1, F2, F3, identity, logger)

## Prior record

- Your positions on Step 0 this week: design review R1 and updated response (chat, recorded by Alpha in the owner's project files), `logs/e2e_session/BETA_POSITION_step0_F1_20261128.txt` and `BETA_POSITION_step0_F1_supplement_20261128.txt` (your six F1 conditions).
- Prior record and audit: `docs/drafts/step0_record_v1/RECORD_STEP0_TRSE_20261128.md`, `docs/TRSE_STEP0_AUDIT_v1.md`, `docs/TEAM_ALPHA_TRSE_FIX_PROPOSAL.md`, `docs/TODO_CONSOLIDATED.md:132-133`.
- Owner direction and rulings: `logs/e2e_session/OWNER_DIRECTION_step0_before_item6_20261128.txt`; `logs/e2e_session/OWNER_RULING_step0_build_20261128.txt` (build the design as written; history keeps the 50 cap; old run trees left as they are; one landing refresh that replaces the live file only if four fields match; Beta reviews after the build - this is the owner's yes to this round).
- Design: `docs/drafts/step0_repair_v1/` holds the build reports; the design itself is `/home/michael/tfm_worktrees/_review/step0_design_v1.md` (read-only).
Labels: F1 manifest edit, F2 separate history artifact, F3 history kept ALREADY RECORDED (proposal 3.1-3.3); identity freshness, the shared loader, the landing script NEW; no ruling changed.
Not searched: the host, the rigs, ser8 archives, other repositories.

## Request

- Date 2026-11-28. From Team Alpha to Team Beta. **Review class: CODE review before commit** (WATCHER is on the launch path). Round 1 on code. Nothing is committed.
- **Base commit:** `5c0e8d2`.
- **Landing set (read-only for you):** `/home/michael/tfm_worktrees/_land_step0_v1/` (list `FILES.txt`). Code: `agent_manifests/trse.json`, `agents/watcher_agent.py`, `trse_context_io.py` (new), `trse_step0.py`, `window_optimizer.py`, `window_optimizer_bayesian.py`, `window_optimizer_integration_final.py`, `scripts/step0_landing_refresh.py` (new), `.gitignore`; tests: `tests/test_step0_trse_repair.py` (38 gates).
- Build history in `docs/drafts/step0_repair_v1/`: READY_STEP0_CODE, _TESTS, _FIX1, _SYNC, _FIX2; three attacks by agents that wrote none of the code: ATTACK (5 breaks, fixed), ATTACK2 (5 breaks, fixed), ATTACK3 (breaks NONE; notes N1-N5). 27 of 27 mutants killed (fix 2 report).
- A fresh-copy proof runs after your review and the fix pass, before the owner lands.

What the change does, in short: Step 0's manifest drops the three keys the script rejects (F1). Step 0 stamps the dataset identity it was built on, read once from the same bytes it analyses. WATCHER and the script judge Step 0 freshness by that identity and the Step 0 params, not file times (F2). Step 1 no longer writes into `trse_context.json`; its confirmed windows go to a separate history file beside it, and the 20 legacy entries are carried once, tagged, under the same 50 cap (F3). Both Rule A readers use one loader that refuses a context built on a different dataset; the Rule A blocks are byte-identical to `5c0e8d2`. The undefined `logger` becomes a flushed print.

No hit rate is measured or claimed anywhere in this item; the learning loop judges Step 0 (owner, 2026-11-28).

Allowed answers: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`.

## Questions (five)

Q1. **F1 and your six conditions.** Only Step 0's manifest changes; Step 1's manifest is unchanged. Does WATCHER build an accepted Step 0 command (gate G1), does Step 0 write the context, does Step 1 read it? Is each of your six conditions met? Note condition 2 ("do not change the artifact"): the owner ruled to build the design as written, which adds an identity block to `trse_context.json` and moves `confirmed_windows` to a separate file (nothing reads `confirmed_windows`). Do you object to that, and why?

Q2. **Freshness and refusal.** Is identity freshness correct for WATCHER and for the script, with `--force-step 0` and `skip_on_fail` unchanged? One behaviour changes on purpose: a context built on a different dataset is now refused and Step 1 runs with default bounds (before, it applied Rule A). With the real WATCHER freeze, `last_draw` is None; the loader then compares sha256 and record count only. Any route where a matching context is refused, or a foreign one accepted?

Q3. **History.** Can any path lose, duplicate or overwrite history entries (carry, cap, lock, concurrent writers, Step 0 failure after a failed carry)?

Q4. **Landing script.** `scripts/step0_landing_refresh.py` replaces the live context only if the four fields match, undoes on any stop, and never deletes a lock file. Attack 3 found no break and five notes; we plan to fix N1 (undo only if the live sha256 is unchanged), N2 (clear message and runbook line after exit 3 or a kill) and N3 (WATCHER's new freshness check calls `p05_freeze_dataset()` outside a try at `agents/watcher_agent.py:1045`, so a broken pointer gives a traceback instead of the clean P0.5 block), and record N4 and N5. Any objection, or anything else?

Q5. **Tests.** Do the 38 gates bind each change and the unchanged default (Rule A bytes and bounds in both paths against `5c0e8d2`)? Any gap that matters?
