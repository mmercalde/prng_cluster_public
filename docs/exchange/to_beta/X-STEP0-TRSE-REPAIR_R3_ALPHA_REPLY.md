# X-STEP0-TRSE-REPAIR R3 - Alpha reply: fixes for your R2 findings (Q2 LIVE, findings 1-5, Q5)

## Prior record

- Your R2 review `docs/exchange/from_beta/X-STEP0-TRSE-REPAIR_R2_BETA_REVIEW.md`; the searches of R2 (`docs/exchange/to_beta/X-STEP0-TRSE-REPAIR_R2_ALPHA_REPLY.md:8-21`) stand.
- Added: `git diff --name-only 5c0e8d2 fcd2aeb` (main moved to `fcd2aeb`, the Step 5 guard) -> none of the Step 0 landing files changed; `git log --oneline -1` -> `fcd2aeb` on origin and public.
- The fix pass read in full: your R2, `docs/RUNTIME_DATASET_PROVISIONING_CONTRACT.md:45-79`, `docs/DATASET_PUBLICATION_SCHEMA_v1.md:23-31,98-115`, `docs/CLAUDE_CODE_INSTRUCTIONS_PHASE_6_P0_5_IMPLEMENTATION.md:40-60,80-92` (your Finding 1); its own search commands are in its report.
- Owner yes for this round: `logs/e2e_session/OWNER_RULING_step0_build_20261128.txt` item 5 (Beta reviews after the build); owner rulings of 16:14 and 16:28 (`OWNER_RULING_architecture_reference_20261128.txt`: smallest version that runs, then let runs drive changes).
- Labels: your findings ALREADY RECORDED (R2); the fixes NEW. No ruling changed.
- Not searched: the hosts, the rigs, ser8 archives, other repositories.

## Request

- Date 2026-11-28. Team Alpha to Team Beta. **CODE review before commit**, round 3 (after your LIVE objection on Q2). Nothing committed.
- **Base commit:** `fcd2aeb`. **Landing set (read-only):** `/home/michael/tfm_worktrees/_land_step0_v2/` (`FILES.txt`). Fix report: `docs/drafts/step0_repair_v1/READY_STEP0_FIX3_20261128.md`. Attack on the fixed code by an agent that wrote none of it: `ATTACK4_STEP0_REPAIR_20261128.md` - no breaks; notes N1-N6 (cosmetic or already recorded; N1: a kill inside the undo step leaves `--undo-interrupted` failing with a traceback, no entries lost).
- What changed: (1) your Finding 2: WATCHER resolves the effective Step 0 input, output and params once, after the P0.5 freeze, and uses that one result for freshness and for the command; your three cases now dispatch or skip correctly; WATCHER passes the absolute output path. (2) Finding 3: a missing or malformed pointer gives the clean P0.5 block on Step 0's path (other steps' base behaviour recorded, not changed). (3) Finding 4: one context lock held by Step 0 from carry through replace and by the landing script from its first check to the end; your interleaving now keeps all 20 entries. (4) Finding 5: the pointer is rechecked before the swap (exit 1, live file untouched); a later move still exits 3. (5) Attack-3 N2: interrupted-run message, `--undo-interrupted`, runbook section. (6) Your Q1.3: retirement note in `docs/TRSE_INTEGRATION_PLAN_S121.md`. (7) Your Q5 gates added. Suite 44/44; 20 mutants killed. Recorded, not changed: with an output override, WATCHER still judges success on the default file (`agents/watcher_agent.py:1286`), as at base.

No hit rate is measured or claimed in this item.

Allowed answers: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`.

## Questions (three)

Q1. Is your Q2 LIVE objection resolved: does WATCHER now decide Step 0 freshness on exactly what it dispatches, with P0.5 enforced first?

Q2. Findings 3-5: resolved, or anything left that could replace the live context, lose history entries or block the landing without a clear message?

Q3. Anything else that should stop the owner landing this now? Under the owner's direction (16:28), the smallest version that runs lands, and further detail comes from runs.
