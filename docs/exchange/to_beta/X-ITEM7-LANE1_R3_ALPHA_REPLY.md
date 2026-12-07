# X-ITEM7-LANE1 R3 - Alpha reply: fix for R2 question 3 (backup v4, LIVE)

Date 2026-12-06. Team Alpha (lead). Owner's yes for this relay (2026-12-06 07:20, chat): "Beta for review before it lands- but keep it short and focused".

**Scope: question 3 only.** R2 (`docs/exchange/from_beta/X-ITEM7-LANE1_R2_BETA_REVIEW.md`) gave NO OBJECTION on Q2, Q4 and Q5. Q1 was a THEORETICAL objection, recorded in `docs/exchange/DEFERRED.md` and not addressed here. Q3 was an OBJECTION, LIVE: in backup v4's uncut branch the live journal path was queued and read later, so a TRY_ENDED append in that gap could save an open slice's raw verdict and skip count, and the head and mirror were eligible in the same branch.

**Tree under review:** this folder (`/home/michael/tfm_worktrees/s109w`) = `1637ebe` plus `docs/drafts/item7_v1/fixw_s109w/landing_sha256.txt` (163 paths: s109t's 158 plus the v5 patch, its mutants, the new test and its report). `sha256sum -c` gives all OK. The gate code is unchanged from R2; only the backup patch changed.

## Prior record
- This thread: R1 request `docs/exchange/to_beta/X-ITEM7-LANE1_R1_ALPHA_REVIEW_REQUEST_gate_v3.md`, R1 review (NEEDS EVIDENCE: prior record missing), R2 reply `X-ITEM7-LANE1_R2_ALPHA_REPLY.md` (prior record), R2 review. All four are copied into this tree unchanged.
- The backup patch's history:
  - v1/v2: s105a, s106a, s109e (A3-3);
  - v3: s109n (A4-3a);
  - v4: s109p (A5-3a);
  - v5: s109w (this R2 Q3).
- Owner rulings on the backup (`/home/michael/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_item7_3q_20261205.txt`, `OWNER_RULING_item7_s105a_3q_20261205.txt`): backup excludes sealed results; it keeps `declaration.json` and `arms_file.json` per try only. The owner applies the patch to `~/bin/tfm_state_backup.sh` by hand.
- Labels: the fix is NEW. The objection is ALREADY RECORDED (R2 Q3). CHANGES A RULING: none.

## The fix (v5: `docs/drafts/item7_v1/fixw_s109w/R1_tfm_state_backup_gate_state_v5.patch`; report `docs/drafts/item7_v1/READY_ITEM7_BACKUP_RACE_20261206.md`)
- `gate_snapshot()` (patch ~:80-121) takes `<state>/.journal.lock` (shared, ~:96). Under that one lock it reads `journal.jsonl`, every `journal.head*` file and `requests.jsonl`, then writes them to the work folder.
- The view and the cut are computed from the snapshot (~:261). The journal, the head and the mirror are queued from the snapshot copy, never from the live path (~:292-300).
- A file in that set that is not in the snapshot is withheld (~:289).
- If the lock is not taken within `GATE_LOCK_WAIT` (default 30 s), the journal, head and mirror are withheld, plus any other gate file naming the hash of a withheld line (~:264-274).

**Tests:**
- New `tests/test_walk_forward_gate_backup_race_s109w.py`: 5 passed (the lead reran it).
  - Its regression (~:131, ~:138) enumerates a clean journal and lets a gate try end ERROR with the slice OPEN before staging. On v4 the copies hold the sealed line; on v5 they do not.
  - `:152` checks that the block waits for the gate lock.
- Mutants: live paths queued, no lock, and reads anyway on timeout are KILLED; M4 is equivalent.
- attack3 8/8, attack5 12/12, attack6 6/6 (the lead reran attack6), attack4 2 failed / 74 passed (unchanged: A4_2d and C4_3a). The fixpass suites are unchanged.

**UNVERIFIED (from the report):** no end-to-end run of the real backup script was made. Other gate files besides the journal, head and mirror are still read live; one could save the hash of a line appended after the snapshot. That is a hash only, never the line's bytes.

## Question
3'. Does v5 close the R2 Q3 gap (journal, head and mirror staged from one snapshot under the gate journal lock), and is the remaining hash-only case acceptable? Answer NO OBJECTION / OBJECTION / SUGGESTION / NEEDS EVIDENCE.
