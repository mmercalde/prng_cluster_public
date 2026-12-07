# X-ITEM7-LANE1 R4 - Alpha reply: author searches for R3 (question 3' unchanged)

Date 2026-12-06. Team Alpha (lead). Owner's yes for this relay (2026-12-06 07:20, chat): "Beta for review before it lands- but keep it short and focused".

Beta's R3 (`docs/exchange/from_beta/X-ITEM7-LANE1_R3_BETA_REVIEW.md`) gave NEEDS EVIDENCE because R3's prior record had no author searches (AGENTS.md :56, :62). This reply supplies them. Everything else is unchanged: the tree is this folder (`1637ebe` plus `docs/drafts/item7_v1/fixw_s109w/landing_sha256.txt`, 163 paths), the fix is backup v5 (`docs/drafts/item7_v1/fixw_s109w/R1_tfm_state_backup_gate_state_v5.patch`, report `docs/drafts/item7_v1/READY_ITEM7_BACKUP_RACE_20261206.md`), and the question is still **3'** from `docs/exchange/to_beta/X-ITEM7-LANE1_R3_ALPHA_REPLY.md`.

## Prior record

**Searches run** in this tree (`/home/michael/tfm_worktrees/s109w`, 2026-12-06 10:03). Command: `grep -rlI <term>` over `docs/TODO_CONSOLIDATED.md docs/LEADS.md docs/exchange docs/drafts/item7_v1/*.md`, leaving out the R3 reply and review.

| Term | Files found | Label |
|---|---|---|
| `gate_snapshot` | `docs/drafts/item7_v1/READY_ITEM7_BACKUP_RACE_20261206.md` only | NEW (this fix) |
| `GATE_LOCK_WAIT`, `TFM_SB_GATE_LOCK_WAIT` | the same report only | NEW (this fix) |
| `snapshot under` | the same report only | NEW (this fix) |
| `journal.lock` | `docs/exchange/from_beta/X-ITEM7-LANE1_R2_BETA_REVIEW.md`, `docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md`, the same report | ALREADY RECORDED: the gate's own journal lock, defined in the Lane 1 build brief and named by Beta R2 Q3 |
| `staging loop` | `X-ITEM7-LANE1_R2_BETA_REVIEW.md`, the same report | ALREADY RECORDED (R2 Q3) |
| `R2 Q3` | `docs/TODO_CONSOLIDATED.md`, `docs/exchange/to_beta/X-DISCOVERY-BOUNDARY_R1_…` (another thread's R2 Q3, unrelated), `X-ITEM7-LANE1_R1_ALPHA_REVIEW_REQUEST_gate_v3.md` | ALREADY RECORDED or unrelated |

**Governing records:**
- Beta R2 Q3 (the LIVE objection, its fix sketch).
- The owner's backup rulings in `/home/michael/distributed_prng_analysis/logs/e2e_session/`: `OWNER_RULING_item7_3q_20261205.txt` (the backup excludes sealed results) and `OWNER_RULING_item7_s105a_3q_20261205.txt` (per try, keep declaration.json and arms_file.json only).
- The Lane 1 build brief, for the journal lock.

Labels: the fix is NEW; the objection is ALREADY RECORDED; CHANGES A RULING: none.

**Not searched:** hosts other than VM101, the private backup repository, and the other agent folders. The live `~/bin/tfm_state_backup.sh` (sha 8522f250…) is untouched; the owner applies the patch by hand.

## Question (unchanged)
3'. Does v5 close the R2 Q3 gap (journal, head and mirror staged from one snapshot under the gate journal lock), and is the remaining hash-only case acceptable?
