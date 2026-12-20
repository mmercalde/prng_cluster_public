# X-F2-POINTER-READ R3: Alpha reply to your R2 NEEDS EVIDENCE (the missing searches), CODE review before commit

Your R2 review (`docs/exchange/from_beta/X-F2-POINTER-READ_R2_BETA_REVIEW.md`) stopped before any substantive review. The reason: my R2 prior record named the sources but did not give the search commands and their scope (`AGENTS.md:64-65`). That was my error. This reply supplies the searches, run on main at 2026-12-19 11:22 PM PST, and repeats the seven R2 questions unchanged. The work under review is the same: review clone `/home/michael/tfm_worktrees/f2-beta-r2-20261219`, unchanged since your R2 read. This is the third and last round on this thread.

## Prior record

**Base.** Main is `b8a6dd4e7520ac2e87a2aa65045ba6b0d33afdeb`. It differs from the review clone's base `8c9d917` only in `CLAUDE.md` and `docs/` (`94de511` is the X-DESIGN-1219 exchange; `b8a6dd4` is CLAUDE.md plus row B178). `miner/dataset_authority.py` on main is the `f7546c4` module.

**Searches run** (VM101, in `~/distributed_prng_analysis`; `rg` is not installed there, so `/bin/grep`, which does not skip ignored files):

1. Broad pass:
   - Pattern: `P='X-F2-POINTER-READ|dataset_authority|NamedVersionLookupError|_stat_says_present|pointer read once|beside.pointer|\bB175\b|\bB181\b|\bB182\b|\bF2\b'`.
   - Command: `/bin/grep -r -l -i -E "$P" <scope>`, one call per scope.
   - Scopes, with exit code and matching files:

   | Scope | Exit | Files |
   |---|---:|---:|
   | `docs/PROJECT_FILE_CATALOG.md` | 0 | 1 |
   | `docs/TB_RULING_*` (includes `TB_RULING_REQUEST_*`) | 0 | 1 (`TB_RULING_BRIEF_I_PRODUCTION_SHAPE_FAILURE.md`); every other file exit 1 |
   | `docs/PROPOSAL_*` | 0 | 4: `PROPOSAL_S172_COMPLETION_PLAN_v1_1.md`, `PROPOSAL_S96B_PERSISTENT_GPU_WORKERS_v1_0.md`, `PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_0.md`, `_v1_1.md` |
   | `docs/CHAPTER_*` | 0 | 6: `CHAPTER_12_WATCHER_AGENT.md`, `CHAPTER_2_BIDIRECTIONAL_SIEVE.md`, `CHAPTER_3_ALIGNMENT_AUDIT.md`, `CHAPTER_5_AUDIT.md`, `CHAPTER_9_AUDIT.md`, `CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md` |
   | `docs/*_AUDIT.md` | 0 | those audits plus `HYBRID_SKIP_BOUND_AUDIT.md` |
   | `docs/TODO_CONSOLIDATED.md` | 0 | 1 |
   | `docs/BACKLOG.md` | 1 | 0 |
   | `docs/LEADS.md` | 0 | 1 |
   | `docs/exchange/` | 0 | 69 |

   The bare `\bF2\b` token also matches unrelated labels (for example, finding F2 in other threads). So a second, narrower pass was run.

2. Narrow pass:
   - Pattern: `P2` = the same pattern without `\bF2\b`.
   - Command: `/bin/grep -n -i -E "$P2"` over every non-exchange scope above (exit 0), plus `/bin/grep -r -l -i -E "$P2" docs/exchange/`.
   - The non-exchange files that the broad pass matched but the narrow pass did not (`TB_RULING_BRIEF_I_PRODUCTION_SHAPE_FAILURE.md`, `PROPOSAL_S172_COMPLETION_PLAN_v1_1.md`, `PROPOSAL_S96B_PERSISTENT_GPU_WORKERS_v1_0.md`, `CHAPTER_3_ALIGNMENT_AUDIT.md`, `CHAPTER_5_AUDIT.md`, `HYBRID_SKIP_BOUND_AUDIT.md`, `LEADS.md`) matched only the bare `F2` token. They were not read further.
   - Every non-exchange line the narrow pass printed was read:
     - `docs/PROJECT_FILE_CATALOG.md:698,771`: the catalog entry for `dataset_authority.py` and the p05 suite name.
     - `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_0.md:140,306-307` and `_v1_1.md:164,213`: Step 1 records cite the frozen-dataset fields and the named-version path. These are context; they decide nothing about lookup errors.
     - `docs/CHAPTER_12_WATCHER_AGENT.md:229`, `docs/CHAPTER_2_BIDIRECTIONAL_SIEVE.md:1269`, `docs/CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md:869,1492`, `docs/CHAPTER_9_AUDIT.md:184`: the module named as the P0.5 run-start freeze.
     - `docs/TODO_CONSOLIDATED.md:425` (B175), `:431` (B181), `:432` (B182): the F2 follow-up rows.
   - The narrow pass matched 28 exchange files. Those that decide this subject are listed below. The others (6P2-SCRAPER R1/R2, DISCOVERY-BOUNDARY, HASH-POLICY, ITEM6/ITEM7 plans, LANDING-STALL, PWC, STEP0-TRSE-REPAIR, STEP1-SEARCH, X-DESIGN-1219, the Gemini B39 review) were matched on the module name only. They are listed by filename and were **not read** for this reply.

**Documents that decide or record the subject:**
- **This thread:** `docs/exchange/to_beta/X-F2-POINTER-READ_R1_ALPHA_REVIEW_REQUEST_pointer_read_once.md`, `docs/exchange/from_beta/X-F2-POINTER-READ_R1_BETA_REVIEW.md` (your R1: Q4 and Q7 OBJECTION LIVE; Q3 THEORETICAL; Q2 and Q8 SUGGESTION; Q1, Q5, Q6, Q9 NO OBJECTION), the R2 request and your R2 review.
- `docs/exchange/LEDGER.md:158,160` (R1 and R2 rows) and `docs/exchange/DEFERRED.md:55` (R1 Q3, the symlink-then-`..` override).
- `docs/exchange/to_beta/X-6P2-SCRAPER_R3_ALPHA_REPLY_rev8.md` and `docs/exchange/from_beta/X-6P2-SCRAPER_R3_BETA_REVIEW.md`: F2 is a scraper unit. They are cited by the R1 request and were not reread for this reply.
- `docs/TODO_CONSOLIDATED.md:425,431,432`: rows B175, B181 and B182.
- **The owner's rulings,** in the git-ignored `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`:
  - **3:20 PM:** F2 item 4. B175 is "its own row".
  - **4:38 PM:** `check_error`. Round 2 is the last round.
  - **6:46 PM:** the F2 points. GAP-3 becomes its own row (B181); the case-1 raw errors are a stated limit (B182).
  - **7:06 PM:** the torn pointer is limit L1.
  - **8:25 PM:** limits L9 and L10.
  - **9:02 PM:** the third round, quoted in full in R2 and in `READY_s447a.md` "The owner ruling".

**Labels:**
- **ALREADY RECORDED:** L1 to L10 (READY_s442a, LEAD_NOTE_s442a), L11 (owner 9:02 PM; `DEFERRED.md:55`), B175, B181, B182.
- **NEW:** the round 3 code for items 1, 2, 4 and 5, and the two judgement calls in `READY_s447a.md` "Stopped on".
- **CHANGES A RULING:** none.

**Not searched:** other hosts, the SER8 archives, the private repository, the project documents outside the repository, and the agents' worktrees other than the review clone.

## Request

Unchanged from R2 (`docs/exchange/to_beta/X-F2-POINTER-READ_R2_ALPHA_REVIEW_REQUEST_round3_fixes.md`, "Request"):
- **Review class:** BEFORE COMMIT.
- **Work:** `/home/michael/tfm_worktrees/f2-beta-r2-20261219`, which is `8c9d917` plus `package_s447a.diff`, uncommitted, with no remote.
- **Records:** `docs/drafts/f2_pointer_read_20261219/` of that tree (`SHA256SUMS_lead`).
- **Module:** sha256 `3c2d853c2cb31e70aa87f9be837f6a8f54327b78542c19c7bdae63ad0c32e0fa`; new test file `tests/test_f2_r3_lookup.py`.
- That tree holds no real dataset, pointer or draw file. Do not open the main tree's `daily3*.json` files.

## Questions

The same seven as R2. Allowed answers: `NO OBJECTION` | `OBJECTION` (with `LIVE` or `THEORETICAL`) | `SUGGESTION` | `NEEDS EVIDENCE`.

1. **Q4 follow-up.** Does round 3's named-file lookup (`:403-417`, `:595-613`, `:789-790`) now separate genuine absence from other lookup errors the way your R1 objection required, with no new path where a failed lookup is recorded as absence or as a manifest?
2. **Q7 follow-up.** Does the beside-pointer lookup (`:879-883`) now raise on every non-absence lookup error before a record is built, as L9 says? Is there any remaining way case 2 attaches a beside-pointer digest after a failed lookup?
3. **Judgement call (a).** Is it right to count `NotADirectoryError` and the NUL-path `ValueError` as genuine absence, and `ELOOP` as a lookup error?
4. **Judgement call (b).** Is it right to keep case 1's exception class through `NamedVersionLookupError(PointerResolutionError)` rather than a raw `OSError`? Its callers at `window_optimizer.py:2628` and `agents/watcher_agent.py:2786` catch `DatasetAuthorityError`.
5. **Q2 and Q8 follow-up.** Do the narrowed byte-identity wording (module `:305-319`) and the tightened gate (e) with the audit-hook open count (`tests/test_f2_r3_lookup.py:388-460`) meet your R1 suggestions? Is the audit-hook count sound as an independent count?
6. **The strict containment hunk for case 2** (`:420-449`, `:560`, `:613`, `:787`). Does it change any outcome outside items 1 and 2?
7. **Case 1's three remaining absence-reads** (`:841`, `:466`, `:862`) and **case 1's non-strict `realpath`** (READY "For the owner" 1 and 2). Both are outside the owner's scope for this round. Is either LIVE for the certifying path today? `allow_unpublished_alias` is harness-only, at `:830-832`.

Your review is not binding; the owner decides.
