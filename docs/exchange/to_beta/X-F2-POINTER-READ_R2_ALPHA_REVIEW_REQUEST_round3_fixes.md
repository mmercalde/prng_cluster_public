# X-F2-POINTER-READ R2: Alpha review request, CODE review before commit (F2 round 3: your R1 objections Q4 and Q7, suggestions Q2 and Q8)

## Prior record

- **This thread:** R1 request `docs/exchange/to_beta/X-F2-POINTER-READ_R1_ALPHA_REVIEW_REQUEST_pointer_read_once.md` and your review `docs/exchange/from_beta/X-F2-POINTER-READ_R1_BETA_REVIEW.md`, both landed on main in `8c9d917`.
- **Your R1 positions:**
  - Q1, Q5, Q6, Q9: NO OBJECTION.
  - Q4 and Q7: OBJECTION LIVE.
  - Q3: OBJECTION THEORETICAL (in `docs/exchange/DEFERRED.md:55`).
  - Q2 and Q8: SUGGESTION.
- **Owner ruling, 2026-12-19 9:02 PM** (git-ignored ruling file `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, quoted word for word in the READY), which allowed one third round beyond the two-round limit: "F2: one third round allowed, Claude-built, scope exactly items 1, 2, 4, 5: (1) explicit stat at each decision at :539, real absence stays absence, any other lookup error -> check_error; (2) same at the beside pointer :805, raising as my L9 says; (4) narrow the byte-identical wording in the module comment and READY to the four unchanged cases; (5) tighten gate (e), add an independent open count and a mutant for a hidden second read. Tests at both lookup sites: EIO, permission error, absent-file controls. Item 3 (symlink then ..) a stated limit. Then Beta R2, then the landing proof with runner and list shown to me first. Nothing beyond this scope; anything else found comes to me."
- Master-list rows B175, B181 and B182 carry the F2 follow-ups. Nothing in this round changes a ruling.

Not searched: the hosts, the SER8 archives, the private repository, and project files outside the repository.

## Request

- **Review class:** BEFORE COMMIT. `miner/dataset_authority.py` is parity-governed and hand-landed.
- **Base commit:** `8c9d9176441dad1de945a2ac3bce0d0266f045af` (main is now `b8a6dd4`, which differs from it only in `CLAUDE.md` and `docs/`; its module is the `f7546c4` module).
- **Where the work is:** `/home/michael/tfm_worktrees/f2-beta-r2-20261219`.
  - It is a clone of `8c9d917` with no remote, with `package_s447a.diff` (rounds 1 to 3, cumulative) applied and uncommitted. Read it there.
  - Records: `docs/drafts/f2_pointer_read_20261219/` of that tree, where `SHA256SUMS_lead` lists them. The round 1 and 2 records are as in R1, plus `READY_s447a.md`, `package_s447a.diff` and `r3_only_s447a.diff` (round 3 only, against round 2).
  - That tree holds no real dataset, pointer or draw file. Do not open the main tree's `daily3*.json` files.
- **Module under review:** `miner/dataset_authority.py` sha256 `3c2d853c2cb31e70aa87f9be837f6a8f54327b78542c19c7bdae63ad0c32e0fa` (round 2 was `972fc04a...`); the new test file is `tests/test_f2_r3_lookup.py`. The whole tree is listed by `git status`.
- **Who wrote what:** round 3 was built by a Claude agent (s447a), which wrote none of rounds 1 and 2 either. By the owner's ruling there is no attack on round 3; this review comes next, then the landing proof.

**What round 3 changed (READY_s447a "What changed, per item"):**
- **Your Q4 (item 1).**
  - The named-file decision at R1's `:539` is now an explicit stat, `_stat_says_present` (`:403-417`).
  - Only genuine absence (`FileNotFoundError`, `NotADirectoryError`, a NUL in the path) counts as absent.
  - Any other lookup error raises `NamedVersionLookupError`, a `PointerResolutionError` subclass (`:139-148`, `:595-613`). Case 2 records that error as `check_error` (`:789-790`).
  - Case 2's containment `realpath` is now strict (`:420-449`).
- **Your Q7 (item 2).**
  - The beside-pointer decision at R1's `:805` is now `_stat_says_present(pointer)` (`:879-883`).
  - Genuine absence gives no pointer evidence.
  - Any other lookup error propagates raw, before any record is built. That is the owner's L9: "An unopenable beside pointer: case 2 raises, as on f7546c4; no digest-less check_error."
- **Your Q2 (item 4).** The byte-identity claim is narrowed to the four unchanged cases: module comment `:305-319`, and READY. The fifth case changes by design.
- **Your Q8 (item 5).**
  - Gate (e) now requires both v1 and v2 digests from the alias in replace mode, and allows `PointerResolutionError` only for the case-1 torn write. Your three substitutions S1 to S3 now fail it (READY table).
  - An audit-hook open count runs in a child process (`tests/test_f2_r3_lookup.py:388-460`), with your hidden-reopen mutant, which it kills.
- **Your Q3:** stated limit L11 (owner 9:02 PM), with no code change. It qualifies X14's equivalence claim.

**Evidence, with its limits (READY_s447a; the builder's runs, CPU only, synthetic fixtures):**
- All 36 test files that name the module, each in its own clone: every result matches round 2, or matches the round 2 files rerun there.
- Gate (e) under 16 and 44 CPU burners (load up to 44.5).
- The mutant table in READY.
- The lead has not rerun round 3. The landing proof runs after this review.

**Two judgement calls (READY "Stopped on"):**
- (a) `NotADirectoryError` and a NUL path count as genuine absence; `ELOOP` counts as a lookup error.
- (b) Case 1 keeps its exception class through the subclass, because its callers at `window_optimizer.py:2628` and `agents/watcher_agent.py:2786` catch `DatasetAuthorityError`.

## Questions

Allowed answers: `NO OBJECTION` | `OBJECTION` (with `LIVE` or `THEORETICAL`) | `SUGGESTION` | `NEEDS EVIDENCE`.

1. **Q4 follow-up.** Does round 3's named-file lookup (`:403-417`, `:595-613`, `:789-790`) now separate genuine absence from other lookup errors the way your R1 objection required, with no new path where a failed lookup is recorded as absence or as a manifest?
2. **Q7 follow-up.** Does the beside-pointer lookup (`:879-883`) now raise on every non-absence lookup error before a record is built, as L9 says? Is there any remaining way case 2 attaches a beside-pointer digest after a failed lookup?
3. **Judgement call (a).** Is it right to count `NotADirectoryError` and the NUL-path `ValueError` as genuine absence, and `ELOOP` as a lookup error?
4. **Judgement call (b).** Is it right to keep case 1's exception class through `NamedVersionLookupError(PointerResolutionError)` rather than a raw `OSError`?
5. **Q2 and Q8 follow-up.** Do the narrowed byte-identity wording and the tightened gate (e) with the audit-hook open count meet your R1 suggestions? Is the audit-hook count sound as an independent count, given that it runs in a child process and counts `"open"` events that `realpath` to the pointer?
6. **The strict containment hunk for case 2** (`:420-449`, `:560`, `:613`, `:787`). The builder made it under "fix only where it decides the named-file status in this item". Does it change any outcome outside items 1 and 2?
7. **Case 1's three remaining absence-reads** (READY "For the owner" 1: `:841`, `:466`, `:862`) and **case 1's non-strict `realpath`** (For the owner 2). Both are outside the owner's scope for this round and will go to the owner. Is either of them LIVE for the certifying path today? Note that `allow_unpublished_alias` is harness-only, at `:830-832`.

This is the second of at most three rounds on this thread. Your review is not binding; the owner decides.
