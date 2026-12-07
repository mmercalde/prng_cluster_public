# READY s109w — Item 7 backup v5: journal, head and mirror from one locked snapshot (Beta R2 Q3)

## Prior record
- Base: main 1637ebe plus s109t's set (`fixt_s109t/landing_sha256.txt`, sha256 `62ee9441…`). All 158 hashes match (`sha256sum -c`).
- Beta's objection: `s109t/docs/exchange/from_beta/X-ITEM7-LANE1_R2_BETA_REVIEW.md`, question 3. In v4's uncut branch the live journal, head and mirror paths are queued (v4 `:181`, `:211`, `:220`) and only read later in the staging loop (`~/bin/tfm_state_backup.sh:483`). A `TRY_ENDED` written in that gap gets into the backup.
- The gate writes the journal line, the head and the `requests.jsonl` mirror while holding its journal lock: `agents/walk_forward_gate_io.py:493`, `:631-655`; `agents/walk_forward_gate.py:2020-2024`.

## The change (v5 = v4 + the following; `fixw_s109w/R1_tfm_state_backup_gate_state_v5.patch`, sha256 `303ea9eb…`)
- `:46-57` comment. `:80-121` `gate_snapshot()`: takes `<state>/.journal.lock` (shared, `:96`). Under that one lock it reads `journal.jsonl`, every `journal.head*` file and `requests.jsonl`. It then writes them to `WORK/gate_snapshot` (folder 0700, files 0600) and clears the previous run's copies (`:112`).
- `:261` the view and cut are computed from the snapshot. `:292-300` the journal (cut or not), the head and the mirror are queued from the snapshot copy, never from the live path.
- `:289` a file in that set that is not in the snapshot (created later, or not a regular file) is withheld.
- `:264-274` if the lock is not taken within `GATE_LOCK_WAIT` (default 30 s, capped by `left(10)`, env `TFM_SB_GATE_LOCK_WAIT`): the journal, head and mirror are withheld, plus any other gate file that names the hash of any journal line. One MANIFEST_EXCLUDED line records this.
- `~/bin/tfm_state_backup.sh` was not touched (sha256 `8522f250…`). The patch was tested on copies: `tmp/r1v5/bin/` (`bash -n` OK; re-applies byte-identical to a fresh copy).

## Before / after (one suite per process, at most 2 lanes, `tmp/one.sh`, logs `tmp/res/`, `S106X_PATCHED_BACKUP`=v5 copy)
| suite | before (s109t / Beta R2) | after (v5) |
|---|---|---|
| **new** `tests/test_walk_forward_gate_backup_race_s109w.py` | — | 5 passed |
| attack3 / attack5 / attack6 | 8 / 12 / 6 passed | 8 / 12 / 6 passed |
| attack4 | 2 failed, 74 passed | 2 failed, 74 passed (same A4_2d, C4_3a) |
| fixpass_s109e / fixpass2_s109n / fixpass3_s109p (pinned to their own v2/v3/v4) | 27 / 42 / 51 | 27 / 42 / 51 |

- **Regression** (`:131`, `:138`): a clean journal is enumerated, then a normal gate try ends ERROR with the span OPEN, then the staged copies are read. On **v4 it leaks**: the journal and head copies hold the sealed line or its hash (`test_R_before` asserts this). On **v5 it does not**: the journal, head and mirror come from the snapshot, and no staged file holds the line, its hash or `skipped_draws`.
- `:152`: the block waits while the gate holds its lock, then sees the whole append (journal cut, head withheld). `:192` covers the lock timeout. `:211` is the control (bytes equal the live files).
- Mutants (`fixw_s109w/mutants_s109w.py`, result `mutants_result.txt`):
  - M1 (live paths queued), M2 (no lock), M3 (reads anyway on timeout) and V4 itself are all **KILLED**.
  - M4 (skip clearing old copies) **SURVIVED**. It is equivalent: only names in this run's snapshot are queued, so old copies are never saved.
- Not a landing change: s109p's A5-3a tests run on a throwaway copy pinned to v5 gave 5 passed and 1 failed. The failure is `test_C_A5_3a_not_cut_saves_requests_unchanged`, which asserts the **live path** is queued. v5 queues the snapshot copy by design. The new control `:211` checks that the bytes are equal instead. The copy was deleted.

## Files
`fixw_s109w/landing_sha256.txt` = s109t's 158 lines + the v5 patch, the mutants script and its result, the new test and this report. Check it with `sha256sum -c` from the tree root.

## Proposed TODO row text (not edited)
`Item 7 L1 backup v5 (s109w): journal/head/requests.jsonl staged from one snapshot under the gate journal lock; race regression + 4/5 mutants killed (M4 equivalent). Beta R2 Q3 → FIXED-PENDING-REVIEW.`

## UNVERIFIED
- No end-to-end run of the real backup script (dry run or otherwise). Only block 2b was run, through the s109p harness, with real `flock` against a live gate state folder (symlinked).
- Remaining gap: other gate files (not the journal, head or mirror) are still read live in the staging loop. If one of them names the hash of a line appended after the snapshot, it would be saved. That line's own bytes, including `gate_result_sha256`, are in no saved file. I did not measure whether its verdict could be recovered from the hash alone.
- When the lock file does not exist, the backup creates an empty `.journal.lock` (0644) in the gate state folder, as the gate itself would.
- Withheld-file lines in the manifest name the snapshot path under WORK, not the live path (cosmetic; not tested).
- A 30 s lock wait during a 75 s shutdown backup: the timing was not measured. It is capped by `left(10)`.

## Beta reviews of the final code, R1-R4 (recorded by s113b, 2026-12-06)
Source: the relay records in the s109w tree (`docs/exchange/LEDGER.md:121-124`, `DEFERRED.md:35`). The four review files are copied byte-for-byte into `docs/exchange/from_beta/`; each sha256 below equals its LEDGER row. Beta's reviews are not binding; the owner decides.

| Round | Review file (sha256) | Answers | Result |
|---|---|---|---|
| R1 | `X-ITEM7-LANE1_R1_BETA_REVIEW.md` (`4f6e5c16…`) | `to_beta/X-ITEM7-LANE1_R1_ALPHA_REVIEW_REQUEST_gate_v3.md` | Q1-Q5 NEEDS EVIDENCE |
| R2 | `X-ITEM7-LANE1_R2_BETA_REVIEW.md` (`00c3b4a5…`) | `to_beta/X-ITEM7-LANE1_R2_ALPHA_REPLY.md` | Q1 root rule OBJECTION, THEORETICAL (real-arm pool input bytes not hashed; input is null today; DEFERRED.md:35). Q2 A4-2d (a), Q4 crash and reconcile, Q5 attack4 `test_A4_2d`: NO OBJECTION. Q3 backup v4 OBJECTION, LIVE (the race this report's v5 fixes) |
| R3 | `X-ITEM7-LANE1_R3_BETA_REVIEW.md` (`2cf928f4…`) | `to_beta/X-ITEM7-LANE1_R3_ALPHA_REPLY.md` | Q3' NEEDS EVIDENCE: the reply's Prior record had no search commands; no substantive review |
| R4 | `X-ITEM7-LANE1_R4_BETA_REVIEW.md` (`255ac80f…`) | `to_beta/X-ITEM7-LANE1_R4_ALPHA_REPLY.md` | Q3' SUGGESTION, no objection: R2 Q3 is closed for the journal, final head files and request mirror. Nonblocking: with the head rename paused after the snapshot, the staging loop copied `.journal.head.json.tmp.*` (sha256 and sequence number of the new sealed line); verdict recovery UNAVAILABLE. Suggestion: exclude `.journal.head.json.tmp.*` from collection and cover that writer timing in the regression. No code changed for it (proposed TODO row in the s113b report) |

Open after R4: R2 Q1 (THEORETICAL, deferred) and the R4 suggestion. No LIVE objection is open.
