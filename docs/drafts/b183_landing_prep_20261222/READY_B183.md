# READY B183: the sealed ledger reader skips the approved setup header line (landing record)

## Prior record

1. **Searches run.** Scope S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_*
   docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, worktree at
   BASE. `/bin/grep -rli -- "<term>" S`, file counts: `B183` 9; `B176` 13; `X-B183-LEDGER-HEADER` 3; `setup header` 3;
   `four files` 14; `ledger_is_header_only` 1; `b183_landing_prep` 0; `READY_B183` 0; `run_b183_proof` 0. The
   mechanisms were searched by READY_s538a (its Prior record); not repeated.
2. **Found** (hits read): `docs/TODO_CONSOLIDATED.md` rows B176 (`:430` on BASE + K3 + B193), B183 (`:437`), B193
   (`:447`); the R1 pair `docs/exchange/to_beta/X-B183-LEDGER-HEADER_R1_ALPHA_REVIEW_REQUEST_header_line.md` and
   `docs/exchange/from_beta/X-B183-LEDGER-HEADER_R1_BETA_REVIEW.md`; `docs/exchange/LEDGER.md`; Beta B133 R1/R2 `:3`
   (header work left to B176/B183). Other `B176` hits are lists of rows (X-U2-DRAW-SOURCE R1 `:20,:34`, R2 `:17`);
   other `four files` hits are other threads (X-FINDINGS-PLAN, X-PWC-SHUTDOWN, X-MINER-SKIP-SWITCH-2, X-B94-COMPARE) or
   chapters. Inputs read: `READY_s538a.md`, `BETA_R1.md` (in full), `RULINGS_b183.txt`, B193's READY, list and runner.
3. **Labels.** B183 closed: ALREADY RECORDED (row B183; RF:2931, RF:3174, RF:3236, RF:3258). Beta R1's text points in
   limits and "For the owner": ALREADY RECORDED (BETA_R1 lines below). The B176 note: ALREADY RECORDED as owed (BETA_R1
   `:73`; RF:3174 A2, RF:3191). The H16 prose (Beta finding 2): NEW, not changed (Stopped on). Proof list, runner, the
   `hw` split and the H mark: NEW. CHANGES A RULING: none.
4. **Not searched:** the host beyond this worktree, `~/b183_land_inputs/` and my scratch; ser8 archives; the private
   repository; project files outside the repository; `logs/e2e_session/` (cited from the lead's extract as RF:<line>).

Base: 64f424205e899633abe820dcb9058bc385a5f14a
Worktree HEAD checked first: equal. Inputs: `sha256sum -c SHA256SUMS_lead`, 17 of 17 OK.
Proof and scratch folders: `~/s547a_scratch/` (clones `pkg`, `comb`, `fresh`, `plain`, `tlcbase/c`; `logs/`, `collect/`,
`bt/`, `tmp/`, `tools/`). No proof folder. Not committed, not pushed, no branch. No pipeline, GPU, rig, network or ssh.
Synthetic fixtures only. Nothing here measures hit rate.

## What lands, and on what

`package_b183_land.diff`: s538a's package (`agents/watcher_loop.py`, `pool_contract.py`, new
`tests/test_b183_ledger_header.py`, new `tests/test_b183_reader_survey.py`) and the to-do edit. Plus this READY.
**No code change:** with the to-do file and the `@@`/`index` lines left out, the land diff equals `package_s538a.diff`
byte for byte. Paths: `landing_paths.txt` (6).

It lands after K3+B189 and after B193. The tree it was cut on (`~/s547a_scratch/comb`), in order:

| Step | Result |
|---|---|
| BASE + `package_s538a.diff` alone | clean, no offset (`git apply --check`; `patch --dry-run`) |
| BASE + `k3/k3_tracked.diff` + `k3_new.tar` (4 files) | clean, no offset |
| + `b193/package_b193_land.diff` | **clean, no offset, no fuzz, including its to-do hunk.** The brief expected the to-do hunk might fail; it does not: B143+B144 landed (`019c162`) with the to-do text B193's hunk was cut on |
| + `b193/beta_r2_asserts.diff` | clean: `test_attack_s534a.py` `@@ -81`, `test_lost_receipt_b193.py` `@@ -830`, no offset |
| + `package_s538a.diff` | clean. `pool_contract.py` hunk 2 at offset +24 (`@@ -787` lands at `:819`, B193's lines above it); every other hunk no offset. **No conflict; no refitted code diff** |

- **Fresh-clone check** (`~/s547a_scratch/fresh`): BASE, K3 (diff + tar), B193 land diff, asserts, then
  `package_b183_land.diff`: `git apply --check` and `git apply` succeed; all five B183 files and four B193/K3 files `cmp`
  equal to `comb`. `git diff --check` clean.
- **On plain BASE** (`~/s547a_scratch/plain`): the land diff's to-do hunk does not apply (it needs B193's
  "Brought current" line, `TODO_CONSOLIDATED.md:2`); its code hunks do (`--exclude=docs/TODO_CONSOLIDATED.md`).
- If the lead puts B193's hash into B193's "Brought current" line before B183 lands, the first to-do hunk loses its
  context and needs a refit (one line).

## The to-do edit (`todo_edit.diff`, inside the land diff)

Cut on the combined tree. Three hunks:
- A "Brought current 2026-12-22 at this commit" line on top: row B183 LANDED, its round history, the record path.
- Row B183 (`:439` after the edit): "CLOSED, LANDED with this commit": round 0, fix round s459a (A1, A3; RF:3174),
  attack s462a (no break; A01, A06 as H17, H18; RF:3258), refit s538a, Beta R1 all six NO OBJECTION; anchors on the
  combined tree (`pool_contract.py:103-106`, `:822`, `:868-869`; `agents/watcher_loop.py:504-509`); limits by name
  (Limit 2 in the owner's words, K1, the round-0 and s459a limits, O1, the docstring, H16's prose). Evidence cell adds
  RF:2931, :3174, :3236, :3258, s462a and Beta R1. "Was: OPEN, not started" kept.
- Row B176 (`:432`): one bracketed note: B183 has landed; K1 is part 2's to fix (header-only handling and a skip that
  keeps validating; S07-S09 become ordinary tests; S06 updated; Beta R1 Q1); the header goes into the ledger, the
  receipts file and the floor log; a fourth file is the owner's question (RF:3077; Beta R1 Q5); A2 (RF:3174); the
  truncation check after setup including O1 (Beta R1 Q6). Worded without "this commit" so B176 needs no hash later.

`scripts/todo_landing_check.py --base 64f4242… --include-untracked`: BASE rc 1 (C2 on rows B143, B144, lines 393, 394:
they still say "this commit"); combined tree without the edit rc 0 (five C2 notes); with it rc 0, six C2 notes "hash to
fill in after landing" (B129, B133, B183, B189, B193, B198). Logs `~/s547a_scratch/logs/tlc_*.log`.

## Tests (pytest form, s547a)

| Tree | `test_b183_ledger_header` | `test_b183_reader_survey` | `test_lost_receipt_b193` |
|---|---|---|---|
| BASE + package (`pkg`) | 18 passed | 11 passed, 3 xfailed | — |
| combined (`comb`) | 18 passed | 11 passed, 3 xfailed | 14 passed (with Beta R2 asserts) |

Equal to READY_s538a's counts. Logs `~/s547a_scratch/logs/{pkg,comb}_test_b183_*.log`, `comb_lr.log`. Collect-only on
the 54 test files of the list: all rc 0 or 5 (`~/s547a_scratch/collect/summary.txt`). Nothing else was run.

## Beta R1, point by point (all six NO OBJECTION; nothing holds the commit; no code change made)

| BETA_R1 line | Point | Where it goes |
|---|---|---|
| `:3` | The request left out the earlier stream-binding contract (K125 R1 `:57-59`, ITEM6-PLAN R3 `:45`, lane A READY `:74,:137`): crossed streams and an unbound ledger with records are refused; the exemption keeps both checks. RF:2738 pairs the ledger with its lock; RF:2792 names three data files | Limit 9 |
| `:7` | The option (i) memo listing the four files was unavailable to Beta | For the owner 1 |
| `:40` | No setup writer has landed on main; unmodified K4 refuses a header-only and a header + sealed record setup (rc 2, `ERROR_BACKLOG_STATE_UNKNOWN`), files unchanged | Limit 3 (K1) |
| `:42` | B176 needs header-only handling and a skip that keeps validating; then S07-S09 ordinary, and S06 (pins both header-only and 0-byte refusal, `test_b183_reader_survey.py:164-201`) updated | B176 note; Limit 3 |
| `:46` | "Inserting a header into an already sealed file without adjusting references would invalidate identities. Fresh setup precedes sealing." | Limit 10 |
| `:52` | The 0-byte comparison is right for H16's grading check; "This comparison grants no permission for K4 to accept zero bytes." | Limit 11 |
| `:54` | "H16's assertion is specific to its fixture." (a named target gets `ERROR_SEAL_DAMAGED` from `LINE_NO_RECEIPT` in all six cases) | Limit 11 |
| `:58` | Exact bytes confirmed (99 raw-file combinations matched BASE) | nothing |
| `:62-64` | Beta infers the ledger lock is the fourth file; RF:3076-3081 does not list the four; the ledger lock must already exist, the floor lock can be made on first use. A grades header gives `STREAM_UNBOUND_LEDGER` and the grade reader returns it as a grade. "Spell out the four paths in B176 and test first binding against its actual setup output. There is no basis here to exempt grades." | B176 note; For the owner 1 |
| `:68` | A 0-byte ledger beside header-only receipts binds fresh; "B176 should check for truncation after setup, including the inverse pair" | Limit 7 (O1); B176 note |
| `:72` | Finding 2: H16's docstring and part 4 comment (`tests/test_b183_ledger_header.py:641-643`, `:730`) still say missing equals empty | Limit 8; Stopped on |
| `:73` | Finding 3: a late matching receipt moves `PARTIAL_SEAL` to `SEALED`; an earlier-stamped second receipt moves the selected time 12:00 to 11:00 UTC, still `SEALED`; with or without a header. Rows `:426,:433` (Beta's numbering) omit A2 and Limit 2 | Limit 2; to-do edit (both rows) |

## Limits by name

1. **Nothing here measures hit rate.**
2. **Limit 2 (RF:3236):** "The pre-seal boundary records the receipts file but nothing compares it. A2 closes the setup
   route. Receipt damage after a seal is B133's ground, not B183's." Beta measured it (BETA_R1 `:73`): a late receipt
   moves `PARTIAL_SEAL` to `SEALED`; a second, earlier receipt moves the selected time; the reader and classifier only.
3. **K1:** K4 part 1 refuses a set-up ledger, receipts file or floor log that holds records (strict xfail S07-S09);
   B176's to fix. Today a header-only setup is refused like a 0-byte one (S06; BETA_R1 `:40`).
4. A header-only receipts file beside a populated ledger is refused; header + receipts with no binding is refused.
5. `ledger_is_header_only` keeps its name though it also judges the receipts file.
6. Round 0: the ledger header on a 0-byte ledger (Limit 1); a leap second `:60` is rejected (A3).
7. **O1:** a 0-byte ledger beside a header-only receipts file binds fresh (BETA_R1 `:68`); B176's truncation check.
8. **The test text:** the docstring points to round 0's `READY_b183.md`, not in the repository; H16's docstring
   (`:641-643`) and part 4 comment (`:730`) still say a missing receipts file reads as the empty one. The assertions
   (`:752-761`) are right (BETA_R1 `:72`).
9. **Binding contract** (BETA_R1 `:3`, `:68`): the existing binding and crossed-path checks run first; only the missing-
   binding branch exempts the two exact header-only files (`agents/watcher_loop.py:504-509`).
10. **A header put into a file already sealed** without changing its references would break line identities. Setup
    comes before the first seal (BETA_R1 `:46`); B176 refuses while a cycle is open (A2, RF:3174).
11. **H16 part 4** compares header-only with 0-byte for grading only; it is specific to its fixture and gives K4 no
    licence to accept 0 bytes (BETA_R1 `:52`, `:54`).
12. ATTACK_s462a's Limit 2 (the append-only receipts route, by reading only), carried.

## The proof (not run)

`PROOF_LIST_B183.md`: 55 lines (A 36, B 12, C 7), forms checked by collect-only on the combined tree. Runner
`run_b183_proof.sh NEW_ROOT OUT BASE_SHA`: `bash -n` clean; not run. No sha fixed in it (the G_BASE_ROOT revision is
read from `test_c13_audit_result_g.py:522`). `B183_SELFTEST_DIR` and `WF_GATE_BLIND_ROOT` set under OUT, so neither
new file nor the wf blind suite writes the clone's `data/` or `~/.cache`. Splits: `nowd` 44 (VM101 beside a landing),
`wd` 10 (W/D, not host-bound: Kamrui, or VM101 between landings), `hw` 1 (`test_step23_auto_proof`: VM101 only, and
only between landings). **On VM101 for the host check:** `test_loop_entry_replay`, `test_loop_wiring`,
`test_step23_auto_proof` (red on the Kamrui, READY_s538a section 5). **Not on VM101 while the owner lands:** the 11 W/D
lines. New W marks: `test_step3_history_guard` (Step 3 shell, coordinator stand-in), `test_walk_forward_gate_blind`
(`watcher_agent.py --help`).

## For the owner

1. **The fourth file** (READY_s538a For the owner 2, still open). RF:3077 says setup writes the header "into each of the
   four files". Row B183 names three. Beta infers the ledger lock (BETA_R1 `:62`) and found no memo listing them
   (`:7`); it sees no basis to exempt the grades file (`:64`). B176's brief should name the four paths. Which are they?
2. **K1 stays B176's** (READY_s538a For the owner 1): written into B176's row by this edit.
3. **H16's prose** (Stopped on): a two-place comment fix in a test file, or land as is with Limit 8?
4. **Order of hashes:** if B193's "Brought current" line gets its hash before B183 lands, the first to-do hunk needs a
   one-line refit.
5. Gate 22 is red on the two new untracked test files until they land (expected).

## Stopped on

**BETA_R1 `:72` (finding 2).** It asks to update H16's docstring and part 4 comment. That is an edit inside a test
file, and the brief allows no code change, so it is not made. The assertions are right; only the prose is stale. It is
Limit 8 and For the owner 3. Nothing else stopped. The folder is written. Not done, by the brief: no proof run, no
Beta relay.

## Files (this folder)

`package_b183_land.diff`, `todo_edit.diff`, `READY_B183.md`, `PROOF_LIST_B183.md`, `run_b183_proof.sh`,
`landing_paths.txt`, `SHA256SUMS` (not listing itself).
