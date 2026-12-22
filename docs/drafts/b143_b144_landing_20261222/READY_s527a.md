# READY s527a: B143 + B144 landing staging (WATCHER exit codes, Step 3 freshness)

## Prior record

Searches, from the worktree root (BASE + package + to-do edit):

```sh
S="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/"
/bin/grep -rn -E "B143|B144" $S                                                        # 8 lines, each read
/bin/grep -rln -E "s488a|s527a|cx-b143|_pipeline_failure_exit_code|APPROVAL_HALT_EXIT_CODE" $S   # only docs/TODO_CONSOLIDATED.md (this edit)
```

`TB_RULING_*` covers `TB_RULING_REQUEST_*`. Documents found that record the subject:

- `docs/TODO_CONSOLIDATED.md:393-394`: rows B143 and B144, OPEN at BASE (this package closes them).
- `docs/TODO_CONSOLIDATED.md:379` (row B129): B143's Chapter 13 half is item (13) of B129's before-switch-on
  list. Status, not changed here.
- `docs/TODO_CONSOLIDATED.md:25`, `:33`, `:590`: header lines that opened the rows (2026-12-11). History only.
- `docs/exchange/from_beta/X-ONE-DATASET_R2_BETA_REVIEW.md:35`, `:63`: Beta R2 Finding 1 / Q5, open before counted
  WATCHER use. Cited by the rows.
- Owner rulings, `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (read only): RF:3178 (C1-C4),
  RF:3414 (round 2 F2-F5; F6, F7 limits), RF:3591 (G1 fixed in round 3, G2 limit), RF:3652 (G4-3: "B143i lands
  first, then B119 is refit"), RF:3718 (E2 fixed in the landing staging; A1, L1, L2 limits), RF:4265 (this job:
  staging prep only, no Step 3 worker tests on VM101).
- Inputs: Codex `READY` (round 3, `cx-b143j`) and `ATTACK_s488a.md`.

| Item | Label |
|---|---|
| Package `cx-b143j` (rounds 0-3) and s488a's tests | ALREADY RECORDED (Codex READY; ATTACK_s488a; RF:3718 "Ship s488a's tests") |
| E2 fix in the landing staging | ALREADY RECORDED (RF:3718); built here |
| A1, L1, L2, G2, F6, F7 limits | ALREADY RECORDED (RF:3718, RF:3591, RF:3414) |
| M5 class still survives behavioural tests (child 5-254 other than 7, 255) | ALREADY RECORDED as s488a M-S; not ruled in RF:3718 (see For the owner) |
| U2 "this commit" in B78, B192, C25 becomes `92813f9` | NEW (a to-do fill-in, as the brief asks) |
| No BASE proof cache for `92813f9` | NEW (a status) |

**Not searched:** the host, the ser8 archives, the private repository, project files outside the repository. The
ruling file was read only at the lines named above and the block headers around them.

Base: 92813f9b289a66af9bc6af0e1b5e89a3ac9b8858

`git rev-parse HEAD` in the worktree was the first command and returned this sha. Main at the end of the job:
`92813f9`, clean. Inputs: `sha256sum -c SHA256SUMS` OK for both input folders (3/3 and 2/2).

Proof and scratch folders: proof none (not run). Scratch `~/s527a_scratch/` (5.1 GB: `lanes/`, `mut/`, `todo/`,
`plist/`, `gen/`, `e2/`, `applycheck/`, `applycheck2/`, `pre_e2/`, `bin/`). No process of s527a is running. For
removal at landing (row B178): `chmod -R u+w ~/s527a_scratch` then `rm -rf ~/s527a_scratch`, in-use check first.
The six new test files are untracked in this worktree; Gate 22 red from them is expected; its allowlist was not
touched.

## What is staged

`package_s527a.diff` (sha in `SHA256SUMS`): 15 paths against BASE, listed in `landing_paths.txt`.

- Code: `agents/watcher_agent.py` (owner hand-landed), `chapter_13_triggers.py`, `run_step3_full_scoring.sh`.
- Tests changed: `tests/test_step3_history_guard.py`, `tests/test_watcher_b109_loopback.py`,
  `tests/test_watcher_followup_repairs.py`, `tests/test_why_report_auto.py`, `tests/test_why_report_flags.py`.
- Tests new: `tests/test_attack_s451a_b143_b144.py`, `tests/test_attack_s467a_b143_b144.py`,
  `tests/test_attack_s478a_b143_b144.py`, `tests/test_attack_s488a_b143_b144.py`, `tests/test_watcher_b143_b144.py`,
  `tests/test_watcher_b143_b144_proposal.py`.
- `docs/TODO_CONSOLIDATED.md` (the to-do edit, also alone in `todo_edit.diff`).

Checked in a fresh `--no-hardlinks` clone at BASE (`~/s527a_scratch/applycheck`): `git apply --check` and `git apply`
exit 0; all 15 paths byte-equal to this worktree; `git apply -R --check` exit 0; `git diff --check` clean.
`todo_edit.diff` applies alone to BASE (`applycheck2`).

## Refits

**None.** `package_cx_b143j.diff` (made on `74878fb`) applied to `92813f9` with `git apply -v`, no offset, no fuzz,
no reject; then `package_s488a_tests.diff` the same. Main moved 10 commits (`74878fb..92813f9`), but
`git diff --stat 74878fb 92813f9 -- <the 14 package paths>` is empty. After applying, the 13 package files hash as
Codex READY says and s488a's test file as ATTACK_s488a says (`50cd96fa…`).

`git log --oneline 74878fb..HEAD -- <file>`, each empty:

| File | Changed on main since `74878fb` |
|---|---|
| `agents/watcher_agent.py` | no |
| `chapter_13_triggers.py` | no |
| `run_step3_full_scoring.sh` | no |

## E2: s488a suggestion applied in the landing staging, owner RF:3718

Alone in `e2_only_s527a.diff` (made against BASE + `package_cx_b143j.diff` + `package_s488a_tests.diff`; 4 files,
33 lines in, 9 out). It is also inside `package_s527a.diff`.

1. `agents/watcher_agent.py:5152`, `_pipeline_failure_exit_code`:
   before `if not isinstance(code, int) or code in (3, APPROVAL_HALT_EXIT_CODE):`
   after `if not isinstance(code, int) or code in (2, 3, APPROVAL_HALT_EXIT_CODE):`
   A step that ran and whose child exited 2 now exits 1 (archived `failed_by_cli` on `--approve`), so exit 2 on
   `--approve` and `--run-pipeline` means only "refused, nothing ran" (argparse, `--dry-run`, `:5296-5305`).
2. `tests/test_watcher_b143_b144.py:116`: direct table row `({"success": False, "failed_step": 3, "return_code": 2}, 1)`.
3. `tests/test_watcher_b143_b144.py:140-157` (ends before `:160`): new `test_approve_child_exit_two_is_archived_and_exits_one`
   (`--approve`, child 2: exit 1, pending file gone, one archive `failed_by_cli`).
4. Text pin retarget, `tests/test_why_report_flags.py:906` (`B143_B144_HUNKS`): the hunk line now carries
   `(2, 3, APPROVAL_HALT_EXIT_CODE)`. This one line serves both pins s488a names:
   `test_why_report_flags.py::test_argv_builders_unchanged` and
   `test_attack_s467a_b143_b144.py::test_hold_c4_undo_gives_the_base_watcher_exactly` (which reverses
   `B143_B144_HUNKS` through `T._b143_b144_undo`, `:226-238`). s467a's file is unchanged.
5. `tests/test_attack_s488a_b143_b144.py`: A1 test gets `@pytest.mark.xfail(strict=True, reason="limit, owner
   2026-12-20 4:55 PM block")` (`:137`). Text E2 made untrue: the module docstring (gap tests "expected to FAIL on
   the package"), the E2 section comment ("exit 2 still has two meanings") and the two E2 docstrings ("also exits 2")
   now say what held before the fix and what holds with it. The test bodies are unchanged; s488a's two E2 tests pass.

Exit-code text in the code: none that E2 makes untrue. `_pipeline_failure_exit_code`'s docstring ("a nonzero
process status") still holds; `agents/watcher_agent.py` has no other exit-code table (`grep -n -iE 'exit(s)? [0-9]|exit
code'`). The exit-code table in Codex READY (row "2 … or propagated child exit 2") is an input file and is not
edited; with E2 it reads:

| Exit | `--approve` | `--run-pipeline` | Request state |
|---|---|---|---|
| 0 | success, archived `completed_by_cli` | normal return, incl. F6 | archived / n.a. |
| 1 | pre-dispatch refusals; failed run with child 2, 3, 4, non-int, ≤1 or missing; halt after a step; raised run; A1 | invalid `--params`; pin refusals; safety halt; failed step with child 2, 3, 4, non-int, ≤1 | archived (A1: pending, limit) |
| 2 | argparse error, `--dry-run` refusal only | argparse error, `--dry-run` refusal only | pending (nothing ran) |
| 3 | B109 refusal only | B109 refusal only | pending (L2: text only) |
| 4 | halt before the first step only | never | pending |
| 5-255 | failed run, child code, capped at 255 | failed step, capped | archived (L1) |

## Tests (BASE against NEW)

Each suite in its own process and its own `git clone --shared` of main at BASE (`~/s527a_scratch/lanes/<tree>/<suite>/tree`,
`run.log` first line the command), `--basetemp` and `TMPDIR` in the lane, thread limits and `CUDA_VISIBLE_DEVICES=''`,
two processes at most (`~/s527a_scratch/bin/lanes.sh`). BASE = BASE tracked files + the six new package test files
(as in rounds 2 and 3). NEW = BASE + the whole package. The lanes ran before the to-do edit was written; none of the
ten reads `docs/TODO_CONSOLIDATED.md`.

| Suite | BASE | NEW |
|---|---|---|
| `test_watcher_b143_b144.py` | rc 1, 46 failed, 14 passed | rc 0, 60 passed |
| `test_watcher_b143_b144_proposal.py` | rc 1, 3 failed | rc 0, 3 passed |
| `test_attack_s451a_b143_b144.py` | rc 1, 10 failed, 5 passed | rc 0, 15 passed |
| `test_attack_s467a_b143_b144.py` (2 deselected) | rc 1, 20 failed, 3 passed, 1 skipped | rc 0, 24 passed |
| `test_attack_s478a_b143_b144.py` | rc 1, 24 failed, 3 passed, 1 xfailed | rc 0, 27 passed, 1 xfailed (G2) |
| `test_attack_s488a_b143_b144.py` | rc 1, 4 failed, 1 xfailed | rc 0, 4 passed, 1 xfailed (A1) |
| `test_why_report_flags.py` | rc 0, 32 passed | rc 0, 32 passed |
| `test_watcher_followup_repairs.py` (script) | rc 0, 17/17 PASS | rc 0, 17/17 PASS |
| `test_watcher_retries_zero_r18.py` | rc 0, 32 passed | rc 0, 32 passed |
| `test_watcher_safety_repairs.py` (script) | rc 0, 21/21 PASS | rc 0, 21/21 PASS |

BASE reds are the package's new tests on unpatched source, as in every round. No NEW red. BASE's
`test_why_report_flags.py` is BASE's own tracked file (its pin is BASE's).

`scripts/todo_landing_check.py --base 92813f9` (scratch clones `~/s527a_scratch/todo/{BASE,NEW}`, with and without
`--include-untracked`, same result): **BASE rc 1**, red names `C2 line 328`, `C2 line 442`, `C2 line 476` ("row says
'this commit' but was not changed by this landing": rows B78, B192, C25 after the U2 landing). **NEW rc 0**, notes
`C2 line 393`, `C2 line 394` ("hash to fill in after landing": B143, B144).

### Cases left out here, and why

- `test_attack_s467a_b143_b144.py::test_f2_f3_daemon_continues_after_failed_auto_approval[returned,raised]`: they
  run `run_daemon` (`:74`); the brief forbids a WATCHER daemon on VM101. s488a ran them on round 3 (26/26).
- Not in the brief's ten, so not run: `test_watcher_b109_loopback.py` (2 daemon cases), `test_step3_history_guard.py`,
  `test_step3_stale_chunk_repro.py`, `test_s295a_lock_and_trap.py`, `test_s297a_run_dir.py`, `test_why_report_auto.py`
  (Step 3 worker chain), `test_watcher_fixes_r14_r15_r17_b21.py` and the rest of the landing list.

## Mutants on the E2 line

Each in its own clone of NEW (`~/s527a_scratch/mut/<name>/`), run against `test_watcher_b143_b144.py`,
`test_watcher_b143_b144_proposal.py`, s451a, s467a (daemon cases deselected), s478a, s488a, `test_why_report_flags.py`.
"Pins" = `test_why_report_flags.py::test_argv_builders_unchanged` and four more tests in that file that check the same
hunk list (`test_run_start_lists_open_flags_and_reminds_once`, `test_new_flag_notified_once_repeat_not`,
`test_reader_failure_never_stops_the_pipeline`, `test_watcher_send_failure_then_retry`), plus s467a
`test_hold_c4_undo_gives_the_base_watcher_exactly`; they kill every edit of the line.

| Mutant (line 5152) | Killed by (behaviour) | Result |
|---|---|---|
| M1 `code == APPROVAL_HALT_EXIT_CODE` | b143 `test_direct_cli_exit[outcome6-1]` (child 3) and `[outcome7-1]` (child 2), b143 `test_approve_child_exit_two_is_archived_and_exits_one`, s451a `test_f1_approve_cli_archives_pipeline_outcome[halted]`, s478a `test_g1_approve_failed_step_exits_one_and_archives`, `test_g1_direct_cli_failed_step_exits_one_without_creating_a_request`, s488a `test_hold_g1_approve_every_exit_code_has_one_request_state`, both s488a E2 tests; and the pins | killed, 15 failed |
| M3 reverted `code in (3, APPROVAL_HALT_EXIT_CODE)` (round 3) | b143 `[outcome7-1]` (child 2 row), b143 approve child-2 test, s488a `test_gap_e2_approve_child_exit_two_differs_from_usage_refusal`, `test_gap_e2_direct_cli_child_exit_two_differs_from_usage_refusal`; and the pins | killed, 10 failed |
| M5 (s488a's) `code in (3, APPROVAL_HALT_EXIT_CODE, 5)` | the same four as M3 (it drops 2); and the pins | killed, 10 failed |
| M5 on the E2 line `code in (2, 3, APPROVAL_HALT_EXIT_CODE, 5)` | **none**; only the pins (6 failed) | killed by text pins only |

So E2 is pinned by behaviour on both routes. A remap of another child code (5, 6, 8-254) is still caught only by the
text pins: s488a's M-S finding, half closed (child 2 is now pinned; child 5-254 other than 7 is not).

## Limits (stated, owner-ruled)

- **G2** (RF:3591): a daemon failure notice is lost when archiving the request raises, and the request stays
  `processing_by_watcher`. s478a's strict xfail.
- **A1** (RF:3718, with G2): `--approve` that finishes a run and cannot archive leaves the request `pending`
  (re-run risk). s488a's strict xfail, reason "limit, owner 2026-12-20 4:55 PM block". Pre-existing on BASE.
- **L1** (RF:3718): exits 129-255 can collide with a shell's report of WATCHER dying by a signal (128+N).
- **L2** (RF:3718): a B109 refusal after a loop-back prints "NOT RUN" after steps ran; the request state is right.
- **F6** (RF:3414): direct `--run-pipeline` exits 0 for an incomplete range with no failed step.
- **F7** (RF:3414): walk-forward restore without the Step 3 history-input record makes the next freshness check
  mark the aggregate stale.

E2 condition (RF:3718): "If E2's fix turns anything else red in the landing proof, it becomes a limit." Nothing
turned red in the ten suites run here; the landing proof is not run.

## To-do edit (`todo_edit.diff`)

- Rows B143 (`:393`) and B144 (`:394`): third cell begins **DONE this commit** with the rounds (round 0, cx-b143h,
  cx-b143i, cx-b143j), the attacks (s451a, s467a, s478a, s488a) and their tests, the package path, E2 as applied in
  the landing staging (RF:3718), the rulings and the limits by name (G2, A1, L1, L2, F6, F7). The old text is kept
  after it.
- Rows B78 (`:328`), B192 (`:442`), C25 (`:476`): "lands with this commit" → "lands with `92813f9`" (the U2
  landing). Each hit of "this commit" in the file was read: `:83` (a quotation about an earlier landing), `:113`
  ("Where the project stands at this commit", a header) and `:1060` ("the table at this commit") are not the U2
  landing and are unchanged.
- Not done here: the "Brought current" header line and section 1 counts (the lead's), and the B143/B144 hashes
  after landing.

## Proof list and runner

`PROOF_LIST_B143.md` (89 entries: 11 package tests, 14 core, 61 that name a changed path, 4 that name only the to-do
file; greps per path, run form by `--collect-only`, arguments, marks W3/D/L/R, solo flag, cache column) and
`run_b143_proof.sh` (form of `run_u2_proof.sh`; default `PROOF_SKIP="W3 D"`; `bash -n` clean; not run).

BASE cache: `~/tfm_proof_cache/` has no `92813f9` entry. The newest, `74878fb`, is not valid for `92813f9` under
proof routine item 2: `74878fb..92813f9` changes code outside `docs/` and `*.md` (`pool_contract.py`,
`chapter_13_diagnostics.py`, `utils/dataset_publication.py`, `utils/draw_source_decide.py`,
`scripts/stage_release.py`, 31 test files). 35 of the 89 entries have a `74878fb` result.

## For the owner

1. **M-S remainder:** a child exit 5-254 other than 7 is pinned only by the text pins (mutant `(2, 3, 4, 5)` passes
   every behavioural test). RF:3718 did not rule on M-S. Fix (one parametrized row, e.g. child 5 → 5, in
   `test_direct_cli_exit`) or limit.
2. **Order** (RF:3652): B143 lands before B119's round, which is then refit on top.
3. **Proof marks:** with the default, 8 files are skipped whole and 4 lose cases (list in `PROOF_LIST_B143.md`). Their
   package cases ran on the Kamrui in s488a on round 3 (without E2).

## Stopped on

The folder is written. Nothing committed, pushed, landed or launched. No proof run. No GPU, rig, network or ssh.
No real dataset, pointer, draw file, ledger, receipt or notices file was opened by s527a. Nothing here measures
hit rate.
