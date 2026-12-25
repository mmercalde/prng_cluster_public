## Prior record

**Searches run** at `6f70b93`, in this worktree: `/bin/grep -rlE -- "<term>" S`, with S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (`TB_RULING_*` covers the requests; `/bin/grep` because the shell's `grep` skips `.gitignore`d files).

| Term | Files |
|---|---|
| `s756a\|s760a` | none |
| `b129_round_a\|round_a_land` | none |
| `X-B129-ROUND-A` | the Alpha request and the Beta review of R1; `DEFERRED.md:76` (Q1, THEORETICAL); `LEDGER.md:192` |
| `safety_start_blocked` | the same request and review |
| `step_started` | the Beta review |
| `skipped as fresh` | `TODO_CONSOLIDATED.md:419` (row B129), read: it names row B144 (Step 3 skipped as fresh for other histories), another subject |
| `BEFORE SWITCH-ON\|before switch-on` | `TODO_CONSOLIDATED.md` (row B129's list, items (1) to (14)); three exchange files of other threads (X-ITEM7-PLAN, X-B123-SETTINGS, X-U34B-CODE), from their names another subject, text not read |
| `gate12_coordinator_witness` | the request and review of X-B129-ROUND-A R1 |
| `L21\|L22\|L24\|L25` | seven X-ITEM6-PLAN and X-SELFPLAY-ENGINE files; with word boundaries no match in the request read; another subject |
| `step1_loopback` | `TODO_CONSOLIDATED.md`, the request of X-B129-ROUND-A R1, the request of X-B109-LIMITS R1 |

**Read:** `ATTACK_s756a.md` whole; `fix2/READY_round_a_r4.md` and `DELTA_FOR_ATTACK.md` whole; `request/READY_round_a_r3.md` whole; the request of X-B129-ROUND-A R1, lines 1-60 and 125-223; Beta's review whole; row B129 of the to-do list (`:419`, whole) and its header and top lines; B119's landing record (`HAND_LANDING.md`, `PROOF_RECORD.md`, `PROOF_LIST_B119.md` lines 1-80 and 150-204, `todo_edit.diff`); `scripts/owner_land.py:75-95,525-555`; `scripts/todo_landing_check.py` whole; `scripts/gate12_parity_gate.py:174-195`; `agents/watcher_agent.py:4580-4665` and the lines named below, with the package applied; `agents/__init__.py:20-45`; `docs/PROOF_CORE_LIST.md` (file names only).

| Item | Label |
|---|---|
| READY r5's corrections: L21 widened, L22 in three forms, the proposed condition, "what is left", the base | ALREADY RECORDED: `ATTACK_s756a.md` A1, N2, N3 (in this folder, `attack_s756a/`). The base move to `6f70b93` is NEW (documents only) |
| L24 (A2), L25 (A3), N9 (N1) as limits of the READY | ALREADY RECORDED as findings in `ATTACK_s756a.md`; NEW as READY text. N9 was partly recorded: r4 "Silent stop", s749a `DELTA_FOR_ATTACK.md` row 2 |
| N3a (a Step 0 child that cannot be started uses up the request) | ALREADY RECORDED: `READY_round_a_r3.md` N3; `ATTACK_s756a.md` A1 |
| Row B129's list: items (3), (5) to (10) closed | ALREADY RECORDED as round A's scope: row B129; request "What is built"; ruling line 4478 (as Beta read it) |
| Row B129's list: items (15) to (17) added | NEW on the list (ordered by the brief; the findings are s756a's) |
| A new row for L21 | NEW |
| The landing set, the hand commit | NEW; form ALREADY RECORDED in `docs/drafts/b119_landing_set_20261223/HAND_LANDING.md` |
| The proof list | NEW; form ALREADY RECORDED in `PROOF_LIST_B119.md` |

CHANGES A RULING: none. **Not searched:** VM101, SER8, the Kamrui, the rigs, the private repository, `logs/`, the owner's ruling file, project files outside the repository. No dataset, pointer, draw, ledger or key file was opened.

# s760a: round A, the corrected record and the landing set (documents only)

**Package lines unchanged: yes. Both diffs apply on `6f70b93` with no offset and give the attacked files byte for byte. 12 repository paths, 2 of them by hand by `owner_land.py`'s rule, all 12 plus the record folder in one hand commit. Nothing here measures hit rate.**

Base 6f70b93, main 6f70b93 (`git rev-parse --short=7 HEAD` gave `6f70b93` as the first command; main itself was not read). Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s760a_inputs`: rc 0, no line printed (108 files OK). STOPPED-MEMORY: none (no test was run). No read or command was refused.
Scratch: `/tmp/s760a.S4AA` (archive trees and my own scripts), removed at the end. Proof folders: none.

## What is in this folder

- `REPORT_s760a.md` (this file) and `SHA256SUMS` (every file in this folder and below, except itself).
- `record/`: the intended contents of `docs/drafts/b129_round_a_land_20261224/`, which the landing commits. Its own `SHA256SUMS` lists every file in it except itself. A copy of this report is in it.

| File in `record/` | What |
|---|---|
| `READY_round_a_r5.md` | READY r5 (task 1) |
| `CHANGES_r5.md` | old and new text of each change from r4 (task 1) |
| `todo_edit.diff` | the to-do edit (task 2) |
| `HAND_LANDING.md`, `land_copy_round_a.sh`, `landing_paths.txt`, `landing_sha256.txt`, `APPLY_CHECK.txt` | the landing set (task 3) |
| `PROOF_LIST_round_a.md`, `KNOWN_REDS_83.txt` | the proof list (task 4) |
| `todo_check_by_reading.txt` | my own reading of `todo_landing_check.py`'s checks on the edit (not the repository's program) |
| `package_A-W_s749a.diff`, `package_A-G_s749a.diff`, `hand_landed_s749a.diff` | the package, s749a's bytes |
| `attack_s756a/` | s756a's attack, bytes unchanged; `logs/` renamed `run_logs/` (`PATHS.md`) |
| `READY_round_a_r4.md`, `READY_round_a_r3.md`, `CHANGES_r2.md`, `CHANGES_r3.md` | the earlier READYs and change notes, as given |

Beta's review is on main already: `docs/exchange/from_beta/X-B129-ROUND-A_R1_BETA_REVIEW.md` (byte-equal to the input copy), cited by name and not copied.

## 1. READY r5

Every correction of s756a, in its own sense: L21 as wide as A1's table (on main today, loop-back on or off, Step 0, Step 2, Steps 2 to 4 skipped as fresh); L22 in three forms (N2); the proposed condition with what it would not close (loop-back off; any request starting at Step 2 or later; it would carry A2 to the top of the loop); A2 as limit L24 (a results file that says `skipped` or `blocked_by`; s756a made it up; no program found that writes one; the real folder not looked at); A3 as L25 (X1, X8, X11 change approvals with every behaviour test green; X7 caught only by `s478a`; X9 no effect found); N1 as N9; N3a (a Step 0 child that cannot be started uses up the request); the base (N3). All earlier limits kept: by reference in the body, and word for word in the READY's annex (L1 to L20, N3 to N5, N7, N8, "Silent stop", "One difference from the base", and r4's table of changed limits). I read `agents/watcher_agent.py` with the package to check the lines the corrections cite: `:4588-4594` (`_lb` only when loop-back is on and the range includes Step 1), `:4609-4615` with `:4612` (`if not step_started`), `:4642` (`step_started = True`), `:4646-4648` (the work rule), `:4655-4662` (the fix), `:3350` (`_find_results`), `:5289` and `:5824` (the readers). They say what s756a says.

## 2. Row B129 and the new row (`record/todo_edit.diff`)

Three rows change and one line is added at the top; nothing else.

- **Top:** a new "Brought current 2026-12-24 at this commit" line for round A; B119's line changes from "at this commit" to "at `6f70b93`".
- **Row B119:** "DONE this commit:" becomes "DONE `6f70b93`:". This is required: B119's record says the next commit must fill it, and `todo_landing_check.py` C2 fails on an unchanged row that says "this commit".
- **Row B129:** one note at the head of its status cell. **Closed by round A:** items (3), (5), (6), (7), (8), (9), (10), shown by `docs/drafts/b129_round_a_land_20261224/READY_round_a_r5.md` ("What is built") and `tests/test_watcher_b109_round_a.py`, `tests/test_gate12_b109_round_a.py`; their limits stay. **Added, needing loop-back on:** (15) A2 (L24), (16) the approval effects of A3 (X1, X8, X11; L25), (17) L22 in its three forms. Each is "fixed or stated as a limit by the owner, proof routine item 4; this adds no gate". L21 is pointed to the new row.
- **New row `Bxxx`** (number left to the lead), after row B218: L21, on main, needs no switch; status `OPEN 2026-12-24 ... No build ordered; needs no switch; fix or limit: the owner`.

**Against `scripts/todo_landing_check.py`, by reading** (I did not run it): C1 passes (the to-do file changes). C2: the only changed row saying "this commit" is B129, which this landing changes, so it is a NOTE; row B119 no longer says it. C3: the one backticked hash after a keyword in a changed section-0 row is `6ccc4f3` (old text of B129), which resolves; my text puts no hash after "landed", "commit" or "at". C4: the first currency line with a hash becomes line 7, `6f70b93`, which resolves and is HEAD. C5: no changed row has status LANDED. C6: no changed row's status says NOT BUILT or NOT STARTED. My own script that repeats C2, C3, C4 and C6 on the changed rows gave the same (`record/todo_check_by_reading.txt`). The landing block runs the real check before the commit.

I added no gate, waiting period or authority mechanism. Items (15) to (17) are placed on an existing list because the brief orders it; whether they must be closed before switch-on is the owner's, as for every item there.

## 3. The landing set

**Applies on HEAD: yes.** On a `git archive` of `6f70b93`: A-G then A-W, `git apply -v`, every hunk clean, no offset, no fuzz; A-W then A-G gives the same tree (`diff -r` empty); `hand_landed_s749a.diff` gives the same two files. The 11 package files equal, byte for byte, the 11 hashes in s749a's `apply_checks.txt`, which s756a's tree matched. No hunk moved. B119's four diffs fall away: the B119 bytes are on HEAD (`landing_sha256.txt` of B119's record checks OK on HEAD). Between s756a's base `231006a` and HEAD, `c33d31d` (fetch transport) touches no package file. All in `record/APPLY_CHECK.txt`.

**Paths: 12 in the repository**, with sha256 and line count in `HAND_LANDING.md` and `APPLY_CHECK.txt`: the 11 package files and `docs/TODO_CONSOLIDATED.md`. **By hand by rule: 2**, `agents/watcher_agent.py` and `gate12_launch.sh` (`scripts/owner_land.py:86`, `HAND_LANDED_FILES`; refused in `check_governed`, `:536-551`). The package touches nothing under `agent_manifests/` or `miner/` (`:87`) and no file of `GOVERNED_FILES` (`scripts/gate12_parity_gate.py:174-185`). As with B119, everything lands in **one hand commit**: the 12 files and the record folder, listed in `landing_paths.txt` (the record folder's files, and `PROOF_RECORD.md` as the last line, which the finisher adds).

**The owner's block** (`HAND_LANDING.md`): full typed paths, `git -C` with no `cd` before the copy; a stop after every check (main unchanged and no WATCHER running; the landing tree's hashes; the list and its size read first; the copy; the hashes after the copy, the real `todo_landing_check.py`, and the exact `git status`; then `git add --pathspec-from-file`, the staged count and `git write-tree` against the expected tree, commit, both pushes). The copy is a script, `land_copy_round_a.sh`, that follows proof routine item 6 (`set -euo pipefail` first; full paths; a stop on an empty path, `/` or `/home/michael`; `--list` before `--copy`; size checked after). I tried it on scratch paths: list, copy, size check, and the refusals of no argument and of `/home/michael`. **The expected tree is left open for the finisher** (step 5 of the lead's list).

**A path problem found and fixed:** `.gitignore:93` ignores every folder named `logs/`, so the 59 files of the attack's `logs/` could not be added. As in the transport landing, the folder is `run_logs/` in the record, bytes unchanged; s756a's own `SHA256SUMS` is kept and `SHA256SUMS_run_logs` checks the renamed paths. No other record file is ignored (checked with `git check-ignore --no-index`).

## 4. The proof list (`record/PROOF_LIST_round_a.md`)

**105 files: 99 for the Kamrui, 6 for VM101.** Found by `/bin/grep` over the tree with the package: 8 test files the package adds or changes (PKG); 71 more that name `watcher_agent`, `gate12_launch`, `gate12_coordinator_witness` or a changed test file (NAME); 20 that import the `agents` package, which imports `agents.watcher_agent` at `agents/__init__.py:32` (IMP; B119's list did not count these, so the lead may drop them by ruling); 6 more from `docs/PROOF_CORE_LIST.md` (13 in all). 17 hits are helpers, fixtures or mutant runners, left out as B119 left them out.

**End-to-end tests that start a program which reaches a changed module:** none beyond NAME. The programs that start `agents/watcher_agent.py` or `gate12_launch.sh` (11, listed in the proof list) are named by no other test; `scripts/launch_fleet_manual.sh` names `gate12_launch.sh` only in a comment (`:178`).

**VM101:** `tests/test_loop_entry_replay.py` and `tests/test_loop_wiring.py` (owed, as the brief says), `test_gate12_cleantree_admission.py`, `test_gate12_gpu_gate.py`, `test_s172_d6_liveness_gate.py` (READY r3: need VM101), `test_step23_auto_proof.py` (host name). **After the commit:** `test_stage4_miner_launch.py` (wants `gate12_launch.sh` equal to HEAD) and `test_s172_phase4_coordinator.py` (Gate 22 reds on untracked `.py`; the record holds `.py` probes).

**The 83 known reds:** `attack5_s211a.py` 55 and `attack6_s220a.py` 28, named one by one in `record/KNOWN_REDS_83.txt` with the line of each in s756a's logs (`attack_s756a/run_logs/suite_new_attack5_s211a.txt`, `suite_new_attack6_s220a.txt`; each test's failure text is in its own section of the same log, above the summary). s756a: the same names as on s727a's tree, and the same failure text except a run-time stamp and its digest in four (`run_logs/reds_compare.txt`; its first line counts 54 distinct names for attack5 by its own parsing, the pytest summary 55).

**Does the package change `tests/test_b35_step2_pin_default.py`'s manifests, as B119 and B137 did? No.** The package's 11 paths include no file under `agent_manifests/`, no `watcher_policies.json` and not that test. With the package applied, `agent_manifests/` (7 files) and `watcher_policies.json` are byte-identical to HEAD (`diff -r`, `cmp`), and the test's sha256 is `7fb583abcca223769e7416d1b909edadef5ad33d8476daf8fe6a78caa796c039`, the same as on HEAD and as B119's ruled edit gave it. It stays on the list because it names `watcher_agent`.

## 5. Hit rate and seeds

Nothing in this job measures hit rate, and nothing is judged by whether a seed is found.

## Owner requirement and progress

Row B129, round A (owner points P1 to P11, ruling line 4478 as Beta read it). Toward TFM operating on its own: round A can land with its switch off, its record true on the day it lands, and what still stands between it and switch-on is the rest of row B129's list (items (1), (2), (4) and (11) to (14), whose state this job did not check, and the new (15) to (17)), plus one row (L21, on main, no switch needed) for the owner to rule fix or limit.

## OPEN FOR THE LEAD

1. **The number of row `Bxxx`** (three places in `todo_edit.diff`), then the to-do hash in `landing_sha256.txt` and `HAND_LANDING.md`, then `SHA256SUMS` (step 1 of the lead's list).
2. **The other worker-kill lines of `gate12_launch.sh`:** `READY_round_a_r3.md` and r4 carry a to-do row as text ("the lead gives the number"). The brief asked for one new row (L21), so I did not add it. Add it to this landing's to-do edit, or leave it out with a reason.
3. **The earlier attacks and READYs** (s721a, s731a; s704a, s716a, s719a, s727a) are not in my inputs; they are at `R/` in the Beta review worktree on VM101. If the record folder should hold them, the finisher copies them and renews `landing_paths.txt` and `SHA256SUMS`.
4. **The IMP rows** of the proof list (20 files) follow the rule's word "imports"; B119's list did not have them.
5. **Size:** the record folder is about 3.4 MB (3,412,331 bytes before this line was corrected), 2.2 MB of it the old and new `attack5` suite logs (equal size, both cited by `reds_compare.txt`).
6. `git add --pathspec-from-file` needs git 2.25 or later; this host has 2.34.1; VM101's version was not read.
