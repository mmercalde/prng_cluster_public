## Prior record

**Searches run** (task s803a, 2026-12-24, worktree HEAD `ebb6f68`; the record set = `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (covers `TB_RULING_REQUEST_*`), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`):

- S1 `/bin/grep -rlE --exclude=LEDGER.md 'B181|B182|ITEM9[^0-9]|M1 item 9[^0-9]|lx09|lb09|l099a|l013a|test_b181' <the record set>`: 7 files. `docs/TODO_CONSOLIDATED.md` (rows B181 `:486`, B182 `:487`, B184 `:489`, each read in full); the F2 thread `docs/exchange/to_beta/X-F2-POINTER-READ_R1_ALPHA_REVIEW_REQUEST_pointer_read_once.md`, `_R2_…round3_fixes.md`, `_R3_ALPHA_REPLY.md` and Beta's R1 and R3 reviews (not read beyond the limits L6-L8 the records cite); `docs/exchange/from_beta/X-U5A-VERIFIER-OUTPUT_R1_BETA_REVIEW.md:9` (names B182 as context for another reader; decides nothing here).
- S2 `ls docs/drafts | /bin/grep -iE 'item9|i09|lx09|lb09'`: nothing. **No record of item 9 is on main.** `ls docs/exchange/to_gemini docs/exchange/from_gemini`: threads M1-ITEM19 and M1-ITEM25 among others, none for item 9. `docs/exchange/GEMINI_LEDGER.md` ends with the X-M1-ITEM19 line (10 lines).
- S3 the strategy: `/bin/grep -n` on `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md`: `:65` ("remaining actual same-read gap (9)"), `:121` ("finish applicable corrections 9/20/23/50").
- S4 `scripts/owner_land.py:20-35`, `:80-95`, `:536-550`; `scripts/gate12_parity_gate.py:170-190`: which paths the script refuses and why.
- S5 the rig copy: `/bin/grep -n -i 'scp|deploy|rsync'` over `gate12_launch.sh`, `scripts/launch_fleet_manual.sh`, `docs/CLAUDE_CODE_INSTRUCTIONS_RUN4_LAUNCH_PREP_20261114.md`; then `docs/PHASE6_PREREQS.md:115-135`, `docs/REMOTE_NODE_SETUP_CHECKLIST.md:120-161`, `deploy_to_rigs.sh:1-30` (in `HAND_LANDING_i09.md`).
- S6 the inputs given (`~/s803a_inputs`, 59 files; `sha256sum -c --quiet SHA256SUMS_lead` exit 0, no output): the package, READY_lx09, attack l013a, read l099a with its probes and logs, the Gemini request, review and ledger line; item 41's landing set as the form.

**Documents that decide or record the subject**

| Document | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:486` (row B181) | The fault: size, sha256 and count from three reads. OPEN, not built; after F2. Owner 2026-12-19 6:46 PM: "Write it as its own master-list row." |
| `docs/TODO_CONSOLIDATED.md:487` (row B182) | Case 1's raw errors, a stated limit. Owner 6:46 PM: "case 1's raising becomes a stated limit with its own row." |
| `docs/TODO_CONSOLIDATED.md:489` (row B184) | F2, the pointer read once, landed `0d55b28`; the rigs need the file's bytes before the next GPU run |
| `docs/exchange/to_beta/X-F2-POINTER-READ_R1_ALPHA_REVIEW_REQUEST_pointer_read_once.md:64-66` | F2 limits L6 (a directly named FIFO waits at the open), L7, L8 |
| `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:65`, `:121` | Item 9 in tracks 3 and A |
| `scripts/owner_land.py:87`; `scripts/gate12_parity_gate.py:179` | `miner/` is landed by hand; the file is governed |
| `docs/PHASE6_PREREQS.md:121-132` | The rig copy method: targeted `scp` from VM101 of bytes from `git archive`; digests are the evidence |

**Labels**

| Item | Label |
|---|---|
| One read for size, sha256 and count | ALREADY RECORDED (B181); landed by this set |
| The damaged case (unreadable file, wrong declared size), both halves | ALREADY RECORDED (B182 for case 1's raising; l013a GAP-1, Gemini Q3 and finding 5, l099a GAP-1); written into row B182 by `todo_edit.diff` |
| A directly named FIFO | ALREADY RECORDED (F2 L6); unchanged |
| l099a NIT-1 to NIT-4, Gemini finding 6 | ALREADY RECORDED (`ATTACK_l099a.md` "Findings"; the Gemini review section 4); NEW to the master list, stated here |
| Gemini finding 1 (documents the request did not name) | ALREADY RECORDED each in its own file; NEW to this item's prior record: rows B185, B191, `docs/DATASET_PUBLICATION_SCHEMA_v1.md`, `docs/RUNTIME_DATASET_PROVISIONING_CONTRACT.md`, `docs/CLAUDE_CODE_INSTRUCTIONS_PHASE_6_P0_5_IMPLEMENTATION.md`, `docs/PROOF_CORE_LIST.md`, `docs/exchange/GEMINI_RELAY_PROTOCOL.md` (named, not reopened here; READY_lx09's prior record cites the three contract documents) |
| Anything that changes a ruling | none |

**Not searched:** the host beyond this worktree, the Kamrui, SER8, the rigs, the private repository, `logs/` (the owner's ruling file; his words are quoted from row B181 and B182 and the brief), project files outside the repository, READY_lb09 (not given), l013a's probe and test files, the builder's scratch on SER8, `tests/test_gemini_relay.py`.

## What lands

**Base: `ebb6f688efc8799fb95d4d133ac5dfed2c719c78`** (main, item 49). Proof and scratch folders: none left (s803a's trees under `/var/tmp/s803a_t` are removed at the end of the job). READY_lx09's base is the same commit.

**M1 item 9** (row B181): `miner/dataset_authority.py` takes a dataset file's size, sha256 and record count from one read. For a directly named version file that is `_read_direct_identity`; on the pointer route the size comes from the open file and the sha256 and count from the same read. A file replaced between reads now gives one read's record or a refusal. No setting, no option, no switch. **One commit, by the owner's hand**, the exchange inside it (`landing_paths.txt`, `HAND_LANDING_i09.md`).

`package_i09_land.diff` is `package_lx09.diff` byte for byte (sha256 `0a8132a1…f329d5`). On a `git archive ebb6f68` tree after `git init`, `git apply --check -v` passes for all four paths, and `git apply` gives:

| File | sha256 after | READY_lx09 |
|---|---|---|
| `miner/dataset_authority.py` (by hand) | `28f63220982db2d0d3ff2fec4c359be75ad73caba61800273de332d69ab3fc80` | equal |
| `tests/attack_s440a/test_s440a_f2_attack2.py` | `933543ab713de07058ad9a5eba6b5ca6fb36d3593200c2894a9e0d9aeab80482` | equal |
| `tests/test_f2_r3_lookup.py` | `0c8c808c7b21b63b2587ea57836babba6524efd3606e6dc390798593b3613f0e` | equal |
| `tests/test_b181_dataset_single_read.py` (new) | `ad5e3c50f4f1eca8ab8cc72ad26b22162edb890409429e2e20de27bd5bd98374` | equal |

So the bytes built, attacked, reviewed in their first form and read in their last form are the bytes that land. The running file is the same in lb09 and lx09; fix round 1 changed only the new test file (l099a section 3).

## Who built, attacked, reviewed and read

- **Built:** Codex, cx-lb09 (2026-12-23, on `b6f5e60`), then fix round 1 cx-lx09 (2026-12-24, on `ebb6f68`), tests only. READY_lx09 says `BUILT: partly`: broader proof incomplete.
- **Attacked:** Claude agent l013a on `b6f5e60`: BREAK 0, GAP 1, NIT 2, "READY FOR GEMINI: yes".
- **Reviewed:** Gemini in Beta's place, X-M1-ITEM9 R1, 2026-12-24 1:43 PM PST, on `4128f4f` plus the lb09 package: Q1, Q2, Q4 NO OBJECTION; Q3, Q5 SUGGESTION; Q6 NEEDS EVIDENCE; six findings. Not binding; it holds nothing. Request drafted by Claude task s781a.
- **Last read:** Claude agent l099a on `ebb6f68` with lx09: BREAK 0, GAP 1, NIT 4, "LAND IT: yes" with GAP-1's line added to the limits (it is, below).

## Stated limits

1. **GAP-1, the damaged case, case 1 (the alias).** When the pointer names a file that cannot be read and its declared size is wrong, the package opens before it checks the size, so a bare `PermissionError` (already raised on main when the declared size is right, row B182) now comes with a wrong size too, past the refusal handlers at `window_optimizer.py:2641` and `agents/watcher_agent.py:2844`.
2. **GAP-1, the same case at a third caller.** `scripts/provision_dataset_fleet.py:75` then ends in a traceback where main prints `RESULT: FAIL`; the exit code is 1 both times.
3. **GAP-1, case 2.** A run given an explicit version beside such a pointer records `beside_pointer_status: check_error` where main records `refused_as_manifest`.
4. **NIT-1.** `test_e_real_writer_process_never_mixed` in `tests/test_f2_pointer_read_once.py` can go red by timing alone, in either tree; a red there is rerun alone in both trees.
5. **NIT-2.** If the pointer read were cut at the declared size (`miner/dataset_authority.py:664`), a file that grows after the open would be accepted, and no test in the five files l099a ran against that change notices; the package as built refuses it.
6. **NIT-3.** Decoding the bytes with another encoding (`:242`) is noticed by none of those five files; the package matches main on UTF-8 and bad UTF-8 content.
7. **NIT-4.** On the pointer route, a second read for the digest or the count is caught only by the existing `tests/test_f2_r2_check_error.py::test_named_file_read_from_the_checked_open`, not by the new file.
8. **A FIFO named directly** still waits at the open (F2 limit L6, unchanged); with one writer it now records the real size where main needed two writers and recorded 0 (l013a NIT-2).
9. **The whole file in memory with the count off:** on the pointer route `data = f.read()` (`:664`) holds the whole file even when the record count is not checked, where the direct route streams (Gemini finding 6).
10. **Refusal text** for a pointer that names a directory or a FIFO now says "is a directory" or "is a FIFO" instead of the size text; the error class is the same (l013a NIT-1).
11. **`[same_size]`**, one of the two variants of `test_same_inode_rewritten_after_read`, catches nothing that `[different_size]` misses; it is harmless (l099a section 11).
12. **The callers were not started whole.** The limit's outcomes come from the callers' own `try` blocks run with the real module (READY_lx09, l099a section 5) and one real command, `scripts/provision_dataset_fleet.py --verify-only` with a made-up pointer (l099a section 7). Gemini Q3 traced further callers by reading (`scripts/stage_release.py`, `agents/watcher_loop.py`, `chapter_13_diagnostics.py`); none of them was run.
13. **The 22 files of l099a section 6** have not been shown green by any run of this item (`PROOF_LIST_i09.md`, column §6).

## GAP-1 opened at both places (s803a, on a `git archive ebb6f68` tree with the package applied)

**Yes, both read so.**

- **`miner/dataset_authority.py`** (package). Main, `:615-623`: `actual_size = os.path.getsize(target)` and a `DatasetIdentityError` on a wrong size, before any open; `getsize` needs no read permission. Package, `:655-662`: `with _open_named_version(target, pointer_path) as f:` first, then the size from `os.fstat`. `_open_named_version` (`:711`) re-raises an open error on a regular file unchanged (`:733-742`; its docstring, `:719-720`: "Any other open error (no permission, gone) propagates unchanged"). In case 2, `_classify_beside_pointer` catches it at `:831` (`except Exception:   # OSError, …`) and returns `BESIDE_POINTER_CHECK_ERROR` = `"check_error"` (`:309`); on main the size refusal is a `DatasetIdentityError`, a `DatasetAuthorityError` (`:159`), caught at `:827-828` (`:791-792` on main) as `BESIDE_POINTER_REFUSED` = `"refused_as_manifest"` (`:307`). l099a cites `:832`; the `return` is on `:832`, the `except` on `:831`.
- **`scripts/provision_dataset_fleet.py`** (unchanged by the package). `:73-78`: `frozen = D.resolve_pointer(pointer)` inside `try`, `except D.DatasetAuthorityError` at `:75`, then `print("\nRESULT: FAIL")` and `return 1`. `resolve_pointer` (`miner/dataset_authority.py:573`) has no `try` around `_frozen_from_pointer_manifest`, so the `PermissionError` leaves `main()` uncaught: a traceback, and Python's exit code 1. On main the `DatasetIdentityError` is caught at `:75`: `RESULT: FAIL`, `return 1`, exit code 1 through `sys.exit(main())` (`:152`).

## How the review was closed

- **Q3 (SUGGESTION, the bare error):** a stated limit, no code. Owner 2026-12-19 6:46 PM, row B182, "case 1's raising becomes a stated limit with its own row"; advisor 2026-12-24 2:00 PM. Limits 1-3 above, and row B182 by `todo_edit.diff`. Gemini's own smallest fix was the same: "make no code change here … add one line to the stated limits".
- **Q5 (SUGGESTION, two test faults):** corrected in fix round 1 (cx-lx09). Defect 1: `test_same_inode_rewritten_after_read` now has a `[different_size]` variant and asserts `len(old)` (`tests/test_b181_dataset_single_read.py:123-134`). Defect 2: the three size, digest and count messages are each reached by their own fixture and compared as exact text (`:202`, `:226`, `:264` as READY_lx09 cites them). l099a confirmed both: faults 14 and 20 turn `[different_size]` red; fault 2 matches the exact text (`ATTACK_l099a.md` section 1).
- **Q6 (NEEDS EVIDENCE, no run on the base):** answered in part by READY_lx09's runs on SER8 and l099a's runs, both on `ebb6f68`; the rest is the landing proof, `PROOF_LIST_i09.md` (70 lines; the 22 files of l099a section 6 are marked; the owner's live harness is named).
- **Findings 1-6:** 1 (documents) in this prior record; 2 is Q6; 3 and 4 are Q5; 5 is limits 1-3; 6 is limit 9.
- **Q1, Q2, Q4:** NO OBJECTION; nothing to close.

## Landing order and what to check first

Landings named to come first: items 25, 7, 45, 17, round A, 24, 19, 41, B196. Before this one lands, on the main of that moment (`M`):

1. **Code lines.** `git diff --stat ebb6f68 M -- miner/dataset_authority.py tests/attack_s440a/test_s440a_f2_attack2.py tests/test_f2_r3_lookup.py tests/test_b181_dataset_single_read.py window_optimizer.py agents/watcher_agent.py scripts/provision_dataset_fleet.py scripts/gate12_parity_gate.py scripts/owner_land.py` empty means no line the package changes or the limits cite has moved. Then on a fresh `git archive M` tree after `git init`: `git apply --check -v package_i09_land.diff` must pass and the four files must hash as above. To see which earlier landing touches a file: `git log --oneline ebb6f68..M -- <path>`.
2. **Which of them touch the same files.** Item 41's set (the only one given here) touches `docs/TODO_CONSOLIDATED.md` and `docs/exchange/GEMINI_LEDGER.md`, and none of the package's four paths. The others' packages were not given; step 1's command answers it for each. Every landing rewrites the to-do's top lines; any with a Gemini review adds a ledger line.
3. **The to-do.** `git apply --check todo_edit.diff` fails once any earlier landing rewrites the "at this commit" line at the top. Then redo by hand: the earlier landing's "at this commit" becomes "at `<its sha>`" and its row's "DONE this commit" gets the same sha; add this set's top line and the B181 and B182 cells unchanged. If B204's `ebb6f68` was already filled in, drop that hunk. `git diff ebb6f68 M -- docs/TODO_CONSOLIDATED.md | /bin/grep -E '^[-+]\| B18[12] '` empty means rows B181 and B182 are untouched.
4. **The Gemini ledger.** `exchange/gemini_ledger_i09.diff` applies on `ebb6f68` (`git apply --check -v`, checked here), while the X-M1-ITEM19 line is the last. **If item 7's, item 45's or item 41's ledger line lands first**, it becomes the last line and this diff fails on context. Then add the X-M1-ITEM9 line, byte for byte the `+` line of `exchange/gemini_ledger_i09.diff`, as the new last line, after theirs; the file's sha256 then differs from `landing_paths.txt` and is recorded at landing. `git diff ebb6f68 M -- docs/exchange/GEMINI_LEDGER.md` empty means nothing moved.
5. **The rigs.** After the commit, the rigs get the new `miner/dataset_authority.py` before the next governed run (`HAND_LANDING_i09.md`).

## READY

The package is ready to land on `ebb6f68` after the targeted proof in `PROOF_LIST_i09.md` (not run here) and the owner's live harness. One commit, by the owner's hand: the package, the to-do, the Gemini request, review and ledger line, the records and this folder's top level (`landing_paths.txt`, 22 paths).

Base: `ebb6f688efc8799fb95d4d133ac5dfed2c719c78`.
Proof and scratch folders: none (s803a's `/var/tmp/s803a_t` removed at the end of the job). The builder's scratch `/tmp/lx09-ebb6f68` on SER8 is named in READY_lx09; it is not part of this set.

Nothing here measures hit rate.
