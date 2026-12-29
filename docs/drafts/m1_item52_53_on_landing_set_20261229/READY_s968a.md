# READY s968a — the seal-time check ON, one more round (X-M1-SEAL-ON R1), four points

Base: e305c197e6c327e9b94ceee000cb3a4b35711680 (the first command, `git rev-parse --short=7 HEAD`, answered `e305c19`)
Main at the start: e305c19 (the same).
Proof and scratch folders: `/tmp/s968a_2wl9` (test trees `base`, `new`, `pkg` and their work folders). It was removed at the end of the job (see the last section). None remain.
Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s968a_inputs`: no output, rc 0, all four inputs match.
Package laid on first: `package_item52_53_on.diff`, sha256 c872a0bfd5671fa46f7ac3d92efb382fba95cce6729208e6aa690138c6b7827d (matches the order's `c872a0bfd5671fa4`). It passes `git apply --check` on e305c19. Between 9691f25 (its base) and e305c19 only documents and drafts changed, no program file.

## Prior record

Searches run (worktree at e305c19, read-only):
- `grep -rn "samefile\|_made_up_stream\|stream_settings\|STREAM_SETTINGS\|_isolated_file" --include=*.py .` (repository, code and tests). Hits: `chapter_13_diagnostics.py` (`_made_up_stream`, the package), `scripts/make_loop_workspace.py:224` (`stream_settings`, the package), `scripts/stage_release.py:402-412` (`_isolated_file`, item 6) and its 9 callers, `tests/test_create_real_stream_settings_s950a.py:99-110`.
- `sed -n` reads of `chapter_13_diagnostics.py:110-130` (`storage`), `:276-345`, `scripts/make_loop_workspace.py:1-60, 187-260, 340-400`, `scripts/stage_release.py:236-256, 395-415`, `agents/watcher_loop.py:320-380, 407-420`, KE12 in `tests/test_stage_release_k3.py:1366-1460`, the fixture `Real` in `tests/test_loop_real_mode.py:52-104`.
- The review `X-M1-SEAL-ON_R1_BETA_REVIEW.md` read whole (input folder).
- Not run for this job: the document searches of `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md` and `docs/exchange/`. The order is limited to Beta's four named points, and Beta's own prior record lists them (`docs/TODO_CONSOLIDATED.md:652` B238, `docs/exchange/DEFERRED.md:82-85`). I rely on that record and did not repeat it.

Labels:
- Q3 (a folder lookup error frees a stream and makes a wrong final grade): ALREADY RECORDED in X-M1-SEAL-ON R1 Q3 (Beta, LIVE). The owner ordered the correction (2026-12-28, 9:17 PM). It is put right here.
- Q2 (a write through a linked `configs`): ALREADY RECORDED in X-M1-SEAL-ON R1 Q2 (THEORETICAL). Put right here.
- Finding 2 (the settings hashes are not in the marker): ALREADY RECORDED in X-M1-SEAL-ON R1, "Additional finding 2". Put right here.
- Point 4 (the sentence "a refusal writes nothing"): ALREADY RECORDED in X-M1-SEAL-ON R1 Q2. Put right here.
- Q4 (compare only one block of the policy file): ALREADY RECORDED as a suggestion. It is not in this order and nothing was changed for it.
- Nothing here CHANGES A RULING.

Not searched: the host beyond this worktree, ser8 archives, the private repository, project files outside the repository, logs/e2e_session (git-ignored).

## What TFM can do with this that it cannot do now, and what turns it on

- **A replay or practice stream keeps its grade when a folder lookup fails for a moment.** Today, on the package, one I/O or permission error while the grader checks the marker's two folders makes a replay with the shipped settings (switch on) write `ERROR_NOT_FROZEN`. That grade is final, so a healthy retry cannot correct it (Beta's table; the new KE12 case shows it on the package). With this change the error stops the look before the grader, nothing is written, and the next healthy look grades as usual (`GRADED_HIT` in the test). This keeps the practice, replay and real distinction while the switch is on. Practice and replay are what TFM runs today.
- **`create --real` cannot be steered by a link to write the settings outside the stream's folder.** It also records in the real workspace's marker which two settings files the stream grades by, with path and sha256. That record is there even when nothing was copied and even when the stream is the source checkout, so a later grade's recorded hashes can be traced back to setup (hash policy, CLAUDE.md §1 rule 9).
- **What turns it on:** nothing new. The change takes effect with the package's switch, which is on in `watcher_policies.json` `grade_draw_time`. Real mode stays off on main (`loop_real_mode`), and the real workspace record only appears when `create --real` runs. No gate, no pin, no new setting.

## The points, one by one

### 1. Q3, LIVE: done
- File: `chapter_13_diagnostics.py`. `_made_up_stream` (line 276) now calls `_same_folder` (new, line 302) for the two lookups. `_same_folder` runs `os.path.samefile` inside the existing `storage(named)`:
  - `FileNotFoundError` or `NotADirectoryError` returns False, so the stream is not freed, as before.
  - Every other `OSError` is raised again by `storage()` with the declared path in the message. The grader is never reached and nothing is written.
  - The outer `except` no longer takes `OSError`. It keeps `ValueError, KeyError, TypeError, AttributeError` (a marker with bad fields, or a path with a NUL byte, still says nothing).
  - The docstring says all of this.
- An error never gives an exemption. Missing parts and non-folder parts free nothing, in Beta's words.
- **Loop of links and a name too long:** these are now `OSError` that are neither of the two. They stop the look; before, they freed nothing. No existing KE12 case uses either. The existing cases (dot, link, missing dotdot, file dotdot, alias dotdot, nowhere) give the same states as before. KE12 passes. I kept to Beta's words and changed nothing for these two.
- Test: `tests/test_stage_release_k3.py`, KE12, a new block after the marker read-error block. It covers 8 cases: replay and nested practice, × the workspace lookup and the ledger-folder lookup, × EIO and EACCES.
  - Each case fails exactly one `os.stat` of the declared path inside `samefile`. The frame is checked, so no other stat is touched.
  - It checks that the look raised `OSError` naming the path, that the fault was hit, that no grade line exists, that the next look gives `GRADED_HIT`, and that exactly one grade line exists afterwards.
- Red on the package (package code, new test): `KE12 BEHAVIOUR [KE12] lookup replay workspace OSError: not stopped: ERROR_NOT_FROZEN` (log `k3_KE12_pkgcode_newtest.log`). The gate stops at its first failed check. That this refusal is final on the package is shown by Beta's table (healthy retry still `ERROR_NOT_FROZEN`, 0 new grades), not by a second check here.
- **New stop. Who meets it:** anyone who grades a stream that holds a `loop_workspace.json`: the loop through the orchestrator, a person running Chapter 13 by hand, and the preview. They meet it when a folder lookup fails with an error other than "missing" or "not a folder". They get an `OSError` naming the path and the existing storage advice ("Fix the permission or the disk fault, then run the same command again; ..."). The exit codes are unchanged (the same kind of error).

### 2. Q2, THEORETICAL: done
- File: `scripts/make_loop_workspace.py`, `stream_settings` (line 225). Before a file at the stream's folder is compared or written, its place goes through item 6's own `_isolated_file` (`scripts/stage_release.py:402-412`).
  - A link in `configs` or in the file's own place, or anything not one plain file, refuses: `STREAM_ISOLATION: <path> is not a single plain file in a folder without links; nothing was copied`. The exit code is 2 and no workspace is made.
  - The stream root itself is already the resolved real path from item 6's binding (`stage_release.py:242, 253`).
- The source-checkout stream is not checked, compared or written (nothing is copied there). "Untouched" holds: the new test checks the source tree's file sums before and after.
- Test: `tests/test_create_real_stream_settings_s950a.py::test_a_link_in_place_of_configs_refuses_by_name_and_the_folder_it_points_to_stays_empty`. In it `root/configs` is a link to an empty sibling folder. The test checks exit 2, `STREAM_ISOLATION` with the path, the sibling still empty, no `watcher_policies.json` in the root, and no workspace.
- Red on the package: `assert 0 == 2` (exit 0; log `s950a_pkgcode_newtests.log`). The test stops at the exit code, so the file in the sibling was not looked at in that run. Beta reports that file (R1 Q2).
- **New refusal. Who meets it:** the person running `create --real`, when the stream folder's `configs` or one of the two files is a link, is not a plain file, or **has a second hard link**. That last case comes from item 6's rule `st_nlink != 1`. It is a limit: a settings file there that is hard-linked elsewhere now refuses too.

### 3. Finding 2: done
- File: `scripts/make_loop_workspace.py`.
  - `create` (line 370) puts `"stream_settings": [...]` in the real marker, beside `real` and `stream`. It is filled by `stream_settings(..., record)`.
  - Each entry is `{"path", "sha256"}` for `configs/scraper_6p2.json`, then `watcher_policies.json`.
  - For a separate stream folder, the sha256 is taken from the clone's bytes already in hand. These are the bytes that are copied, or the bytes found equal there.
  - For the source checkout, the two files there are read and hashed as they stand. An absent file gives `"sha256": null`.
- `require_real_binding` (`agents/watcher_loop.py:407-420`) compares only `real` (root, config_sha256) and `stream`, so the new key changes no start check. `test_loop_real_mode` passes 83 of 83. No gate and no pin.
- Tests (same file): `test_the_marker_names_both_files_by_path_and_sum[absent]` and `[same bytes]`, and `test_the_source_checkout_is_recorded_as_it_stands_and_left_alone`.
- Red on the package: `KeyError: 'stream_settings'` and a `TypeError` for the extra argument (3 failures; log `s950a_pkgcode_newtests.log`).
- **New refusal (small). Who meets it:** in the source-checkout case `stream_settings` now reads the two files there; before, it read nothing. A file there that exists but cannot be read (for example a dangling link or no read permission) refuses `STREAM_SETTINGS_UNREADABLE: <path>`, exit 2. The person running `create --real` from a checkout that is its own stream meets it. Grading that stream would fail on the same file anyway. The docstring of the existing test `test_the_stream_in_the_source_checkout_itself_gets_nothing` says "nothing read there". Its assertions still hold, but that phrase is now inexact for the record path. I did not edit that older test.

### 4. One sentence: done
- `scripts/make_loop_workspace.py:7-8`: "a refusal writes nothing, but for one case: the two stream settings files of `create --real` are whole and stay when a later step of it refuses". The existing test `test_a_create_that_fails_behind_the_copy_leaves_whole_files_and_a_second_create_goes_on` covers that behaviour and passes.

## Planted faults (one per point, each in a scratch copy of the new tree, removed after)
1. `_same_folder` catches every `OSError` (the old behaviour) → KE12 `BEHAVIOUR ... lookup replay workspace OSError: not stopped: ERROR_NOT_FROZEN` (`fault1_KE12.log`).
2. The `_isolated_file` call replaced by `pass` → `test_a_link_in_place_of_configs...` FAILED, `assert 0 == 2`; 13 others pass (`fault2_s950a.log`).
3. The record of a copied or compared file dropped → `test_the_marker_names_both_files_by_path_and_sum[absent]` and `[same bytes]` FAILED; 12 pass (`fault3_s950a.log`).

## Runs (new tree = e305c19 + package_s968a.diff; one test process at a time, foreground; peak memory from `/usr/bin/time -v`)
| File | Result | Peak | Log |
|---|---|---|---|
| tests/test_create_real_stream_settings_s950a.py | 14 passed | 92 MB | s950a_new.log |
| tests/test_stage_release_k3.py --only KE10 | PASS | 58 MB | k3_KE10_new.log |
| tests/test_stage_release_k3.py --only KE11 | PASS | 51 MB | k3_KE11_new.log |
| tests/test_stage_release_k3.py --only KE12 | PASS (incl. "lookup_error": 8 cases) | 58 MB | k3_KE12_new.log |
| tests/test_watcher_loop_lane_a.py --only G58 | PASS | 511 MB | laneA_G58_new.log |
| tests/test_loop_real_mode.py | 83 passed | 508 MB | loop_real_mode_new.log |
| tests/test_loop_real_cycle.py -k items_52_53 | 9 passed, 169 deselected | 551 MB | loop_real_cycle_items_52_53_new.log |
| tests/test_practice_streams.py (script form) | 33 of 33 PASS | 93 MB | practice_streams_new.log |
| package code + new tests: s950a | 4 failed, 10 passed (red as wanted) | 92 MB | s950a_pkgcode_newtests.log |
| package code + new KE12 | BEHAVIOUR (red as wanted) | 58 MB | k3_KE12_pkgcode_newtest.log |

No red on the new tree, so there was nothing to compare by text against the tree without the package. No process came near 3 GB and none was killed for memory.

Before each run I grepped each test file for `/home/michael`, `distributed_prng_analysis`, dataset, pointer, ledger, grade and seal names. Every path hit is built under the test's own temporary folder (`d`, `pred`, `tmp`, `stream.root`, `real.root`) or under `REPO`, which is the archive tree in `/tmp`. The only `/home/michael` hits are two comments in `test_watcher_loop_lane_a.py:1578, 1793` naming attack reports, which are not opened. So every file was allowed to run. The work folders were set inside `/tmp/s968a_2wl9`: `K3_SELFTEST_DIR`, `WL_SELFTEST_DIR`, `TMPDIR`, and the default `REPO/data` of practice streams. Every command started with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=`, with the torch python first on PATH. Each tree got its own git folder from `gitenv16.sh` (alternates to the read-only object store); GIT_DIR was never exported.

## Count of lines by file (against the package, `delta_since_seal_r1.diff`)
- `chapter_13_diagnostics.py`: 8 program lines (2 changed, 6 new in `_same_folder`) and 7 docstring lines.
- `scripts/make_loop_workspace.py`: 17 program lines and 5 docstring lines (2 of them for point 4).
- **Program lines: 25, under the limit of 30.** My estimate before writing was about 18; the lead's was 11 to 13. The difference is the source-checkout record (point 3 asks for it "also for the source checkout", where nothing was read before) and passing the record out through a list argument. I used the list argument rather than changing what the function returns, so that the existing `stream_settings` tests stay as they are.
- Tests: `tests/test_stage_release_k3.py` +29, `tests/test_create_real_stream_settings_s950a.py` +34 (on top of the package).
- Not changed: the hit rule, `pool_contract.py`, the switch's three meanings, practice and replay when nothing fails (KE12 base equality and KE11 pass), and Q4.

## Every limit, plainly
- A loop of links or a name too long in a marker's declared folder now stops the look instead of freeing nothing (see point 1). An operator has to fix the marker or the path. There is no test of these two kinds.
- A hard-linked settings file in the real stream's folder now refuses `create --real` (item 6's rule, point 2).
- In the source-checkout case `create --real` now reads the two files there and can refuse an unreadable one (point 3).
- The pair of settings files is still not written atomically as a pair. Point 4 only states this; it does not change it.
- The real marker record is made at setup only. Nothing compares it later (on purpose: "no gate, no pin").
- Nothing here measures hit rate. No real stream, dataset, pointer, draw or ledger was opened.

## New test files and tests (full paths in the worktree)
No new test file. The new tests are in existing files:
- `/home/michael/.local/state/api-agents/worktrees/20261228-212448-s968a/tests/test_stage_release_k3.py` (KE12, the block "s968a (SEAL-ON R1 Q3)")
- `/home/michael/.local/state/api-agents/worktrees/20261228-212448-s968a/tests/test_create_real_stream_settings_s950a.py`. This file is itself new in the package (untracked on e305c19). Gate 22 may show it as untracked; that is expected and its allowlist was not touched.

## What was not run (left to the lead)
- `tests/test_hash_fields_b7_b9_b10_b11.py`: not run here by order (it killed a job on 12-28).
- The full `test_stage_release_k3.py` (only KE10, KE11, KE12, one each), the whole `test_watcher_loop_lane_a.py` (only G58), the whole `test_loop_real_cycle.py` (only `-k items_52_53`), the mutant modes (`--mutants`).
- `scripts/todo_landing_check.py` and gate 22.
- Every file on the forbidden list. No pytest call ran without a file name.

## Files in this folder
`package_s968a.diff` (e305c19 → package + this round; `git apply --check` and apply OK in a fresh `git archive e305c19` tree; sha256 begins dff482dbbf09d97d), `delta_since_seal_r1.diff` (package tree → new tree; sha256 begins 3e192777bfc1e1fe), `READY_s968a.md`, `logs/*.log`, `SHA256SUMS`.

## End of job
- `/tmp/s968a_2wl9` removed (my own folder, by full name).
- The intent-to-add entry for `tests/test_create_real_stream_settings_s950a.py`, which was used to make the diff, was taken out of the worktree index again with `git reset -q -- <that file>`. The file stays untracked, as the package left it.
- `git config --get core.worktree` in the worktree: the answer is in the job's final output (expected: nothing).
