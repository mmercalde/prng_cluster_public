## Prior record

**ITEM 9, READ: BREAK 0, GAP 1, NIT 4; running code unchanged yes; each check has its own test yes; limit sentence true yes; LAND IT: yes** (with the one line of GAP-1 added to the stated limits)

Base `ebb6f68`, checked first. `sha256sum -c --quiet SHA256SUMS_lead`: exit 0. Nothing here measures hit rate.

Searches, in this worktree:

```
grep -rnE "B181|B182" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange     (first 30 hits shown; rows and limits cited here opened)
grep -rlE "dataset_authority|test_s440a_f2_attack2|test_f2_r3_lookup|test_b181" tests --include='*.py'
```

`TB_RULING*` covers `TB_RULING_REQUEST_*`.

| Item | Label |
|---|---|
| Size, digest and count from different reads | ALREADY RECORDED: `docs/TODO_CONSOLIDATED.md:486` (B181) |
| Case 1 raises errors raw | ALREADY RECORDED: `docs/TODO_CONSOLIDATED.md:487` (B182) |
| A directly named FIFO waits at the open | ALREADY RECORDED: limit L6, `docs/exchange/to_beta/X-F2-POINTER-READ_R1_ALPHA_REVIEW_REQUEST_pointer_read_once.md:64` |
| GAP-1 (the unstated half) | ALREADY RECORDED as l013a GAP-1; still open |
| NIT-1 to NIT-4 | NEW |

Nothing here CHANGES A RULING. Not searched: the host, the SER8 archives, the private repository, the live ruling file.

## Findings

**GAP-1. READY states only half of the changed damaged case.** The pointer names a file that cannot be read and its declared size is wrong. READY's limit covers the alias route. It does not say that a run given an explicit version beside such a pointer now records `beside_pointer_status: check_error`, where HEAD records `refused_as_manifest`. The earlier attack and Gemini both asked for that line. READY also names two callers. A third, `scripts/provision_dataset_fleet.py:75`, now ends in a traceback where HEAD prints `RESULT: FAIL`; the exit code is 1 both times (`logs/cli_compare.txt`). No code change is asked for, only the words.

**NIT-1. `test_e_real_writer_process_never_mixed` can go red by timing alone.** On the first full run of `tests/test_f2_pointer_read_once.py`, HEAD was red in `[replace-alias_case1]` and the package in `[replace-explicit_v1_case2]`. Both reds say the reader never saw the second pointer in 300 tries; neither reports a mixed record. The test then passed in 6 of 6 repeats on each tree, and the whole file passed on both. In the landing proof, a red here is rerun alone in both trees, as the proof routine already says.

**NIT-2.** If the pointer read were cut at the claimed size (`miner/dataset_authority.py:664`, `f.read(claimed_size)`), a file that grows after the open would be accepted, and no test in the five files I ran against it notices. My probe shows the package itself refuses it.

**NIT-3.** Decoding the bytes with another encoding (`:242`) is noticed by none of those five files. My record comparison shows the package matches HEAD on UTF-8 and bad UTF-8 content.

**NIT-4.** On the pointer route, a second read for the digest or the count is caught only by the existing `test_f2_r2_check_error.py::test_named_file_read_from_the_checked_open`, not by the new file. READY's fault table shows the second-read faults for a directly named file only.

## 1. The earlier findings on this package

The inputs hold the earlier attack's report but not its probe files, so I rebuilt the probes from the report (`probe_l099a.py`).

| Earlier finding | Now | Shown by |
|---|---|---|
| l013a GAP-1, alias route | code same; now stated in READY | probe, "unreadable, size wrong, alias" |
| l013a GAP-1, explicit version's status word | code same; **not fixed**, still unstated | probe, "version beside it"; GAP-1 above |
| l013a NIT-1, text for a named folder or FIFO | same; harmless | probe, "named dir", "named fifo" |
| l013a NIT-2, FIFO named directly | same: waits, then records the real size | probe, FIFO section |
| Gemini Q5 defect 1, size compared with itself | fixed | faults 14 and 20: `[different_size]` is red |
| Gemini Q5 defect 2, one pattern fits three messages | fixed, exact text | fault 2 |
| Gemini finding 5, limit missing from READY | fixed for the alias route only | GAP-1 |
| Gemini finding 6, whole file in memory with count off | same, not addressed | `miner/dataset_authority.py:664` |
| Gemini Q6, no run on the current base | partly: section 4 here, and section 6 | logs |

A swap at every open and size probe in turn (16 positions, four settings): HEAD recorded mixed identities in 4, 4, 2 and 1 positions, the package in none.

## 2. The five checks, taken out one at a time

| Check out | Red tests | Reason given |
|---|---|---|
| Size at open (`:658`) | `test_pointer_refuses_size_mismatch_before_read` only | "must be refused before reading" |
| Size after the read (`:667`) | `test_pointer_refuses_size_mismatch_after_open` only | did not raise |
| Digest (`:673`) | `test_pointer_refuses_digest_mismatch_at_equal_size` only | did not raise |
| Count (`:684`) | `test_pointer_refuses_record_count_mismatch` only | did not raise |
| One read, direct file | several in the new file (faults 13 to 20) | the field that was reread differs |
| One read, pointer route | `test_named_file_read_from_the_checked_open` (faults 5, 6) | NIT-4 |

Every new or changed test proves what its name says. The `[same_size]` variant catches nothing in my list that `[different_size]` misses. It is harmless.

## 3. The running code

`miner/dataset_authority.py` is `28f63220982db2d0d3ff2fec4c359be75ad73caba61800273de332d69ab3fc80` with the package before and with this one. Between the two packages only `tests/test_b181_dataset_single_read.py` differs, and `delta_since_lb09.diff` applied to the old file gives the new one byte for byte. `git apply --check` and `git apply` on this base: exit 0.

## 4. Test files, one at a time, both trees

Every fixture sits under pytest's `tmp_path`: `test_b181:125`, `test_s440a:47`, `test_f2_r3:90`, `test_f2_pointer_read_once:63`, `test_f2_r1:204`, `test_f2_r2:49`, `test_b35:56`. None names the main folder. Highest memory: 94 MB.

| File | HEAD | Package |
|---|---|---|
| `test_b181_dataset_single_read.py` | 11 failed, 3 passed | 14 passed |
| the same file as it was before this round | not run | 10 passed |
| `test_s440a_f2_attack2.py` | 26 passed, 2 xfailed (HEAD version) | 27 passed, 1 xfailed |
| `test_f2_r3_lookup.py` | 39 passed (HEAD version) | 39 passed |
| `test_f2_pointer_read_once.py`, first run | 1 failed, 13 passed | 1 failed, 13 passed (another case, NIT-1) |
| `test_f2_pointer_read_once.py`, second run | 14 passed | 14 passed |
| `test_f2_r1_beside_pointer.py` | 55 passed | 55 passed |
| `test_f2_r2_check_error.py` | 55 passed | 55 passed |
| `test_b35_step2_pin_default.py` (extra; neither earlier job ran it) | 87 passed | 87 passed |

The three that pass on HEAD are the open-size, digest and count refusals, which HEAD already had. The socket case that failed on SER8 passes here.

## 5. The limit's sentence (B182)

True as worded, for both callers. The callers' own `try` blocks were taken from `window_optimizer.py` and `agents/watcher_agent.py` and run with the real module and a made-up file I may not read. The programs were not started whole.

| Tree | Declared size | Optimizer | WATCHER |
|---|---|---|---|
| HEAD | right | `PermissionError` | `PermissionError` |
| HEAD | wrong | refused, exit 2 | `blocked_by=dataset_authority_p0_5` |
| Package | right | `PermissionError` | `PermissionError` |
| Package | wrong | `PermissionError` | `PermissionError` |

It leaves out what GAP-1 names.

## 6. For VM101 at the landing

Not shown green by READY's SER8 runs, by l013a's runs on this machine (on `b6f5e60`, not repeated by me) or here:

| Reason | Files (`tests/`) |
|---|---|
| Opens the live dataset or the main tree | `test_s172_phase6_p05_dataset_authority.py`, `test_step0_trse_repair.py` |
| Too large here, or not run by order | `test_discovery_boundary.py`, `test_grading_link.py`, `test_preflight_cleanup_r1_fixes.py` |
| Did not finish here; could not run on SER8 | `test_step1_b123_published_trial_config.py`, `test_hash_policy_b1_b6.py` |
| Red in both trees here (l013a), so nothing is shown; red, not run or no final result on SER8 | `test_flag_model_binding.py`, `test_step5_old_vmap_guard.py`, `test_registry_ll_register.py`, `test_loop_entry_replay.py`, `test_loop_wiring.py`, `test_practice_streams.py`, `test_why_report_flags.py`, `test_why_report_auto.py`, `test_step0_switches_item6c.py`, `test_s172_resolved_execution_set.py`, `test_s172_phase4_coordinator.py`, `test_s172_threshold_propagation.py`, `test_step1_search_record_stage1.py`, `test_seed_domain_cursor_amendment.py`, `test_chapter1_p0_corrections.py` |

These 22 come on top of the package's own three files and `docs/PROOF_CORE_LIST.md`, which the proof routine already asks for. `test_ll6_inference_bundle.py` does not name a changed path. The miner file is hand-landed and governed (`scripts/owner_land.py:87`, `scripts/gate12_parity_gate.py:179`), so the rigs need the same bytes before the next governed run.

## 7. Off is off

The package adds no setting or option. 108 of 112 comparisons (records, error classes and texts, count on and off) are identical. The four that differ are GAP-1's two and l013a NIT-1's two, all with a damaged pointer target. A direct FIFO differs too (l013a NIT-2). By a real command, `scripts/provision_dataset_fleet.py --verify-only` with a made-up pointer and no node list: healthy, wrong size, wrong count and wrong digest give the same output and exit code. An unreadable file gives the same error with other line numbers in the traceback. Unreadable plus wrong size is GAP-1.

## 8. The withdrawn test

No line rests on it: a search of both diffs and READY for its four phrases finds nothing.

## 9. Planted faults (`logs/faults.txt`)

"b181", "r3", "r2" and "s440a" are the test files of section 4. Each fault ran against b181, r3 and the `gap3` and `break1` cases of s440a. One that passed those also ran against `test_f2_r1` and r2.

| # | Fault | Caught by |
|---|---|---|
| 1-4 | each of the four refusals off | b181, one test each (section 2) |
| 5 | pointer digest from a second read | r2 |
| 6 | pointer count from a second read | r2 |
| 7 | open size by path, before the open | b181, r3 |
| 8 | open size by path, after the open | r3 |
| 9 | pointer's recorded size by path | r3 |
| 10 | pointer read cut at the claimed size | **not caught** (NIT-2) |
| 11 | pointer opened without the regular-file check | b181, r3, s440a |
| 12 | pointer counts with the count off | b181 |
| 13 | direct digest from a second read | b181 |
| 14 | direct size by path | b181, r3 |
| 15 | case 3 count from a second read | b181 |
| 16 | case 2 count from a second read | b181 |
| 17 | count off, size by path | b181 |
| 18 | count off, digest from a second read | b181 |
| 19 | case 2 recorded size by path | b181, r3 |
| 20 | case 3 recorded size by path | b181 |
| 21 | count off, only the last piece's size kept | b181 |
| 22 | count off, still counts | b181 |
| 23 | decoded as latin-1 | **not caught** (NIT-3) |

## 10. READY, sentence by sentence

True where I could check: the base, the hashes, the cited lines of the module and the new test file, the messages, the seven faults' outcomes, the eight limit outcomes, 14 and 10 passed, the scope, and the list of files that name the module (none is missing). Not checkable here: the SER8 counts, the four `cmp` runs and the 48-match count.

What is left:
- GAP-1's line in the limits: `miner/dataset_authority.py:832` (package), `scripts/provision_dataset_fleet.py:75`.
- Row B181 still says "OPEN, not built": `docs/TODO_CONSOLIDATED.md:486`.
- The runs of section 6.

## 11. The smallest part that does the job

| Hunk | Needed | Why |
|---|---|---|
| `_sha256_bytes`, `_count_records_bytes` | yes | digest and count from bytes already read |
| `_read_direct_identity` | yes | the one read |
| `_SizedRead` | yes, for count off | keeps streaming there; reading it all would also be correct, with more memory |
| Pointer route: size from the open file, one read | yes | the size came from the path |
| Case 2 and case 3 use the one read | yes | the fault itself |
| `test_s440a` GAP-3 change | yes | a strict expected failure that now passes would be red |
| `test_f2_r3` renumbering and two moved injections | yes | the path size probes are gone |
| `test_b181`, the ten earlier cases | yes | the only proof of the repair |
| `test_b181`, this round: `[different_size]`, exact text, three refusal tests | yes | each is the only one red for its check |
| `test_b181`, this round: `[same_size]` | no | nothing in my list needs it; harmless |

## How it was run

Two trees from `git archive HEAD` in one temporary folder: code, tests, JSON and shell files, without `docs/`. I first left the shell files out, which made `test_b35` red in both trees; with them it is green, and the logs kept are the second run. `test_s440a` needs one old commit, so its run could read this worktree's git folder. One test process at a time, in the foreground. No memory stop. All trees and scratch folders are removed.
