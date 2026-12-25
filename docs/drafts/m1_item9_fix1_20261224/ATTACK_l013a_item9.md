STOPPED-MEMORY: `tests/test_discovery_boundary.py`, in the HEAD tree and in the package tree. My own guard killed it at 3 GB (peaks 3,783 and 3,421 MB). Both had finished their gates and were in the mutant part. Not rerun.

# Attack l013a on item 9 (cx-lb09, row B181): one read of the dataset file

**BREAK 0, GAP 1, NIT 2. READY FOR GEMINI: yes** (hand the reviewer the three points below with it)

Base: `b6f5e60f32ebf1e0a4fb5e0bbe83dd460153a2a5`, checked first. Input hashes: `sha256sum -c --quiet SHA256SUMS_lead` exit 0, no output. Nothing here measures hit rate.

## Prior record

Searches (this worktree):

```
grep -rnE "B181|per.swap|retrain_swap" docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange
grep -rn "beside_pointer_status\|refused_as_manifest" --include=*.py .     (code outside tests and docs)
grep -rlE "dataset_authority" tests --include=*.py
```

`docs/TB_RULING_REQUEST_*` is covered by the `TB_RULING_*` pattern. I looked at the first 20 lines of the first search and opened the rows and limits cited here, not every hit.

| Item | Label |
|---|---|
| The fault: size, digest and count from different reads | ALREADY RECORDED: `docs/TODO_CONSOLIDATED.md:451` (B181) |
| Stale path size on the pointer route | ALREADY RECORDED: F2 limits L7, L8, `docs/exchange/to_beta/X-F2-POINTER-READ_R1_ALPHA_REVIEW_REQUEST_pointer_read_once.md:65-66` |
| A directly named FIFO blocks at the open | ALREADY RECORDED: F2 limit L6, same file `:64`. Refusing it would be CHANGES A RULING; not built |
| GAP-1, NIT-1 and NIT-2 below | NEW |

Not searched: the host, the SER8 archives, the private repository, the live ruling file, the design and check files the brief names (`CHECK_s663a.md` and others).

## 1. The package

`git apply --check` and `git apply` both exit 0 on a `git archive HEAD` tree. Four files:

| File | Hand-landed |
|---|---|
| `miner/dataset_authority.py` (sha256 after: `28f63220...fc80`, as READY says) | **yes** (`miner/`) |
| `tests/test_b181_dataset_single_read.py` (new) | no |
| `tests/attack_s440a/test_s440a_f2_attack2.py` | no |
| `tests/test_f2_r3_lookup.py` | no |

The miner file is governed (`scripts/gate12_parity_gate.py:179`), so the landed bytes must reach all three rigs before the next governed GPU run.

## 2. What "partly" means here

All the code the brief asks for is built. What was missing was evidence: Codex could not start any test (its memory wrapper failed), so READY has no red or green counts.

| Asked, not delivered | Safe to land without it? |
|---|---|
| Red-before and green-after counts | Supplied here, section 5 |
| Byte comparison of records against HEAD | Supplied here, section 3 |
| Runs of the test files that import the module | Supplied here except the files listed as left out in section 5 |
| Refusal of a directly named FIFO (9-3) | Yes; ordered left out |
| `todo_row.txt`, `logs/` | Yes; the launcher note's shorter output list replaces them |

All seven tests the brief lists are present, including both entry points of test 6 and both cases of test 7.

## 3. Is an ordinary dataset's record the same, byte for byte?

**Yes.** `compare_records_item9.py` wrote one synthetic fixture folder and serialized every record in both trees with clock and node pinned: 90 lines per tree, count on and count off. These are identical: the alias; a version with its own pointer; a version with no pointer; a version beside another version's pointer; an unrelated file; the unpublished alias; CRLF text; empty, non-array and bad UTF-8 files; and pointers with a wrong count, wrong size, or malformed size or count.

Every difference found (8 of the 90 lines, plus the FIFO case tested separately):

| Case | HEAD | Package |
|---|---|---|
| The pointer names a file that cannot be opened **and** its manifest size is wrong; run given another version beside it | record says `beside_pointer_status: refused_as_manifest` | record says `check_error` (GAP-1) |
| Same, run given the alias | `DatasetIdentityError` | `PermissionError` (GAP-1) |
| The pointer names a directory or a FIFO, run given the alias | `DatasetIdentityError`, "size" text | `DatasetIdentityError`, "is a directory" / "is a FIFO" text (NIT-1) |
| A FIFO named directly, with a writer | needs two writers; records `size_bytes: 0` | one writer; records the real size (NIT-2) |
| The file changes during the resolve | mixed record | one read's record, or a refusal: the repair |

## 4. CHANGES A RULING

One point, 9-3 (refuse a directly named FIFO, owner-accepted limit L6). It is left out: `_read_direct_identity` uses a plain blocking `open`, and my FIFO test shows the call still waits at the open.

## 5. Tests

**Mine**, `test_l013a_item9.py`, 34 cases: package 34 passed; HEAD 31 passed, 3 failed. The three reds on HEAD are the fault itself (a replacement between reads; a target that grows after the size check, count on and off).

It covers sizes around the 1 MiB read chunk; error class and text for ten kinds of bad content, compared with `count_records`; name-digest refusal before the count; directory, missing and unreadable files; a replacement at each open and size probe in turn; a target that grows after the size probe; and the FIFO limit.

**The build's own new file**, `test_b181_dataset_single_read.py`: plain tree 10 failed, package 10 passed. GAP-3 in `test_s440a_f2_attack2.py`: strict expected failure on HEAD, ordinary pass with the package. (`test_s440a` needs one old commit from git, so I gave the tree a read-only pointer to this worktree's git folder; the byte-identity cases ran and were not skipped.)

**Existing test files that import the module**, one at a time, both trees. Files red only with the package: **none** among the files that ran to the end. `test_discovery_boundary.py` was stopped for memory; its results up to that point were the same in both trees apart from folder names. `test_step1_b123_published_trial_config.py` did not finish in 400 s in either tree; no failure had appeared by then.

| File | HEAD | Package |
|---|---|---|
| `test_s440a_f2_attack2` | 26 passed, 2 xfailed | 27 passed, 1 xfailed (GAP-3 now ordinary) |
| `test_s433a_f2_attack` | 25 passed | 25 passed |
| `test_f2_pointer_read_once` | 14 passed | 14 passed |
| `test_f2_r1_beside_pointer` | 55 passed | 55 passed |
| `test_f2_r2_check_error` | 55 passed | 55 passed |
| `test_f2_r3_lookup` | 39 passed (HEAD version) | 39 passed (retargeted version) |
| `test_u1_attack_s476a` | 113 passed, 2 xfailed | 113 passed, 2 xfailed |
| `test_u1_attack_s483a` | 29 passed | 29 passed |
| `test_u1_attack_s489a` | 71 passed | 71 passed |
| `test_u1_dataset_publication` | 52 passed | 52 passed |
| `test_dataset_histories` | 60 passed | 60 passed |
| `test_staged_label_attack_s526a` | 17 passed, 3 xfailed, 54 subtests passed | 17 passed, 3 xfailed, 54 subtests passed |
| `test_make_run_cut` | 2 passed | 2 passed |
| `test_watcher_fixes_r14_r15_r17_b21` | 33 passed | 33 passed |
| `test_watcher_applied_record` | 2 failed, 29 passed, 13 skipped | 2 failed, 29 passed, 13 skipped |
| `test_registry_ll_register` | 1 failed, 8 passed | 1 failed, 8 passed |
| `test_loop_entry_replay` | 12 failed | 12 failed |
| `test_loop_wiring` | 6 failed, 4 passed | 6 failed, 4 passed |
| `test_stage_release_k3` | 13 passed | 13 passed |
| `test_b94_held_sidecar` | 86 passed | 86 passed |
| `test_u5a_attack_s520a` | 18 passed, 3 skipped, 1316 subtests passed | 18 passed, 3 skipped, 1316 subtests passed |
| `test_practice_streams` | 2 failed, 31 passed | 2 failed, 31 passed |
| `test_step1_b123_d4_s424a_ofd` | 33 passed | 33 passed |
| `test_flag_model_binding` | 6 failed, 54 passed | 6 failed, 54 passed |
| `test_step5_old_vmap_guard` | 2 failed, 31 passed | 2 failed, 31 passed |
| `test_hash_policy_b1_b6` | time limit, not finished | time limit, not finished |
| `test_why_report_flags` | 1 failed, 27 passed, 4 errors | 1 failed, 27 passed, 4 errors |
| `test_watcher_b109_loopback` | 219 passed | 219 passed |
| `test_seal_damaged_b133` | 2 failed, 54 passed | 2 failed, 54 passed |
| `test_step1_b123_published_trial_config` | time limit, not finished | time limit, not finished |
| `test_step0_switches_item6c` | FAIL | FAIL |
| `test_s172_resolved_execution_set` | RESULT: FAIL | RESULT: FAIL |
| `test_preflight_cleanup_r1_fixes` | FAIL | FAIL |
| `test_s172_phase4_coordinator` | exit 1 | exit 1 |
| `test_s172_threshold_propagation` | exit 1 | exit 1 |
| `test_step1_search_record_stage1` | FAIL | FAIL |
| `test_seed_domain_cursor_amendment` | FAIL — seed-domain cursor amendment red | FAIL — seed-domain cursor amendment red |
| `test_chapter1_p0_corrections` | FAIL | FAIL |
| `test_pwc_backup_stage3` | VERIFICATION test_pwc_backup_stage3 COMPLETE | VERIFICATION test_pwc_backup_stage3 COMPLETE |
| `test_discovery_boundary` | STOPPED-MEMORY | STOPPED-MEMORY |
| `test_hash_policy_b1_b6::test_B6_step6_inputs` | 1 passed | 1 passed |
| `test_hash_policy_b1_b6::test_ENC_text_mode_parity` | 1 failed | 1 failed |
| `test_hash_policy_b1_b6::test_W3_missing_checkpoint` | 1 failed | 1 failed |
| `test_hash_policy_b1_b6::test_W4_retire_on_refusal` | 1 passed | 1 passed |
| `test_hash_policy_b1_b6::test_B5_postload_swap` | 1 passed | 1 passed |
| `test_why_report_auto` | FAIL (15/24 gates, 0 skipped, 13/21 mutants killed) | FAIL (15/24 gates, 0 skipped, 13/21 mutants killed) |

Left out:
- `tests/test_grading_link.py` and `tests/test_ll6_inference_bundle.py`: by order (killed at 4 GB today).
- `tests/test_s172_phase6_p05_dataset_authority.py`: opens the live dataset; for the owner's landing proof.
- `tests/test_step0_trse_repair.py`: it observes the live tree (`:51`), which this job may not read.
- Helpers, probes and fixtures that are not test files (`tests/phase6/*`, `tests/attack_s332a/*`, `tests/attack_s418a/*`, `tests/fixtures/*`, `tests/b123_d4_*`, `tests/capture_run4_*`, `tests/run4_prelaunch_*`).

A file red in both trees proves nothing about this package. Several need a full git checkout or the live machine's name and disk, which this setup lacks; the landing proof covers them in a clone. `test_hash_policy_b1_b6.py` passed the time limit as a whole, so its last tests were run one by one; `test_registry_ll_register.py` ran a second time with read-only git access, and the table shows that run.

## 6. Findings

**GAP-1. A recorded status word changes in one damaged case, and READY does not say so.** When the pointer names a file that cannot be opened and the manifest's size is also wrong, HEAD noticed the size first; the package opens first. With an explicit version the record's `beside_pointer_status` goes from `refused_as_manifest` to `check_error`; through the alias the error goes from `DatasetIdentityError` to a raw `PermissionError`, which code catching `DatasetAuthorityError` will not catch. This follows from build choice 9-5 (size from the open), fits the F2 rule "a check that could not run is `check_error`", and `identity_key()` is unchanged. No code outside the module reads the status word. Ask: one line in READY's limits; no code change.

**NIT-1.** The refusal text differs when the pointer names a directory or FIFO; the class is the same and the new text is clearer.

**NIT-2.** A directly named FIFO that does get a writer now records its true size. L6 itself is unchanged.

## 7. Existing tests that were changed

Each is a retarget, not a weaker test. The two injections on removed path-size calls moved to the explicit open and to the size probe on the checked open, with the same verdicts and a required hit. GAP-3's assertion is stronger: it now requires the exact manifest digest and size.
