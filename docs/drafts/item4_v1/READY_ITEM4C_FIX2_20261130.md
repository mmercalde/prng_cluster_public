# READY · item 4c fix 2 (s12s, 2026-11-30) · answers Beta X-ITEM4C R1 Q2 and Q4

## Prior record

**Searches run** (read only, main tree `/home/michael/distributed_prng_analysis`, `/bin/grep` so `.json` is not skipped):

| # | Command (scope: `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/ docs/drafts/item4_v1/`) | Hits |
|---|---|---|
| S1 | `/bin/grep -rlniE "publish.*Phase 6\|Phase 6.*publish\|step3_result"` | `docs/exchange/from_beta/X-ITEM4C_R1_BETA_REVIEW.md` only |
| S2 | `/bin/grep -rlniE "\.ready.*(before\|invalidat)\|invalidat.*\.ready\|mixed cache\|partial.*copy"` | X-ITEM4C R1 review; `docs/exchange/LEDGER.md:95` (ledger row); `X-PWC-SHUTDOWN_R3_BETA_REVIEW.md:39` (other subject: PWC backup export, not the Step 3 ramdisk) |
| S3 | `/bin/grep -rlniE "X-ITEM4C"` | the R1 review, our R1 request, `LEDGER.md:95` |
| S4 | `/bin/grep -niE "item 4c\|4c" docs/TODO_CONSOLIDATED.md` | `:39` (item 4 row: 4c lands before the first counted on run), `:40` (compare-child failure: strict at landing, option 2 later), `:41` (grading link, label-history hashing is item 4c) |
| S5 | `/bin/grep -nE "\bN-1\b\|\bN-3\b\|TG-1\|TG-4"` in `docs/drafts/item4_v1/*.md` and our R1 request | request `:100-103`, `:188`, `:251-282` (open notes N-1..N-4, TG-1..TG-4) |
| S6 | `ls logs/e2e_session/ \| grep -i 4c` | `OWNER_RULING_item4c_and_offon_20261129.txt`, `OWNER_RULING_item4c_compare_failure_20261130.txt`, `relay_item4c_R1_20261130.log` |

**Documents that already decide or record the subject**

- `docs/exchange/from_beta/X-ITEM4C_R1_BETA_REVIEW.md` Q2, Q4, findings 2 and 3: the two LIVE objections this fix answers.
- `docs/exchange/to_beta/X-ITEM4C_R1_ALPHA_REVIEW_REQUEST_code.md:263-265` (open note 5): "Remote `.ready` removal is best effort (`|| true`) ... a later off run may still trust a remote dir by name." Fix 2 closes this note for on-mode copy failures.
- `logs/e2e_session/OWNER_RULING_item4c_compare_failure_20261130.txt:1-3`: the strict compare rule. Kept unchanged (G2.compare_* gates green, below).
- `logs/e2e_session/OWNER_RULING_item4c_and_offon_20261129.txt:1`: 4c lands before the first counted on run. `docs/TODO_CONSOLIDATED.md:39,40,47`.

**Labels**

| Item | Label |
|---|---|
| F2: publish the Step 3 record only after Phase 6 passes, atomically, with the successful exit and artifact digests | ALREADY RECORDED (Beta R1 Q2, finding 2). This is its build |
| F3: drop `.ready` before touching either history, local and remote; skip a remote whose drop fails | ALREADY RECORDED (Beta R1 Q4, finding 3; our request open note 5). This is its build |
| Step 5 on refuses a record without `step3_result.status = validated` | NEW (how this build answers Beta's "so a separately started Step 5 can tell") |
| The before-counted-run items (draft TODO block below) | ALREADY RECORDED (Beta R1 Q5, finding 4; request `:245-282`; TODO `:39-47`). Not built here |
| Nothing here changes a ruling | — |

**Not searched:** the host outside this repo, ser8 archives, the private repository, project files that are not in the repository, rigs (no ssh, by rule).

## 1. What was copied first

The 8 files in `/home/michael/tfm_worktrees/_land_item4c_v1/FILES.txt`, copied byte for byte onto `d1dfa3f`. All 8 sha256 values matched the source folder and the R1 request landing list (`X-ITEM4C_R1_ALPHA_REVIEW_REQUEST_code.md:328-337`). Fix 1 and the port are therefore the base for fix 2.

## 2. F2 · Phase 5 published the record before Phase 6 validated (Beta Q2, finding 2)

**Change**

- `run_step3_full_scoring.sh:620-636`: Phase 5 writes the record as `survivors_with_scores.step2_binding.json.pending`. It also records `results_dir` and `scoring_jobs_sha256`, the sha256 of the job bytes it read (`:513-515`).
- `run_step3_full_scoring.sh:679-682,721-727`: the Phase 6 exit code is captured. If Phase 6 fails under on, the pending file is removed, one ERROR line is printed, and the script exits with Phase 6's own code. Under off the exit code and output are the same as before.
- `run_step3_full_scoring.sh:729-748`: under on, after Phase 6 passes, `publish_step3_record` runs. If it fails, the pending file is removed and the script exits 1.
- `run_step3_full_scoring.sh:83-86`: the pre-scan at the top of a real on run also removes a leftover `.pending`. The record itself was already removed there by fix 1.
- `utils/step2_config.py:645-704`: `pending_path_for` and `publish_step3_record` do the following:
  1. Read the pending record and check that the scored file still hashes to its `aggregate_sha256`.
  2. Add `step3_result`: `status: "validated"`, `validator`, `aggregate_file` and `record_file` (absolute paths), `aggregate_sha256`, `results_dir`, `scoring_jobs_sha256`, both history sha256 values, and `pin_digest`.
  3. Write `.<record>.tmp.<pid>` in the same directory, fsync it, and `os.replace` it onto the record name.

  A failure before the rename publishes nothing. After the rename, a pending file that cannot be removed is ignored: Step 5 never reads it, and the next on run removes it.
- `utils/step2_config.py:822-829` (`check_step3_handoff`, Step 5 on only): refuses a record whose `step3_result.status` is not `validated`, or whose `step3_result.aggregate_sha256` differs from the record's. This is how a separately started Step 5 tells whether Step 3 exited successfully.
- Old pair: fix 1's top-of-run removal is unchanged. A failed Phase 6 leaves no record, so Step 5 on refuses both the new failed aggregate and any old pair ("binding record ... missing").

**New gates** (`tests/test_item4c_history_binding.py:735-985`, `sc_p6`)

| Gate | What it does | Fix 2 | Fix 1 (`F.` row) | d1dfa3f (`B.` row) |
|---|---|---|---|---|
| `G2.phase6_refusal_publishes_no_record` | Old good pair in the run dir. Real on shell run. The coordinator stub (`COORD_ERRROW`, `:741-757`) runs the real worker, then turns the row Phase 5 will put first into a worker error row (features `{}`, an `error` key, seed, score and stamps kept; the `full_scoring_worker.py:526-528` shape). Needs: Phase 5 passed, Phase 6 refused, rc != 0, no record and no `.pending`, and the default Step 5 on handoff refuses with "binding record" | PASS | red: record present, **Step 5 rc 0, wrote models** (Beta's finding reproduced) | red |
| `G2.record_published_validated_with_paths` | Good on run. The record has `step3_result` with status validated, absolute paths, `aggregate_sha256` = sha256 of the scored file, `scoring_jobs_sha256` = sha256 of `scoring_jobs.json`, both history hashes, no stray temp or pending file, and the "published after Phase 6" line | PASS | red (no `step3_result`) | red |
| `G2.step5_refuses_unvalidated_record` | The same record with `step3_result` removed (a record written before Phase 6, the fix-1 shape) beside the scored file. Step 5 on must refuse with "not validated" and write nothing | PASS | red (Step 5 rc 0, trained) | red |
| `G2.publish_rename_failure_leaves_no_record` | Unit test: `os.replace` stubbed to raise. Needs: the error is raised, no record, the pending file kept, and the dir holds only the scored file and the pending file (no temp file left) | PASS | red (function absent) | red |

**Mutants** (`tests/test_item4c_history_binding.py:1450-1468`), all KILLED in the final run:

| Mutant | Killed by |
|---|---|
| `CM_p5_publishes_record`: Phase 5 writes the real record name | `G2.phase6_refusal_publishes_no_record` |
| `CM_publish_ignores_p6_rc`: publishes after a failed Phase 6 | `G2.phase6_refusal_publishes_no_record` |
| `CM_publish_no_status` | `G2.record_published_validated_with_paths` |
| `CM_s5_no_validated_check` | `G2.step5_refuses_unvalidated_record` (Step 5 rc 0, trained) |
| `CM_publish_not_atomic`: writes the record name directly | `G2.publish_rename_failure_leaves_no_record` |

## 3. F3 · a failed on history copy left `.ready` over a mixed cache (Beta Q4, finding 3)

**Change**

- `run_step3_full_scoring.sh:293-304` (localhost): `rm -f $RAMDISK_DIR/.ready` now runs **before** the two `cp` commands. If the removal fails, the run stops with exit 3 ("cannot remove") and nothing is copied. A copy that then fails still exits 3, and no `.ready` is left, so the next preload (off included) reloads the default files.
- `run_step3_full_scoring.sh:350-363` (each remote): `ssh node "rm -f $RAMDISK_DIR/.ready"` runs **before** the history `scp`. If it fails, the shell prints a WARNING ("cannot remove ... no history copied there"), copies no history there, and leaves the node out of dispatch. A failed history scp after that is reported as before. The old best-effort `|| true` removal after the copy (request open note 5) is gone.
- `ramdisk_preload.sh` is unchanged.

**New gates** (`sc_cache`, `tests/test_item4c_history_binding.py:835-895`). The remote is simulated without ssh. `SSH_EXEC_STUB` runs only commands that name the run's private ramdisk stand-in, on `stubroot/<host>/_ramdisk`. `SCP_EXEC_STUB` copies the sources in order and can fail part way through (`:762-792`). Nothing is written under `/dev/shm` (`Z.dev_shm_prng_unchanged` PASS).

| Gate | Setup → check | Fix 2 | Fix 1 (`F.` row) | d1dfa3f |
|---|---|---|---|---|
| `G1.partial_local_copy_then_off_gets_defaults` | Warm local cache with the default bytes and `.ready`; CLI histories with other bytes under the default basenames; the cache's holdout file read-only. The on run copies train, fails on holdout and exits 3. Then an off `--dry-run` with the real preload. The bytes at the paths named by the off jobs must equal the defaults, and the preload must not say "Already loaded" | PASS | red: "Already loaded" True, **train = the alternate bytes** (Beta's finding reproduced) | red |
| `G1.remote_history_fail_then_off_gets_defaults` | Warm local and remote caches. The history scp to stubnode lands train, then fails on holdout. Then the off preload. stubnode is left out, and the off job paths on stubnode must give the default bytes | PASS | red: train = the alternate bytes on stubnode | red |
| `G1.remote_invalidation_fail_skips_node` | The ssh `rm -f .ready` on stubnode fails (rc 255). stubnode must be left out with the "cannot remove" warning, get no history scp, keep its cache bytes, and the off preload must give the defaults | PASS | red: node kept, history copied, cache changed | red |

**Mutants** (`:1469-1490`), all KILLED:

| Mutant | Killed by |
|---|---|
| `CM_local_sentinel_after_copy` (the fix-1 order) | `G1.partial_local_copy_then_off_gets_defaults` |
| `CM_remote_sentinel_after_copy` (the fix-1 order with `|| true`) | `G1.remote_history_fail_then_off_gets_defaults` |
| `CM_remote_inval_fail_ignored` | `G1.remote_invalidation_fail_skips_node` |

**Existing gate whose setup changed:** `G1.localhost_copy_fail_stops` (`:540-547`). It made both the cache dir and its files read-only. With the sentinel now removed first, a read-only dir stops the run one step earlier, at "cannot remove", and that case is still gated by `G1.sentinel_not_removable_stops`. The gate now makes only the files read-only (`lock_ramdisk(..., "files_ro")`, `:270-278`), so the copy failure is still what it tests. Its mutant `CM_shell_copy_fail_ignored` is still KILLED.

## 4. Helpers changed so other suites follow the new order

- `tests/test_item4b_input_binding.py:344-346,354,371-387`: `run_aggregate` runs the shell's Phase 5 heredoc. Under on, for a shell that has `PUBLISH_EOF`, it then runs `VALIDATE_EOF` and `PUBLISH_EOF` in order and removes `.pending` if either fails, the same as the shell. A shell without `PUBLISH_EOF` (fix 1, d1dfa3f) runs as before. The 4b and 4c gates that read the record from an aggregate-only run therefore read a record published after Phase 6.
- `tests/test_item4_step2_reach.py:725-726`: its hand-written Step 3 record now carries `step3_result` (status validated), as the real Step 3 writes it.
- `tests/test_item4c_history_binding.py`:
  - `--fix1-src DIR` (`:1229-1232`) with the `P2.` check and the `F.` rows (`:1292-1307`).
  - The three fix-1 mutants `CM_shell_record_after_preload_*` now match the pre-scan block with the new `.pending` line (`:1419-1424`).

## 5. Runs (final bytes; every lane is its own fresh clone of main at d1dfa3f with the 8 files copied in; CPU only; TMPDIR on the big disk)

| Suite | Lane | Result | Log (`docs/drafts/item4_v1/item4c_fix2_logs/`) |
|---|---|---|---|
| `tests/test_item4c_history_binding.py --baseline-rev d1dfa3f --prefix-src …/20261129-200945-s12m_item4c --fix1-src …/_land_item4c_v1` | R_4c (own clone) | **gates 62/62; red rows 47/47 (35 B at d1dfa3f, 5 R before fix 1, 7 F on fix 1); mutants 43/43; RC 0**; `Z.no_py_under_data` PASS | `R_item4c_history_binding.txt`, `R_item4c_results_json.txt` |
| `tests/test_item4b_input_binding.py` | R_4b (own clone) | gates 34/34, mutants 30/30, RC 0; `Z.no_py_under_data` PASS | `R_item4b_input_binding.txt` |
| `tests/test_item4_step2_reach.py` | R_C | 80/80, RC 0 | `R_C_test_item4_step2_reach.txt` |
| `tests/test_step2_worker_c2.py` | R_C | 10/10 gates, 10/10 mutants, RC 0 | `R_C_test_step2_worker_c2.txt` |
| `tests/test_step2_launcher_c1.py` | R_C | 18/18 cases, 14/14 mutants, RC 0 | `R_C_test_step2_launcher_c1.txt` |
| `scripts/diagnostics/e2e_step3_selftest.py` | R_C | 18/18 (H3 parity with the launcher's AGGREGATE_EOF, H6 Phase 6 floor), RC 0 | `R_C_e2e_step3_selftest.txt` |
| `tests/test_grading_link.py` (gates; it calls `prediction_generator` → `utils/step2_config`) | R_D | 62 passed, 0 failed, RC 0 | `R_D_test_grading_link.txt` |

**7 of 7 suites green.** Each log header has HEAD `d1dfa3f…` and the 8 sha256 values below. 4b, 4c and the R_C chain ran side by side, 3 lanes at most. Grading link started when 4b ended.

Not run:
- The walk-forward (the lead runs it).
- `tests/test_e2e_vote_harness.py`: it names the shell only in a comment (`:11`) and imports no changed file.

Log sha256:

```
5ea57edb09e0f5f91fd4dd3abb59a7dfc896302382bd532698373902a65f2afd  R_C_test_item4_step2_reach.txt
af571ba6c270406923ced80a38250338f7f3ad19931a151541bd7d17eaa6a6f7  R_C_test_step2_worker_c2.txt
d62955f5a58d88199341d71142c2294b6eb0267185fc23fb92ca6f13c533eea7  R_C_test_step2_launcher_c1.txt
4a5313e7b70626236ce87b2b6b6b81d024ebfa5540ac94b19f6a21ce79e9bb2c  R_C_e2e_step3_selftest.txt
0b5739fe5d26121faab2d864d06303984c6892a08c606465f53c25b2d936795b  R_D_test_grading_link.txt
8f66dcde04c044356087240e6ad2dfd588085bc96d35a024b933f029fc17826e  R_item4b_input_binding.txt
a70b77d626f6e1423b911e9983bdb5229e918a8a5e8023aff723a0af965f1bda  R_item4c_history_binding.txt
567e496d626de4bf432da0380039bc6eb9de727082b00ebf4ff8bee1a5158e5a  R_item4c_results_json.txt
5e8188441e99e5925b93b4eb960f3bd704b7dec7d8310c7adfee591509c5ffb3  run1_A_item4c_history_binding_PENDING3.txt
```

**Red along the way:**

1. **Run 1 of the 4c suite: RC 1.** Gates were 62/62 and mutants 40/43. Three fix-1 mutants (`CM_shell_record_after_preload_*`) were PENDING: their match text no longer appeared exactly once, because I added the `.pending` line to the pre-scan block. This was a test-text fault in my edit, not a code fault, so it is not a code regression on fix 1. Fixed (§4); 43/43 in the final run. Log: `run1_A_item4c_history_binding_PENDING3.txt`.
2. In run 1, `CM_s5_no_validated_check` was killed only by a crash its own half-edit caused (`AttributeError`), not by Step 5 accepting the record. I widened it to disable the whole condition. In the final run it is killed because Step 5 trains (rc 0).
3. **Two 4c reruns were stopped by me before they finished:**
   - A2: to fix the mutant in item 2.
   - A3: to make the post-rename pending removal non-fatal (§2).

   Their partial logs stay in the lane folder only.
4. The first-round 4b, R_C-chain and grading-link runs were on bytes before that last `utils/step2_config.py` edit. They were all green but are superseded by the R_ runs above.
5. In the 4b suite, `M.CM_s5_no_pin_check_stale` is killed with the text "binding record ... is missing", not "pin digest". This is not new: the same line appears in the s12p 4c and fix-1 proof logs (`…/s12p_4cport/docs/drafts/item4_v1/item4c_logs/item4b.txt`, `item4c_fix1_logs/item4b.txt`).

## 6. Open points, stated plainly

- **Choices I made inside Beta's ask** (lead or owner may want another shape):
  - The field name `step3_result` and its contents.
  - Step 5 on now requires that field. Any 4c record written by fix-1 code is refused. 4c is not landed, so no production record exists; UNVERIFIED for scratch copies elsewhere.
  - The pending name `<record>.pending` and the temp name `.<record>.tmp.<pid>`, both in the record's directory.
  - A remote whose `.ready` cannot be removed is left out of dispatch, as Beta asked.

  None changes off behaviour or a ruling.
- **Not gated:**
  - A SIGKILL between Phase 5 and publish. By reading the code it leaves a `.pending` and no record, so Step 5 refuses (this is TG-1's class).
  - The case where the pending file cannot be removed after the rename (now ignored by design).
- **`ramdisk_preload.sh` still trusts names and `.ready`.** Fix 2 makes sure an on copy never leaves `.ready` over files it changed. A cache changed some other way is outside this fix.
- **Real ssh, scp and rigs: UNAVAILABLE.** The remote gates use exec stubs. Real `ssh … rm -f` returns 0 when the file is absent and 255 when ssh fails; the stub models the 255 case. The F2 gate's error row is constructed, as in Beta's probe.
- **Yardstick:** these gates are plumbing checks: they make sure off and on runs read the bytes they claim to read. Whether on beats off is a hit-rate question for item 7's paired walk-forward on unseen draws against `k/1000`. Nothing here measures it.

## 7. Draft TODO block for the lead (Beta R1 before-counted-run items; NOT built here)

```
| — / 3 | Item 4c follow-ups before the first COUNTED --step2-apply on run (Beta X-ITEM4C R1 Q5, finding 4; request :245-282) | NOT BUILT |
|   a. F4 cutoff reconciliation: set the positional train and label cutoff from the exact Step 3 histories (the files named by the 4c digests and the declared origin) and reconcile it with Step 5's reported boundaries (--lottery-data count, --holdout-draws) and W2's seal; W2 must refuse a recorded train count that is not the bound file's (Beta finding 4: 29 accepted for a 30-draw file). Carried by item 7's run record. |
|   b. Frozen run scope: Step 3 output + binding record, pin, Step 5 study and model outputs, Step 6 inputs and seal in one isolated run dir with demonstrated write control, or identity checked on the bytes each step loads (single-writer; TODO:45 re-read class; ATTACK1 T-5, ATTACK2 N-2). |
|   c. Study reuse: fresh per-arm, per-origin Optuna studies for the first off/on comparison, or proof a resumed study belongs to the same input and cutoff (the 4c digests are recorded after the data fingerprint is computed). Any compared child and selected checkpoint carry the same input identity and cutoff. |
|   d. N-1: catch the ijson IncompleteJSONError at the Step 5 item-4 check so a truncated scored file gives the [item 4] refusal line, not a traceback (fails closed today). |
|   e. TG-1..TG-4: SIGKILL a real on Step 3 between record removal and publish; symlink / relative --survivors and --step3-binding; truncated scored file into Step 5 (N-1); run the three non-LightGBM compare children for real. (Beta's late-validation and cross-mode cases are now gated by fix 2.) |
|   f. Real remote use: confirm deployed worker/helper bytes and a good pull on the intended hosts, with evidence for any localhost retry. |
|   g. Counted comparison: the same eligible unseen targets and the actual distinct k for each pool; on/off hits measured against k/1000 in item 7. Live grading still needs the outcome-known log writer and grade-before-release. |
|   h. Beta finding 1 (records): the next request cites OWNER_RULING_e2e_Q1_20261123.txt, OWNER_RULING_W2_step6_survivor_source_20261127.txt, OWNER_RULING_architecture_reference_20261128.txt. |
| Compare-failure option 2 stays as recorded (TODO:40). |
```

## 8. Landing list (vs d1dfa3f)

| File | vs d1dfa3f | vs fix 1 (`_land_item4c_v1`) | sha256 |
|---|---|---|---|
| `full_scoring_worker.py` | modified | same | `4de76488600446ec880c60c793d28e7858e781a74b91ab86078acf6921ca3c9c` |
| `generate_step3_scoring_jobs.py` | modified | same | `c8ac82ddafb8c7cf336c23d3ddbf0fe9ecb480973c7062c4b7ab830290871e72` |
| `meta_prediction_optimizer_anti_overfit.py` | modified | same | `e4e14a809178aab7db09fd4aa7888417c5afbe609a0dd0378061748b0a779d70` |
| `run_step3_full_scoring.sh` | modified | **changed** | `cf98031d6a9ab0416cd5d1f3f32d6797c326aa94df1128db79bc6fccd51b5be4` |
| `tests/test_item4b_input_binding.py` | modified | **changed** | `5acbd44c4ef98e24ff6eafe679b9ebfc1636ed33212a5abd418cd58d2267d5eb` |
| `tests/test_item4c_history_binding.py` | new | **changed** | `cf0a85c968e76448d38f614c5d93313a22b78fcd971cd962e2448ed3f34d2098` |
| `tests/test_item4_step2_reach.py` | modified | **changed** | `fc5c01c0e7bfb262b6d3a355b9e7ec6d81e260175a92be8172b78e3f90a8d81c` |
| `utils/step2_config.py` | modified | **changed** | `4ed803d563ee570798e0b7a064efe71d7c8a4f8c4b66a87e746ee1d1503ca159` |

Plus this report and `docs/drafts/item4_v1/item4c_fix2_logs/` (9 .txt files, sha256 in §5). None of the files is in the owner-by-hand set.

FILES.txt-style list:

```
./run_step3_full_scoring.sh
./tests/test_item4b_input_binding.py
./tests/test_item4_step2_reach.py
./tests/test_item4c_history_binding.py
./full_scoring_worker.py
./generate_step3_scoring_jobs.py
./meta_prediction_optimizer_anti_overfit.py
./utils/step2_config.py
./docs/drafts/item4_v1/READY_ITEM4C_FIX2_20261130.md
./docs/drafts/item4_v1/item4c_fix2_logs/
```

Hygiene:
- Nothing committed or pushed. No pipeline, WATCHER, relay, GPU or ssh. No write to the main tree or another worktree.
- `/dev/shm` untouched (gate `Z.dev_shm_prng_unchanged` PASS).
- The lane clones' `data/` dirs (selftest and grading-link outputs, 0 `.py` files) were moved to `/home/michael/agent_lanes_20261130/s12s/data_moved/`.
- This worktree has no `data/`.
- Lane clones and raw logs stay under `/home/michael/agent_lanes_20261130/s12s/`.
