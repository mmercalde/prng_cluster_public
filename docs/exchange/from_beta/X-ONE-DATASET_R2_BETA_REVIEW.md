# X-ONE-DATASET · Team Beta review · Round 2

2026-12-12 PST. Before commit. Base `b7a0bc0feaae55b76b3cebc31fdb1d6dbdfc4e3e`. Reviewed the s300a package at `/home/michael/tfm_worktrees/onedata-20261212`.

Inbox tree `git status --porcelain` at intake

```text
?? docs/exchange/to_beta/X-ONE-DATASET_R2_ALPHA_REPLY_history_builder_and_step3_guard.md
```

Staged tree `git status --porcelain` at intake

```text
 M agents/watcher_loop.py
 M run_step3_full_scoring.sh
 M scripts_coordinator.py
 M tests/test_item4b_input_binding.py
 M tests/test_s50c_c5_c1.py
 M tests/test_step23_runtree_endpoints_proof.py
?? docs/drafts/one_dataset_b2_20261210/
?? docs/exchange/to_beta/X-ONE-DATASET_R2_ALPHA_REPLY_history_builder_and_step3_guard.md
?? tests/attack_s293a/
?? tests/attack_s299a/
?? tests/test_dataset_histories.py
?? tests/test_s295a_lock_and_trap.py
?? tests/test_s297a_run_dir.py
?? tests/test_step3_history_guard.py
?? utils/dataset_histories.py
```

## Prior record

Alpha supplied the required searches and their limits. I searched the Beta rulings, proposals, chapter audits, master list and exchanges for the result-folder handoff, merge history record, refused starts, readiness sentinel, WATCHER outcome and freshness, and proof failures. I checked audit B2 (`docs/CHAPTER_13_AUDIT.md:80`), the R1 review, the December 11 owner rulings cited below, and `CLAUDE.md:43` and `:334`.

**Finding 1 · ALREADY RECORDED · Governing records omitted from the prior record.** P-Q7, P-F3 and P-Q3 already have rows B143, B144 and B145. Cite and update those rows when the separate packages are reviewed. The 20:29 results-folder ruling and the 22:05 paired-proof ruling also belong in the prior record. Alpha cites the former in the body and calls for the full proof in the evidence table. B137’s 09:21 sequencing correction is carried forward correctly. `docs/TODO_CONSOLIDATED.md:9`, `:359`, `:365–367` and `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:494`, `:509`, `:585`, `:726`, `:739`, `:757`.

- **ALREADY RECORDED.** R1 Q9, Q10 and refused-start cleanup are the fixes under review. The R2 builder race, the shared ramdisk and job-file limits, and A2 remain recorded. `docs/exchange/DEFERRED.md:47–48`, `docs/TODO_CONSOLIDATED.md:151`, `:367` and the R2 request at `:147–152`.
- **NEW.** The single-file recovery message gap, the dry-run wording correction, the staged reply checksum discrepancy, and the paired fixture observations below.
- **CHANGES A RULING.** None.
- **Not searched.** SER8, the private repository, Drive, the rigs and live run state. Git checks covered the base and staged package.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 | NO OBJECTION | — |
| Q2 | NO OBJECTION | — |
| Q3 | NO OBJECTION | — |
| Q4 | SUGGESTION | — |
| Q5 | NO OBJECTION | — |
| Q6 | NO OBJECTION | — |

## Reasoning

**Q1.** For one supported Step 3 start, the coordinator claims its directory in the launch tree before dispatch. Phase 4 takes the single new directory and refuses on an ambiguous observation. The fixture with an older, later-dated folder and identical seeds and job count merged the current rows and left the earlier record byte-identical. The no-folder and older-manifest-write fixtures both exited 1 with no aggregate. Exit 1 fits failure to identify the run output. Exit 3 is the history guard’s refusal. The directory comparison relies on a single writer during the interval. A separate process creating a second folder or rewriting an earlier manifest can make a good run fail closed. `scripts_coordinator.py:544–547`, `:581–582`, `:865–874`, `:1054–1059`, `run_step3_full_scoring.sh:215–221`, `:845–861`, `:873–903`, `:1101–1103`, `tests/test_step3_history_guard.py:458–488`.

**Q2.** On a completed default-mode scoring run, the shell starts with a provisional history record. The merge reads the train bytes once, hashes that buffer, and parses that same buffer for global features. Success requires the atomic record update. The changed, unreadable and unwritable-record cases refused in the fixture. `matched: true` records the history check through the merge read. It can survive a later aggregate or Phase 6 failure, so it carries no completion claim. A dry run exits before the merge. The `--step2-apply on` route has its item 4c binding record, published after Phase 6. `run_step3_full_scoring.sh:463–468`, `:1070–1087`, `:1192–1253`, `:1390–1392`, `:1495–1522`, `tests/test_step3_history_guard.py:553–593`.

**Q3.** Remove the earlier aggregate from the active path when a non-dry start owns the lock and refuses. Step 5 discovers the aggregate by its fixed path, so retaining it there with a new notice would require its reader to enforce that notice. The lock refusal preserves the active invocation’s file. The set-id refusal keeps exit 2 and preserves the item 4c sidecar while the trap removes the earlier aggregate. The trap’s cleanup is best-effort and requires a writable directory. Narrow the comment and reply wording to say the dry run preserves the aggregate. A successful dry-run fixture still preloaded, created the lock and wrote job specifications, then stopped before dispatch. `agent_manifests/reinforcement.json:6–9`, `run_step3_full_scoring.sh:113–148`, `:263–269`, `:420–468`, `:1141–1146`, `tests/test_s57f_step23_fixup.py:252–257`, `tests/attack_s299a/test_s299a_attacks_retargeted_s300a.py:38–53`.

**Q4.** The `ready_gone` message matches the probe outcome and leaves the run unproven. The named manifest keys and the advice to compare the reported manifest path are accurate. The silent-rig advice correctly describes WATCHER’s hard SSH preflight and its missing-module and exception cases. For a hand start, say that localhost must still have verified copies. Another remote machine answering is insufficient. Also narrow the missing-manifest fallback to the expected hashes under `Details` for the affected files. In a fixture that removed the manifest and changed only train, exit 3 included the reference train digest and no reference holdout digest, although the advice asked for both. `run_step3_full_scoring.sh:195–204`, `:741–749`, `:798–805`, `:1010–1013`, `:1032–1040`, `:1059–1063`, `:1093–1099`, `ramdisk_preload.sh:228–232`, `:257–263`, `preflight_check.py:509–517`, `agents/watcher_agent.py:2429–2465`, `:2551–2564`.

**Q5.** I found no remaining LIVE objection specific to the s300a landing. R1 Q9 and Q10 pass the targeted regressions. The owner-required full paired proof is still due. For counted WATCHER use, B143 and B144 remain open. A halted Step 3 can still appear successful to the CLI and Chapter 13, and the freshness path can bypass the guard before the history overrides are applied. Carry B137 in the owner’s stated order before enabling B109. These are open statuses. `docs/TODO_CONSOLIDATED.md:359`, `:365–366`, `agents/watcher_agent.py:2594–2622`, `:2642–2651`, `:4540–4552`, `:5521–5526`, `chapter_13_triggers.py:715–725`, `CLAUDE.md:334–348`.

**Q6.** A1 is closed for the real coordinator’s local claim. The random suffix gives starts in the same second separate names in normal use. A forced collision still returns 2 before node setup or job dispatch and leaves the prior directory byte-identical in the fixture. Step 2’s `--preserve-paths` continues to use the per-job paths and bypasses the run claim and manifest. Rig directories follow the selected name and still use `mkdir -p`. A collision on a rig alone remains outside the local exclusivity check, with no evidence of one in current use. A2’s injected write inside the coordinator is the owner-recorded limit. `scripts_coordinator.py:217–240`, `:682–693`, `:734–758`, `:865–877`, `:1037–1039`, `:1528–1539`, `run_scorer_meta_optimizer.sh:445–448`, `tests/test_s297a_run_dir.py:59–131`.

## Additional findings and verification

**Finding 2 · NEW · Reply checksum.** The patch and all 14 code and test files match. The staged reply and inbox reply both hash to `f53d66f609c71180238c10bece7d84f04531c13cb76daf8790e77af6771ccc68`. `SHA256SUMS_s300a:4` records a different digest. Use the current reply digest when recording the handoff. The patch hash is `13fa7d8a4deecb82d7bd03c2f53ae9721b97879da8a1397ec3dc96a6ec470721`.

**Finding 3 · NEW · Proof observations.** With the guard tests in a combined pytest invocation, importing their existing stale-chunk helper set `TFM_RIG_PROFILE=config` process-wide. The endpoint fixture inherits it. This accounts for the configured-address failures in that combined run. The separate endpoint and s57f run gave 42 passed and the same two Step 2 fixture failures on unchanged main and on s300a. The collection attempts reported `Operation not permitted` and produced no logged pull. Remote collection evidence from this environment is **UNAVAILABLE**. Run these suites in separate pytest processes for the lead’s proof and record the two baseline failures against the paired results. `tests/test_step3_history_guard.py:34–37`, `tests/test_step3_stale_chunk_repro.py:68–70`, `tests/test_step23_runtree_endpoints_proof.py:122–147`, `:359–373`, `:601–609`, `tests/test_s57f_step23_fixup.py:286–293`, `coordinator.py:2665–2670`, `:2712–2713`.

**Ran locally.** Patch apply check on main, reverse apply check in the staged tree, `bash -n`, and SHA-256 verification. With `~/venvs/torch` active, the builder passed 60, lock and trap 3, coordinator 8, retargeted s299a 11, C5/C1 8, and the five selected guard gates passed. I also ran the two scratch checks described in Q3 and Q4. The original attack files reproduced Alpha’s recorded results, s293a 4 passed with A2 failing and s299a 2 passed with nine old-draft assertions failing. Record those expected outcomes explicitly in the full proof. The original s299a file depends on an absolute path to a prior agent’s draft (`tests/attack_s299a/test_s299a_attacks.py:23–24`).

**Read and unverified surfaces.** I traced the merge and publication paths on both modes and the WATCHER and Chapter 13 caller paths. The lead’s full paired proof and real-rig execution remain **UNAVAILABLE** in this review. The synthetic checks measure file identity, failure handling and provenance. Hit-rate evidence was outside this review.
