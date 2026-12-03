## Prior record

- Checked Alpha’s S1–S5 and searched the exchange and ledger, Beta rulings, proposals, chapter audits, consolidated TODO, backlog, sync records and Step 0–6 drafts with `rg`. Looked for B16/B17, O-6, the resolved execution set, the ramdisk allow-list, W-2 and shared ramdisk writes. Checked candidate call sites and looked for prior records of the collection and environment behavior discussed below.
- **ALREADY RECORDED** — The build order, B16/B17 run-tree faults, O-6, item 4c’s input binding and the remote-copy failure policy. Finding 1 supplies the governing references missing from Alpha’s prior record. Read the owner records for faults first, automatic O-6, the hand-run default, the proof relay, and the B17/ramdisk decisions. B-2 and the A-1 through A-6, N1 and R2 coverage notes are recorded status.
- **NEW** — The submitted implementation, Beta’s file identity and local test results, and the status of the owner’s requested B-2 TODO entry. **CHANGES A RULING** — None.
- Search exclusions were rigs and Proxmox hosts, ser8 archives, the private repository and live run state. Read-only host checks covered the named owner records, staged files, scratch source trees and proof reports and logs.

# X-STEP23-BATCH R1 · Team Beta pre-commit code review

2026-12-02 PST. Base read `d6b4235afb8c6c5e517feef090001e995c928f65`. Code anchors below refer to the candidate or its matching scratch source unless otherwise specified. The 39 landing files match the request and `FILES.txt`, and match the Step 2–3 scratch tree byte for byte, with `tests/test_why_report_flags.py` matched to the combined scratch tree as specified. Both scratch trees report the stated base. Main `git status --porcelain` at first read follows.

```text
?? docs/exchange/to_beta/X-STEP23-BATCH_R1_ALPHA_REVIEW_REQUEST_code.md
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Refreshed-cache gates | NO OBJECTION | — |
| Q2 · Item 4c mutants | SUGGESTION | — |
| Q3 · Step 3 `on` path | NO OBJECTION | — |
| Q4 · Worker and survivor digests | NO OBJECTION | — |
| Q5 · Whitespace in the opt-out | SUGGESTION | — |
| Q6 · Unmapped localhost paths | NO OBJECTION | — |
| Q7 · C5 and C1 | NO OBJECTION | — |
| Q8 · Attack coverage | NO OBJECTION | — |
| Q9 · Coordinator localhost guard | SUGGESTION | — |
| Q10 · Collection host list | NO OBJECTION | — |
| Q11 · W-2 and B-2 follow-ups | SUGGESTION | — |
| Q12 · Shell guards | SUGGESTION | — |
| Q13 · Down-node branch coverage | SUGGESTION | — |
| Q14 · Inherited verified-node variable | SUGGESTION | — |
| Q15 · R2 test allowance | NO OBJECTION | — |
| Q16 · Other landing concerns | NO OBJECTION | — |

## Answers

**Q1.** The assertions check the warning naming `stubnode`, fresh localhost histories, localhost as the sole off worker, zero retries, and aggregate equality to the baseline’s successful refresh. Alpha’s two logged cases each compare 40 rows. The remote has old/old histories in the headroom case and new/old histories in the partial-copy case. The partial-copy case’s `skip_seen` check is automatic because its message is `None`. The per-node bytes and worker assertions carry that case. `tests/test_item4c_history_binding.py:1080–1086,1100–1131,1149–1162`; s57f `lane_i4c.log:50–51`.

**Q2.** Carry the naming and duplicate coverage as follow-ups. The local headroom and remote WATCHER cases now target their named scenarios. The `both_back_headroom` kill covers the remote change in that fixture, and `both_back_noskip` exercises the same observable failure as the single local mutant. The 61/61 count is the number of listed mutants killed. The localhost WATCHER mutant was redundant and its removal is documented. `tests/test_item4c_history_binding.py:2118–2143`; `ramdisk_preload.sh:211–219`; s57f `lane_i4c.log:152,155–158,170`.

**Q3.** Keep the default-cache allow-list off the `on` path. That path stages its own history files, excludes failed transfers and verifies the chunk and history bytes at worker read, including on retry. The launcher still executes the common preload first, so a fatal preload can stop it. Q14 covers the inherited environment case. `run_step3_full_scoring.sh:129–138,335–395,398–444,490–498`; `full_scoring_worker.py:635–677,715–736`.

**Q4.** The pin path checks any localhost worker hashes present and exits 5 before publication on a mismatch. It records the rig worker hashes as provenance. W-2 independently checks the survivor digest supplied by every otherwise eligible trial before acceptance, in both config modes. An old worker result missing that digest is refused. See Q11 for the limits of what the trace proves. `run_scorer_meta_optimizer.sh:348–364,395–405,415–455`; `tests/test_step2_b17_results_tree.py:685–703`; `tests/test_step2_launcher_c1.py:590–600`.

**Q5.** Carry A-6. Normalize the profile consistently before the earliest shell guard. Alpha’s fixture measured exit 2 and zero network calls with a padded opt-out, with deletion of the existing Step 3 binding record before refusal on `on`. That deletion can leave the prior scored output without its Step 5 binding. WATCHER supplies the canonical frozen name on its normal path. The measured case uses a hand-set value and a set ID. `run_step3_full_scoring.sh:64–101,116–119`; `run_scorer_meta_optimizer.sh:94–114`; `ramdisk_preload.sh:25–31`; `step23_endpoints.py:88–94,241–250`; `agents/watcher_agent.py:3124–3132`; `utils/step2_config.py:866–873`; s60x report §1 A-6.

**Q6.** The default refusal protects run-tree isolation before directory creation and dispatch. The path check covers the effective path of the script, args and expected output, including symlinks and `--option=value`. The override is explicit and warns. The targeted CLI case passed. `scripts_coordinator.py:605–641,808–839,1409–1414,1484–1487`; `tests/test_step23_runtree_endpoints_build.py:589–616`.

**Q7.** Phase 5 takes the exact directory chosen in Phase 4. The existing Phase 4 mtime selection remains the recorded scope limit of C5. Both launchers discard inherited node caches before sourcing the preload. Direct sourcing keeps C1’s profile/set-ID-keyed cache. Beta’s C5 and C1 selections passed. `run_step3_full_scoring.sh:128–134,510–519,554–555,579–586`; `run_scorer_meta_optimizer.sh:122–129`; `ramdisk_preload.sh:33–68`; `tests/test_s50c_c5_c1.py:60–96,149–179`; s54x report N-3.

**Q8.** Sufficient local evidence for this code review. The first attack’s reported B-1, W-1, W-2 and N-6 failures have V2 gates, and Q2 covers the W-3 test change. The later attacks identify bounded gaps and the scheduled B-2 race. The s62p rerun closes the two charged proof failures. It reran the affected suites on the combined build and clean control. Fleet behavior and held-out hit rate remain **UNAVAILABLE**. `tests/test_s57f_step23_fixup.py:268–303,396–404`; `tests/test_step2_launcher_c1.py:590–600`; s54x §0–2, s60x §1–2, s62x §1, s60p §4 and s62p results.

**Q9.** Carry A-4. Filtering occurs after endpoint resolution and before coordinator directory creation or assignment. With a configured localhost removed by the list the CLI returns 2. An unset variable skips this filter. A focused test with localhost in the input config and absent from the supplied list would directly cover this layer. `scripts_coordinator.py:505–512,555–576,787–789,835–839,1484–1487`.

**Q10.** The reviewed Step 2 shell supplies `only_hosts`. The collector applies it before the local read or remote request, keeps the local alias check, and preserves existing defaults for omitted arguments. Both other production calls located in the search omit it, including the Step 2 execution manager’s separate collection route. `run_scorer_meta_optimizer.sh:319–337`; `coordinator.py:2564–2566,2589–2613`; `steps/step2_execution_manager.py:240–250`; `run_full_scoring.sh:74–81`.

**Q11.** Carry A-3 and A-5. Any otherwise eligible result with a missing or wrong digest is excluded from `study.tell`. The mismatch fails collection before publishing a config or pin even when enough other trials meet the minimum. Accepted trials may already have been written to the study. Add a fixture that still meets the minimum after the bad result is excluded. The worker hashes the path and later reopens it for scoring, so the digest cannot prove the actual worker read across a replacement. Keep this limit in B-2 at the owner’s scheduled point. Closing it requires verifying the same bytes that are parsed or binding jobs to isolated inputs. A bad NPZ could change the winning parameters. Its effect on hit rate is unknown and would require a paired walk-forward on the same unseen draws with the actual pool sizes and `k/1000` recorded. `run_scorer_meta_optimizer.sh:348–405,415–455`; `scorer_trial_worker.py:555–566,660–665,699–714,174–185`; s60x report A-3 and A-5; `OWNER_RULING_b17_ramdisk_same_batch_20261202.txt:13`.

**Q12.** Carry the recorded coverage gaps. The exact opt-out is guarded in both the shell and the preload. The local venv-activation case passed with `LD_LIBRARY_PATH` unset. The test marker can pass even if nounset is never restored. Assert the restored shell option in that fixture as a follow-up. `run_scorer_meta_optimizer.sh:15–21,94–100,124–126`; `ramdisk_preload.sh:25–31`; `tests/test_s57f_step23_fixup.py:407–432`.

**Q13.** Carry A-1. The candidate passes the verified list to the coordinator in both off branches. Prioritize the combined down-node and endpoint-change fixture among the coverage follow-ups. It should check what the coordinator actually dispatches in the down-node branch. The measured surviving mutant was an omitted guard in that branch. `run_step3_full_scoring.sh:490–498`; `tests/test_s57f_step23_fixup.py:268–286`; s60x report A-1.

**Q14.** Carry N1 and explicitly clear the inherited value for the Step 3 `on` launch when revisiting it. Step 2 and Step 3 off supply their own lists. The `on` command inherits the variable. An inherited value can silently shrink the planned fleet apart from the coordinator warnings, or refuse when it removes localhost. For a caller using a rigs-only config an empty filtered list can reach assignment and index into an empty list. This is outside the reviewed default launch, which begins with configured localhost and a verified list from preload. `run_step3_full_scoring.sh:490–498`; `run_scorer_meta_optimizer.sh:271–279,298–301`; `scripts_coordinator.py:560–576,730–752,1415–1417`.

**Q15.** The independent R2 guard test passed. The allowance removes one occurrence per listed line and checks the remaining count. Order and placement come from the behavioral coverage. The s62x report shows h1/h1b detecting the edits that this guard alone accepts. Keep those behavior tests with the allowance. `tests/test_why_report_flags.py:514–521,599–603,631–639`; `tests/test_step23_runtree_endpoints_build.py:999–1028,1160–1204,1246–1262`; s62x report A5.

**Q16.** No LIVE code objection to this batch on the stated base. WATCHER’s normal route freezes before preflight and hands the set identity to the Step 2 and Step 3 children, which refuse a changed resolved set. The reported P1–P6 are control failures or fixture limitations, with the detailed results in s60p §4–5. The requested B-2 tracker entry is still due, as recorded in Finding 2. Landing order is Step 2–3 first and hash second, with the V2 WATCHER edit applied by the owner. The owner decides landing. `agents/watcher_agent.py:1929–1952,1970–1985,2112–2117,3099–3138,3154–3176`; `step23_endpoints.py:97–122,147–164`; landing `FILES.txt:5–10`; s60p §4–5; s62p results; `OWNER_RULING_b17_ramdisk_same_batch_20261202.txt:5–7,13`.

## Findings

1. **Governing records missing from Alpha’s prior record · ALREADY RECORDED.** The TODO row summarizes the blockers. The primary O-6 audit and the resolved-set brief explain the older six-consumer scope that the automatic O-6 ruling extends. The Step 0–6 runbook records the B16/B17 run-tree boundary and the off-path choice for the first pass. Chapters 4 and 12 supply the non-fatal remote copy rule that N-6 implements. These govern Q3, Q8 and Q16. `docs/CLAUDE_CODE_INSTRUCTIONS_RESOLVED_EXECUTION_SET.md:38–77`; `docs/CHAPTER_9_AUDIT.md:159–162`; `docs/CHAPTER_4_AUDIT.md:64`; `docs/drafts/item7_v1/RUNBOOK_STEP0_6_TEST_RUN_20261201.md:61–63,99–103`; `docs/CHAPTER_4_FULL_SCORING.md:402–408`; `docs/CHAPTER_12_WATCHER_AGENT.md:912–916`.
2. **B-2 tracking · ALREADY RECORDED, entry still due.** The owner called for a TODO entry now and scheduled the shared-ramdisk repair after the Step 0–6 pass. The proposed row is in s57f §7. The base TODO has no matching entry, and neither it nor another tracked TODO change is in the submitted landing manifest. Record the row with the landing. `docs/TODO_CONSOLIDATED.md:20–24,60`; `OWNER_RULING_b17_ramdisk_same_batch_20261202.txt:13`; s57f READY §7; landing `FILES.txt`.

## Evidence run and read

Beta ran the three patch SHA-256 checks, all 39 landing hash and byte comparisons, `bash -n` on the three changed shell files, and in-memory compilation of the 18 in-scope Python files. With `~/venvs/torch` active, 13 selected local tests passed across the C5/C1, s57f and endpoint-build suites. Those selections covered resolver defaults, WATCHER child environment, W5b CLI refusal, C5/C1, naming unchecked nodes, remote mid-copy failure with local substitutes and venv activation. The R2 argv-guard selection separately passed against the combined scratch tree, with the same test and WATCHER bytes as the landing folder. The test output included existing Pydantic deprecation warnings.

Beta read the s57f item 4c gate and mutant outcomes, the s54x/s60x and s62x reports, and the s60p and s62p proof records. The six s62p log digests matched the recorded prefixes. Both sides report 32 why-flags tests, 25/25 why-flags mutant checks, and 14/14 LL6 gates with 13/13 mutants killed. A full independent suite or attack rerun, real rig transfer and result pulls, deployed worker identity and GPU results are **UNAVAILABLE** here. The record measures launch and input plumbing. Hit-rate evidence on draws the sieve never saw is **UNAVAILABLE**. `CLAUDE.md:43–66`; `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md:18–20`.
