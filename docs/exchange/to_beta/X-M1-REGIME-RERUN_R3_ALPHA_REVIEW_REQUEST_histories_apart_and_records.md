# X-M1-REGIME-RERUN R3: Alpha review request. CODE review before commit: your two LIVE objections of R2 and the three damaged records; an approved full rerun after a regime day, synthetic practice only; off

## Prior record
**Searches by the lead** on main `e305c19`, 2026-12-28, scope `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`, `grep -rlE`: `X-M1-REGIME-RERUN`; `regime_histories|verify_histories`; `_before|\.before`; `step2_apply`; `COPIES`. The builder's own list stands in READY_s949a.

| Where | What | Label |
|---|---|---|
| `docs/exchange/from_beta/X-M1-REGIME-RERUN_R2_BETA_REVIEW.md` | Q1 and Q3 LIVE; three damaged records; Q2 THEORETICAL; Q4 on our words; finding 1 on two missing limits | ALREADY RECORDED; all worked in |
| `docs/exchange/DEFERRED.md:86` | Q2 holds nothing | ALREADY RECORDED; words only |
| `docs/TODO_CONSOLIDATED.md` rows B161, B203, B213, B214, B236 | the write-back's conditions and the rerun | ALREADY RECORDED; B203 stays open |
| The owner, 2026-12-27, 2:16 PM | the rerun "for controlled synthetic practice development"; "No new substantive search or alteration of the current practice experiment is authorized." | the order |
| The owner, 2026-12-28, 6:33 PM | "Yes to the fourth fix round for Beta's Q1 and Q3. Correct the underlying recovery and history-management defects using existing mechanisms. Preserve recovery integrity and the intended separation between training and evaluation data." | the order for this round |

Nothing CHANGES A RULING. **Not searched:** other hosts, the private repository, the owner's practice runs.

## Request
- **Review class: BEFORE COMMIT.** Base `9691f25ce190afaf4a60a8361cef4758ec5ded0d`; main has documents only behind it.
- **Under review:** `package_regime_rerun.diff`, sha256 `6e4d6b05fbda0e80e5915fe9dbd9cf3cbca9b598d499a168b2a06567ff291b8b`: `agents/watcher_loop.py`, `scripts/practice/run_practice_loop.py`, `chapter_13_orchestrator.py` (unchanged since R1), four test files. No policy file changes.
- **Review clone:** `/mnt/scratch/beta_copies/regime-r3b-20261228` (tree `a92963fae4065d51974c269170546da3495c78f0`); the package beside it, `.diff`; your R2 form, `/mnt/scratch/beta_copies/regime-r2-20261228`; what changed since, `/home/michael/tfm_inbox/vm/lead_20261224/s965_regime/delta_since_r2.diff`; logs, `/home/michael/tfm_inbox/vm/lead_20261224/s965_regime/logs/`.
- **Boundary:** main is for READING only (the owner's permanent rule, 2026-12-28, 7:56 PM): no program, test or probe is imported or run from main's folder or with main on the program path. For a comparison take the base commit in a scratch copy. Write nothing but your review file. Start every test with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY`: with them set a made-up halt path starts the installed alert program. Made-up draws in a temporary folder; no card, no rig, no real step, no training.
- **Who did what, all Claude:** s949a built the round, `/home/michael/tfm_inbox/kr/s949a/docs/drafts/m1_regime_rerun_r4_s949a/READY_s949a.md`; s965a read it without having written it: BREAK 0, GAP 2, NIT 5, `/home/michael/tfm_inbox/kr/s965a/docs/drafts/m1_regime_r4_read_s965a/ATTACK_s965a.md`. The lead laid in its two tried corrections as they are and its cases as a test file.

## What changed since R2 (33 program lines more: 28 of s949a, 5 of s965a)
1. **Your Q3.** The shortened histories lie in `regime_histories/` inside the copy, where the real Step 1 writes nothing; Steps 3 and 5 are pointed there, and the existing `verify_histories` is asked right before each of them, as item 26's retrain does it. A failed check is a failed rerun: the old files, one seal by the old model. The stand-in for Step 1 now writes its own split of the whole dataset under the two names, as `window_optimizer.py:1400-1404` does; with it the R2 form refuses the next three retrains, this form compares them.
2. **Your Q1.** In practice an error while a cycle record is READ refuses before anything is written (`_cycle_read`): `context.json`, `pending.json`, `grade_check.json`, `pre_seal.json`. A context that is gone or no JSON beside a yes or the swap's journal is refused by name and not abandoned. The next start with whole files puts everything back and seals once.
3. **The damaged records.** An empty or non-object decision counts as lost and is made again; old files beside the live ones without a COPIES line are refused by name and never reported as put back; decision and audit both lost ends `STOPPED decision_lost` with the old files back.
4. **Found by s965a, about operating by itself:** an old file that an EARLIER swap of the workspace had left (item 26's retrain whose clean-up failed) would have blocked every later failed rerun for good, though nothing was lost. A file that another swap's journal lists is that swap's; one that no journal lists is still refused.
5. **Your Q2:** the waiting text names the missing approval.

## Questions
- **Q1.** Is there still a kill, a read error or a lost record that leaves new survivors beside the old model, a wrong "put back", or a draw sealed twice or lost?
- **Q2.** Do Steps 3 and 5 of a rerun now learn from the cut, whatever the real Step 1 writes, and are the next retrains compared?
- **Q3.** Can an honest cycle now be stopped for good by one of the new refusals?
- **Q4, the owner's question.** Does this package bring in a temporary limitation, a duplicate function or an unnecessary performance restriction?

## Limits
1. **"Off is unchanged" holds outside practice only.** In ORDINARY practice with the switch off eight cases differ from main; each refuses, none writes; they are listed one by one in READY_s949a, point 5. Whoever calls Chapter 13 directly with `--sealed-write-back on` gets B213 and B214 whatever the switch says.
2. Item 27's limit 39 is closed in practice only; in real mode one read error on `context.json` still stops the loop for good, as on main. Its G3 stands: one read error of `c13_request_audit_only.json`, `grade_call.json` or a history file also does.
3. Only Steps 3 and 5 get the cut. Steps 1 and 2 see the held-back draws, Step 4 sees them through their outputs; the later check may favour settings selected with them. Direction and size are unmeasured.
4. The cut reaches the real Step 3 because practice runs it with `step2_apply` on. With it off, Step 3's own guard refuses (exit 3) and the old model seals; nothing learns from the wrong file.
5. If THIS rerun's journal is lost and one of its old files has a name that an earlier journal lists, that one name is not counted; the window, database and survivors are never in item 26's journals, so the refusal still comes.
6. The refusal's text says "After this error no step was run"; Step 6 may have run before it.
7. `_cycle_read` is close to main's `_read_or_refuse`; folding them together would change real mode.
8. The real copy step and the real Steps 1 to 5 have not run in a rerun. The limits 3 to 7 of R2 hold.

## Tests on exactly this package (the Kamrui, processor only, made-up data, stand-in steps)
| File | Result |
|---|---|
| `test_b140_loop_staged_name` | 38 passed |
| `test_b161_sealed_write_back` | 60 passed |
| `test_b179_no_final_before_target` | 13 passed |
| `test_loop_attribution` | 1 passed |
| `test_loop_real_cycle` | 168 passed |
| `test_loop_real_mode` | 83 passed |
| `test_practice_loop_item54` | 130 passed |
| `test_practice_random_control` | 34 passed |
| `test_practice_streams` | 33 of 33 pass |
| `test_retrain_histories` | 257 passed |
| `test_s965a_regime_leftovers` | 7 passed |
| `test_watcher_loop_lane_a` | 40 of 40 gates pass |

Red before, on your R2 form: 11 of s949a's 13 cases; on s949a's form: s965a's leftover case and the decision that is a list. Planted faults: seven of s949a, each caught; two of s965a, one caught, the other has its test now.

Known and not of this package: `test_a_silent_step_6_is_ended_at_the_draw_time[False]` in `test_loop_real_cycle` depends on time and is red now and then on the base with the same text (1 of 4 tries).

## Logs, sha256
- `test_b140_loop_staged_name.log` `f3f2fe6315765aff4c0a18e56dc90adb60f1f8fef73615afbab7e5918e0f016b`
- `test_b161_sealed_write_back.log` `1296d9b8a5c1e304f5e8d4c2148a8293132860159711ac49293680f58a27a8e9`
- `test_b179_no_final_before_target.log` `d5da273f13e23373be122771c041e002964cc6902d71d45b6afedea3477a672b`
- `test_loop_attribution.log` `10226aa90a5d9bfc0add594692ab6779ba9befd68f400963fb5fa21c95a95305`
- `test_loop_real_cycle.log` `7bd631a22227fae324540955d3fc7bebd9b7fb43b5de5684cbd01784f33f52eb`
- `test_loop_real_mode.log` `283a7fda82e4df80254d3b006e882aead1a08ac612160b387683389b77cd6786`
- `test_practice_loop_item54.log` `c838541595377bd7040d2471504693135b52a36ab82304b56d10a4d62f5150c4`
- `test_practice_random_control.log` `db884e0db1a9e073e8c1e970b3fbc5a430e10357e0a814af382d97e1dcc779ce`
- `test_practice_streams.log` `0265e7c1b24670b60dd278cf3daafff370680d5c686aa8e0afbb750a39dcdbf6`
- `test_retrain_histories.log` `8e3a04e45e10f2fd89a5b675b84607d2bbe2ea4b769a02ad6e1b37dbe8c37e9a`
- `test_s965a_regime_leftovers.log` `f660939a06a472fdc191ec6ee5b7b0ac749d31ef49b8df29c71f9b4d054d4782`
- `test_watcher_loop_lane_a.log` `a96021a6485bfb211cf625bea6c42c386a4101d5841015a30de8186bca4e18ae`

This package measures no hit rate.
