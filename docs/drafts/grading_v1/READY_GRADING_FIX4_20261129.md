# READY · grading link fix 4 (s11i, 2026-11-29) · Beta X-GRADING-LINK R1, F1-F8

Team Alpha task agent. Worktree `/mnt/scratch/tfm_worktrees/sub/20261129-041025-s11i_gradefix4`,
main `435a46b`, item 4 (`_land_item4_v1`) copied in first, then grading (`_land_grading_v1`), both
byte for byte (`fix4/fix4_copyin_sha256.txt`: item 4 35/35, grading 31/31, 0 FAILED). Nothing
committed, pushed or launched. CPU only (`CUDA_VISIBLE_DEVICES=""`), synthetic draws only, no rigs.

## Prior record

**Searches run** (main tree, read only), each pattern over `docs/PROJECT_FILE_CATALOG.md`,
`docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`,
`docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`:

    /bin/grep -rliE "<pattern>" <the scope above>
    patterns: "durable|fsync|receipt"  "torn"  "outcome.known|known before|known-but"
              "primary arm|arm-draw|per.arm"  "S140b"  "consecutive_misses|miss streak|miss counter"
              "config.only|survivor_source"  "step2.*sidecar|data_context.step2|label history|label cutoff"

Hits read in context (the rest were keyword matches on other subjects: RANGE-MINER WAL fsync,
KPI governance, miner skip switch, rig faults).

**Documents that decide or record the subject**

| Record | What it holds |
|---|---|
| `docs/exchange/from_beta/X-GRADING-LINK_R1_BETA_REVIEW.md` (Q1, Q3, Q4, findings 2-4) | the eight items fixed here |
| `logs/e2e_session/OWNER_RULING_grading_link_20261128.txt:1` | earliest sealed pool per draw counts, later ones SUPERSEDED |
| `logs/e2e_session/OWNER_RULING_next_work_20261126.txt:9-12` | option C: grade each new draw against sealed pools first, then release; counted test starts later |
| `docs/PROPOSAL_FINDINGS_20261113_RESOLUTION_v1_1.md:65-86` | WP-2 Stage B (one contract), WP-3 (distinct k, one membership hit per draw, primary pool declared in advance, missing/stale are errors) |
| `docs/CLAUDE_CODE_REPORT_STEP6_CH13_GRADING_CONTRACT_STAGE_A.md:375-408` | §8.2: only GRADED_* in the hit rate; near hits must not feed S140b tiers; idempotent grading |
| same, `:434-447` | Option B: no S140b write-back unless GRADED_*; Step 1's consumer of `downstream_score` "needs its own ruling"; ERROR/PENDING/ABSTAINED must not advance `consecutive_misses` or fire HIT_RATE_COLLAPSE |
| `docs/CHAPTER_13_AUDIT.md:88-90, 175, 188-192` | one-snapshot `hit_rate_collapse` (B3); N1 near hits in `best_rank`; S2 KPI triggers audit-only until calibrated |
| `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10-26` | owner amendment 2026-11-24: walk-forward is the gate; triggers audit-only |
| `docs/exchange/from_beta/X-ITEM4-STEP2_R1_BETA_REVIEW.md:47-53` | item 4 scored-input gaps (Beta finding 3 cites it) |
| `docs/drafts/grading_v1/READY_GRADING_CODE_20261128.md:186-202`, `READY_GRADING_FIX2_20261128.md:217-245` | publication-delay limit, near-hit write-back, one-snapshot trigger, missing S2.5/S1.5 checks, torn-ledger N1, R1 deferral |

**Labels for what this document raises**

| Item | Label |
|---|---|
| F1 durable seal; known-before-released cutoff | NEW (Beta R1 Q1); the publication-delay limit itself is ALREADY RECORDED (`READY_GRADING_CODE_20261128.md:188-193`) |
| F2 torn seal line, second counted grade | NEW effect (Beta R1 Q1); torn-ledger risk ALREADY RECORDED (N1, `READY_GRADING_FIX2_20261128.md:234-235`) |
| F3 no shared lock | NEW (Beta R1 Q1) |
| F4 cross-arm denominator | NEW (Beta R1 Q1); primary pool rule ALREADY RECORDED (WP-3, proposal `:78-85`) |
| F5 sealed orchestrator feeds S140b / triggers | NEW activation of ALREADY RECORDED behaviour (Stage A `:434-447`, Ch13 audit N1, B3, S2) |
| F6 scored input identity | ALREADY RECORDED gap (`READY_GRADING_CODE_20261128.md:199-202`, Beta item 4 R1 `:47-53`), built here |
| F7 config-only route | NEW (Beta R1 finding 4) |
| F8 miss counter | ALREADY RECORDED deferral (R1, `READY_GRADING_FIX2_20261128.md:219-224`), built here |
| S140b skipped in every sealed cycle | follows Stage A `:443-446` (Step 1's consumer needs its own ruling); no ruling changed |
| Counted triggers still one-snapshot | ALREADY RECORDED (`docs/CHAPTER_13_AUDIT.md:88-90, 188-192`) |
| `predictions/` not git-ignored (ledger, grades, and now receipts and lock files) | NEW observation, see Open items |
| CHANGES A RULING | none |

**Not searched:** the host, ser8 archives, the private repository, project files outside the
repository (e.g. `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`).

## 1. What changed, per item

Files changed by fix 4 (all in the grading set): `pool_contract.py`, `chapter_13_diagnostics.py`,
`chapter_13_orchestrator.py`, `prediction_generator.py`, `tests/test_grading_link.py`,
`tests/test_grading_code_gates.py`. Item 4 files are not changed (`fix4_copyin_sha256.txt` §3).
Legacy defaults are unchanged: G17 (Chapter 13 legacy output), G18 (orchestrator passes no
argument in legacy), G19 (Step 6 default output, exit code and files), G46 (unbound skip rule),
code gates S1 and S5 all pass against `fcd2aeb` / HEAD sources.

Gates G47-G56 were run against the FIX3 code (this worktree with the four grading code files of
`_land_grading_v1`, `GRADING_CODE_ROOT`): **all 10 fail with BEHAVIOUR**
(`fix4/new_gates_before_20261129.txt`). After: all pass (`fix4/f01_grading_link_gates.log`).

### F1 · durable seal (Beta R1 Q1)

- Before: a live grade compared `generated_at_utc` (build time) with publication. Beta's probe: a
  record appended after the truth pointer graded `GRADED_HIT` (`new_gates_before`: G47
  `['GRADED_HIT']`). A seal made after the outcome was known but before release also counted (G48
  `['GRADED_HIT']`).
- After: Step 6 seals with `pool_contract.append_sealed` (`prediction_generator.py:1529`,
  `pool_contract.py:381`): under the ledger lock it writes and fsyncs the record lines (and the
  directory for a new file), then takes `durable_utc`, then appends one receipt per record
  (`tfm.e2e.pool_seal_receipt.v1`, ledger line + line sha256) to `sealed_pools.receipts.jsonl`.
  The grader uses the receipt time (`pool_contract.py:883-916`): no receipt →
  `ERROR_SEAL_UNPROVEN` (not final); durable time at or after any publication of the target →
  `ERROR_NOT_FROZEN`; and the seal must predate the time the outcome first became known to TFM, read
  from an append-only outcome-known log (`tfm.e2e.outcome_known.v1`, `OutcomeKnown`,
  `pool_contract.py:450`; Chapter 13 `--outcome-known-log`, default
  `predictions/outcome_known.jsonl`, `chapter_13_diagnostics.py:74,1256`). No entry for the target →
  `ERROR_SEAL_UNPROVEN`; known at or before the seal → `ERROR_NOT_FROZEN` (final). Counted grades
  carry `seal_durable_utc` and `outcome_known_utc`.
- Gates: **G47** delayed append (plain append → UNPROVEN; real sealer after the pointer →
  NOT_FROZEN; unit), **G48** known-but-unreleased → NOT_FROZEN, **G49** a valid earlier seal still
  counts, records both times; no known entry → UNPROVEN, then counts once the entry exists.
- Mutants killed: **M56** (seal time = build time), **M57** (known time not compared), **M58**
  (seal compared at grading time, so a valid seal never counts).
- Limit, stated as fact: nothing writes the outcome-known log yet. The intake (scraper, 6-P2) is
  not built. Until it writes one line per draw when it first reads it, **every live sealed grade is
  `ERROR_SEAL_UNPROVEN`**. That is the strict reading of Beta's "known-but-unreleased" item. A
  switch that takes the publication time as the known time would reopen the gap Beta named; it is
  not built. Owner's call. The known time is self-reported by the intake; a late log line
  under-states it (UNVERIFIED how the intake will stamp it).
- "Use the same frozen seal set for the grade and release" (Beta Q1): release is not built; the
  grader reads ledger + receipts under the ledger lock as one snapshot (`pool_contract.py:1177-1182`).

### F2 · torn seal line

- Before: an unterminated last line holding a complete object was read as a record and graded;
  a retry then glued onto it and a second counted grade appeared (G50 before: case A open tail graded
  `ERROR_MALFORMED`, case B `GRADED_HIT`; Beta's probe: two counted grades for one arm and draw).
- After: `read_ledger` returns the last line without a final newline as `OPEN_TAIL`, whatever it
  holds; it is never graded and claims nothing (`pool_contract.py:505-518, 1021`). Receipts and
  outcome-known lines follow the same rule. `append_sealed` first closes a torn tail with
  `TORN_CLOSER = b"#TORN-TAIL-CLOSED\n"` (`pool_contract.py:88, 348`): its first byte is not JSON
  whitespace, so the torn line plus any prefix of the closer stays invalid JSON forever. A record
  without a receipt claims no first slot (`pool_contract.py:1015`). Each grade now carries
  `first_for_key`; `grade_sealed_ledger` pins the first decision per (arm, target) from the grade
  file (`pool_contract.py:1166-1175`), so a later repair cannot move it.
- Gate **G50**: (A) partial object and (B) complete object without newline, each with two real
  retries: run 1 grades nothing, retry 1 → line 1 `ERROR_MALFORMED`, line 2 counted, retry 2 →
  `SUPERSEDED`, one counted grade throughout; (E) unterminated line with a matching receipt is not
  graded; (C) a complete receipt without newline is never a receipt, before or after a retry; (D)
  a repair that makes line 1 sealed after line 2 was counted leaves line 1 `SUPERSEDED`.
- Mutants killed: **M59** (open tail read), **M60** (sealer does not close the tail), **M61** (tail
  closed with a bare newline), **M62** (first decision not pinned).

### F3 · one lock

- Before: two graders on the same paths each appended the same grade (G51 before: 2 counted rows).
- After: `grade_sealed_ledger` holds an fcntl lock on `<grades>.lock` around read / check / write
  (`pool_contract.py:319, 1160`), and the ledger lock while reading the seal set. Both entry points
  (diagnostics CLI and orchestrator) reach the grader only through `grade_sealed_ledger`
  (`chapter_13_diagnostics.py:213`). `--dry-run` (write=False) takes no lock and creates no lock
  file (G42 still shows a dry run changes nothing).
- Gate **G51**: one thread through `chapter_13_diagnostics.generate_diagnostics`, one through the
  real `Chapter13Orchestrator.run_cycle` (DB and approvals stubbed), the grade-file read slowed by
  0.6 s: exactly one counted row persisted, new events `{0, 1}`.
- Mutant killed: **M63** (lock is a no-op).

### F4 · arms

- Before: with `--sealed-arm`, `summary_current` still counted both arms (G52 before: `(None, 2, 1)`).
- After: `--sealed-arm` is the predeclared primary arm (`chapter_13_diagnostics.py:229-236`; also
  `chapter_13_orchestrator.py --sealed-arm`, `:137, 1135`). Without it, a one-arm ledger uses that
  arm; several arms and none declared → `primary_arm: None`, nothing counted. `summary_current`
  is the primary arm's only (`:295`); `summary_by_arm` keeps arms apart; `summary_arm_draw_pairs`
  is the cross-arm total, `"unit": "arm-draw pairs"` (`pool_contract.py:1231-1250`).
- Gate **G52**: two-k call (k20 miss, k1 hit) → primary summary one observation, by-arm
  `{k1: (1,1), k20: (1,0)}`, pairs labelled with 2; undeclared → nothing counted.
- Mutant killed: **M64** (counted summary pools every arm).

### F5 · orchestrator consumers

- Before: a sealed cycle with no seal wrote zeros to S140b and fired `hit_rate_collapse`; a
  near-only miss wrote `hit_at_20 = 1.0` (Beta finding 2; G53 before: S140b received a write).
- After (`chapter_13_orchestrator.py:325-342, 407-421`): in a sealed cycle the S140b write-back is
  skipped (`steps.s140b.written: false`), so Step 1's warm-start reads nothing from it; triggers run
  only when the due draw has a counted grade of the primary arm written by this cycle
  (`counted_due_new`, `chapter_13_diagnostics.py:301`), else `outcome: no_counted_grade`, no
  approval request. The sealed hit rate given to triggers is the primary arm's counted membership
  rate (`chapter_13_diagnostics.py:679-686`), never a near-hit score.
- Gate **G53** (real `run_cycle`, DB writer and approvals stubbed): missing seal, abstention,
  near-only miss → no S140b write in any; the first two fire no trigger; the near-only miss is a
  counted miss with hit rate 0.0 and streak 1.
- Mutants killed: **M65** (S140b still written), **M66** (triggers on an unavailable grade).
- Recorded, not changed: a counted miss can still fire the one-snapshot `hit_rate_collapse`
  (`docs/CHAPTER_13_AUDIT.md:88-90`); triggers stay audit-only by ruling (S2, `:188-192`). Writing a
  sealed S140b score (Stage A Option B) needs the owner's ruling on Step 1's consumer
  (Stage A `:443-446`).

### F6 · scored input identity (W2 on item 4)

- Before: Step 6 took scored rows with Step 2 stamp A and a model sidecar recording B, exit 0, one
  seal (Beta finding 3; G54 before: `foreign: rc 0, ledger 1`).
- After (`prediction_generator.py:1118, 1487-1495`): with `survivor_source scored`, before any work,
  Step 6 requires (1) the rows all unstamped or all one applied `metadata.step2` stamp
  (`utils/step2_config.check_row_stamps`), (2) that identity equal to the sidecar's
  `data_context.step2.config_sha256` (none = step2_apply off), (3) the sidecar's
  `holdout_window.end_draw` (else `training_window.end_draw`) ≤ the draws before the target.
  Otherwise `STEP 6 REFUSED`, exit 1, nothing sealed. Each seal records `w2_input` (both
  identities, the label end, the sidecar sha256).
- Gate **G54**: foreign stamp, unstamped rows vs a stamped model, label end reaching the target →
  refused, no ledger; matching pair → sealed with both identities.
- Mutant killed: **M67** (check skipped).
- Limit, stated as fact: the label end is Step 5's declared window
  (`compute_data_context`, `meta_prediction_optimizer_anti_overfit.py:523-616`), where
  `holdout_draws` is the CLI value (default 1000, `:3353`), not the length of the
  `holdout_history.json` Step 3 labelled on (20% of the history, `window_optimizer.py:1272-1278`).
  The check is a count, not a hash of the history. A stronger check needs Step 5 to record its
  history's last key or sha256 (an item 4 / Step 5 change; not made here).

### F7 · config-only scored route

- Before: `survivor_source: scored` in the config with `--survivors-scored` and no flag exited 2
  asking for `--survivors-forward` (Beta finding 4; G55 before: dry run rc 2).
- After (`prediction_generator.py:1272, 1363, 1402-1408`): the early check uses the flag, else the
  config's `survivor_source` read quietly from the section `PredictionConfig.from_json` reads
  (`prediction`, else top level); required paths are checked again after the config is loaded, on
  the effective source. With no config key the legacy error path is unchanged.
- Gate **G55**: config-only dry run rc 0 and sealed run rc 0 (record `survivor_source scored`);
  flag spelling rc 0; config scored without `--survivors-scored` rc 2 naming it.
- Mutant killed: **M68** (check on the raw flag only).

### F8 · miss counter (R1, Beta Q3)

- Before: a fresh state's first miss gave 0; a crash after the grade write then restart gave 5 then
  4; two new draws in one release moved the counter once (G56 before: fresh first miss 0).
- After: `pool_contract.miss_streak` (`:1252`) counts, in draw order, the primary arm's counted
  grades back from the latest until a hit. Diagnostics puts it in
  `prediction_validation.sealed_consecutive_misses` (`chapter_13_diagnostics.py:1009-1014`) and
  `compute_pipeline_health` uses it with or without previous diagnostics (`:676-686`). Legacy path
  untouched. No primary arm → the previous value is kept.
- Gate **G56**: fresh first miss → 1; grade written, no save, restart → (1, 1); two new draws in one
  release, both misses → 2.
- Mutants killed: **M69** (only the latest counted draw), **M46** (redefined, see §3).

### G30 and TMPDIR (Beta R1 evidence note)

The pinned grader refuses an out-dir under `/tmp` (R21, `scripts/diagnostics/e2e_grader.py:247,
1023-1027`). G30 now runs the grader's own read / resolve / membership path in process in every case,
and its CLI only where R21 allows; the grader is not changed. With the work dir under `/tmp` and
`TMPDIR=/tmp`: FIX3 test FAIL (`rc 2`), fix 4 test PASS (66 hits in process); default work dir with
`TMPDIR=/tmp`: PASS (`fix4/g30_tmpdir_before_after_20261129.txt`).

## 2. Runs (full suites, no `--only`, logs in `docs/drafts/grading_v1/fix4/`)

| Suite (log in `fix4/`) | Result | rc |
|---|---|---|
| `tests/test_grading_link.py` (`f01`) | 56/56 gates (G01-G56) | 0 |
| `tests/test_grading_link.py --mutants` (`f02`) | 69/69 KILLED (M01-M69) | 0 |
| `tests/test_grading_code_gates.py --out data/...` (`f03`; also `c01`) | ALL PASS, ALL MUTANTS KILLED (13 gates, 13 mutants) | 0 |
| `tests/test_step1_screen.py` full (`c02`) | 16/16 gates, 15/15 mutants detected, sentinel PASS | 0 |
| `tests/test_1b_step6_nn_refusal.py` (`c03b`, absolute `--out`) | 8/8 gates, 9/9 mutants | 0 |
| same, first run (`c03`) with a relative `--out` | 7/8: `cli_exit_codes` could not find its fixture: `tests/ll6_step6_runner.py:68-72` opens the relative path after `chdir`. My argument form, not the code; FIX3 passed an absolute path | 1 |
| `tests/test_item4_step2_reach.py` (`c04`) | 74/74 | 0 |
| `tests/test_e2e_vote_harness.py` (`c05`) | 15/15, 17/17 mutants | 0 |
| `tests/test_e2e_vote_ordering.py` (`c06`) | 6/6, 3/3 mutants | 0 |
| `tests/test_e2e_vote_ll5.py` (`c07`, imports Step 6) | 3/3, 3/3 mutants | 0 |
| `tests/test_ll6_inference_bundle.py` (`r08`, run alone) | 14/14, 13/13 mutants | 0 |
| `tests/test_ll7_signed_attribution.py` (`r09`, run alone) | 16/16, 10/10 mutants | 0 |
| `tests/test_ll8_attribution_cycle.py` (`r10`, run alone) | 30/30, 23/23 mutants | 0 |
| same three, first runs (`c08`-`c10`) | each failed only its no-write gate, on files this agent was writing at the same time (`f0*` logs, `data/grading_link_selftest/...` of the mutant run); rerun alone, all pass | 1 |
| `tests/test_ll_feature_settings.py` (`c11`) | 51/51, 15/15 mutants | 0 |
| `tests/test_registry_ll_register.py` (`c12`, calls Step 6 argv) | 9/9 | 0 |
| `tests/test_selfplay_nn.py all` (`c13`) | 46/46 gates, 59/59 mutants, 0 skipped | 0 |
| `scripts/diagnostics/e2e_walk_forward_selftest.py` (`c14`) | 108/108, 3236 s | 0 |
| root `test_prediction_generator.py`, `test_task_8_4.py`, `test_phase_8_soak.py --mode synthetic` (`root_tests_before_after_20261129.txt`, scratch copies) | before = after: 19 passed / 12 failed (same 14 failure lines, SurvivorScorer API, pre-existing); 8_4 rc 0; soak 11/11 | 1 / 0 / 0 |
| new gates G47-G56 on the FIX3 code (`new_gates_before_20261129.txt`) | 10/10 FAIL, BEHAVIOUR | - |

The first full mutant run (`m01`, before the §3 gate repairs) had M48, M49, M62 SURVIVED; `f02` is
after the repairs. `optuna_studies/` on the main tree: same listing before and after the runs
(125 entries, no leak). TMPDIR was `/mnt/scratch/tfm_scratch_gradefix4/tmp` (outside the tree).

## 3. Test changes that move an expectation (each stated)

- G41, G42: the counter after one miss is now 1, not prior 4 + 1 (F8: derived from the grades).
- M46 (credited G41) redefined: the old mutant (drop `grade_new`) is moot once the streak is
  derived; M46 now drops the derived streak so the old previous + due-grade rule runs. Killed.
- G43: its outcome-known time is set at c2, so only the publication records can catch the late
  seal; with known = first publication, F1's known check masks M49 (seen in the first mutant run:
  M49 SURVIVED; after the change KILLED).
- M48, M49, U1, U4, U5 mutant patterns follow lines that fix 4 moved or re-indented.
- Fixtures: c13 dirs write one receipt per record (durable = `generated_at_utc`) and outcome-known
  lines at first publication; unit grades get the same by default; the vote-harness fixture
  sidecars get training/holdout windows ending at the fixture's last row (F6).
- G50 case C/D first draft graded the retry on a new version, so the pin path was never reached
  (M62 SURVIVED); fixed to grade the retry on the same version (M62 KILLED).

## 4. Open items (for Michael)

1. **Outcome-known log.** Nothing writes it; until the intake does, every live sealed grade is
   unproven (F1). The intake brief (6-P2) needs one line per draw at first read.
2. **`predictions/` is not git-ignored** (`git check-ignore` reports nothing for
   `predictions/sealed_pools.jsonl`, `pool_grades.jsonl`, and the new
   `sealed_pools.receipts.jsonl`, `*.lock`, `outcome_known.jsonl`). On a real tree these appear as
   untracked files. The ledger and grade file were already so before fix 4. `.gitignore` is not in
   the grading set; not changed.
3. **S140b in sealed cycles** is skipped, not rebuilt (Stage A Option B needs the Step 1 ruling).
4. **F6 label end** is a declared count, not a history hash (see F6).
5. **No attack agent** has run on fix 4 (CLAUDE.md asks for one before any Beta round).
6. Code gates' S2 mutant writes `prediction_generator.py` under `<out>/mut_pg/` and removes it at
   the end (pre-existing, `tests/test_grading_code_gates.py`); no `.py` is left under `data/`.

None of this is a hit-rate result. TFM's hit rate on untouched draws against `k/1000` is not
measured here: **UNAVAILABLE**.

## 5. Landing file list (grading set; sha256 from the worktree)

| File | Status vs main | sha256 | Origin |
|---|---|---|---|
| `chapter_13_diagnostics.py` | modified | `39d710c179765be0b6f994749f71c2abdd8c30e707b0e6c34b7549f74aa726ec` | **changed here (s11i)** |
| `chapter_13_orchestrator.py` | modified | `896045e5a53be67b66c2ed125828a3645da85a3f44fcc07f38d2045b713d7989` | **changed here (s11i)** |
| `prediction_generator.py` | modified | `f3934ab2f0319e5b6f61ba0bf34a2f23e356c82731c355ee599055b0ecafa57e` | **changed here (s11i)** |
| `docs/drafts/grading_v1/LOG_GRADING_FIX1_RUNS_20261128.txt` | new | `30dfa0c46cb01e60e5f6c414eb1228e689530d19636ff0e4a7177659db19ae5b` | copied unchanged |
| `docs/drafts/grading_v1/LOG_GRADING_MUTANTS_DRY_S11A_20261128.txt` | new | `5be2db064210ed65da92df22a18741fa602dc8932151af8343ece2b787cbea12` | copied unchanged |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_CODE_GATES_20261128.txt` | new | `21f953ad07bc986cd8c5a3b99c883721a0132759dc4a272ab2e30c290df4d951` | copied unchanged |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_GATES_20261128.txt` | new | `99b2053d062dcb03bdfcbed3e435112740ab8f113a1d92bf4a4fab6c4e1d8aac` | copied unchanged |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_MUTANTS_20261128.txt` | new | `8cda56bdef8244c81deea516b50d354da6224d1536df80cc161a0961eaa6d421` | copied unchanged |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_SUITES_20261128.txt` | new | `4decf1259b453debbb73aaecc02be2fe9ccb88b65023f0fa101a555c2de20caa` | copied unchanged |
| `docs/drafts/grading_v1/LOG_GRADING_TESTS_UNPATCHED_20261128.txt` | new | `1f58750fd68600589aee347b5ecb1c73142f12ab662c1cf2999952d6d69ef350` | copied unchanged |
| `docs/drafts/grading_v1/READY_GRADING_CODE_20261128.md` | new | `5b5b1521e2b2bbf11001746805e0433d252c806b181d98e5dee7160ff29697b6` | copied unchanged |
| `docs/drafts/grading_v1/READY_GRADING_FIX1_20261128.md` | new | `382eed761180265662f7c47ce2c4583f0736866293fb22ca58342c96d1fd2363` | copied unchanged |
| `docs/drafts/grading_v1/READY_GRADING_FIX2_20261128.md` | new | `fd7d6f0fb046b0b68fc5543a87f1b4c6ad2f1fe664d7d950b794424d648000a7` | copied unchanged |
| `docs/drafts/grading_v1/READY_GRADING_FIX3_20261128.md` | new | `fab8b268ccc6147701da590026ba8e4f3e82809ed869b687999cdeb352958328` | copied unchanged |
| `docs/drafts/grading_v1/READY_GRADING_SYNC_20261128.md` | new | `a839e380c1692450cedf72e37ee42d4a1a65ded8f794cfca14e9c64466ef2d58` | copied unchanged |
| `docs/drafts/grading_v1/READY_GRADING_TESTS_20261128.md` | new | `4a5d1d6213281d48d7c3438d0ef509f77dd29ba674a34b56ce862346c69341a5` | copied unchanged |
| `docs/drafts/grading_v1/fix1_copyin_sha256.txt` | new | `9b14b2e4f51719b0a83ea202219c63b34de218ceb2d104d340a1ccc03eabaf26` | copied unchanged |
| `docs/drafts/grading_v1/fix1_repro_before_after.txt` | new | `4ff91137ac4190384bb521d694d987391308e0be700c3afa5bd78538c94e3933` | copied unchanged |
| `docs/drafts/grading_v1/fix2/LOG_GRADING_FIX2_RUNS_20261128.txt` | new | `06875d40e015c8d92af15059183f201f6927fa4db57e23141500e529fa317ca9` | copied unchanged |
| `docs/drafts/grading_v1/fix2/attack2_after_20261128.txt` | new | `567d613d132cd62677d0370058727c709c27bf00380d5d9d8fc369080a2d1fe7` | copied unchanged |
| `docs/drafts/grading_v1/fix2/attack2_before_20261128.txt` | new | `d18f9bd64b40f4cbb20eb9b105f1588a35c64d35248993d2f3828ed4c1933655` | copied unchanged |
| `docs/drafts/grading_v1/fix2/chain.sh.txt` | new | `fba2047e449f6da1369ae42996fcaa3c6253e4d407fff02c60b1be0be04b5ce1` | copied unchanged |
| `docs/drafts/grading_v1/fix2/fix2_copyin_sha256.txt` | new | `01e53fe4800160120ba2a262e01841ed97141ef9a95d00e25ac061f1e8bc26bf` | copied unchanged |
| `docs/drafts/grading_v1/fix2/new_gates_before_20261128.txt` | new | `8a2d11a21b53db7d7b322ca66fb950f5581484f5117ba209b27b408424e6679f` | copied unchanged |
| `docs/drafts/grading_v1/fix3/LOG_GRADING_FIX3_RUNS_20261128.txt` | new | `efcaf0296e50423763c6687d57857e4953858c88e0b93d2632c06f66a385d507` | copied unchanged |
| `docs/drafts/grading_v1/fix3/chain1.sh.txt` | new | `e0b2add66e46592ea4d7d0e59f25373fc3d7a943b07a715f3cf52bdc3eba1768` | copied unchanged |
| `docs/drafts/grading_v1/fix3/chain2.sh.txt` | new | `dce62c866d0537a1cb87008392380104916a26fed7bbc8f9b8b1aa060169d49b` | copied unchanged |
| `docs/drafts/grading_v1/fix3/chain3.sh.txt` | new | `01a4bc1fe386cb96ab3d713286ed67cb7d515f4efcb5afd7cb205971a74d8030` | copied unchanged |
| `docs/drafts/grading_v1/fix3/fix3_before_after.txt` | new | `a0433cf29828f2e0e7647152acc98687505ae877d40fbea284ba544f12e605db` | copied unchanged |
| `pool_contract.py` | new | `4ae61814a4ea20f84f39abc153e2f629c9f529f130cb0cda3acb25f120f72ec4` | **changed here (s11i)** |
| `tests/test_grading_code_gates.py` | new | `e5ff00f2c569e20f1b7c6ea2dfb956122443d0ac92eaf28b700e457140e3ee0d` | **changed here (s11i)** |
| `tests/test_grading_link.py` | new | `c3ddd9a36720de8237248d14945f3d39e5a9f6fade05419ea64535757a406fae` | **changed here (s11i)** |
| `docs/drafts/grading_v1/fix4/SUMMARY1.txt` | new | `69411c897ae654b414cbb818e9706c62a66704c51d1ee3802cf4c3576f04b3a3` | new (s11i) |
| `docs/drafts/grading_v1/fix4/SUMMARY2.txt` | new | `7f863aa49c2fbe90eb2e0e233c78cc83070c945e9387c0649153bdbafed409d3` | new (s11i) |
| `docs/drafts/grading_v1/fix4/c01_grading_code_gates.log` | new | `4b2171c9143c02a5d47421849d032629e553826d1b4cf744b3e9282f48ab88c6` | new (s11i) |
| `docs/drafts/grading_v1/fix4/c02_step1_screen_full.log` | new | `4c88e43e4349d9dfe0db6b1c6d700cd1e721b6824f36989137eaac0a6ca3881d` | new (s11i) |
| `docs/drafts/grading_v1/fix4/c03_1b_step6_nn_refusal.log` | new | `87e3d16139e183b3eea09f3859a82c621a85d32815cf22eae2f6f369afaecfa2` | new (s11i) |
| `docs/drafts/grading_v1/fix4/c03b_1b_step6_nn_refusal_abs_out.log` | new | `fa7f1ec0a3c51500740e5a02500bb2121a5095e60a662c7c07b12fb04c001fd7` | new (s11i) |
| `docs/drafts/grading_v1/fix4/c04_item4_step2_reach.log` | new | `6e72c15e5dcf6c1baf09b7d235fc3167ffe4faeeb522bfe0269a8bc8f6ca2f0f` | new (s11i) |
| `docs/drafts/grading_v1/fix4/c05_e2e_vote_harness.log` | new | `2e2cad0281c86a045731c3d2b964add7c80f2043d976986bca2ded3fe9c358b2` | new (s11i) |
| `docs/drafts/grading_v1/fix4/c06_e2e_vote_ordering.log` | new | `22778ec502cd17df9372a1f8d9bd0c1852da0eb706e5dc33a45f090ff307c9b6` | new (s11i) |
| `docs/drafts/grading_v1/fix4/c07_e2e_vote_ll5.log` | new | `07dad8b02feccf5f96525211867433b1666f16555167500bd0efe7ed230a0b3c` | new (s11i) |
| `docs/drafts/grading_v1/fix4/c08_ll6_inference_bundle.log` | new | `63aef15bd111a3316e20c6bc665bcbbdf24174ee0fee2874b16725e2f072fbb0` | new (s11i) |
| `docs/drafts/grading_v1/fix4/c09_ll7_signed_attribution.log` | new | `eb90b0587ca9dd10ce415d33ee87115fa0e8e77d8cb0f6771bb02e53af7c277e` | new (s11i) |
| `docs/drafts/grading_v1/fix4/c10_ll8_attribution_cycle.log` | new | `b54dc023e504a7357b51e4413bf8a02b109e30364829e8c286d48c00d69e3d63` | new (s11i) |
| `docs/drafts/grading_v1/fix4/c11_ll_feature_settings.log` | new | `88732bd3ee14e75a6263f53d7f434266ebd20c6933a2bd01c3bc9bacb2b255bb` | new (s11i) |
| `docs/drafts/grading_v1/fix4/c12_registry_ll_register.log` | new | `20de4ff50cfd94ada73402ae34dacc73cbe0c7239f02298466ae4ba0a64c4c8e` | new (s11i) |
| `docs/drafts/grading_v1/fix4/c13_selfplay_nn_all.log` | new | `411a98dd163929f8165a3f9d32c132e6b274c91fc45f3bc0110b617205d40895` | new (s11i) |
| `docs/drafts/grading_v1/fix4/c14_e2e_walk_forward_selftest.log` | new | `f05a8adb446ef21969d42e6b8e5fa7edf617215652ca09ce1faea4ddd354c180` | new (s11i) |
| `docs/drafts/grading_v1/fix4/chain1.sh.txt` | new | `9413554269282dbaa41af8a1e7b4d812f2ae7d0cc6eb2467e36b5a0a6b281920` | new (s11i) |
| `docs/drafts/grading_v1/fix4/chain2.sh.txt` | new | `ddd1a1892055d5d386bfda3bf7912239e75c47af00d5584b0f3bfa68c7053722` | new (s11i) |
| `docs/drafts/grading_v1/fix4/f01_grading_link_gates.log` | new | `9d3132a4a4715866d52468be45d047b00ec83e34083ba35bb5543e5824eac916` | new (s11i) |
| `docs/drafts/grading_v1/fix4/f02_grading_link_mutants.log` | new | `213a96e8cb25fe6ad1df67d770a57fd91433f194ca301438207b99717140efab` | new (s11i) |
| `docs/drafts/grading_v1/fix4/f03_grading_code_gates.log` | new | `888c13cf487c862a8b60c5ef51c4a82a954e7d4a516882778292cc343381d640` | new (s11i) |
| `docs/drafts/grading_v1/fix4/fix4_copyin_sha256.txt` | new | `6b7f292a2cd16e5183aed5ff555ab15fba4a824d0691c066682d5ccd64e3a8a9` | new (s11i) |
| `docs/drafts/grading_v1/fix4/g30_tmpdir_before_after_20261129.txt` | new | `c786452da2cb80f2060c60587acf6325c1fffc7c511dcb3bfebd3186635fa438` | new (s11i) |
| `docs/drafts/grading_v1/fix4/m00_grading_link_gates.log` | new | `b0b49d3c88d365494276397445faa723d09ba8fb446154046d5cb5441d7229b5` | new (s11i) |
| `docs/drafts/grading_v1/fix4/m01_grading_link_mutants.log` | new | `0f6152e2f9f55792f77a5da57e530a1ceb441051467c76f682eab4261dcc9811` | new (s11i) |
| `docs/drafts/grading_v1/fix4/new_gates_before_20261129.txt` | new | `81e15cdc1fd4a7529becb412ce4f5719400de7468eb9e45becc531523e089ab9` | new (s11i) |
| `docs/drafts/grading_v1/fix4/r08_ll6_inference_bundle.log` | new | `303ac624e4cee07964c2f28d7df5ffd1cb52b1cf2de5befc9befe61a807d325a` | new (s11i) |
| `docs/drafts/grading_v1/fix4/r09_ll7_signed_attribution.log` | new | `e5f2cd490761821e91c6e692a2d5a2fe52e662f98f89ca314ef84e9d489f982b` | new (s11i) |
| `docs/drafts/grading_v1/fix4/r10_ll8_attribution_cycle.log` | new | `c1e70e8dcc0983647b7878a4bb58178f9d74528f1328a8b09f00ec4d21d74930` | new (s11i) |
| `docs/drafts/grading_v1/fix4/root_tests_before_after_20261129.txt` | new | `0f0ea464d39f1d19102d8377f0ef91023b674ca3852337da50d66cc87068a4b6` | new (s11i) |
| `docs/drafts/grading_v1/READY_GRADING_FIX4_20261129.md` | new | this file | new (s11i) |

The lead's `FILES.txt` needs the fix-4 files above (`fix4/` and this report) added. The `.sh.txt` chain
scripts are records, not run by any code. The `fix4/*.log` files are git-ignored (`git status
--ignored` shows them as `!!`): landing them needs `git add -f`. Run output (`data/`, `logs/test_item4_step2_reach`,
`logs/test_step2_*`) was moved to `/mnt/scratch/tfm_scratch_gradefix4/moved_out/`; no `.py` is left under `data/` or `logs/`.

Owner landing: Michael commits and dual-pushes. Item 4 lands first (owner order); its set is
unchanged and not listed here.
