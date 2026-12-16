# LANDING RECORD s354a: d2 (B136) master-list record, rows B149 and B150 (2026-12-13)

Documents task s354a, Team Alpha (Claude). Worktree on main `7f92422`. Nothing committed or pushed; no code edited; no
pipeline, GPU, rig or ssh. **Nothing here measures hit rate.**

## Prior record

### 1. Searches run (worktree at `7f92422`, `/bin/grep` so `.json` is not skipped)

Pattern `P = 'ijson|allow_nan|4,?300 digits|yajl2_c|temporal_stability_(std|trend).*(NaN|nan)|non-finite feature|NaN feature|read.path split'`, case-insensitive:

```
for s in docs/PROJECT_FILE_CATALOG.md 'docs/TB_RULING_*' 'docs/TB_RULING_REQUEST_*' 'docs/PROPOSAL_*' \
         'docs/CHAPTER_*' 'docs/*_AUDIT.md' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/; do
  /bin/grep -rlEi "$P" $s; done
git show 7f92422:docs/TODO_CONSOLIDATED.md | /bin/grep -nEio "$P"
/bin/grep -nEi 'NaN|Infinity|isfinite' docs/LEADS.md docs/BACKLOG.md
/bin/grep -nEi 'ijson|non-target|other feature|4,?300|requirements|Step 3.*(NaN|write)' \
   <s335a worktree>/docs/drafts/b136_round_20261213/PRIOR_RECORD_s335a.md
```

Hits: catalog 0; TB_RULING 1 (`TB_RULING_S177_KPI_GOVERNANCE.md:581`, `allow_nan=False` on a KPI writer: other
subject); TB_RULING_REQUEST 0; PROPOSAL 1 (`PROPOSAL_WATCHER_KPI_GOVERNANCE_STATES_v1_1.md:426,435,471`, KPI writer:
other subject); CHAPTER 0; AUDIT 0; BACKLOG 0; LEADS 0 for the pattern (the NaN/Infinity grep hits only the word
"provenance"); TODO on `7f92422` 0; exchange 3: `X-U34B-DESIGN_R3_BETA_REVIEW.md:52` and its Alpha reply `:14,151,177`
(`allow_nan=False` for U-34 provenance records: other subject), `X-ITEM4C_R1_ALPHA_REVIEW_REQUEST_code.md:38,102`
(N-1: a truncated scored file under on ends Step 5 with an ijson traceback; related to B150's ijson-path traceback).

### 2. Documents that already decide, authorise, schedule or record the subject

- Owner card answers 2026-12-13 ~18:56 (F2, F3) and 18:13 item 6: `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:1182-1185` (git-ignored).
- B136 rulings (`:798`, `:804-807`, `:828-832`, `:902-904`, `:923-926`, `:939`, `:948-949`, `:1153-1155`), as listed in READY_s337a §8.
- Row B136 (`docs/TODO_CONSOLIDATED.md`, the row itself); row A5 (Stage 2 Q2, `holdout_quality` null under strict).
- `PRIOR_RECORD_s335a.md:64` (ijson unpinned, NEW to the list, s331a A2), `:121`, `:137-138` (NaN target on the json path; ruled 16:24).
- `X-ITEM4C_R1_ALPHA_REVIEW_REQUEST_code.md:102` (N-1, ijson traceback on a truncated file).
- READY_s337a §7, §8; ATTACK_s346a §0-§6.

### 3. Labels

| Item | Label |
|---|---|
| B136 landing note (rulings, exits, messages) | ALREADY RECORDED (READY_s337a §8; rulings above) |
| A5 null-target note | ALREADY RECORDED (ruling `:923-926`; READY_s337a §8) |
| F1 item4c gate narrowed to one child | NEW to the list (ATTACK_s346a F1); behaviour ruled 06:44, `:804-807` |
| F2 ijson segfault, row B149 | NEW; stated limit by owner ~18:56 |
| F3 read-path split, row B150 | NEW; related: X-ITEM4C R1 N-1 (ijson traceback, truncated file) |
| Step 3 can write NaN into a feature field | NEW (this record, section 3) |
| F4, F5 stated limits | ALREADY RECORDED (READY_s337a §7.2, §7.1) |
| F6, F7, F8 | NEW to the list (ATTACK_s346a) |
| ijson unpinned | ALREADY RECORDED (s331a A2; PRIOR_RECORD_s335a:64); version now named |
| B147 in the totals | ALREADY RECORDED as a row (d1); the count is NEW |

No item CHANGES A RULING.

### 4. Not searched

The Zeus/rig hosts, ser8 archives, the private repository, project files not in the repository, and other
unlanded worktrees (B146's work). Step 1's NPZ metadata writer was not read (B150 item 3).

## 1. What was done

Base: `/home/michael/tfm_worktrees/_briefs/20261213/d1_todo/merged.md` (sha256
`4d956fa8a9da79be946896c821ccab741479faeb82b7b50ae91208d676d45cc2`) copied to `docs/TODO_CONSOLIDATED.md`, then
five edits, nothing else:

1. Header note (new line above s348a's): what this landing adds, 438 rows, 312 open.
2. Row A5 status cell: the 10:27 null-target note (READY_s337a §8 text), count unchanged.
3. Row B136 status cell: the d2 landing record (READY_s337a §8 text) brought current with s346a F1-F8 and the ijson
   version and backend; B136 stays OPEN, counted NONE (its done-when needs WATCHER, switch on, looping back in a test).
4. New rows B149 (F2) and B150 (F3, with the Step 3 finding), after B148.
5. Delta note after s348a's: B147, B149, B150 each NONE; NONE 146 to 149, open 309 to 312, rows 435 to 438; 0b (B)
   NONE 80 to 83, rows 147 to 150. B146 not added.

Row count check: 50 rows `B100`-`B150` in the table (B146 absent).

## 2. Inputs (read only) and their state

- Build s337a: `READY_s337a.md` sha256 `4ab15be0057316e8a01ee978b79b131cf487ed303c247f48ebe1bdde53a844de`,
  `package_s337a.diff` `e789c27758d241ee65b78d8c5ad0498e7c5ec1149a46129610c18785f0902768` (from `SHA256SUMS_s337a`).
- Attack: `ATTACK_s346a.md` (s346a worktree), F1-F8, no BREAK.
- Prior record: `PRIOR_RECORD_s335a.md` `df3266bb225a3cc7529a17e70a6ddb96d0fe7eb69ebe0f835ab517338b3f663a`.

## 3. Step 3 finding: can Step 3 write NaN or Infinity into a feature field?

**It can. Measured on synthetic histories; not established for a production-length history.**

Writers and casts (read on `7f92422`):
- `full_scoring_worker.py:866` `json.dump(results, f, indent=2)` and the merge `run_step3_full_scoring.sh:1392`
  `json.dump(all_survivors, f, indent=2)`: default `allow_nan=True`, so a NaN is written as the token `NaN`. The merge
  reads chunks with `json.load` (NaN-tolerant).
- Casts keep NaN: `full_scoring_worker.py:429`, `:441`, `:456` (`float(v)`), `survivor_scorer.py:843`
  (`float(stacked_cpu[i, j])`), metadata `survivor_scorer.py:111-117` (`float(meta[field])`).
- The only finiteness check in Step 3's feature path is the per-seed sieve pair under `on` (`survivor_scorer.py:120-131`).

Sources:
1. **Batch path** (production, `full_scoring_worker.py:410` -> `extract_ml_features_batch`): with exactly one
   temporal window, `temporal_stability_std` (torch unbiased std, `survivor_scorer.py:775`) and
   `temporal_stability_trend` (divided by `((x - x_mean) ** 2).sum()` = 0, `:781`) are NaN. One window occurs when the
   train history has exactly `temporal_window_size // 2` draws (`:761-769`; searched sizes `[50, 100, 150, 200]`,
   `run_scorer_meta_optimizer.py:69`, or 50-100, `generate_scorer_jobs.py:58`; window counts 3-10, `:70`, `:59`), so
   25-100 draws. The sequential fallback guards it (`:490-495`: numpy std, ddof 0; polyfit only with more than one window).
2. **Both paths**: a train history of one draw gives NaN `pred_std`, `residual_std`, `actual_std` (torch unbiased std;
   batch `:688`, `:695`, `:700`; single `:504-506`, `:531`). An empty history returns the empty-feature dict (`:647-648`, `:437-438`).
3. **Not established**: the 18 legacy NPZ metadata fields (e.g. `skip_entropy`) are copied in unchecked
   (`:111-117`); whether Step 1 can write a non-finite value there was not read.

Guarded (read): battery FFT/autocorrelation (`survivor_scorer.py:332`, `:350`, `:366`, `:378`); residue KL clamp
(`:750-751`); global features (`models/global_state_tracker.py:156`, default state under 100 draws; `:59`, `:200`,
`:312`); `holdout_quality` uses rates and means only (`holdout_quality.py:61-`).

Probe (`logs/s354a/probe_step3_nan.py`, CPU, `CUDA_VISIBLE_DEVICES=""`, java_lcg, mod 1000, 2 seeds, random
history; output `logs/s354a/probe_step3_nan.out`):

```
n=1                     n=    1 W=100 K=5 batch  non-finite=['actual_std', 'pred_std', 'residual_std'] json_has_NaN_token=True
n=1                     n=    1 W=100 K=5 single non-finite=['actual_std', 'pred_std', 'residual_std'] json_has_NaN_token=True
n=2                     n=    2 W=100 K=5 batch  non-finite=[] json_has_NaN_token=False
one window (n=W/2)      n=   50 W=100 K=9 batch  non-finite=['temporal_stability_std', 'temporal_stability_trend'] json_has_NaN_token=True
one window (n=W/2)      n=   50 W=100 K=9 single non-finite=[] json_has_NaN_token=False
two windows (n=60)      n=   60 W=100 K=9 batch  non-finite=[]
production-like         n= 5000 W=100 K=9 batch  non-finite=[]   (single: [])
```

Scan of every `survivors_with_scores*.json` over 1 KB in the main tree (4 files: `./survivors_with_scores.json`,
`results_archive/{synthetic_baseline,phase0_baseline}/survivors_with_scores.json`,
`phase0_baseline/survivors_with_scores_partial.json`) for a bare `NaN`/`Infinity` token: 0 in each.

Tied to hit rate: a NaN feature that reaches training on the plain-json path changes what the trees learn from that
column (XGBoost and LightGBM read NaN as missing) with no record, and the pool is graded as if the column were clean.
What would settle the open part: read Step 1's writer for the 18 merged metadata fields; list the train-history
lengths any configured run (main, selfplay, e2e fixtures) can hand Step 3; scan every retained Step 3 output.

## 4. Check output

`python3 scripts/todo_landing_check.py` (rc 0), on merged.md as copied and on the edited file:

```
todo landing check: pass against base HEAD
```

## 5. Hashes

- `docs/TODO_CONSOLIDATED.md`: `3ca7c4cee6ec2bbc1ba6670c13a4a60d2b41ecce9fc28e2de1ce82d5368038ac`
- base `merged.md`: `4d956fa8a9da79be946896c821ccab741479faeb82b7b50ae91208d676d45cc2`
- `logs/s354a/` (git-ignored): `probe_step3_nan.py` `ea696fc58c683b05a45946cb529b4b8b72ac982bd8b7b806bbe1d980eeaa3f76`,
  `probe_step3_nan.out` `dbf203ce187958012b90d7402f0cbd0b68855b8cb876fcaa01c7e13646debe85`,
  `probe_step3_nan.err` `796c5453850c72d4f0be6c9183442038e8f7e0ede760f5e7c7a693a4e1ec9e85`,
  `check_after.out` `e0b7eaf07fca629da237695ea72d5e65dd50e16b08f19954a3231ec95273bb59`,
  `todo_vs_merged.diff` `d983b7d59a629e25a1ad2a9c2b22b1cdcec8beb789e2be5a5c742d20aa55e7b8`.
  The probe is cited by row B150; the lead may move it into `docs/drafts/` before landing (logs/ is git-ignored).

## 6. Notes for the lead

- READY_s337a and ATTACK_s346a are cited by repo path `docs/drafts/step5_b136_20261211/`; they exist only in the
  s337a and s346a worktrees and must land with the package for those citations to resolve.
- F1 is to be named to Beta in the next exchange (written into B136's note).

## 7. Diff against merged.md (`diff merged.md docs/TODO_CONSOLIDATED.md`)

```
4a5,6
> **Brought current 2026-12-13 ~19:00 at `7f92422`** (documents task s354a, to land with the d2 (B136) package after d1; no re-audit of rows): row B136 takes the d2 landing record (build s337a, attack s346a F1-F8) and row A5 the 10:27 null-target note; new rows B149 (ijson `yajl2_c` segfault on integer tokens over 4,300 digits, a stated limit; owner 2026-12-13 ~18:56 F2: "Stated limit + row (Recommended)") and B150 (Step 5 read-path split for a NaN/Infinity outside the target, with the Step 3 finding; owner ~18:56 F3: "A: open a master-list row for the split between the two read paths. Mark that the plain-json path trains and publishes silently, which is the worse case, and record whether Step 3 can ever write NaN or Infinity into a feature field."). B147 (d1's row) was left out of B148's totals and is counted here. B146 is reserved by other unlanded work and is not added. No row closes. 438 rows, 312 open (section 1). Record: `docs/drafts/step5_b136_20261211/LANDING_RECORD_s354a.md`.
> 
202c204
< | A5 / not placed (Step 2; relates to P0-A, :270) [track A; lane -] | Step 2 feature contract `utils/feature_contract.py` (sha256 23d98c6d; strict mode fails closed on renamed or missing features) and the C2 before/after comparator `scripts/diagnostics/step2_parity_compare.py` (c389ad94), both only on `step2-repair` `930fa8b`. Still open on main: a label exception becomes `holdout_quality = 0.0` (`full_scoring_worker.py:463-524`); Steps 5 and 6 zero-fill missing features (`meta_prediction_optimizer_anti_overfit.py:748`, `:775`; `prediction_generator.py:1013`); no contract hash or contract-keyed study. Rows :270, :271 cover the LL-1/LL-2 parts only | [2026-12-07 20:34 owner: yes to the lead's answer: Q3: one real Optuna keying test when ported. Q4: its own Beta request with the port; OWNER_RULING_lead_recommends_20261207.txt. OPEN, waits on NONE; work: with the port, run one real Optuna keying test and send the port as its own Beta request. Counted NONE] [2026-12-07 evening: Q1, Q2 ANSWERED (owner 19:33, agreed as recommended, `OWNER_RULING_owner_questions_batch1_20261207.txt` item 1): under the strict feature contract Step 6 refuses the integer-survivor pool path and Step 5 refuses with holdout quality missing; strict stays opt-in. Left: Q3, Q4 (lead recommends, section 1) and the port. Counted LEAD-RECOMMENDS] [2026-12-07 triage: Stage 2 Q1 and Q2 (strict mode refuses the Step 6 integer path; Step 5 refuses a null `holdout_quality`) are owner questions, on the section 1 list; Q3 and Q4 are lead recommendations (`docs/drafts/todo_recount_20261207/OWNER_QUESTIONS_TRIAGE.md`)] NOT ON MAIN (lead-checked). Next: port onto item 4's `--step2-apply` path, rebuild or retire, with a record; the comparator lands with the harness (A4) or is retired [2026-12-04 night, s100r (sign-off s99v gaps 4, 5, 6; lane 1 gaps 4-6; BR3.11-3.13): decide with this port or retire: (a) Stage 2 owner questions Q1 (strict refuses the Step 6 integer path), Q2 (`holdout_quality` null under strict), Q3 (static check of the contract-keyed study), Q4 (Beta round), `READY_STEP2_WIRING_STAGE2_20261124.md:39-42` on `step2-repair`; (b) the branch's in-code `TODO(step2-wiring #1..#18)` anchors (14 present, only on `step2-repair`) are carried into the A5/A6/piece C port list or retired with the branch; (c) branch suites to port with the code: `tests/test_step2_wiring_stage2.py`, `tests/test_step2_wiring_stage3.py` (no main equivalent)] | br 2, br 3; wt W15 |
---
> | A5 / not placed (Step 2; relates to P0-A, :270) [track A; lane -] | Step 2 feature contract `utils/feature_contract.py` (sha256 23d98c6d; strict mode fails closed on renamed or missing features) and the C2 before/after comparator `scripts/diagnostics/step2_parity_compare.py` (c389ad94), both only on `step2-repair` `930fa8b`. Still open on main: a label exception becomes `holdout_quality = 0.0` (`full_scoring_worker.py:463-524`); Steps 5 and 6 zero-fill missing features (`meta_prediction_optimizer_anti_overfit.py:748`, `:775`; `prediction_generator.py:1013`); no contract hash or contract-keyed study. Rows :270, :271 cover the LL-1/LL-2 parts only | [2026-12-07 20:34 owner: yes to the lead's answer: Q3: one real Optuna keying test when ported. Q4: its own Beta request with the port; OWNER_RULING_lead_recommends_20261207.txt. OPEN, waits on NONE; work: with the port, run one real Optuna keying test and send the port as its own Beta request. Counted NONE] [2026-12-07 evening: Q1, Q2 ANSWERED (owner 19:33, agreed as recommended, `OWNER_RULING_owner_questions_batch1_20261207.txt` item 1): under the strict feature contract Step 6 refuses the integer-survivor pool path and Step 5 refuses with holdout quality missing; strict stays opt-in. Left: Q3, Q4 (lead recommends, section 1) and the port. Counted LEAD-RECOMMENDS] [2026-12-07 triage: Stage 2 Q1 and Q2 (strict mode refuses the Step 6 integer path; Step 5 refuses a null `holdout_quality`) are owner questions, on the section 1 list; Q3 and Q4 are lead recommendations (`docs/drafts/todo_recount_20261207/OWNER_QUESTIONS_TRIAGE.md`)] NOT ON MAIN (lead-checked). Next: port onto item 4's `--step2-apply` path, rebuild or retire, with a record; the comparator lands with the harness (A4) or is retired [2026-12-04 night, s100r (sign-off s99v gaps 4, 5, 6; lane 1 gaps 4-6; BR3.11-3.13): decide with this port or retire: (a) Stage 2 owner questions Q1 (strict refuses the Step 6 integer path), Q2 (`holdout_quality` null under strict), Q3 (static check of the contract-keyed study), Q4 (Beta round), `READY_STEP2_WIRING_STAGE2_20261124.md:39-42` on `step2-repair`; (b) the branch's in-code `TODO(step2-wiring #1..#18)` anchors (14 present, only on `step2-repair`) are carried into the A5/A6/piece C port list or retired with the branch; (c) branch suites to port with the code: `tests/test_step2_wiring_stage2.py`, `tests/test_step2_wiring_stage3.py` (no main equivalent)] [2026-12-13 (s354a, d2 landing record; text READY_s337a §8): owner 2026-12-12 10:27 (`OWNER_RULING_four_track_lanes_20261209.txt:923-926`): Step 5 refuses null targets (B136, exit 1, `B136_NULL_TARGET_IS_MISSING`); the strict Step 3 contract (Stage 2 Q2, `holdout_quality` null under strict) and this refusal must be reconciled before strict Step 3 lands. Count unchanged] | br 2, br 3; wt W15 |
364c366
< | B136 / Step 5, every model family fails (owner 2026-12-11 08:20) **HIGH** (owner 2026-12-11 08:44) [track C; lane Step 5] | Step 5 exits non-zero when every model family fails. Today a compare run in which every family failed ends with exit 0 (`meta_prediction_optimizer_anti_overfit.py:464`) and the canonical model files are the previous pass's, so WATCHER records a pass. WATCHER's loop-back waits for exit code 3 (`agents/watcher_agent.py:4107-4114`), which Step 5 never gives. With `--step2-apply on`, any failed family already ends the run with exit 1 (`:401-408`); that is not code 3 either. Owner, verbatim: "the Step 5 all-families-failed exit fix goes next after B94 lands, because B109 cannot be turned on without it." | [2026-12-11 (s265a): NEW ROW for recorded work, OPEN, not built. Starts after B94 lands (RF:426-428); both change the same file. Ruled 2026-12-07 19:44: Step 5 exits non-zero when every family fails, and WATCHER treats that as a loop-back to a new window search (`OWNER_RULING_owner_questions_batch2_20261207.txt:10`). Until now it was only question Q4 inside row B94, and was named on rows B109 and B129 (item 12 of the switch-on list) as needed before B109's switch goes on. Not in the B94 package (row B94, note of 2026-12-10 10:10: "Q4 (non-zero exit when every family fails) is NOT in this package"). Beta X-B109-LIMITS R1 Q8 confirmed the dependency by reading; its Q7 asks that the all-fail regression use the real Step 5 exit before activation. Done when a run in which every family really failed exits 3 and WATCHER, switch on in a test, loops back. Priority word: LEAD TO DECIDE; the list has no rule that passes HIGH on, B109 is HIGH by the owner's own word (2026-12-07 12:42) and its switch depends on this row. Counted NONE] | `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:426-430`; `docs/drafts/watcher_b109_20261210/PACKAGE_B109_FINAL.md:111`; `docs/exchange/from_beta/X-B109-LIMITS_R1_BETA_REVIEW.md` Q7, Q8; rows B94, B109, B129 |
---
> | B136 / Step 5, every model family fails (owner 2026-12-11 08:20) **HIGH** (owner 2026-12-11 08:44) [track C; lane Step 5] | Step 5 exits non-zero when every model family fails. Today a compare run in which every family failed ends with exit 0 (`meta_prediction_optimizer_anti_overfit.py:464`) and the canonical model files are the previous pass's, so WATCHER records a pass. WATCHER's loop-back waits for exit code 3 (`agents/watcher_agent.py:4107-4114`), which Step 5 never gives. With `--step2-apply on`, any failed family already ends the run with exit 1 (`:401-408`); that is not code 3 either. Owner, verbatim: "the Step 5 all-families-failed exit fix goes next after B94 lands, because B109 cannot be turned on without it." | [2026-12-11 (s265a): NEW ROW for recorded work, OPEN, not built. Starts after B94 lands (RF:426-428); both change the same file. Ruled 2026-12-07 19:44: Step 5 exits non-zero when every family fails, and WATCHER treats that as a loop-back to a new window search (`OWNER_RULING_owner_questions_batch2_20261207.txt:10`). Until now it was only question Q4 inside row B94, and was named on rows B109 and B129 (item 12 of the switch-on list) as needed before B109's switch goes on. Not in the B94 package (row B94, note of 2026-12-10 10:10: "Q4 (non-zero exit when every family fails) is NOT in this package"). Beta X-B109-LIMITS R1 Q8 confirmed the dependency by reading; its Q7 asks that the all-fail regression use the real Step 5 exit before activation. Done when a run in which every family really failed exits 3 and WATCHER, switch on in a test, loops back. Priority word: LEAD TO DECIDE; the list has no rule that passes HIGH on, B109 is HIGH by the owner's own word (2026-12-07 12:42) and its switch depends on this row. Counted NONE] [2026-12-12/13 (landing record s354a; text READY_s337a §8, brought current with attack s346a F1-F8): built in rounds s303a, s308a, s311a, s324a (attacks s305a, s310a, s317a, s331a) and held round d2 s337a (prior record s335a; attack s346a: no BREAK). Owner rulings, ruling file `OWNER_RULING_four_track_lanes_20261209.txt`: 12-12 01:11 item 4 (`:798`, test_watcher_b109_loopback fix folded in); 06:44 item 2 (`:804-807`, exit 3 only for real fit failures, a code fault in every family -> 1, single-model no-variance -> 3); 08:00 items 2, 3 (`:828-832`, target missing on every row -> 1, empty list -> 3, missing or unreadable file -> 1, A5 in the landing record); 09:38 item 4 (`:902-904`, any row lacking the target -> 1, field and count named; selfplay keeps its zero-fill); 10:27 (`:923-926`, null = missing); 13:57 item 6 (`:939`, a non-object row = missing); 16:24 items 4, 5 (`:948-949`, NaN/Infinity = missing, message names both problems; a non-number target exits 1); 12-13 question card (`:1153-1155`, NaN-tolerant parse, own parts). Step 5 now exits 3 when every family fails on real fit failures and 1 on code faults; before any family runs it exits 1 on a bad `--test-holdout`, a missing, unreadable or non-list survivors file, rows whose `features` is not an object, and any row whose `holdout_quality` is absent, null, NaN/Infinity, not a number, or not a JSON object, with one message naming the field, the count and each part (e.g. "missing from 14 of the 4,000 survivor rows (3 absent, 2 null, 2 NaN/Infinity, 7 not a number)"), on both read paths (ijson; json.load, NaN-tolerant). Selfplay's zero-fill and the loader are unchanged. Attack finding A5 (s310a): READY_s311a §6. Test fixture change (s346a F1): item4c gate `G0.compare_off_child_fail_rc_unchanged` now fails one compare child, not all four (`tests/test_item4c_history_binding.py:1639-1641` in the package; READY_s337a §4); its meaning (item 4c's check does not run under off) is kept and its mutant still dies. Every child failing under off is now B136's exit (1 on code faults, 3 on fit failures; 06:44, `:804-807`), tested in B136 a1-a4 (each `apply_off` and `apply_on`) and b1 (real children, off). Beta reviewed the old form (X-ITEM4C R1 `:112`); the change is to be named to Beta in the next exchange. The all-four-families-fail exit 1 case keeps its own tests, a3 and b1 `no_features` (owner 2026-12-13 18:13 item 6; s346a). Stated limits: (F4, READY_s337a §7.2) a target finite as float64 but beyond float32 (1e39, 3.5e38) passes the check, and each family then fails on an infinite float32 label: exit 1 by traceback, not the named message; (F5, §7.1) a file the check refuses is read a second time whole (281 MB, NaN in the last row: 26 s, max RSS 1.32 GB; clean file 15 s, 126 MB); (F2, owner 2026-12-13 ~18:56 "Stated limit + row (Recommended)") an integer token of more than 4,300 digits segfaults ijson 3.4.0.post0, backend `yajl2_c` (rc -11, no message), on base and package alike; the json path refuses it cleanly (exit 1); hand-made or damaged input only; row B149. F3 (a NaN/Infinity outside the target: ijson path traceback rc 1, plain-json path trains and publishes rc 0, identical on main): row B150. (F6) with no absent rows the message reads "(0 absent, ...)", s324a's form, where the owner's example has none. (F7) the item4c file header ("off must equal e29271d") does not yet name the one-child exception; one comment line if the file is touched again. (F8) a compare run with fit failures in some families and a code fault in another exits 1 (test a4): consistent with 06:44 "exit 3 only for real fit failures"; the mixed case is named here for the owner. Open for the lead: ijson (installed 3.4.0.post0, default backend `yajl2_c`, Python 3.10.12, `~/venvs/torch`) is in no tracked requirements file (s331a A2); without ijson the check gives the same messages word for word (s346a §5). Records in `docs/drafts/step5_b136_20261211/`: `READY_s337a.md` and `SHA256SUMS_s337a` (READY sha256 `4ab15be0...a844de`), `ATTACK_s346a.md` (written in worktrees s337a and s346a; the lead lands them with the package), `LANDING_RECORD_s354a.md`. Counted NONE] | `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:426-430`; `docs/drafts/watcher_b109_20261210/PACKAGE_B109_FINAL.md:111`; `docs/exchange/from_beta/X-B109-LIMITS_R1_BETA_REVIEW.md` Q7, Q8; rows B94, B109, B129 |
375a378,379
> | B149 / Step 5 read, ijson segfault on very long integers (owner 2026-12-13 ~18:56) [track C; lane Step 5] | An integer token of more than 4,300 digits anywhere in `survivors_with_scores.json` (the target or any other field) kills Step 5 on the ijson path with a segfault: rc -11, no message (attack s346a F2). ijson 3.4.0.post0, default backend `yajl2_c`, CPython 3.10.12 (`~/venvs/torch`): CPython refuses int-from-string above 4,300 digits and the C backend mishandles that ValueError. Other backends raise instead (`yajl2_cffi` JSONError, `python` UnexpectedSymbol, `yajl2` KeyError). The plain-json path refuses the same file cleanly (with B136: exit 1, "cannot be read as JSON"; before B136: a traceback). Same rc -11 on main and with the B136 package. Hand-made or damaged input only: Step 3's writer writes features as Python floats (`full_scoring_worker.py:429`, `:441`, `:866`; merge `run_step3_full_scoring.sh:1392`), never long integers. WATCHER would see rc -11, which is not 1. Possible fixes (ATTACK_s346a section 2), not chosen: refuse integer tokens longer than 4,300 digits before ijson reads the file, or read with json first when the file is small; either is new work for the owner to choose | [2026-12-13 (s354a, d2 landing record): NEW, OPEN, a stated limit for now (owner 2026-12-13 ~18:56, card F2, verbatim: "Stated limit + row (Recommended)"). Not in the B136 package. Not checked: other ijson versions; the non-default backends end to end. Counted NONE] | `docs/drafts/step5_b136_20261211/ATTACK_s346a.md` sections 0 (F2), 2 (F2 detail), 5; `docs/drafts/step5_b136_20261211/LANDING_RECORD_s354a.md`; `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:1182-1184` (git-ignored); rows B136, B150 |
> | B150 / Step 5 read paths split on a NaN/Infinity outside the target; can Step 3 write one (owner 2026-12-13 ~18:56) [track C; lane Step 5] | A NaN or Infinity token in `survivors_with_scores.json` anywhere other than the effective target (another feature; a top-level target shadowed by `features`; a duplicate key whose last value is finite) passes B136's check, which covers the target only. Step 5's loader then splits by read path (attack s346a F3, real single-model xgboost, 100 rows): the ijson path dies with an `IncompleteJSONError` traceback (rc 1), because the loader has no fallback on parse errors (`meta_prediction_optimizer_anti_overfit.py:1001-1031` on `7f92422`; `:1283-1310` with the package); **the plain-json path (`except ImportError`, `json.load`, `:1032-1034`) trains and publishes a model with the NaN feature value, rc 0, with no message: the worse case.** Identical on main. Which path runs depends only on whether ijson imports, and ijson is in no tracked requirements file (B136, s331a A2). **Can Step 3 write NaN or Infinity into a feature field? Yes, it can (measured on synthetic histories, s354a probe); not established for a production-length history.** Step 3's writers use `json.dump` with the default `allow_nan=True` (`full_scoring_worker.py:866`; merge `run_step3_full_scoring.sh:1392`), the casts keep NaN (`float(v)`, `full_scoring_worker.py:429`, `:441`, `:456`; `survivor_scorer.py:843`), and nothing in Step 3 checks feature finiteness (the one check is the per-seed sieve pair under `on`, `survivor_scorer.py:120-131`). Two sources measured: (1) batch path (the production path, `full_scoring_worker.py:410`): with exactly one temporal window, `temporal_stability_std` (torch unbiased std, `survivor_scorer.py:775`) and `temporal_stability_trend` (slope divided by `((x - x_mean) ** 2).sum()` = 0, `:781`) are NaN; one window happens when the train history has exactly `temporal_window_size // 2` draws (25-100 for the searched sizes, `run_scorer_meta_optimizer.py:69-70`, `generate_scorer_jobs.py:58-59`; searched window counts 3-10); the sequential fallback guards it (`:490-495`, numpy std, polyfit only with more than one window); (2) both paths: a train history of one draw makes `pred_std`, `residual_std`, `actual_std` NaN (torch unbiased std, `:688`, `:695`, `:700`; `:504-506`, `:531`). Not established: (3) NPZ metadata copied in unchecked by `float(meta[field])` (`survivor_scorer.py:111-117`; the 18 legacy fields, e.g. `skip_entropy`); whether Step 1 can write a non-finite value there was not read. Guarded (read): battery FFT and autocorrelation (`:332`, `:350`, `:366`, `:378`), residue KL (clamp, `:750-751`), the global features (`models/global_state_tracker.py:156` default state under 100 draws, `:59`, `:200`, `:312`), `holdout_quality` (rates and means only, `holdout_quality.py:61`). With a 5,000-draw synthetic history, no non-finite feature on either path; the four `survivors_with_scores*.json` files in the main tree hold no NaN/Infinity token. Tied to hit rate: a NaN that reaches training silently changes what the trees learn from that column (XGBoost and LightGBM read NaN as missing) with no record of it, and the pool built from that model is graded as if the column were clean. What would settle it: read Step 1's writer for the 18 merged metadata fields; check which train-history lengths any configured run (main, selfplay, the e2e fixtures) can give Step 3; scan every retained Step 3 output for NaN/Infinity tokens. Candidate fixes, flag-selectable, current behaviour the baseline: Step 3 refuses or records non-finite features (`allow_nan=False` or a check before the dump); Step 5's check extends to every feature on both paths; the ijson path falls back to `json.load` like the check does | [2026-12-13 (s354a, d2 landing record): NEW, OPEN, not built, outside the B136 rulings (16:24 and 12-13 cover the target only). Owner 2026-12-13 ~18:56, card F3, verbatim: "A: open a master-list row for the split between the two read paths. Mark that the plain-json path trains and publishes silently, which is the worse case, and record whether Step 3 can ever write NaN or Infinity into a feature field." Counted NONE] | `docs/drafts/step5_b136_20261211/ATTACK_s346a.md` sections 0 (F3), 2 (F3 detail), 5; `docs/drafts/step5_b136_20261211/LANDING_RECORD_s354a.md` section 3 (Step 3 finding, probe `logs/s354a/probe_step3_nan.py` and `.out`, git-ignored, sha256 there); `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:1182-1185` (git-ignored); rows B136, B149, A5 |
523a528,529
> 
> [2026-12-13 ~19:00 (s354a, to land with the d2 (B136) package, after d1): delta from the s348a note. Rows B147 (land_defaults `--part compare`, FIFO hang; d1's row, left out of the s348a totals), B149 (Step 5 read, ijson segfault on very long integers, a stated limit) and B150 (Step 5 read-path split on a non-target NaN/Infinity; Step 3 finding), each NONE. B146 is reserved by other unlanded work and is not counted here. No row closed: B136 stays open under NONE. 0b (B): NONE 80 to 83, rows 147 to 150. Totals: NONE 146 to 149, open 309 to 312, rows 435 to 438. HAND 15, DONE 102, PARKED 10, SUPERSEDED 3, UNKNOWN 11 unchanged. The table above is not redrawn.]
```

## 8. Lead note at landing (2026-12-15): a main red that d2 fixes (b109)

`tests/test_watcher_b109_loopback.py::test_gate[g_real_compare_runner]` was red in BASE only in the d2 full proof
(2026-12-14; BASE 1 failed / 218 passed, NEW 219 passed). Main's stub in that test writes a canonical sidecar, which is
refused since B94 option D (`c832b4f`); d2's package updates the test (exit 3 for B136 fit failures; sidecar to
`S88_COMPARE_CHILD_SIDECAR`), so NEW passes. It is a main red fixed by d2, not a d2 regression. Prior record: not
recorded as a main red in `PROOF_s289a.md`, the master list, `LEADS.md`, `BACKLOG.md` or the B94 drafts (searched
2026-12-14 15:4x); only `READY_s193a` names the case. Recorded here per the owner (2026-12-14 15:37, 15:54, 16:09 item 4).
