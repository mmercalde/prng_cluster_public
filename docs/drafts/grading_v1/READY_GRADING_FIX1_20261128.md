# READY · Grading link + W2 · fix pass 1 (s11e) · 2026-11-28

Team Alpha task agent s11e. Worktree `/mnt/scratch/tfm_worktrees/sub/20261128-194800-s11e_gradefix_r2`,
main `435a46b`. **Nothing was committed or pushed. Nothing was launched** (no pipeline, no WATCHER,
no relay, no real run). No GPU (`CUDA_VISIBLE_DEVICES=""` on every python run), no rigs, no ssh. The
main tree was only read. Synthetic draws only; no draw value was read or printed (one key-only count
on the main tree's `daily3.json`, dates and sessions only, §Deviations 5). All run outputs and
`TMPDIR` are in `/mnt/scratch/tfm_worktrees/sub/s11e_out/`, outside the worktree.

## Prior record

### Searches run (this worktree = main `435a46b` + the s11c files)

1. `/bin/grep -rlniE 'TARGET_MISMATCH|SEAL_UNPROVEN|earliest (dataset )?version|first version (that )?holds|grade_new|consecutive_misses.*(twice|once per)|survivors-scored.*intersection|next draw after|history_last'`
   over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_*
   docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`
   → **0 files**.
2. `/bin/grep -rniE 'TARGET_MISMATCH|SEAL_UNPROVEN|grade_new' docs/ logs/` (outside `grading_v1/`) → 0 hits.
3. `/bin/grep -nE 'published_utc|stamp' docs/DATASET_PUBLICATION_SCHEMA_v1.md`; `WP-1` in
   `docs/PROPOSAL_FINDINGS_20261113_RESOLUTION_v1_1.md`; `O3` in `docs/CHAPTER_7_AUDIT.md`.
4. Read in full: the attack report `…/20261128-183614-s11d_gradeattack/docs/drafts/grading_v1/ATTACK_GRADING_20261128.md`
   and its scripts and logs in `attack_s11d/`; the plan
   `…/20261128-163255-s10b_grading/docs/drafts/grading_v1/PLAN_GRADING_LINK_W2_20261128.md` (its own
   prior record covers the full required scope for this link); `READY_GRADING_SYNC_20261128.md`;
   owner records `logs/e2e_session/OWNER_RULING_grading_link_20261128.txt` and
   `OWNER_RULING_architecture_reference_20261128.txt` (main tree); Beta
   `docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md` Q3 (main tree, `:58-64`).

### What already records the subject

| Record | What it says |
|---|---|
| `ATTACK_GRADING_20261128.md` B1, B2, B3, N1-N8 | The breaks fixed here, with repros. |
| `READY_GRADING_CODE_20261128.md:68-72` (deviation 4) | The old frozen rule: `exact` for a direct successor, else `bound`; no `published_utc` → `ERROR_NOT_FROZEN`. Changed here (B1, N2). |
| `READY_GRADING_TESTS_20261128.md:116` | The legacy `consecutive_misses` rule. Unchanged for legacy. |
| `docs/DATASET_PUBLICATION_SCHEMA_v1.md:42-58,80` | Version files `daily3-<UTC>Z-<sha256[:12]>.json` are immutable; the `<UTC>` stamp is the publication time ("redundant with the timestamp inside `version_id` by construction"). B1 reads these. |
| same, `:94-104` (§4) | Lineage is append-only; a correction opens a new lineage with `predecessor_sha256: null`. |
| Plan §2 item 5; `docs/DAILY3_CONSUMER_CONTRACT_v1.md:445` | Canonical row order (evening before midday) moves row indexes after a release. Why B2 uses real-time order. |
| `docs/PROPOSAL_FINDINGS_20261113_RESOLUTION_v1_1.md:46` (WP-1), `docs/CHAPTER_7_AUDIT.md:125` (O3) | Which index Step 6 *should* vote at is open. Not decided here. |
| Owner ruling 2026-11-28 (2) | Earliest sealed pool counts, later ones SUPERSEDED. Unchanged. |

### Labels

| Item | Label |
|---|---|
| B1 fix: first publication from the version files; `ERROR_SEAL_UNPROVEN` | NEW (it replaces the `bound` rule ALREADY RECORDED at `READY_GRADING_CODE:68-72`; that rule was not an owner ruling) |
| B1 fix: target absent from the whole producer dataset (closes N6) | NEW |
| B2 fix: `ERROR_TARGET_MISMATCH`; Step 6 refuses a non-next target | NEW |
| B2 order: real time (midday before evening) | NEW (an interpretation; owner question 1) |
| B3 fix: counter moves only on a newly written grade | NEW |
| N2 fix: no `published_utc` → retryable | NEW (changes `READY_GRADING_CODE:71-72`, not a ruling) |
| N7 fix: `--survivors-scored` refused under `intersection` | NEW |
| N1 torn line, N3, N4, N5 | ALREADY RECORDED (attack NOTES) — status, not fixed here |

### Not searched

The host outside the named trees, ser8 archives, the private repository, project files not in the
repository, rigs.

## Deviations from the brief, and choices, said first

1. **"Date and session order" is read as real time** (midday before evening, `pool_contract.time_order_key`),
   not canonical row order. Reason: canonical order moves a row's position when a later evening
   arrives (plan §2 item 5), so a check by canonical position would give a different answer
   depending on when Chapter 13 runs. Real-time position does not move once the draws before the
   target are in. Effect: the attack's `[A2a]` case is now also `ERROR_TARGET_MISMATCH`. The attack
   did not claim `[A2a]` as a break, because it touches WP-1. **This is owner question 1.**
2. **More fixtures than record B relied on a mismatched target.** The brief named
   `tests/test_grading_link.py:859` (record B). Records E1, E2 and F in the same fixture, and the
   unit gates G03, G05 and G10, also sealed on V1 (which ends at day 199 midday) for targets after
   199 evening. All of them now use `rec_next()` (`tests/test_grading_link.py:321`): the history
   that ends right before the target. G22's second run targeted the draw two ahead, so it now seals
   the same next draw again; it still tests append-only. G11, G12 and G30 are replays on one fixed
   file whose targets follow the file's own index; they now grade with `mode="replay"`. B1 and B2
   are live rules. In `tests/test_grading_code_gates.py`:
   - U7 moves to `mode="replay"` for the same reason.
   - U3 and U4 get the true `predecessor_sha256`.
   - U1's "no published_utc" now expects `ERROR_SEAL_UNPROVEN`, which is the N2 change the brief asked for.
   - S2, S4 and the S2 mutant used targets that are not the next draw. They now use 2020-04-30
     midday, and S4 seals that one target.
3. **What "cannot be established" means (B1).** If the grading version's `predecessor_sha256` is the
   record's `dataset_sha256`, the check is `exact`: the grading version's own `published_utc`
   decides, as before. Otherwise the grader reads the version files in the pointer's directory.
   The pool counts only if no version file published at or before `generated_at_utc` holds the
   target. The result is `ERROR_SEAL_UNPROVEN` (non-final) when:
   - no records are given;
   - the grading version is not in the records at its `published_utc`;
   - its predecessor is not in the records; or
   - a version file published before the seal cannot be read or verified.

   **Limit:** if a version file was deleted, the grader cannot see it. If that deleted file held
   the target before the seal, the grade still counts. The schema says version files are never
   deleted (§1). That is the only protection.
4. **Two new states** instead of reusing old ones:
   - `ERROR_SEAL_UNPROVEN`: not final; a new grading version grades it again.
   - `ERROR_TARGET_MISMATCH`: final. Once the grading version holds a draw before the target that
     the producer did not have, later versions hold it too. A removed row would show as
     `ERROR_STALE` first.
5. **Step 6's "next draw"** is the next slot on the two-session schedule (`pool_contract.next_draw_key`,
   `pool_contract.py:177`). I measured the main tree's `daily3.json`, keys only: since the first
   midday draw (2002-11-04) the schedule breaks once (2019-01-25 midday is absent). At such a
   break Step 6 would declare the absent slot, and its grade would stay `PENDING`, which never
   counts. The grader does not use the schedule. It checks the target against the grading
   version's own draws.
6. B3 leaves one legacy behaviour as it is: the first run with no previous diagnostics starts the
   counter at 0. That is why the attack's `[A3a]`/`[A3b]` "after" rows read 0 → 0. G41 shows the
   fix with a previous counter of 4.

## Setup

Copied byte for byte from `/home/michael/tfm_worktrees/sub/20261128-174726-s11c_gradesync`
(`git status --porcelain -uall`, no `data/` there). Every sha256 matched the source:
`docs/drafts/grading_v1/fix1_copyin_sha256.txt`. **None of the copied files is in
`git diff --name-only fcd2aeb 435a46b`**, so no merge was needed; copying over `435a46b` was safe.

## The breaks

Repro output, before (the s11c tree) and after (this tree), from the attack's unchanged scripts:
`docs/drafts/grading_v1/fix1_repro_before_after.txt`.

### B1 · a pool counts only if it was sealed before its target could be known

- **Cause.** Before this fix, the frozen check looked only at the grading version's `published_utc`
  (s11c `pool_contract.py:484-496`). When the grading version was not the producer's direct
  successor, the result was marked `"bound"` and still counted. A seal made after an earlier
  version had already published the target therefore passed. The "target in the producer" check
  also looked only at `rows[:cutoff]`, not the whole producer file (N6).
- **Fix.**
  - `Publications` (`pool_contract.py:407`) lists the version files and reads each one at most
    once, only when needed.
  - `_frozen_by_publications` (`pool_contract.py:461`) applies the rule in Deviation 3 and is called
    from `_grade_one` (`pool_contract.py:663-667`). A grade that counts now shows
    `frozen_check: "publication_records"` plus `frozen_versions_checked`.
  - In live mode the target must be absent from the whole producer dataset
    (`pool_contract.py:622-630`).
  - Chapter 13 passes the records of the pointer's directory to the grader
    (`chapter_13_diagnostics.py:206-213`).
- **Repro.** `[A1]` before: `GRADED_HIT, frozen_check "bound"`. After: `ERROR_NOT_FROZEN`.

### B2 · the declared target must be the draw that follows the producer's history

- **Cause.** Step 6 votes `seq[len(history)]`, but the record's target was whatever the caller
  declared. Neither Step 6 nor the grader checked that the two match.
- **Fix.**
  - **Grader**, live mode only. `_target_follows` (`pool_contract.py:381`), called at
    `pool_contract.py:644-647`, sorts the grading version's draws by date and session
    (`_RowIndex.time_position`, `pool_contract.py:372`). The target must come after every producer
    draw and sit at position `data_cutoff_index`. In other words, the draws before the target are
    exactly the producer's history. Any other case is `ERROR_TARGET_MISMATCH`, which is final and
    never counts.
  - **Step 6.** It refuses with exit 5 unless the target is `next_draw_key(latest draw of the
    history)` (`prediction_generator.py:1375-1385`).
  - **Fixture.** Record B is fixed at `tests/test_grading_link.py:1004` (and E1, E2, F; Deviation 2).
- **Repro.**

  | Case | Before | After |
  |---|---|---|
  | `[A2b]` | `GRADED_HIT` | `ERROR_TARGET_MISMATCH` |
  | `[A2c]` | `GRADED_HIT` | `ERROR_TARGET_MISMATCH` |
  | `[A2a]` | `GRADED_HIT` | `ERROR_TARGET_MISMATCH` (Deviation 1) |
  | `[S5]` Step 6 CLI, both targets | exit 0, sealed 1 | exit 5, sealed 0 |

### B3 · `consecutive_misses` moves once per target draw

- **Cause.** In `sealed` mode the due grade was read from the current grade set, old or new, and
  every run moved the counter by it.
- **Fix.**
  - `load_sealed_grading` marks whether the due grade was written by this run (`grade_new`,
    `chapter_13_diagnostics.py:220-223`) and puts it in `due_grade.newly_written` and in
    `prediction_validation.grade_new` (`:946`). Both are written in sealed mode only.
  - `compute_pipeline_health` leaves the counter unchanged when `grade_new is False`
    (`chapter_13_diagnostics.py:642-645`).
  - In legacy mode there is no `grade_state` and no `grade_new`, so the rule is unchanged.
- **Repro.**

  | Case | Before | After |
  |---|---|---|
  | `[A3a]` | 0 → 1 | 0 → 0 |
  | `[A3b]` | 0 → 1 | 0 → 0 |
  | G41, starting counter 4 | — | 5 on the first grade; 5 on the rerun; 5 on the back-fill version |

  The "before" for G41 is in "Before/after of the new gates" below.

### Small ones from the NOTES

- **N2.** A grading version with no `published_utc` is now `ERROR_SEAL_UNPROVEN`, which is not final
  (`pool_contract.py:649-653`). `[A5]` before: `ERROR_NOT_FROZEN` (final=True). After:
  `ERROR_SEAL_UNPROVEN` (final=False). G37 shows the record graded `GRADED_HIT` on the next version
  that has a `published_utc`.
- **N7.** `--survivors-scored` with an effective `survivor_source` of `intersection` (from the flag
  or the config) now stops with exit 2 and the message "--survivors-scored is read only with
  survivor_source 'scored' …" (`prediction_generator.py:1309-1312`). G40 checks it.
- **N6** is closed by the B1 whole-file check (G35, `held_after_cutoff`).

### Defaults unchanged

Every new behaviour is inside a path that is already behind a switch that is off by default:

- `--pool-source sealed`;
- `--seal-pool-ledger`;
- `--survivors-scored` (a flag that did not exist on main).

G17/S5 (Chapter 13 legacy output) and G19/S1 (Step 6 default output) pass against the baseline.

## Before/after of the new gates

Run against the unfixed s11c tree with `GRADING_CODE_ROOT` (log `s11e_out/before_new_gates.log`):

| Gate | Result on the unfixed tree |
|---|---|
| G35, G37, G38 | CRASH (`no attribute 'Publications'`) |
| G36 | BEHAVIOUR: late seal `GRADED_HIT` |
| G39 | BEHAVIOUR: skip on v2 `GRADED_HIT` |
| G40 | BEHAVIOUR: target ('2020-05-30', 'evening') exit 0 |
| G41 | BEHAVIOUR: no `grade_new` |
| G16 (extended) | BEHAVIOUR: a GRADED_MISS this run did not write moved the counter 4 → 5 |

The attack repros above are the behaviour-level "before" for G35, G37 and G38.

## Gates and mutants

`tests/test_grading_link.py`: **41 passed, 0 failed** (`s11e_out/suite1.log`). This is 34 old gates
plus 7 new ones:

| Gate | What it checks |
|---|---|
| G35 | B1 unit |
| G36 | B1 through Chapter 13 |
| G37 | B1 unproven + N2, retryable |
| G38 | B2 unit |
| G39 | B2 through Chapter 13, final |
| G40 | Step 6 B2 + N7 refusals |
| G41 | B3 |

G16 is extended with `grade_new`.

Mutants: `--mutants` gives **46 of 46 KILLED**, rc 0 (`s11e_out/mutants.log`, `s11e_out/mut/mutants.json`).
M01-M35 are unchanged and all still killed. The new ones and the check each died on:

| Mutant | Kind | Gate | Weaker version | Killed on |
|---|---|---|---|---|
| M36 | WRAP | G35 | B1: frozen check reads only the grading version's `published_utc` (old `bound` rule) | `[G35] sealed after a2 was published: GRADED_HIT` |
| M37 | WRAP | G36 | same, end to end through Chapter 13 | `[G36] late seal: ['GRADED_HIT']` |
| M38 | WRAP | G35 | B1: target checked against producer `rows[:cutoff]` only | `[G35] target in the producer dataset after the cutoff: GRADED_HIT` |
| M39 | WRAP | G37 | B1: an unreadable version file published before the seal is skipped | `[G37] unreadable version: GRADED_HIT` |
| M40 | WRAP | G37 | N2: no `published_utc` is final `ERROR_NOT_FROZEN` | `[G37] no published_utc: ['ERROR_NOT_FROZEN']` |
| M41 | WRAP | G38 | B2: declared target trusted | `[G38] target two draws ahead: GRADED_HIT` |
| M42 | WRAP | G38 | B2: target need only be after the producer's latest draw (no position check) | `[G38] target two draws ahead: GRADED_HIT` |
| M43 | WRAP | G39 | B2: declared target trusted, through Chapter 13 | `[G39] skip on v2: ['GRADED_HIT']` |
| M44 | SRC | G40 | B2: Step 6 seals a target that is not the next draw | `[G40] target ('2020-05-30', 'evening'): exit 0 (want 5)` |
| M45 | SRC | G40 | N7: Step 6 ignores `--survivors-scored` under `intersection` | `[G40] --survivors-scored with intersection: exit 0` |
| M46 | WRAP | G41 | B3: counter moves on a grade this run did not write | `[G41] rerun on the same version: ('GRADED_MISS', False, 6)` |

SRC mutants run Step 6 from its source with one line weakened. The source is written as `.src`
under the run dir outside the worktree, never as `.py` (`tests/test_grading_link.py:392`, `run_s6`).

`tests/test_grading_code_gates.py`: **13/13 gates PASS, 13/13 mutants KILLED**, rc 0
(`s11e_out/codegates.log`). Its S2 mutant really sealed (`sealed_mut.jsonl`, target 2020-04-30
midday, skips 0) and was killed on the skip rule, not on an exception.

## Existing suites (the s11c list, this tree, one after another)

Same commands as s11c (`s11e_out/chain.sh`), torch venv. Four suites demand `--out` under
`data/`; they were run there, and the whole `data/` (3,099 `.py` copies made by the suites) was
then moved to `s11e_out/data_moved/`. No `data/` dir is left in the worktree. No live
`optuna_studies/` file was written (`find … -newer` the start marker: none).

| Suite | Result |
|---|---|
| `test_1b_step6_nn_refusal.py` | 8/8 gates, 9/9 mutants, PASS |
| `test_ll6_inference_bundle.py` | 14/14 gates, 13/13 mutants (rerun; see below) |
| `test_ll_feature_settings.py` | 51/51 gates, 15/15 mutants |
| `test_ll7_signed_attribution.py` | 16/16 gates, 10/10 mutants, PASS |
| `test_ll8_attribution_cycle.py` | 30/30 gates, 23/23 mutants, PASS |
| `test_e2e_vote_ll5.py` | 3/3 gates, 3/3 mutants |
| `test_e2e_vote_ordering.py` | 6/6 gates, 3/3 mutants |
| `test_e2e_vote_harness.py` | 15/15 gates, 17/17 mutants |
| `test_selfplay_nn.py all --only G-STEP6-SAME,G-TST-DEFAULT` | 2/2 gates; 6 killed, 0 not killed, 4 skipped (credited to gates outside `--only`, as in s11c) |
| `test_step1_screen.py --only G-POOL-IDENTITY` | PASS |

ll6 failed in the chain run: rc 1, 13/14. The failing gate was `LL6.no_write_outside_out`, and the
only change it saw was `?? docs/drafts/grading_v1/READY_GRADING_FIX1_20261128.md`. I had created
this report in the worktree while ll6 was running. Run alone afterwards, with nothing else
touching the tree, ll6 passed 14/14, 13/13 (`suites/ll6_rerun.log`). Both logs are kept.
Summary and sha256 of every log: `docs/drafts/grading_v1/LOG_GRADING_FIX1_RUNS_20261128.txt`.

## Recorded, not fixed (status)

- **N1** torn ledger line: still `[A4] BREAK`. Cheap fix in the attack report: write `\n` first if
  the file does not end in one.
- **N3** a seal between the draw and its publication counts: as ruled. **N4** `ERROR_MISSING` and the
  counter look at the latest draw only.
- **N5** `scored` with `--schema-check off` zero-fills missing features. The plan recommends `fail`;
  it is not enforced.
- `history_last` in the record is still the file's last row, not the latest draw in real time. In
  canonical order those differ on a complete date. The grader does not read it. Step 6's B2 check
  uses `latest_draw_key`.
- **Cost, UNVERIFIED at scale.** When the grading version is not the direct successor, each record
  makes the grader hash and read every version file published at or before its seal, once per
  Chapter 13 run (cached in the run). The main tree has one version file today.
- **Deleted version file (Deviation 3):** if one held the target before the seal, the grader cannot
  see it.

## Owner questions

1. B2 order: is "the draw that follows its history" the next draw **in real time** (midday before
   evening), as built? The alternative is canonical row order, which changes after a release and
   touches WP-1 / Ch7 O3.

## Landing file list (sha256)

Base: main `435a46b`. All of these are code and docs on top of it. Nothing under `data/`. Owner by
hand (unchanged from s11c): `agent_manifests/prediction.json` is not touched here.

| File | Status | sha256 | Origin |
|---|---|---|---|
| `pool_contract.py` | new | `9f82b4c4cad502f9e3fa96d7d05e0896a75372d36924ee501fa070e97cfea0ab` | edited here (s11c copy `a8f17b49…`) |
| `prediction_generator.py` | modified | `f1e464fc65e393b6af2fa3a0e69e60a69722e24333119b2f1f96db758d087b88` | edited here (s11c copy `ba016106…`) |
| `chapter_13_diagnostics.py` | modified | `71febe6bd821d04530d0a4ec0d0867e44720c62107c10b96524b944c5f2095f0` | edited here (s11c copy `612bbb72…`) |
| `chapter_13_orchestrator.py` | modified | `369af5830d1a7ff7e19e6bc1afaf486917d27c9190d87ac1877cd00d9a3ae3cd` | copied unchanged (s11c) |
| `tests/test_grading_link.py` | new | `6febaf689b9e1efad2d8019b5d1bd370b38b85fcf2fc05073dcdaac50f2f0989` | edited here (s11c copy `403b3e16…`) |
| `tests/test_grading_code_gates.py` | new | `3e6fa8385ba86be36fc57f6afcecca691b73fe0c9607f0e8ff494138adc82305` | edited here (s11c copy `5324d01f…`) |
| `docs/drafts/grading_v1/READY_GRADING_FIX1_20261128.md` | new | this file | new here (s11e) |
| `docs/drafts/grading_v1/LOG_GRADING_FIX1_RUNS_20261128.txt` | new | `30dfa0c46cb01e60e5f6c414eb1228e689530d19636ff0e4a7177659db19ae5b` | new here (s11e) |
| `docs/drafts/grading_v1/fix1_repro_before_after.txt` | new | `4ff91137ac4190384bb521d694d987391308e0be700c3afa5bd78538c94e3933` | new here (s11e) |
| `docs/drafts/grading_v1/fix1_copyin_sha256.txt` | new | `9b14b2e4f51719b0a83ea202219c63b34de218ceb2d104d340a1ccc03eabaf26` | new here (s11e) |
| `docs/drafts/grading_v1/READY_GRADING_CODE_20261128.md` | new | `5b5b1521e2b2bbf11001746805e0433d252c806b181d98e5dee7160ff29697b6` | copied unchanged (s11c) |
| `docs/drafts/grading_v1/READY_GRADING_TESTS_20261128.md` | new | `4a5d1d6213281d48d7c3438d0ef509f77dd29ba674a34b56ce862346c69341a5` | copied unchanged (s11c) |
| `docs/drafts/grading_v1/READY_GRADING_SYNC_20261128.md` | new | `a839e380c1692450cedf72e37ee42d4a1a65ded8f794cfca14e9c64466ef2d58` | copied unchanged (s11c) |
| `docs/drafts/grading_v1/LOG_GRADING_MUTANTS_DRY_S11A_20261128.txt` | new | `5be2db064210ed65da92df22a18741fa602dc8932151af8343ece2b787cbea12` | copied unchanged (s11c) |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_CODE_GATES_20261128.txt` | new | `21f953ad07bc986cd8c5a3b99c883721a0132759dc4a272ab2e30c290df4d951` | copied unchanged (s11c) |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_GATES_20261128.txt` | new | `99b2053d062dcb03bdfcbed3e435112740ab8f113a1d92bf4a4fab6c4e1d8aac` | copied unchanged (s11c) |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_MUTANTS_20261128.txt` | new | `8cda56bdef8244c81deea516b50d354da6224d1536df80cc161a0961eaa6d421` | copied unchanged (s11c) |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_SUITES_20261128.txt` | new | `4decf1259b453debbb73aaecc02be2fe9ccb88b65023f0fa101a555c2de20caa` | copied unchanged (s11c) |
| `docs/drafts/grading_v1/LOG_GRADING_TESTS_UNPATCHED_20261128.txt` | new | `1f58750fd68600589aee347b5ecb1c73142f12ab662c1cf2999952d6d69ef350` | copied unchanged (s11c) |

The attack evidence stays in the s11d worktree (`attack_s11d/`; scripts' sha256 are at the top of
`fix1_repro_before_after.txt`). Per CLAUDE.md, the next step is an attack agent that did not write
this fix, then Beta.
