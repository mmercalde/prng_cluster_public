SET STAGED AND PROVED: see "Finisher's addendum" at the end; it governs where it differs from the text below (base, to-do edit, staging names, proof).

# READY: B161's landing set, on main `b6f5e60` after B156 lands (s694a, 2026-12-23)

## Prior record

**Searches run**, in the s694a worktree at `b6f5e60`, with S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_*
docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (`TB_RULING_*` covers the
requests): `/bin/grep -rlE -- "<term>" S` for `B161`, `sealed-write-back`, `switched-off register`, `B21[0-9]`, `b161-land`;
`/bin/grep -rnoE '\bB(20[234]|20[89]|21[0-9])\b' docs` for the row numbers; `/bin/grep -rniE 'switched-off register|switch register'
docs/*.md` for the register; and, for the proof list, `/bin/grep -rlE` over `tests/` on `b6f5e60` plus B156 (terms in
`PROOF_LIST_B161_land.txt`).

| Found | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md`, row B161 | the item, OPEN on `b6f5e60` |
| `docs/exchange/to_beta/X-B161-SEALED-WRITE-BACK_R1_…_REQUEST_…md`, `…_R2_…` | the review requests; R2 carries "Refit after B166", the switch, limits L1 to L10 |
| `docs/exchange/from_beta/X-B161-SEALED-WRITE-BACK_R1_BETA_REVIEW.md` | round 1; ledger row 183 records BOUNDARY VIOLATION |
| `docs/exchange/from_beta/X-B161-SEALED-WRITE-BACK_R2_BETA_REVIEW.md` | round 2, REVIEW RECEIVED: the review this lands on |
| `docs/exchange/to_beta/X-B35-PIN-DEFAULT_R1_…_REQUEST_…md:154-165` | proposes rows B203 and B204 (the two rows the switch-on waits on) |
| `docs/TODO_CONSOLIDATED.md:5` | "B202 to B204 and B208 are not on this list" |
| `switched-off register` | only in the two B161 requests (owner note P10); no tracked register file found |

| Item | Label |
|---|---|
| The package, its refit onto B166, the switch default off | ALREADY RECORDED (`READY_b161_refit.md`; R2 request; RF:2519, RF:4983, RF:5004) |
| B161 lands after B156 (both touch only `docs/TODO_CONSOLIDATED.md` in common) | NEW (this set's order) |
| Beta R2 Q3 and Q6 handled as record text (L9) and row B213 | NEW |
| Beta R2 finding 2 as row B214 | NEW |
| Beta R2 finding 1 (database in the workspace check) as a switch-on condition in row B161 | NEW (Beta R1 and R2 finding 1 ask for it) |
| The switched-off register entry written into row B161, since no register file exists | NEW; the owner may want it elsewhere |
| Row numbers B213 and B214 | NEW; free on `b6f5e60` and after B156 (which takes B211, B212) |
| CHANGES A RULING | none |

**Not searched:** the ruling file (git-ignored; quoted from the B161 records), the Kamrui, SER8, the private repository, the inboxes,
project files outside the repository. Item 10's set was not available (its input folder was empty), so its row numbers are unknown.

Base: b6f5e60f32ebf1e0a4fb5e0bbe83dd460153a2a5 (s694a's first command gave `b6f5e60`). The set lands on B156's landing commit, whose
parent must be this base; `stage_b161.sh` checks that by content.
Proof folder: none yet (the lead's proof). Scratch folders: `~/s694a_scratch/` (s694a, VM101; removed at the end of s694a),
`~/s633a_scratch/` (Kamrui, the refit). Staging folder `~/tfm_worktrees/b161-land-20261223/` and dry-run clone `~/s694a_dry/b161/`
once `stage_b161.sh` runs. Remove each at landing.
STOPPED-MEMORY: none. No test was run by s694a; only `git apply --check`.

## The package and its hashes

`package_b161_r3refit.diff`, sha256 `aec51043c968eec526ec27d222197f1701e1d8cae5d824454c610fac15e4695f` (s633a). It is the diff Beta read
in round 2 (R2 review, "Trees and checks": tree `e2d07d5921a57a596a4dd09ff298cf606cb2e880` on `aafa0c0`).

- `git apply --check --whitespace=error` on a `git archive` tree of `b6f5e60`: exit 0. Applied there, the seven files have exactly the
  hashes below, which are the R2 request's file table and `CLONE_MANIFEST.txt`.
- `aafa0c0..b6f5e60` changes, outside `docs/`, only `utils/owner_notice.py` and three `tests/test_owner_notice*.py` files (B205).
  B156 adds `scripts/proof_lane*` and five `tests/test_b156_*` files. None is a package file.

| File | +/- | sha256 after the package |
|---|---|---|
| `chapter_13_diagnostics.py` | 20/2 | `90280f7ef5804e3632197bf4fd45d3cb6b1032701b1aaa64be46ec58983cc79c` |
| `chapter_13_orchestrator.py` | 101/1 | `401d650460e21a8f78dcaf874c885784c4457247ad23cca79a13504871f0a06c` |
| `database_system.py` | 117/2 | `8c513b5a1e324a1ac4a87f115149d26d03a04adfcf10e2202facf90ecc7d8f54` |
| `prediction_generator.py` | 111/3 | `16dd95680f8c2a9616fb07ac59265f20590e8e66dcfcffcebb2eb1d1f113ebce` |
| `window_optimizer_bayesian.py` | 1/0 | `11410b315da2d022515f4d6e3d4d60ee6d969eaa1b65b75ccf7abbf1bd359e3e` |
| `tests/test_b161_sealed_write_back.py` (new) | 1094/0 | `ff4e0b8e38b8249e017fe38623f588b688aef42ddd695f2f9ed0440c39e70e9f` |
| `tests/test_discovery_boundary.py` | 47/3 | `c0ae9b4c6bf305ec755367578573a57185eeaa6dcce620be913cb8f2c312ed94` |

**What lands besides the code** (39 paths in all, `landing_paths_b161.txt`):

- `docs/drafts/b161_landing_prep_20261223/records/`: the 21 records Beta read (R2 request lines 77-99), taken from s633a's
  `clone_files.tar` (sha256 `4983d848…7cccb`); each is checked against `CLONE_MANIFEST.txt`.
- `docs/drafts/b161_landing_set_20261223/`: this READY; `todo_edit_b161.diff`; `landing_paths_b161.txt`; `PROOF_LIST_B161_land.txt`;
  `CLONE_MANIFEST.txt` (s633a); `refit_EDITS.diff` (s633a's `EDITS.diff`, the request changes); `refit_results.txt` (s633a's
  `logs/results.txt`); `refit_SHA256SUMS.txt` (s633a's `SHA256SUMS`, which holds the sha256 of each refit log);
  `B161_R1_BOUNDARY_RECORD.txt` (the lead's); `SHA256SUMS` (made by `stage_b161.sh`).
- **Not landed:** s633a's `.log` files and `clone_files.tar` (`*.log` and `*.tar` are ignored by `.gitignore`). They stay in
  `~/s694a_inputs/b161/` on VM101 and in `~/s633a_scratch/` on the Kamrui, traceable by hash through `refit_SHA256SUMS.txt`.

**Hand-landed paths: none.** No path is in `GOVERNED_FILES`, under `miner/` or `agent_manifests/`, or `agents/watcher_agent.py`,
`gate12_launch.sh`, `scripts/gate12_parity_gate.py`. `git check-ignore --no-index -v` prints nothing for the 39 paths (run at `b6f5e60`).

## The proof list

`PROOF_LIST_B161_land.txt`: 92 files, NEW only, on the staged tree, every core. It is every file under `tests/` that imports or names
a changed path (the five production files, the two test files, `docs/TODO_CONSOLIDATED.md`, `scripts/todo_landing_check.py`), every
test file that names a helper so found, the two package test files, and `docs/PROOF_CORE_LIST.md`. It was made on `b6f5e60` plus B156,
because that is the tree the set lands on.

- **`tests/test_discovery_boundary.py` runs on VM101 only.** So do `tests/test_gate12_cleantree_admission.py`,
  `tests/test_loop_entry_replay.py`, `tests/test_loop_wiring.py`, `tests/test_step23_auto_proof.py` and
  `tests/test_hash_fields_b7_b9_b10_b11.py` (marked `[VM101]`).
- Four files read the tree's dataset (`[DATASET]`); the clone needs the pointer files copied from main.
- It covers what Beta R2 finding 1 lists as UNAVAILABLE for the refit: the three VM101 files and the four B166 files
  (`tests/attack_s411a/test_s411a_runs.py`, `tests/test_step1_b123_d4_s409a_lock.py`, `tests/test_step1_b123_d4_s434a_m10.py`,
  `tests/test_d4_attack_s552b.py`).
- The NEW clone must be the staged tree with both record folders: two `.py` files land under `docs/drafts/` (`tests_s582a.py`,
  `tests_s589a.py`), and gates that scan tracked `.py` files must see them.
- BASE is the cache for B156's landed main sha. Reds known on main from s633a's reruns: `test_registry_ll_register.py`
  (`test_ll_argv_behaviour`), `test_hash_policy_b1_b6.py` (`test_ENC_text_mode_parity`), and the gate lists in `READY_b161_refit.md`
  ("Red names"). A red not in the cache is rerun alone in both.

## Beta round 2: the two suggestions

**Q3, quoted in full** (`docs/exchange/from_beta/X-B161-SEALED-WRITE-BACK_R2_BETA_REVIEW.md`, "Reasons"):

> **Q3.** Completed attempts logged success or a skip reason. G16 wrote three credits, logged five individual skips and recorded 31 skipped rows out of 71 on each credit. Conflicts are reported separately. A cycle can fail before the attempt. With a file blocking creation of the archive directory, I got one durable grade, `counted_due_new=True`, a cycle error and no B161 line or `s140b` result. After clearing the obstruction, retrying the same grade file wrote no credit. Add a warning naming the record when saving diagnostics fails after grading, or limit L9's logging claim to attempts reached. See `chapter_13_diagnostics.py:257–261,1268–1279`, `chapter_13_orchestrator.py:385–394,433–460,620–625`, `database_system.py:582–586,613–620,646–671` and `tests/test_b161_sealed_write_back.py:686–712`.

**Handled:** both of Beta's ways. L9's logging claim is limited to attempts reached (text below, in this record), and the warning is
follow-up row **B213**. No fault: no credit is written wrongly. The grade is never credited, which L9 already states ("for any reason");
only its last sentence ("The skips are logged") said more than holds. The switch is off, and nothing on main turns it on.

**Q6, quoted in full** (same file, "Reasons"):

> **Q6.** Only the writer creates the table, under `BEGIN IMMEDIATE`. It inserts without overwriting existing credit or trial values. The shared helper can migrate an old history schema. Once a credit exists, a changed grading version, dataset, state or membership cannot extend it. See `database_system.py:489–501,588–589,621–662` and `tests/test_b161_sealed_write_back.py:565–579,648–683`.
>
> Document the scope of replay protection in L9. I wrote two credits, added the third history row and retried. The original grade file gave zero new credits. Selecting a fresh grade file for the identical grade added one credit and logged two conflicts. Another fresh file added zero. The stored skipped counts were 13, 13 and 0. Newness depends on the grade file, uniqueness is per contributor and skipped counts describe each attempt. The first result stands. See `chapter_13_orchestrator.py:199–209,1351–1353`, `chapter_13_diagnostics.py:257–261,320,397`, `database_system.py:633–665` and `tests_s582a.py:465–473`.

**Handled:** as text, in L9 below. No fault: each contributor is credited at most once, and the first result stands. Round 1's Q6 also
asked for a test of the cycle case; that test is part of row B213.

**L9, as this record states it from now on** (replaces L9 of the R2 request, "Stated limits" item 10):

> L9: the write-back runs only in the cycle that writes the grade. If it is skipped in that cycle, for any reason, or the switch is off,
> that grade is never written back later. A write-back attempt that is reached logs its result: each credit written, each skipped
> contributor with its reason, and each existing credit as a conflict. A cycle that fails after the grade is written and before the
> attempt (for example, when the diagnostics archive cannot be saved) logs its own error, but no line names the record or says the
> write-back did not run; row B213. Replay protection has three scopes: a grade is new relative to the grade file the cycle reads, so
> the same grade read again from a fresh grade file is attempted again; uniqueness is per contributor, so such an attempt can add a
> credit for a contributor that had none (for example, one whose history row was added later) and never a second credit for one that
> has one; and `rows_skipped` describes the one attempt that wrote the row. The first result stands (P8).

**Beta's other two findings** (not suggestions; no LIVE objection):

1. Finding 1 (crossed workspace; the database follows the working folder): it is a condition for turning the switch on, written into
   row B161: when the switch is wired, the workspace check includes the database. Its second part (refit proof coverage) is the proof
   list above.
2. Finding 2 (incomplete or out-of-range contributor fields; Beta: "a theoretical gap"; needs a record the current Step 6 does not
   write): follow-up row **B214**. It shows a gap in the request's "whole field" claim (request line 144), not a wrong credit from
   anything Step 6 writes. This record states it as a limit until B214 is done: the contributor check does not require each
   contributor's `generation_id` and `generation_artifact_sha256`, and a missing `study_name` or `trial_number`, or a trial number
   outside SQLite's integer range, ends the attempt with a logged error and no credits.

## Round 1

Round 1 ended BOUNDARY VIOLATION because two git-ignored files, `logs/rig_parity_20261223/parity_before.json` (sha256 `6dcaae8e…3662`)
and `parity_before.log` (`2b8d52ff…5813179`), were created at 13:43:07 in the main tree during the 436 s relay run (relay log
`logs/beta_relay/X-B161-SEALED-WRITE-BACK_R1.log`, lines 20-21; `B161_R1_BOUNDARY_RECORD.txt`); round 2 is the review this set lands on.

## The to-do edit (made last)

`todo_edit_b161.diff` is made against `docs/TODO_CONSOLIDATED.md` as B156 leaves it (sha256 `39e33d9d…fe9694`).
`git apply --check` passes there; it does not apply to `b6f5e60` alone, by design. It holds the text `@B156_SHA@` in three places;
`stage_b161.sh` replaces them with B156's landed short sha before applying it (the landed diff keeps the placeholder form).

- Row B161: DONE, "this commit", with what is always on (W1, W5, W6), the switch, who built, attacked and reviewed it, and the
  **switched-off register entry** (owner P10, RF:4575): off, not wired into WATCHER's loop; before it is turned on: rows B203 and B204
  (RF:4983, RF:4686), B35's pin default for WATCHER's default route (P3), the database in the workspace check (Beta finding 1), rows
  B213 and B214.
- New rows **B213** (Q3's warning, and R1 Q6's cycle-case test) and **B214** (finding 2). Both are OPEN, "before the switch is turned
  on" proposed, the owner's call.
- Row B156 and B156's "Brought current" line: "this commit" becomes B156's hash. A new "Brought current … at this commit" line for B161
  stands above it.
- Every changed row has four cells. Among the rows, only B161 says "this commit"; fill in its hash at the next landing.

## Staging and landing

The lead runs `stage_b161.sh` (in this folder) on VM101 after B156 has landed. It refuses unless main is clean, on `main`, its HEAD's
parent is `b6f5e60`, and HEAD changes exactly B156's 21 paths with the bytes B156's set stages. It builds
`~/tfm_worktrees/b161-land-20261223/`, then prints: pid-file process state, `git check-ignore --no-index` for every path, a
conflict-marker scan, the hand-landed check, the dry run in a scratch clone (`~/s694a_dry/b161/`, its remote removed) with the to-do
landing check, and a comparison of the staged tree with main + package + to-do edit + the two record folders. Then the landing
command. Nobody but the owner runs it:

```
cd /home/michael/distributed_prng_analysis && python3 /home/michael/distributed_prng_analysis/scripts/owner_land.py --worktree b161-land-20261223 chapter_13_diagnostics.py chapter_13_orchestrator.py database_system.py prediction_generator.py window_optimizer_bayesian.py tests/test_b161_sealed_write_back.py tests/test_discovery_boundary.py docs/TODO_CONSOLIDATED.md docs/drafts/b161_landing_prep_20261223/records/ATTACK_s582a.md docs/drafts/b161_landing_prep_20261223/records/ATTACK_s589a.md docs/drafts/b161_landing_prep_20261223/records/BRIEF_b161.md docs/drafts/b161_landing_prep_20261223/records/fix1_only.diff docs/drafts/b161_landing_prep_20261223/records/OWNER_POINTS.md docs/drafts/b161_landing_prep_20261223/records/OWNER_RULINGS_b161.txt docs/drafts/b161_landing_prep_20261223/records/package_b161.diff docs/drafts/b161_landing_prep_20261223/records/package_b161_r1.diff docs/drafts/b161_landing_prep_20261223/records/package_b161_r2.diff docs/drafts/b161_landing_prep_20261223/records/package_b161_r3refit.diff docs/drafts/b161_landing_prep_20261223/records/PRIOR_RECORD_b161.md docs/drafts/b161_landing_prep_20261223/records/PROOF_NOTE2.md docs/drafts/b161_landing_prep_20261223/records/r2_only.diff docs/drafts/b161_landing_prep_20261223/records/READY_b161.md docs/drafts/b161_landing_prep_20261223/records/READY_b161_fix1.md docs/drafts/b161_landing_prep_20261223/records/READY_b161_fix2.md docs/drafts/b161_landing_prep_20261223/records/READY_b161_refit.md docs/drafts/b161_landing_prep_20261223/records/refit_only.diff docs/drafts/b161_landing_prep_20261223/records/tests_s582a.py docs/drafts/b161_landing_prep_20261223/records/tests_s589a.py docs/drafts/b161_landing_prep_20261223/records/VERDICT_s620a.md docs/drafts/b161_landing_set_20261223/READY_b161_land.md docs/drafts/b161_landing_set_20261223/todo_edit_b161.diff docs/drafts/b161_landing_set_20261223/landing_paths_b161.txt docs/drafts/b161_landing_set_20261223/PROOF_LIST_B161_land.txt docs/drafts/b161_landing_set_20261223/CLONE_MANIFEST.txt docs/drafts/b161_landing_set_20261223/refit_EDITS.diff docs/drafts/b161_landing_set_20261223/refit_results.txt docs/drafts/b161_landing_set_20261223/refit_SHA256SUMS.txt docs/drafts/b161_landing_set_20261223/B161_R1_BOUNDARY_RECORD.txt docs/drafts/b161_landing_set_20261223/SHA256SUMS -m "B161: the sealed pool names its Step 1 generation; Chapter 13 writes the sealed grade back behind --sealed-write-back, default off, as Beta read it (X-B161-SEALED-WRITE-BACK R2, no LIVE objection); new rows B213 and B214; row B156 gets its landing hash"
```

## Note for Beta's reading after commit

For the after-commit reading of X-B161-SEALED-WRITE-BACK (no new review is asked before commit; R2 found no LIVE objection):

1. The seven files landed have the hashes R2 verified (table above); no code changed after R2. The base moved from `aafa0c0` to
   B156's landing commit; nothing between them touches the seven files.
2. R2 Q3 and Q6: L9 is restated in `READY_b161_land.md` ("Beta round 2"); the warning and the cycle-case test are row B213.
3. R2 finding 2 is row B214, stated as a limit until then. R2 finding 1's database check is a switch-on condition in row B161.
4. The proof result for the refit coverage R2 marked UNAVAILABLE is in the proof record for this landing (the lead fills in where).
5. The switch is off and not wired into WATCHER's loop. Nothing here measures hit rate.

## Limits and for the lead

1. The proof has not been run. Run `PROOF_LIST_B161_land.txt` on the staged tree before the landing command.
2. `stage_b161.sh` was checked with `bash -n` only; it was not run (s694a may not write outside its folder).
3. If anything other than B156's set lands first (item 10, for example), `stage_b161.sh` refuses: the to-do edit is then refitted
   onto the new to-do text, and the row numbers B213 and B214 are checked against that set.
4. The R1 request copy among s633a's inputs (sha256 `84c5343b…`) is not the R1 request on main (`c16b6fc4…`); it is not landed.
5. No tracked "switched-off register" was found; the entry is in row B161. If the owner keeps such a register elsewhere, it goes there
   too.
6. Nothing here measures hit rate.

## Finisher's addendum (2026-12-23). It governs where it differs from the text above

**Base.** Staged on main `744f6d67a170dcb45d380402cf1d8ab9fdb69c0a`. B156 landed as `665e8b4`. The commits since are documents only: `494a78e`, `5bf9877`, `ea7e1b2` (exchange records) and `744f6d6` (the v1.4a documents).

**What changed in this set since s694a wrote it.** No byte of the seven code and test files: they are what Beta read in round 2. The to-do edit is remade on the present to-do file, words only; row B156 already had its hash. The staging script checks that main is clean and that everything after B156 is a document (`docs/`, `*.md`; advisor 7:48 PM); it used to allow `docs/exchange/` only. The staging folder and scratch clone have new names; the old ones are kept.

**Proof.** Run on `5bf9877` plus this set, and on the earlier heads the table names. The commits since are the documents above. The proof was not repeated for them: owner, 2026-12-23 7:45 PM: "B161's completed proof should not be unnecessarily repeated because of the documentation landing"; and the cache rule of 2026-12-15. Rerun on the tree staged on `744f6d6`: the files that read `docs/` live, and those that read the live `HEAD`. "Same as base" means the same exit code and the same failing tests, or the same last line.

| Test files | With the set | Main | Standing | Trees |
|---|---|---|---|---|
| The 92 files of `PROOF_LIST_B161_land.txt` (Kamrui, 4 GB; 12 of them are counted on VM101 instead) | 9 red | | the nine are rows below | `b6f5e60` + B156 + set |
| `test_gate12_cleantree_admission`, `test_hash_fields_b7_b9_b10_b11`, `test_loop_wiring`, `test_discovery_boundary`, `test_step23_auto_proof`, `test_ll6_inference_bundle` | pass | not run | green | `665e8b4` + set |
| `test_loop_entry_replay` | 2 failed, 10 passed (E09, E28) | the same two | same as base | `665e8b4` + set |
| `test_grading_link` | 1 failed, 61 passed (G61) | the same one | same as base | `665e8b4` + set |
| `attack2_item7/test_res_leak` | 20 passed, 1 deselected | the same | green | `494a78e` + set |
| `test_s172_miner_seed_start`, `test_s172_phase6_p05_dataset_authority`, `test_step1_search_record_stage1`, no dataset in the tree | red | the same last lines | same as base | `665e8b4` + set |
| `test_step1_b123_published_trial_config` | 530 passed | 530 passed | green; two cases red on the Kamrui are a difference of that machine | `5bf9877` + set |
| `test_hash_policy_b1_b6` | 1 failed, 11 passed (`test_ENC_text_mode_parity`) | the same one | same as base | `5bf9877` + set |
| `test_pwc_backup_stage3`, `test_s172_d6_2_checkpoint_reconciliation`, `test_seed_domain_cursor_amendment` | red | red, the same exit code and last line | same as base | `5bf9877` + set |
| `test_registry_ll_register` | 1 failed, 8 passed (`test_ll_argv_behaviour`) | the same test, the same message | same as base | `5bf9877` + set; again on `744f6d6` + set |
| `test_s172_run4_routing_patch` (SER8) | 25 of 26 (`G-UNPINNED-IDENTICAL`) | the same one | same as base | `744f6d6` + set, main at `744f6d6` |
| `test_ll_feature_settings` (SER8) | 50 of 51 (`LL2.leak.runH_window_inside_train`) | the same one | same as base | the same |
| `test_s172_phase4_coordinator` | 62 of 63 (Gate 22) | pass | see below | `5bf9877` + set |
| `test_chapter2_content_gate`, `test_registry_repair`, `test_why_report_flags`, `test_proof_select_measured`, `test_practice_streams` | pass | | green | `744f6d6` + set |
| `test_step0_trse_repair`, `test_watcher_loop_lane_a`, `test_gate12_cleantree_admission`, `test_grading_code_gates`, `test_miner_skip_switch`, `test_step6_open_items_h2_s5_a6`, `test_switch_check` | pass | | green | `744f6d6` + set |
| `scripts/todo_landing_check.py` | pass | | green | `744f6d6` + set |

**Gate 22.** Gate 22 red on the uncommitted tree, transitional; rerun on the landed commit follows. It builds `changed_py` from `git status --porcelain`, so it names every uncommitted `.py`; the eight it names are all on this set's landing list. The checks after the failing line were not reached in that run; the rerun covers them. (`docs/TB_RULING_FIELD6_IMPLEMENTATION.md:112-120`; `docs/TB_RULING_RUN4_ROUTING_PATCH_REVIEW_R2_APPROVED.md:145-151`.)

**The four dataset files** were rerun on `665e8b4` without a dataset, NEW against BASE, equal. With a made-up dataset they were not rerun: the file was not kept; s633a's results on the old main stand. `test_res_leak.py`: 20 passed, 1 deselected on NEW and BASE; the deselected test reads the real dataset file by fixed path and is not run by any session (advisor 6:16 PM).

**Limits.** The two SER8 gates are shown failing alike in both trees, not passing; the second needs an old run's draw copy that is not on SER8. Proof files that read only fixed old commits, a commit's name or the file list were not rerun for the documents commits. The switch stays off; nothing here measures hit rate.
