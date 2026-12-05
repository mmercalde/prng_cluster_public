# ATTACK · grading fix 5 (s17b, 2026-11-29)

Team Alpha attack agent. I did not write fix 5. Target: `/home/michael/tfm_worktrees/sub/20261129-124707-s11l_gradefix5b`
(read only), copied to `/mnt/scratch/s17b_attack/code/` and run there. A second copy,
`/mnt/scratch/s17b_attack/code_base/`, has main's Step 5 file (`12751d0`, which is the same as `e29271d`
for this file, sha256 `8cff3662...`). Nothing committed, pushed or launched. No relay. CPU only
(`CUDA_VISIBLE_DEVICES=""`). Synthetic draws only (the gate file's own fixture, dates in 2000 and
2020). No rigs, no ssh. Nothing written to the main tree or under `/dev/shm`. TMPDIR and all run
output: `/mnt/scratch/s17b_attack/` (outside every tree). At most 2 runs at once.

This is plumbing for counted grades, not a hit-rate result. TFM's hit rate against `k/1000` on
untouched draws is UNAVAILABLE here.

## Prior record

**Searches run** (main tree `/home/michael/distributed_prng_analysis`, read only), each over
`docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`:

    /bin/grep -rlE "<pattern>" <scope above>
    "_close_torn_line|pool_grade_torn|torn-line marker|torn line marker"            -> 0 hits
    "survivor_count_only|record-training-input|record_training_input|training_input_binding"
                                                    -> docs/exchange/sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md
    "pool_grades"                                   -> docs/exchange/to_beta/X-GRADING-LINK_R1_ALPHA_REVIEW_REQUEST_code.md
    "grading fix 5|GRADING_FIX5|X-GRADING-LINK_R2"  -> docs/exchange/sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md

I also searched the agent worktrees' grading reports
(`/home/michael/tfm_worktrees/sub/*grad*/docs/drafts/grading_v1/`) for `close_torn_line|marker|crash`
and read the hits in `READY_GRADING_FIX2_20261128.md`, `READY_GRADING_FIX4_20261129.md`,
`ATTACK2_GRADING_20261128.md` and `ATTACK3_GRADING_20261129.md`.

**Documents that decide or record the subject**

| Record | What it holds |
|---|---|
| `s11l .../READY_GRADING_FIX5_20261129.md` §1, §5 | fix 5 as built; open items 1-3 (row-count default binding, rule c, same stamp) |
| `s11j .../ATTACK3_GRADING_20261129.md` B1, B2 | the two breaks fix 5 answers |
| `docs/exchange/from_beta/X-GRADING-LINK_R1_BETA_REVIEW.md:45` (finding 3) | "refuse a same-schema foreign artifact" |
| `docs/exchange/sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md:451-452` | owner questions open: Step 5 `--record-training-input` default; rule c |
| `s11l .../READY_GRADING_FIX2_20261128.md:128-137` | n1: torn last grade line, `_close_torn_line` appends a newline then a marker |

**Labels**

| Item | Label |
|---|---|
| X1: a crash between `_close_torn_line`'s newline and its marker stops every later grade run | NEW (fix-2 code, present since fix 2; not caused by fix 5). The two-write gap is not named in any record I found |
| Default sidecar: a same-count rescored file seals (`survivor_count_only`) | ALREADY RECORDED (READY fix 5 §5 item 1; owner question, sync `:451`). Measured here, see target 2 |
| Rule c refusal | ALREADY RECORDED (READY fix 5 §5 item 2) |
| Off parity of the Step 5 sidecar | NEW measurement (fix 5 vs main; G59 compares off with on in one tree only) |
| CHANGES A RULING | none |

**Not searched:** the host, ser8 archives, the private repository, project files outside the
repository.

## Target 1 · B1 fix, `pool_contract._end_whole_grade_tail` — fix 5 holds; 1 BREAK next to it (X1, pre-existing)

**Sweep** (`attack_fix5/a5_r1_grade_cut_sweep.py.txt`, output `a5_r1_grade_cut_sweep.txt`). Scenario =
G57's: line 1 HIT and line 2 MISS graded in cycle 1, line 3 HIT sealed before cycle 2. Clean result:
counted 3, hits 2, pins (1 HIT) (2 MISS) (3 HIT). Every grade-file write is an append, so every crash
state is a byte prefix of what was being written. For each state: real `generate_diagnostics`
(sealed), then a rerun. Pass = no exception, no `}{`, counted 3, hits 2, the clean pins, and a rerun
that adds nothing.

| Family | States | Not clean |
|---|---|---|
| A: cycle 1 cut at byte n (every line edge ±2, 25 spaced points) | 37 | 0 |
| C: last line cut after `}` (the B1 shape); cycle 2 (fix 5: newline, then grades) cut at every edge | 32 | 0 |
| B: last line cut mid-object (the fix-2 torn shape); cycle 2 (newline, marker, grades) cut | 43 | **6** |

Fix 5's own path (family C) is clean at every cut, including a cut between its newline
(`pool_contract.py:1144-1147`) and the next append (`:1229-1230`). Its pin and count hold. A dry run
was not re-attacked (G57 covers it).

**X1 · BREAK (pre-existing, fix-2 code).** The 6 states are exactly the window inside
`_close_torn_line` (`pool_contract.py:1119-1129`). It writes and fsyncs `"\n"` (`:1122-1125`), then
appends the marker as a second write (`:1126-1129`). If the machine stops after the first write
and before the marker's last byte, the torn line ends with a newline and no marker names it. The
reader allows a bad line only if it is the open last line or a marker names it (`:1099-1110`).
Otherwise it raises (`:1108`).

- Repro: `attack_fix5/a5_r4_torn_closer_crash.py.txt`, output `a5_r4_torn_closer_crash.txt`:
  - cycle 1 grades `GRADED_HIT`, `GRADED_MISS` (counted 2);
  - the state is line 2 cut mid-object plus the closer's newline;
  - cycle 3, cycle 4 and the bare reader all raise `ValueError ... line 2: bad JSON ... the grade
    file is append-only and must not be hand-edited`;
  - the file is unchanged.
- The same on the fix-4 `pool_contract.py` (s11i, sha256 `4ae61814...`): `a5_r4_torn_closer_crash_on_fix4_pool_contract.txt`.
  So fix 5 did not cause it.
- Effect: the same as attack-3 B1. Every counted grade in the file becomes unreadable, the hit on
  line 1 included, along with its F2 `first_for_key` pin. Every later sealed Chapter 13 run stops
  until someone edits the file by hand, which the file's own rule forbids.
- It needs no outside actor, only two cut writes: one to tear a line, and one in the next run's
  two-write window. That is less likely than B1, which needed one cut.
- Effect on hit rate: no wrong count is reported. Counted grading stops, so the hit rate for that
  arm cannot be measured until the file is repaired.
- A fix direction, for the builder: the reader could treat a terminated bad last line that no
  marker names (or one followed only by a torn marker) as torn again, and append the marker. Or
  the newline and marker could go in one write and the reader could accept that shape. Either way,
  a gate should cut inside `_close_torn_line`.

Concurrency: fix 5 runs only under the grade-file lock (`:1179`, `file_lock(grades_path)`), after
the read. I found no grade-file writer outside `grade_sealed_ledger` in the changed files. Not
re-attacked by run (fix 4 F3 covers the lock). See theoretical note T1.

## Target 2 · B2 binding — no BREAK

The path: `prediction_generator.py:1118-1169` (`_w2_training_input_binding`), called from
`_w2_input_identity` (`:1233`) at `:1545-1553` whenever `survivor_source == 'scored'`. That is the
only place Step 6 seals (`_seal_records`, `append_sealed`: one caller each, `:1581-1587`; the grep is
in this report's run notes).

Probes (`attack_fix5/a5_r2_scored_binding_probes.py.txt`, output `a5_r2_scored_binding_probes.txt`).
Each one runs the real Step 6 CLI with `--seal-pool-ledger --schema-check fail`, Step 2 off:

| Case | rc | Sealed | Binding |
|---|---|---|---|
| every row's features changed (3,731 values), same 41 seeds; **today's default sidecar**, `file_path` = the path Step 6 reads | 0 | 1 | `survivor_count_only`, `file_path_match True` |
| the same rows; sidecar with `training_input` of the own file | 1 | none | refused (sha256) |
| the own rows; `training_input` sidecar | 0 | 1 | `training_input` |
| the own rows in reverse order; `training_input` sidecar | 1 | none | refused (sha256) |
| the own rows; sidecar `training_input: null`, count 41 | 0 | 1 | `survivor_count_only` |

What this shows:

- With `training_input` in the sidecar (Step 5 `--record-training-input on`), I found no scored file
  that is not the training input and still seals. G58 covers the foreign and the one-feature cases.
  Mine are the full rescore and the reordered rows.
- With today's default sidecar, a scored file with the same row count seals. This is **ALREADY
  RECORDED** (READY §5 item 1, owner question in the sync record `:451`), so it is a status, not a
  BREAK. Measured facts for the owner's decision:
  - The case that passes is the common one in the loop. Step 3 scores all Step 1 survivors
    (`agent_manifests/full_scoring.json:3`), so a second Step 3 run over the same survivors gives
    the same count. (I did not run Step 3 to show that it keeps every row: UNVERIFIED by run.)
  - If Step 3 rewrites `survivors_with_scores.json` in place, the seal shows `file_path_match True`,
    the same as a true match.
  - READY §5.1 says the seal's sha256 lets the file "be found later". Under `off`, nothing records
    the sha256 of the file the model was trained on (the sidecar has only `file_path` and
    `survivor_count`, `meta_prediction_optimizer_anti_overfit.py:596-600`). A later check
    therefore needs a copy of the training file or a record of its sha256 kept somewhere else.
  - As a hit-rate prediction: a seal from a model voting on rows it was not trained on is graded
    and counted for `step6_k20`. The counted rate then measures a pairing the pipeline did not
    intend. The size and sign of the effect are UNKNOWN. Running G58's foreign cases with a
    rescored same-count set under `on` and `off` would measure it.
- The reversed-row refusal under `on` is a refusal of the model's own rows. It is safe (nothing is
  sealed), but any tool that rewrites or reformats the file between Step 5 and Step 6 would cause
  it. I found no such tool (UNVERIFIED: I did not search every writer).
- `training_input: null` falls back to the row count. Step 5 never writes that (`:3594-3596` writes
  a record or nothing), so it needs a hand edit (T3).

## Target 3 · off parity — no BREAK

`attack_fix5/a5_r3_step5_off_parity.py.txt` runs the real Step 5 CLI with no switch, from the fix-5
tree and from the main-Step-5 copy, on the same fixture file:

- Single lightgbm (`a5_r3_step5_off_parity_single.txt`):
  - same top-level keys and same `data_context` keys, with no `training_input`;
  - in `data_context`, only `timestamp` differs;
  - after dropping time and path keys, only `training_metrics` r2, train_mae and val_mae differ.
- Control, main vs main (`a5_r3_step5_main_vs_main_single.txt`): the same three metrics differ. That
  is run-to-run training noise on the base code, not fix 5.
- `--compare-models` (`a5_r3_step5_off_parity_compare_sidecar.txt`):
  - the kept sidecar has the same top-level and `data_context` keys, with no `training_input`;
  - only `data_context.timestamp` differs;
  - the winner differed by noise (xgboost vs lightgbm), so the hyperparameter keys differ;
  - the child command lines carry no `--record-training-input`
    (`work/r3c/compare_fix5/cli.txt`: 0 mentions; `:313-314` adds it only for `on`).
- By reading: Step 5 does not serialise `args`, so the new `args.record_training_input='off'`
  reaches no record. `args_dict` is used only for child argv and `diagnostics_options_from_args`
  (`:275-277`).

Step 6's changes in default mode (`intersection`) are not touched by fix 5. The binding runs only
under `scored` (`:1545`). Under `scored` the seal gains `w2_input.training_input_binding`, and rule c
is a new refusal. Both are named in the report (§1, §5 item 2).

## Test gaps (listed once)

1. No gate cuts inside `_close_torn_line`'s two writes (X1). G44 and G57 test whole runs only.
2. G59 compares `off` with `on` in the fix-5 tree. No gate compares the default sidecar with main's
   Step 5 (r3 here does it once, by hand).
3. No gate pins the default-sidecar rescore case (same count, every feature changed). G58's
   same-count case runs only under `training_input`.

## Theoretical notes (recorded, not argued)

- T1. The lock file is `str(path)+".lock"` (`pool_contract.py:313-315`). Two callers that name one
  grade file by different paths (a symlink or a different cwd) take two locks. That needs a
  misconfiguration.
- T2. Step 6 reads the rows (`prediction_generator.py:1494`) before it takes the sha256 (`:1131`).
  If the file is swapped in between, the rows and the hash disagree. That needs an outside actor.
- T3. A hand-written `training_input: null` falls back to the count (measured in r2).
- T4. Step 5 hashes `args.survivors` after loading it (`meta_prediction_optimizer_anti_overfit.py:3596`).
  A rewrite between load and hash records the new bytes. That needs an outside actor.

## Runs and evidence

Only targeted repros were run, no full suites. Evidence is in `docs/drafts/grading_v1/attack_fix5/`
(scripts as `.py.txt`, outputs as `.txt`):

| File | sha256 |
|---|---|
| `a5_r1_grade_cut_sweep.py.txt` | `3783dd1d008a2d8db90de62090b1cfee8d018d9602b0ee28923f915b14904289` |
| `a5_r1_grade_cut_sweep.txt` | `37bde15881a92687673e8c47da98b8b78e71ecaa1e8532911b39534c12691dcb` |
| `a5_r2_scored_binding_probes.py.txt` | `752ebe443290b771b6cc1e6797cd7fd6a233621fd3ef8b4819981f79b678629e` |
| `a5_r2_scored_binding_probes.txt` | `d559e1c63eb4689f0c13634ac42e805012069fa7032da40ed21ca7a26907bf68` |
| `a5_r3_step5_off_parity.py.txt` | `3a16500f9424c80ad13c867394db2a750fc647b98a94920234aebb68c4e6732a` |
| `a5_r3_step5_off_parity_single.txt` | `b4760e41065e6bfb2121c6be1308d3a80f1716876a6b7f28fd8e93c290c30e70` |
| `a5_r3_step5_main_vs_main_single.txt` | `a84fd8489bbbb3b3e9b2aad9fd21841a2869fecd1438c4d3faa9d703d362b661` |
| `a5_r3_step5_off_parity_compare.txt` | `23527860399cfc04200c590cf7d9b2d2d9b8ae0680f624470b2089d5ccf64530` |
| `a5_r3_step5_off_parity_compare_sidecar.txt` | `cf1a3ff35d59fa0bea0bd696e5deebe658d2ff2d2a2cbc19c079fb0818563c9f` |
| `a5_r4_torn_closer_crash.py.txt` | `a739ea29f959cca70f881b0373435766d336010be7818b36b87ad0ab931c143b` |
| `a5_r4_torn_closer_crash.txt` | `6622ec9e6c13d646508d1978a1e54875b77d41c99e138d49b2812bf179925323` |
| `a5_r4_torn_closer_crash_on_fix4_pool_contract.txt` | `053a567e759acf21b960d0a7b66e231c1e5e9874ce28237e3b7b461119c83543` |

Run commands: `python <script> /mnt/scratch/s17b_attack/code /mnt/scratch/s17b_attack/work/<rN>`.
r3 adds `code_base` and a mode, and r4 on fix 4 sets `GRADING_POOL_CONTRACT_PATH`. All runs used
`~/venvs/torch`, `CUDA_VISIBLE_DEVICES=""`, `PYTHONDONTWRITEBYTECODE=1` and
`TMPDIR=/mnt/scratch/s17b_attack/tmp`. The raw work dirs stay in `/mnt/scratch/s17b_attack/work/`. No
`data/` dir exists in this worktree, and there is no `.py` under `data/`. The main tree's git status
was not changed by me (read only throughout).

**BREAK count: 1** (X1, target 1, pre-existing fix-2 code). Target 2: 0. Target 3: 0.

Owner landing: Michael commits and dual-pushes.
