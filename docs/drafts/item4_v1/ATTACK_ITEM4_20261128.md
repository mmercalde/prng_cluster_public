# ATTACK · Item 4 · Step 2 tuned scorer settings reach Step 3; Step 5 records them · 2026-11-28

Team Alpha task agent s12d (attack, one round). I wrote none of this code. Worktree
`/mnt/scratch/tfm_worktrees/sub/20261128-213853-s12d_item4attack`, on main `435a46b`. Nothing committed, pushed or
launched. No pipeline, WATCHER, relay, rig or ssh. `CUDA_VISIBLE_DEVICES=""` on every python command. TMPDIR
`/mnt/scratch/tmp_item4attack/tmp`. Synthetic draws only (`list(range(300))` and the suite's fixtures). No draw values
appear in this file. The main tree was only read.

## Prior record

### 1. Searches run (this worktree = main `435a46b` for tracked docs; main tree for `logs/e2e_session/`)

| # | Command | Scope |
|---|---|---|
| S1 | `/bin/grep -rln -i -E "step2_apply\|step2-apply\|scorer-config-json\|optimal_scorer_config\.pin\|ITEM4\|item 4"` | `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` |
| S2 | `/bin/grep -rn -i -E "metadata\.step2\|unstamped\|pin_digest\|step2 pin"` | same scope |
| S3 | `/bin/grep -n -i -E "step 5.*(off\|default).*(stamp\|config)\|mixed rows"` | the three READY reports, the plan |
| S4 | `ls logs/e2e_session/ \| grep -i -E "item4\|architecture_reference"`; read both rulings named in the task | main tree |
| S5 | Read `READY_ITEM4_CODE` §4, `READY_ITEM4_TESTS` gate table, `READY_ITEM4_SYNC` all, plan §4-§7 | as named |

### 2. Documents that decide or record the subject

- Owner scope: "Step 5 records the settings it trained on" (`logs/e2e_session/OWNER_RULING_item4_scope_20261128.txt:1`).
- Owner: smallest version of each link; runs drive changes (`OWNER_RULING_architecture_reference_20261128.txt:3`).
- Plan §4: "One switch, `step2_apply`" (`PLAN_ITEM4_STEP2_REACH_20261128.md:142`); Piece B, Step 5 refuses mixed rows
  "with `--step2-apply on`" (`:166-169`); plan prior record: Step 5 refuses mixed rows, ALREADY RECORDED Beta R1 §2 (`:44`).
- `READY_ITEM4_CODE_20261128.md` §4 open items: rig deploy of `utils/step2_config.py`, Step 6 `schema_check fail`,
  manifests owner hand-landed. `READY_ITEM4_SYNC_20261128.md` §2.2 harness fix, §6 landing list.
- S1: hits in `docs/CHAPTER_*` and `TODO_CONSOLIDATED.md` are the words "item 4" in other lists (read: e.g.
  `TODO_CONSOLIDATED.md:117` is "SM §12 item 4", selfplay NN); none names `step2_apply` or this code.
- S2: hits are W3 binding ("unstamped report"), not this subject.

### 3. Labels

| Item | Label |
|---|---|
| B1 Step 5 `off` trains on Step-2-config rows and on mixed rows, records nothing | NEW (S2, S3: not in the READY reports or the plan; the plan covers mixed rows only under `on`, `:166-169`) |
| N1 pin identity not bound to rows | NEW |
| N2 truncated rows file: traceback, not a clean refusal | NEW |
| N3 delivery sha not checked against its settings | NEW (needs an outside actor) |
| N4 `--legacy-scoring` missing backslash in Step 2 | NEW here; pre-existing at `435a46b` |
| Rig deploy, Step 6 schema_check, manifests | ALREADY RECORDED (READY_ITEM4_CODE §4) |
| Anything that CHANGES A RULING | None |

### 4. Not searched

The host outside VM 101, ser8 archives, the private repository, project files not in the repository, the rigs.
`docs/CHAPTER_*` text beyond the S1/S2 hits was not read.

---

## 1. Setup

From `S=/home/michael/tfm_worktrees/sub/20261128-194801-s12c_item4sync_r2` (`git -C $S status --porcelain`, no
`data/` there), copied with `cp -p`: the 7 tracked files, `utils/step2_config.py`, `utils/step2_input_check.py`, the
3 tests, the fixture, and `docs/drafts/item4_v1/` (3 READY reports + `sync_logs/`). **All 15 sha256 equal
`READY_ITEM4_SYNC_20261128.md` §6.** `$S` HEAD = this HEAD = `435a46b`. No tracked file edited after setup.

## 2. BREAKS

### B1 (class 4) — Step 5 with `step2_apply off` (the default) trains on Step-2-config rows, and on mixed rows, with no refusal and no record

Fact. The row check and the record run only under `on` (`meta_prediction_optimizer_anti_overfit.py:3434-3436`,
`:3549-3550`). Step 3 `on` stamps every row `metadata.step2` (`full_scoring_worker.py:721`). Nothing in Step 5 `off`
reads that stamp. The switch is a separate CLI flag per step (Step 3 shell, generator, Step 5); the manifests that
would set it once are not drafted (READY_ITEM4_CODE §4). So a run with Step 3 `on` and Step 5 left at its default is
one missing flag away.

Reproduction (synthetic rows the reach suite built; Step 5 = this worktree's code, lightgbm CPU, 1 trial, 2 folds):

    R=logs/test_item4_step2_reach/run        # from: tests/test_item4_step2_reach.py --keep --skip-c1c2
    CUDA_VISIBLE_DEVICES="" S88_FORCE_LGBM_CPU=1 PYTHONPATH=$W python3 -B $W/meta_prediction_optimizer_anti_overfit.py \
      --survivors $R/s5in_on/survivors_with_scores.json --lottery-data lottery.json --model-type lightgbm \
      --trials 1 --k-folds 2 --holdout-draws 60 --output-dir models --study-name pA --storage sqlite:///optuna.db

- A. 40 rows, all `metadata.step2.config_sha256 = cd782b43…`, features `residue_7_*`, `residue_97_*`: **rc 0**,
  sidecar written, `data_context` has **no `step2`**, fingerprint `c3fbc160` (same as an off run), feature schema
  names `residue_7_coherence`, … (`attack_logs/probeA_step5_off_stamped_rows_cli.txt`).
- A2. `s5in_mixed`: 20 rows stamped `cd782b43…`, 20 stamped `ffff…`: **rc 0**, `best_model.meta.json` and
  `best_model.txt` written (`attack_logs/probeA2_step5_off_mixed_rows_cli.txt`). The same file under `on` is refused
  (suite `G5.step5_refuses rows_mixed`).

Why it is class 4: Step 5 trains on rows from another config (and mixed rows) without refusing, and its sidecar says
nothing about the config, so it reads as a default-settings model. The owner scope says Step 5 records the settings it
trained on (`OWNER_RULING_item4_scope_20261128.txt:1`).

Limits, no verdict: no hit-rate effect is claimed. Today's rows never carry `metadata.step2`, so a fix that acts only
when a row carries it (refuse in `off`, or record) leaves today's `off` outputs byte for byte. Whether `off` should
refuse or record is the lead's or owner's choice. If the lead rules that per-step flags must be set together by the
operator and this is out of scope, it moves to NOTES.

## 3. What held (with what I ran)

| Class | Attack | Result |
|---|---|---|
| 1 | Off is today | Read all 7 diffs vs `435a46b`: every off path is `if … is None`/`!= 'on'` guarded and calls old code with old args (`full_scoring_worker.py:359-362,600-601,711,717`; `generate_step3_scoring_jobs.py:263-266,368,419`; `run_step3_full_scoring.sh:187-191`; Step 5 `:308-310,3435`). Reach suite G1 (gen, shell, worker batch + fallback, Step 5) against `git archive 435a46b`: PASS. |
| 1 | Harness | `e2e_step3_harness.py` calls both functions by keyword without the new args (READY_SYNC §2.2); its record gains two flags only (`:207,:215`). Selftests not rerun by me (sync ran 18/18, 108/108). |
| 2 | Settings reach the scorer unchanged | Generator delivers pin params checked equal to the config bytes and values (`utils/step2_config.py:320-324`); canonical JSON, one argv item; coordinator ships it in a quoted heredoc as JSON (`scripts_coordinator.py:987-995`); worker parses, scorer reads the same seven keys (`survivor_scorer.py:186-197`). Ranges in `generate_scorer_jobs.py:54-60` are disjoint, so distinct moduli always hold. Suite G2/G4: PASS. |
| 2 | Stale/other config or NPZ | Step 2 `off` after a `pin` run leaves the old pin; new config bytes differ → refused. NPZ of a new generation → refused (sha). Missing `--config`, bad mode → clean exits. Suite G5 (8 generator cases): PASS. |
| 3 | Label | Label computed with `label_scorer` (default) on both paths (`full_scoring_worker.py:440,498`); `holdout_hits` from `compute_holdout_hits_batch` with no scorer (`:389-395`). Suite G3 batch + fallback: PASS. |
| 4 | Step 5 `on` | Parent checks before compare dispatch (`:3435` before `:3454`); children re-check. Suite G5 step5 (3 cases), G6: PASS. |
| 5 | C1, C2 | `tests/test_step2_launcher_c1.py` 17/17, 13/13 mutants; `tests/test_step2_worker_c2.py` 10/10, 10/10 mutants (`attack_logs/c1.txt`, `c2.txt`). Read C1: converter and `mv` over the symlink are gone; input check is read only; collection gate binds by trial number and params. C2: `sm_arr` set on both branches (`scorer_trial_worker.py:425,436`); `allow_fallback=False` + format check (`:184-190`). |
| 6 | Step 0 not overwritten | `git diff --name-only 435a46b^ 435a46b` ∩ copied files = empty. `git diff 435a46b` on the 7 tracked files: only item-4, C1, C2 and harness hunks (read in full; fcd2aeb's S96B guard intact in context). |

Suite run: `tests/test_item4_step2_reach.py --keep --skip-c1c2`: **60/60 gates, 20/20 mutants killed, rc 0, 125 s**
(`attack_logs/reach_skip_c1c2_60of60.txt`; the C1/C2 gates were run as separate suites above). Main tree: `find`
for files newer than my setup outside `.git`: none (no Optuna leak). No `data/`, `catboost_info/`, `.pytest_cache/`
left in the worktree. Suite scratch left under `logs/test_item4_step2_reach/run` (git-ignored, `.gitignore:92`).

## 4. NOTES (do not count)

- **N1 pin identity is not bound to rows.** Rows carry only `config_sha256`. Two Step 2 runs with the same 11 values
  give equal config bytes; Step 5 then accepts rows made under pin A and records pin B's `pin_digest`, study and
  `survivors_npz_sha256` (probe: two pins via `write_config_and_pin`, same params, NPZ "A"/"B"; `check_scored_rows`
  passes, `step5_record()` returns B's digest and NPZ). Values and `config_sha256` are right by construction. Items 6/7
  name the context by pin digest (READY_SYNC Prior record §2), so they would inherit this. Fix if wanted: stamp
  `pin_digest` in `row_record` (`utils/step2_config.py:367-369`) and compare it.
- **N2 truncated rows file under Step 5 `on`:** `ijson.IncompleteJSONError` is not a `ValueError`, so it escapes
  `_item4_step2_check` (`meta_prediction_optimizer_anti_overfit.py:3289`) as a traceback; rc 1, nothing created
  (`attack_logs/probeC_step5_on_truncated_rows_cli.txt`). Not accepted; only the message is not clean. Same for a row
  whose `metadata` is a non-dict (`utils/step2_config.py:379`, AttributeError).
- **N3** `parse_delivery` does not check `config_sha256` against the settings (`utils/step2_config.py:349-364`); a hand
  edited job file would be scored and stamped with a sha that is not its settings. Needs an outside actor.
- **N4 (pre-existing at `435a46b`)** `run_scorer_meta_optimizer.sh:169-170`: no `\` before `--legacy-scoring`, so
  the legacy branch runs `--legacy-scoring` as a command and `set -e` stops the run. Not item-4 code.
- **N5** Sequential-fallback error rows (`full_scoring_worker.py:518`, `features: {}`) are stamped `applied: true`
  like real rows (`:721`). Same rows exist in `off`.
- **N6** Pin TOCTOU: the generator hashes `--survivors` (`generate_step3_scoring_jobs.py:375`) and later re-reads it
  (`:185,:390`); Step 5 checks then reloads its file. Needs an outside actor.
- **N7** Step 5 fingerprint is unchanged by design, so an `on` run and an `off` run on the same window share
  `fingerprint_hash` for WATCHER loop prevention; the `step2` record sits beside it. Design point for the manifest work.
- **N8** `on` changes `score`, and Step 3 aggregation sorts rows by it (`run_step3_full_scoring.sh:427`,
  ), so row order in `survivors_with_scores.json` differs between modes. Labels per seed unchanged.

## 5. Evidence (`docs/drafts/item4_v1/attack_logs/`, sha256)

    b496a54bef41ba8ab5511269e906c2169db8e114cafc15033e2b62c6d883d4c9  c1.txt
    b8d348ffd2005b7f14d38ee5bbb8266b17570897c39f923744a6d63d22c87b01  c2.txt
    2e45ac59d52eacda12719fa11e0719fc3a80e0ec9288802a5fbf677d6f35ae43  probeA2_step5_off_mixed_rows_cli.txt
    bce42f590da9af5205a292627af334ce8e423f792d942e02fd4de5633ead36aa  probeA_step5_off_stamped_rows_cli.txt
    6f3528c1fdd65b5c15d354a3bfaa59fff33310aaf625f2cb25ddc534a4d2432c  probeC_step5_on_truncated_rows_cli.txt
    25bebdb8d2e36d11f1133e7fff93fca425f465a50322ffaa10989856b14d0a37  reach_skip_c1c2_60of60.txt

None of this is a hit-rate result. The measurement that settles item 4 is walk-forward on back draws, `step2_apply`
off vs on, same unseen draws and `k`, against `k/1000` (item 7 gate).
