# ATTACK · Item 4c · Step 2 "on" history binding · 2026-11-29

Team Alpha attack agent s12n. I did not write item 4c. Code under attack: s12m's worktree
`/home/michael/tfm_worktrees/sub/20261129-200945-s12m_item4c` (on main `12751d0`, uncommitted diff in the five
source files + tests), copied to `/mnt/scratch/s12n_attack/code` (copy byte-equal, `attack_s12n/code_under_attack_sha256.txt`).
Nothing committed, pushed or launched. No pipeline, WATCHER, relay, rig, ssh or GPU (`CUDA_VISIBLE_DEVICES=""`).
Every python run inside a private tmpfs `/dev/shm` (`attack_s12n/shmjail.sh.txt`). Synthetic draws only. At most 2
repros at once, MemAvailable 16 GiB at each start. The main tree was only read.

## Prior record

### 1. Searches run

Scope `SC` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` in this worktree (= main `12751d0`).

| # | Command | Scope |
|---|---|---|
| S1 | `/bin/grep -rlinE -- "<p>"` for `step3-binding`, `step3_binding`, `preload.{0,60}before`, `set -e`, `compare.models.{0,80}step2`, `item 4c` | SC |
| S2 | `/bin/grep -niE "preload\|set -e\|compare"` | main tree `docs/drafts/item4_v1/ATTACK_ITEM4B_20261129.md`, `ATTACK_ITEM4B_FIX1_20261129.md` |
| S3 | Read in full: READY_ITEM4C §2, §3, §5; Beta R2 `:49`; the 4c diff; `ramdisk_preload.sh`; `run_step3_full_scoring.sh:44-460`; Step 5 `main()` and `_s88_run_compare_models` | as named |

### 2. Documents that decide, authorise, schedule or record the subject

- Beta R2 `docs/exchange/from_beta/X-ITEM4-STEP2_R2_BETA_REVIEW.md:49`: "stop the handoff on a refused Step 3";
  "require the current successful Step 3 result and its recorded SHA to match the scored file handed to Step 5";
  "The stock shell preloads fixed names before it reads the CLI".
- Preload-before-CLI order, as a history-content risk: Beta `X-ITEM4-STEP2_R1_BETA_REVIEW.md:41` (preload before
  `--dry-run` parse), `X-E2E-GRADE_R1_BETA_REVIEW.md:53` (preload before `--holdout-history` parse; "already
  recorded in R6 §2.1"). None of these names its effect on the 4c record removal.
- 4b attack `ATTACK_ITEM4B_20261129.md:116`: "The compare-models children re-check (`:308-310`)" — for the 4b checks.
- READY_ITEM4C §5 (s12m worktree): W2 chain not built; single writer not enforced; remote `.ready` best effort;
  preload trusts names; error prefix; job ramdisk path literal; no real hardware; no hit-rate result.
- S1 `step3-binding`, `step3_binding`, `compare…step2`: no hits. `set -e` hits (`CHAPTER_3_*`): other scripts.
  `item 4c` hits: the sync record only (scope, sequence).

### 3. Items this report raises

| Item | Label |
|---|---|
| B1 · an on Step 3 that stops in the preload keeps the old record; Step 5 on trains on the old result | NEW consequence (the preload order itself is ALREADY RECORDED, Beta R1 :41, R2 :49, X-E2E-GRADE :53; its effect on the 4c removal at `:170-175` is not) |
| B2 · `--step3-binding` is not passed to compare-models children | NEW |
| Theoretical notes T-1…T-5 | NEW (recorded, not argued) |
| Test gaps G-1…G-3 | NEW |
| Single writer, W2 chain, remote `.ready`, preload trusts names, ramdisk path literal | ALREADY RECORDED (READY §5); no new consequence found |

No item changes a ruling.

### 4. Not searched

The host, ser8 archives, the private repository, project files not in the repository.

## Result: 2 BREAKs

### Target 1 · Step 3 scores bytes other than the CLI-named files: no BREAK

Read and checked, no way found that passes the aggregate and Step 5:
- Stale ramdisk / same name / `.ready`: the shell copies the CLI files over the jobs' path and re-reads them against
  the job hashes (`run_step3_full_scoring.sh:251-283`); the worker hashes the bytes it then parses, one read
  (`full_scoring_worker.py:654-677,716-735`; `utils/step2_config.py:667-685`). File replaced between hash and read:
  the worker's single read is the check, so a swap fails closed.
- Same basename: refused in the generator when bytes differ (`utils/step2_config.py:642-664`).
- Localhost retry and remote node: the worker check runs on every host; gate `G1.remote_stale_history_refused_retry_rescores`
  covers a stale remote file. Aggregate re-reads `TRAIN_HISTORY` once and uses those bytes (`run_step3_full_scoring.sh:462-491`).
- Holdout at the aggregate is not re-read; rows' holdout hash comes from the args. Only the worker guards it. READY §3
  note says so; by design.
- Symlink: see T-1 (theoretical).

### Target 2 · Step 5 fits on a scored file that is not the current Step 3 aggregate: **BREAK B1**

**B1. A refused on Step 3 that stops in the preload leaves the last record; Step 5 on trains on the last result.**
`run_step3_full_scoring.sh` has `set -e` (`:48`) and calls `preload_ramdisk` with four fixed default names
(`:56-60`) before it parses the CLI (`:107-150`) and before the 4c record removal (`:170-175`). Any preload
failure (`ramdisk_preload.sh:97-99` missing default source; `:125-128` incomplete copy) exits rc 1 there. The old
`survivors_with_scores.json` and `survivors_with_scores.step2_binding.json` stay, they match each other, and
Step 5 `--step2-apply on` passes `check_step3_handoff` and trains. READY §2 H3 says "a run that stops before its
aggregate leaves no record"; that holds only for stops after `:175`. The gate `G1.refused_step3_leaves_no_record`
uses a stop at rc 3 (after `:175`), so it does not see this.

Repro: `attack_s12n/r1_preload_fail_keeps_record.py.txt` (real shell, real `ramdisk_preload.sh` redirected to a private
stand-in, real worker via the 4c suite's coordinator stub, real Step 5). Output `attack_s12n/r1_stdout.txt`
(first run `r1_stdout_first_run.txt`, same result without T1b):

| Case | New on Step 3 | Old record kept | Step 5 on |
|---|---|---|---|
| T1 default `holdout_history.json` absent in run dir; CLI names `cli/holdout_history.json` | rc 1, "Source file not found: holdout_history.json" | yes | rc 0, model written, `step3_aggregate_sha256` = old file's |
| **T1b** as T1, and the new run's CLI holdout has other bytes (`3d06f29…`) than the old record's (`b5072fa…`) | rc 1 | yes | rc 0, model written on rows scored against the **old** holdout (`r1_T1b_shell.txt`, `r1_T1b_step5.txt`) |
| T2 ramdisk without `.ready`, read-only (full or broken `/dev/shm`) | rc 1, cp Permission denied | yes | rc 0, model written |
| CONTROL 4c's own trigger (rc 3) | rc 3 | no | rc 1, "binding record … is missing" |

Consequence for hit rate: in T1b the operator asked Step 3 for a new label block; Step 3 refused; Step 5 trained on
the previous label block's rows and recorded success. A walk-forward that runs Step 3 then Step 5 per window would fit
the wrong window's ranking without any error. This is Beta R2's "stop the handoff on a refused Step 3", not met for
this stop. Fix idea (not done): move the removal above the preload (or above `:54`), or have the preload run after
`--step2-apply` is parsed.

Other target-2 checks, no BREAK: generator refusal exits via `set -e` after the removal (`:221`); aggregate refusal
exits after the removal; `--dry-run` leaves both file and record untouched (no new file written); an off Step 3 after
an on run leaves the old record but writes unstamped rows, which Step 5 on refuses (`check_scored_rows`).

### Target 2 / new flag · **BREAK B2**

**B2. `--step3-binding` is dropped on the compare-models route.** The parent checks the flag
(`meta_prediction_optimizer_anti_overfit.py:3473-3475`), but the child command gets only `--step2-apply on
--step2-config` (`:308-310`), and the args dict passed to the runner has no `step3_binding` (`:3521-3523`). Each child
falls back to the record beside `--survivors`. Compare-models is the WATCHER Step 5 route
(`agent_manifests/reinforcement.json:176`).

Repro: `attack_s12n/r2_compare_drops_step3_binding.py.txt`; output `attack_s12n/r2_stdout.txt`, child log
`r2_child_lightgbm.txt`. Record moved to `rec/step3_record.json`, none beside the scored file:
- Control, single-model lightgbm with `--step3-binding`: rc 0.
- Compare parent, same flags: passes its 4c check, exit 0. Every child command lacks `--step3-binding`. The lightgbm
  child, run for real: rc 1, "the Step 3 binding record …/in/survivors_with_scores.step2_binding.json is missing".
  (The other three children were not run, to save time; their commands lack the flag the same way.)

Consequence: fail closed (no wrong bytes reach a fit), but the flag does not work on the route that counts, and the
compare parent still exits 0 with a refused child. If a different record sits beside `--survivors`, the child checks
and records that one instead of the one named; it must still match the same file bytes, so only the recorded
`step3_binding_record` path differs. Fix idea (not done): pass `step3_binding` into the args dict and the child flags.

### Target 3 · off parity: no BREAK

Read: every new path is gated on `STEP2_APPLY == on` (shell `:173,251,298`), `scorer_config_json is not None`
(generator `:427-444`), the delivery or a hash arg (worker `full_scoring_worker.py:658-659`), or `--step2-apply on` (Step 5 `:3473`).
`_history_from_data` is the old body unchanged (`full_scoring_worker.py:216-218`); off still calls
`load_lottery_history`. Aggregate under off: `_step2_train_bytes` stays None, old read path (`:487-491`). The only
off-visible change is the new Step 5 argparse flag. I did not re-run the G0 gates; I rely on s12m's
`item4c_logs/item4c.txt` for byte equality.

### Target 4 · live files or `/dev/shm`: no BREAK

New writes are under on only: `$RAMDISK_DIR` (by design `/dev/shm/prng/step3` in a real run), remote
`mkdir`/`rm .ready`, and `rm -f survivors_with_scores.step2_binding.json` in the run dir. Tests: the 4c suite
redirects the real preload's `RAMDISK_BASE` (`tests/test_item4c_history_binding.py:95-105`); the 4b stub now sets
`RAMDISK_DIR=$PWD/_ramdisk_stub/step3` (`tests/test_item4b_input_binding.py:83-87`); the reach suite redirects and
refuses `/dev/shm` bases (`tests/test_item4_step2_reach.py:48-51`). After my runs: main tree status shows 6 untracked
`docs/exchange/` files from other sessions (I wrote none); live `optuna_studies/` newest file 2026-11-19; host
`/dev/shm` empty.

## Test gaps (listed once)

- G-1. No gate stops the on shell before `:175` (preload failure, `PYTHON_LOCAL` failure `:76-78`). B1 lives there.
- G-2. No gate runs Step 5 `--compare-models` with `--step3-binding`. B2 lives there.
- G-3. No gate for a CLI history path that is itself the ramdisk file (T-2) or a symlink at the ramdisk path (T-1).

## Theoretical notes (recorded, not argued)

- T-1. `cp` onto an existing symlink at `$RAMDISK_DIR/<basename>` writes through to its target
  (`run_step3_full_scoring.sh:257-258`). No code makes such links (`grep` for `ln -s|os.symlink` near ramdisk/history: none).
- T-2. CLI `--train-history /dev/shm/prng/step3/train_history.json`: `cp` of a file onto itself fails → rc 3, the
  on run stops. Fail closed. UNVERIFIED by run.
- T-3. The record has no run id. An old scored file copied with its own record elsewhere passes Step 5 on
  (self-consistent pair). Close to READY §5 "single writer".
- T-4. Step 5's `--lottery-data` is not bound to the record's train hash; it feeds only `data_context` counts
  (`meta_prediction_optimizer_anti_overfit.py:1626-1628,3552-3555`).
- T-5. Step 5 reads `--survivors` four times for checks, then again to fit (`:3306-3312`, `:1604`); a swap between
  them is not caught. READY §5 single writer.

## Evidence (`docs/drafts/item4_v1/attack_s12n/`, sha256)

| File | sha256 |
|---|---|
| `code_under_attack_sha256.txt` | `07d777ace9cb7eac5ffafdf6ab0c914482ed8bf093689677a3cb417d4177576b` |
| `r1_preload_fail_keeps_record.py.txt` | `b89ccb7c90e1f6f4cfcc65fafe4c1150bf4b30b8850dabb839f03dbf14dc38e9` |
| `r1_stdout.txt` | `beafa439a3c8ab13f63607b51d285a2bb10408978dbf319de9d20e562eb574c7` |
| `r1_stdout_first_run.txt` | `ab2816158bbea53bb7f23e54ab9f8438e0f403ee80c48b2884e07a46e9392b39` |
| `r1_T1b_shell.txt` | `5860dad4466634fd1698ef6fbbffe553579752abf932e69c1da4d35328754ceb` |
| `r1_T1b_step5.txt` | `214fb73fd982587be49739d20b787403ee0b755ade6fc71b333fb9d14fc5bedc` |
| `r2_compare_drops_step3_binding.py.txt` | `985631c5a633730be65626ba8ec89c561eaf8ca49ab20abef62594441c29bda3` |
| `r2_stdout.txt` | `d7fe1e42ac795b222281cff4504419b7cc439e8fa3ea09ca1c0073841f608e6b` |
| `r2_child_lightgbm.txt` | `3b08ce0d7631cc7f9b18fe61eaa7a9dfc24e03eeb0b86ffd96094c3c00ebf99e` |
| `shmjail.sh.txt` | `79b30c6211178f84fca0b0afd11c2d4b2143f4f701db041c5b7c6b43345339f2` |

Rerun: `CUDA_VISIBLE_DEVICES="" shmjail.sh python3 -B -u r1_preload_fail_keeps_record.py <code> <out>` (torch venv);
then `r2_compare_drops_step3_binding.py <out_r1>/t/good <out_r2>`. Scratch trees stay in `/mnt/scratch/s12n_attack/out`
(outside every worktree). No `data/` used; no `.py` under `data/`.
