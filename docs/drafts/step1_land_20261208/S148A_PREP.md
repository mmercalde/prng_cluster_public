# s148a: fresh-copy proof and land commands for the Step 1 package (Land 8), 2026-12-08. Written, not run

## Prior record
- **Searches:** `ls`/`find` of `~/tfm_worktrees/{r22r3stage,r22v_reuse,r22v_ch14c}` (→ `/mnt/scratch/tfm_worktrees`), `~/tfm_inbox`, `logs/e2e_session/*20261207*`, `docs/drafts/r22_v3/`; `/bin/grep -rln "Land 6\|d6b2e54\|owner_land.py --worktree\|git push public main"` over `~/tfm_inbox`, `docs/drafts`, `logs/e2e_session`; `/bin/grep -n` on `docs/TODO_CONSOLIDATED.md` (rows 99, 106-108, 286-287); `git show --stat d6b2e54 6b7f2c3 d97d26a 1af34ab`; `scripts/owner_land.py:1-110,427-445` and `--help`; `scripts/todo_landing_check.py:1-50,100-160,228-247`. The catalog, TB_RULING*, PROPOSAL_*, CHAPTER_*, *_AUDIT, BACKLOG, LEADS were not searched again: this task assembles an already-staged package; STAGE_REPORT's prior record covers them.
- **Found, Land 6 method:** no full-list proof for `d6b2e54` exists on disk. What exists: the lead's targeted check `~/tfm_inbox/r22v_run.sh:1-15` (fresh `git clone --shared` of `af03612` + the package, two suites, `CUDA_VISIBLE_DEVICES= S88_FORCE_LGBM_CPU=1`), and the land form `owner_land.py --worktree <stage> <paths> -m` (precedent `~/tfm_inbox/land_step3_fix.sh:4`; `d6b2e54` = the 20 changed paths of `r22r3stage`). The full base/after method used is Land 1's: `~/tfm_worktrees/s109u/land1_s109u/proof/run_lane.sh:1-31` (per-suite fresh clone, flock queue, GPU hidden, `setsid timeout -k 60 18000`), `jobs_all.txt` (155 jobs: every `tests/test_*.py` + 5 extras), `summarize.py`, `done.txt` (5 lanes, 2026-12-06 09:17-14:12). The lead's posted commit/push commands for `d6b2e54` are not on disk (chat only).
- **Labels:** all ALREADY RECORDED (TODO B106 `:286`, B107 `:287`, Run 3 `:106`, `:108`; `OWNER_RULING_run3_option_i_20261207.txt`, `OWNER_RULING_run3_series_20261208.txt`). NEW: the stage's `sha_list.txt` lists the superseded random-screen hash (below). Nothing CHANGES A RULING.
- **Not searched:** the host, ser8 archives, the private repo, project files outside the repo, chat transcripts of the lead.

## Files written (docs/drafts/step1_land_20261208/)
`prove_step1_land.sh` (bash -n OK, table code py_compile OK, ordering awk dry-tested; not run) · `PACKAGE_SHA256.txt` (24 files) · `land1_durations.txt` (ordering hints from Land 1 `done.txt`, sha256 ad1c2852…) · `TODO_ROWS.patch` (sha256 771171f1…, 4 rows only) · `LAND_COMMANDS.md` · this report.

## Proof design
- Phase A = clone of `6b7f2c3`; phase B = same + 16 files + 8 exchange/LEDGER/DEFERRED files, `sha256sum -c` against `PACKAGE_SHA256.txt` in the master and again in every suite clone. The stage's `sha_list.txt` is cross-checked; its one known mismatch (random_screen, 5b205e0a s134b vs 59e41be5 s135a, STAGE_REPORT) is accepted by name only.
- **Suite count:** 191 ids per phase B (189 in A; b106/b107 are B only): 186 `tests/test_*.py` (`test_ch14_diag_land_defaults` runs as Land 1's `ch14_single`/`ch14_compare`) + 5 Land 1 extras. Lanes hold 186; serial chain 2; solo 1; GPU pass 2.
- **Lanes:** one flock queue per phase, longest first; per phase `max(2, min(4, (nproc - ceil(load1) - 2) / 6))`, now 22 cores, load ~4 → **2 per phase, 4 total** (`LANES_PER_PHASE=3` to override). Started by `xargs -P`, each suite exec'd with SIGINT=SIG_DFL.
- **Same lane, one after another:** `test_step1_random_screen` (rerun once in a new clone if red) then `test_discovery_boundary`, each in a fresh clone (clean scratch). **Alone after the lanes:** `test_s172_staging_partb` A then B (G-VAL-6 free-space race).
- **GPU-needing, held for `--gpu-pass`:** `test_s172_window_anchor_brief_i` (G-SEP-1 needs a cupy device; Land 1 red both sides), `test_s172_threshold_propagation` (logs UNAVAILABLE/no GPU; red both sides in Land 1). `--gpu-pass` refuses while any non-sunshine compute process holds the card.
- Output: one log per suite `ROOT/logs/<A|B>__<id>.log`, `done.txt` per phase, `TABLE.txt` (suite, A, B, same/different), `LIVE_TREE_CHECK.txt` (live `optuna_studies/` and `git status` before/after). Refuses if `/mnt/scratch/step1_proof_20261208` exists. Disk: Land 1 used 29 GB for 310 runs; 261 GB free.
- **Expected wall time:** UNVERIFIED estimate **4-6 h** for the CPU pass at 2 lanes per phase (Land 1: ~57,000 suite-seconds for both sides, 4.9 h on 5 lanes; longest single suite `ch14_compare` 8,035 s; 36 suites Land 1 never ran are ranked at 600 s). GPU pass: minutes.
- **Expected A/B differences not from package behaviour:** `test_s172_phase4_coordinator` Gate 22 (overlay `.py` files show in `git status`; Land 1's after side went red the same way, `runs/after/test_s172_phase4_coordinator/log:35`). The table marks it when Gate 22 is the only failure. b106/b107 show as NEW (B only).

## Land
`TODO_ROWS.patch` applied to a throwaway clone of `6b7f2c3` + the 24 files: `todo_landing_check.py` rc 0 (4 C2 notes "hash to fill in after landing"), also with `--include-untracked`; the clone was then deleted. Land = `owner_land.py --worktree land8stage` with 33 explicit paths, then the owner's hand edit of `agent_manifests/window_optimizer.json` (owner_land refuses `agent_manifests/`); both in `LAND_COMMANDS.md`. No package path is in owner_land's governed set (`scripts/gate12_parity_gate.py` GOVERNED_FILES).

## UNVERIFIED
1. That `d6b2e54` was landed with `owner_land.py` (inferred from the file set and precedent; no record).
2. The land number "Land 8" (5 and 7 were the docs commits `031e2a6`, `6b7f2c3` per the `land5stage`/`land7stage` links).
3. Wall time; durations of the 36 suites Land 1 did not run.
4. That no suite besides the two named needs the card (static grep + Land 1 logs only).
5. The cited line ranges of the nine governing records (files exist; lines not re-read).

## Deviations from the brief
- I created and deleted one throwaway clone outside this worktree (`/mnt/scratch/s148a_landcheck`) to check the patch; ran `owner_land.py --help` (the brief asked for it; the docstring says no agent runs it "in any mode").

## Owner questions
1. Keep the appended R3 Q1 row in `docs/exchange/DEFERRED.md`? (STAGE_REPORT item 6)
2. `window_trials.min` in the manifest: keep 10, or lower it for Run 3's `--trials 1`?
3. Land the manifest wording in the same session as Land 8, or later?
