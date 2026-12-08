# Land 8 (Step 1 package): land commands, 2026-12-08 (task s148a). Written, not run

## Prior record
See `S148A_PREP.md` in this folder (its opening section). Form copied from Land 6 (`d6b2e54`: one
`owner_land.py --worktree <name> <paths> -m` commit, the exchange records inside it) and the
hand-landed precedent `d97d26a` ("Land 2: WATCHER owner file (hand-landed)").

Nothing here runs from an agent session. `scripts/owner_land.py` refuses an agent environment and
needs a terminal and the typed word `land` (`scripts/owner_land.py:1-60`).

## 1. Lead, before the owner (in this order)
1. Run the proof (CPU pass), then `--gpu-pass` once the Step 5 GPU job has ended:
   `nohup bash docs/drafts/step1_land_20261208/prove_step1_land.sh > /mnt/scratch/step1_proof_20261208.nohup.log 2>&1 < /dev/null &`
   Read `/mnt/scratch/step1_proof_20261208/TABLE.txt`. Only a DIFFERENT row is chargeable to the package.
   Copy the table to `docs/drafts/step1_land_20261208/PROOF_TABLE.txt` in the stage worktree.
2. Copy this folder's drafts into the stage worktree, byte-for-byte:
   ```
   S=/home/michael/.local/state/api-agents/worktrees/20261208-092248-s146a
   P=/home/michael/.local/state/api-agents/worktrees/20261208-100028-s148a/docs/drafts/step1_land_20261208
   for f in LAND_COMMANDS.md S148A_PREP.md prove_step1_land.sh PACKAGE_SHA256.txt land1_durations.txt; do
     cp -p "$P/$f" "$S/docs/drafts/step1_land_20261208/$f"; done
   ```
3. Apply the to-do rows and check: `cd $S && git apply --check $P/TODO_ROWS.patch && git apply $P/TODO_ROWS.patch && python3 scripts/todo_landing_check.py; echo rc=$?`
   Expected: four `NOTE C2 ... hash to fill in after landing` lines and `rc=0` (checked by s148a in a
   throwaway clone of `6b7f2c3` + the 24 package files + the patch: rc 0, also with `--include-untracked`).
4. `cd $S && sha256sum -c docs/drafts/step1_land_20261208/PACKAGE_SHA256.txt` (all 24 OK).
5. Stage name: `ln -s $S /home/michael/tfm_worktrees/land8stage` (as `land7stage` was).
6. No `window_optimizer*.py` process may be running: owner_land refuses while one runs
   (`scripts/owner_land.py` `classify_process`). The proof's suites start them, so land after it ends.

## 2. Owner: the land (one commit, both remotes)
```
ssh -t michael@192.168.3.177 'cd /home/michael/distributed_prng_analysis && python3 scripts/owner_land.py --worktree land8stage \
  convert_survivors_to_binary.py window_optimizer.py window_optimizer_bayesian.py window_optimizer_integration_final.py \
  utils/step1_search_ledger.py \
  tests/test_b106_finalizer_alias_guard.py tests/test_b107_trial_end_flush.py tests/test_step1_random_screen.py \
  tests/test_step1_search_record_stage1.py tests/test_pwc_backup_stage3.py tests/test_s172_phase5_d6_production_adapter.py \
  tests/test_miner_skip_switch.py tests/test_discovery_boundary.py tests/test_s172_d6_1_flush_durability.py \
  tests/test_s172_d6_2_checkpoint_reconciliation.py tests/test_s172_phase5_d3_25_candidate_ingress.py \
  docs/exchange/LEDGER.md docs/exchange/DEFERRED.md \
  docs/exchange/to_beta/X-STEP1-RESUME_R1_ALPHA_REVIEW_REQUEST_code_before_commit.md \
  docs/exchange/to_beta/X-STEP1-RESUME_R2_ALPHA_REPLY.md docs/exchange/to_beta/X-STEP1-RESUME_R3_ALPHA_REPLY.md \
  docs/exchange/from_beta/X-STEP1-RESUME_R1_BETA_REVIEW.md docs/exchange/from_beta/X-STEP1-RESUME_R2_BETA_REVIEW.md \
  docs/exchange/from_beta/X-STEP1-RESUME_R3_BETA_REVIEW.md \
  docs/TODO_CONSOLIDATED.md \
  docs/drafts/step1_land_20261208/STAGE_REPORT.md docs/drafts/step1_land_20261208/sha_list.txt \
  docs/drafts/step1_land_20261208/PACKAGE_SHA256.txt docs/drafts/step1_land_20261208/prove_step1_land.sh \
  docs/drafts/step1_land_20261208/land1_durations.txt docs/drafts/step1_land_20261208/PROOF_TABLE.txt \
  docs/drafts/step1_land_20261208/LAND_COMMANDS.md docs/drafts/step1_land_20261208/S148A_PREP.md \
  -m "Land 8: Step 1 package - B106 the manual --config-file path cannot write through a finalizer-owned alias; B107 a trial is charged only with its own records at trial end; Run 3 option (i) --trials means trials to add, resume binds to dataset/PRNG/seed-range identity (Beta X-STEP1-RESUME R1-R3, R3 no LIVE objection; R3 Finding 2 test fix s135a)"'
```
33 paths. owner_land copies them, runs `git add -- <path>` once per path (never `-A`, never `.`),
commits, then pushes `origin` then `public`. If it exits 6 (committed, a push failed), finish with:
`git push origin main && git push public main`

Without owner_land (same rule: explicit paths only): from the main checkout, after copying the 33
files from `$S`: `git add -- <each of the 33 paths>`; `git commit -F <message file>`;
`git push origin main && git push public main`. Never `git add -a` / `-A` / `.`.

`docs/drafts/step1_land_20261208/todo_landing_check.txt` (s146a's rc=1 output before the to-do edit)
and `logs/` are left out on purpose. Drop `docs/exchange/DEFERRED.md` from the list if the owner does
not keep the appended R3 Q1 row (STAGE_REPORT, Exchange files).

## 3. Owner by hand: `agent_manifests/window_optimizer.json` (owner_land refuses `agent_manifests/`)
Wording as quoted in STAGE_REPORT ("Manifest wording for the owner to hand-land"):
- `:312` `param_docs.study_name.description`. Now: "Optuna study DB name to resume (e.g. 'window_opt_1772507547'). Empty = auto-select most recent incomplete study."
  s132a's text (R2 reply `:160`, the `--study-name` help, `window_optimizer.py:1836-1845`; checked against the staged file by s148a): "Optuna study DB name to resume (e.g. window_opt_1772507547). Empty string, serial runs (--n-parallel 1) = auto-select the most recent eligible study holding a COMPLETE trial whose recorded dataset / PRNG / seed-range identity matches this run and that no named resume under another identity has marked mixed; the run refuses (naming each study) if studies were checked and none matches, and starts fresh if there was none to check. --n-parallel > 1 auto-selects by sampler record only (no identity check). A named study is resumed as given. Only used when --resume-study is set."
- `:142` `window_trials.description`. Now: "Number of Optuna trials for window parameter optimization." Becomes (R2 `:159`): "Number of NEW Optuna trial attempts this run adds, fresh or resumed (a pruned attempt uses one without completing)."
- `:139` `window_trials.min` is 10; Run 3 uses `--trials 1`. The owner's value; no value is proposed.

After editing, from the main checkout:
```
python3 -c "import json; json.load(open('agent_manifests/window_optimizer.json'))" && \
git add -- agent_manifests/window_optimizer.json && \
git commit -m "Land 8: Step 1 manifest wording, window_optimizer.json (hand-landed)" && \
git push origin main && git push public main
```

## 4. After landing
Fill the hash in the four rows that say `LANDED this commit` / `lands this commit` (B106, B107, `:106`,
`:108`) in the next docs commit, as was done for `d6b2e54` in `6b7f2c3`.

## Governing records (Beta X-STEP1-RESUME R3 Finding 1; TODO `:108`)
Beta R3 (`docs/exchange/from_beta/X-STEP1-RESUME_R3_BETA_REVIEW.md:42-44`) named these as governing
the package; each file was confirmed present on `6b7f2c3` by s148a (line ranges as Beta cites them, not re-read):
1. `docs/BACKLOG.md:296-301` (D6.2 certified serial only)
2. `docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_7_SOAK.md:20-32` (D6.2 certified serial only)
3. `docs/CLAUDE_CODE_REPORT_STEP1_SEARCH_RECORD_STAGE1.md:306-308` (S7)
4. `docs/TEAM_ALPHA_D6_1_RETURN_TO_BETA.md:73-79` (D6.1 nonfatal write-failure contract)
5. `docs/CLAUDE_CODE_INSTRUCTIONS_S172_D6_2_BOUNDED_REPAIR.md:72-91` (D6.2)
6. `docs/CLAUDE_CODE_INSTRUCTIONS_S172_D6_2_CHECKPOINT_RECONCILIATION.md:280-295` (D6.2)
7. `docs/drafts/item6_v1/READY_S90D_RANDOM_SCREEN_20261204.md:421-434` (random-screen comparator)
8. `docs/exchange/from_beta/X-RANDOM-SCREEN_R2_BETA_REVIEW.md:44-46` (random-screen comparator)
9. `docs/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE5_D3_5.md:276-315` (B106 aliases)
