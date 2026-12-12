# TFM session handoff 2026-12-03, addendum 5 (state at 16:30 PST): stale-chunk fix v5 ready for Beta

Read after addenda 3 and 4. Where they differ, this file governs. Nothing has landed: main is `e67ea98`, clean. No GPU was used today by this work. No agent is running.

## 0. First actions for a new session

1. Connect to the VM101 browser (deviceId `337d9ee9-34bf-4c11-b6a3-c487c96374e1`), terminal `http://127.0.0.1:7681`, confirm host `zeus-ubuntu-vm`.
2. `api-agent status | tail -8` should show nothing running. Confirm main is `e67ea98` and clean.
3. The one thing waiting on the owner: his yes to send v5 to Beta (section 5).
4. Reading long files from VM101: copy them as `.txt` into `~/tfm_worktrees/_read/` and open `http://127.0.0.1:7698/_read/<name>.txt` in a second tab of the VM101 browser, then read the page text. That server (`python3 -m http.server 7698`, bound to 127.0.0.1) was already running. This is far cheaper than screenshots.

## 1. The patch

`/mnt/scratch/s85_combined/step3_stale_chunk_fix_final_v5.patch`
sha256 `36a1fbc6dae7f0f60eea5b31eeced58cfc0095f1bd364927079f3a13c1deb94f`
15 files, +2138 −133 against `e67ea98`. The applied tree is `/mnt/scratch/s85_combined/final` (uncommitted).

How it was built, each layer applied cleanly on the one before:

| Layer | From | What |
|---|---|---|
| v2 | s83b (DeepSeek) | s81b's three off-arm guards + merge refuses on any error row + reproducer kept as a test |
| v3 | lead | v2 with s81b's FINAL `tests/test_item4b_input_binding.py`. s81b final and s83b were byte-identical on `full_scoring_worker.py`, `generate_step3_scoring_jobs.py`, `utils/step2_config.py`; s83b's s81b suite is a pure superset of s81b's; s83b's item 4c file carries both agents' fixes |
| + s85a | Opus | merge refuses non-integer seeds; gates G3b, G4b, G7b, G7c with four mutants (first attack findings 6, 11) |
| + s85b | Opus, tests only | `e2e_step3_selftest.py` parity fixture gets the NPZ and `SURVIVORS_FILE` (16/18 → 18/18); item 4b down-node gate compares with a clean off run; exact `[s81b]` line lists; s50c C5 mutant re-aimed (first attack findings 1, 7, 8, 9) |
| + s87d | Opus, docs | `docs/TODO_CONSOLIDATED.md:74` moved to "before run 1" (owner 11:29); new rows `:75-77`; `CLAUDE.md:346-347` read-only-what-the-task-needs rule and "every api-agent launch carries --max-turns and --cap"; `AGENTS.md:116-117` pointer |
| = v4 | lead | sha256 `9c41e9782561e64f06734731fc20f1f702e7187c610730847972bead8214ed64`. Attacked by s88x |
| + s89a | Opus | second attack findings 1-3 (section 3) |
| = v5 | lead | the patch above |

The lead read line by line: the four production files' diff (v2), s85b's patch, s89a's patch. s85a's and s87d's patches were read through their READY notes only; **read both patches before Beta** (`~/tfm_worktrees/_read/s85_two_patches.txt` holds them).

Not in the patch and still to go into the landing folder: the runbook edit (s83b worktree, `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md`, +92 −19: section 3 rewritten, new step P01b, P02b file list gains `utils/step2_config.py`); the notes DESIGN, READY (s81b), READY_V2 (s83b), REPRO (s82r), ATTACK (s84x), ATTACK2 (s88x), READY_S85A/S85B/S87D/S89A, U34. s87d's to-do rows cite the s84x attack report by its `docs/drafts/item7_v1/` path, so that report must land with them.

## 2. Suites on v5 (fresh clones at `e67ea98` + v5, four lanes, CPU only, finished 16:23)

| Suite | Result |
|---|---|
| `tests/test_s81b_stale_chunk_off.py` | 29/29 gates, 19/19 mutants |
| `tests/test_step3_stale_chunk_repro.py` | 15/15 gates |
| `tests/test_item4_step2_reach.py` | 80/80 gates |
| `tests/test_s50c_c5_c1.py` | 8 passed |
| `scripts/diagnostics/e2e_step3_selftest.py --workers 3` | 18/18 gates |
| `tests/test_item4b_input_binding.py` | 34/34 gates, 32/32 mutants |
| `tests/test_item4c_history_binding.py` | 68/68 gates, 41/41 red-on-base, 61/61 mutants |

Logs: `/mnt/scratch/s85_combined/logs_v5/` (`SUMMARY.txt` has rc and seconds). The same seven were also green on v4 (`logs_v4/`). Driver: `/mnt/scratch/s85_combined/run_lanes_v5.sh`.

## 3. The two attacks

**First attack (s84x, on s81b's 12:05 patch):** addendum 4. Disposition: findings 1, 2, 6, 7, 8, 9, 11, 13 fixed in v5. Findings 3, 5 (merge compares seeds only; re-reads the NPZ by name), 4 (coordinator removes the failed result after a localhost retry, `scripts_coordinator.py:1326-1328`), 12 (old Step 3 producers lack the fix): to-do rows `:75-77`, after the Step 0-6 run. Lead's reasons: 3/5 are the same class as the parked hash-policy item C4, the worker hash check is the guard, and an `e67ea98` worker refuses a job that carries `--chunk-sha256` without the Step 2 settings; 4 is pre-existing coordinator behaviour and the P01b deploy plus P02b hash check is the pre-run guard. Finding 10: noted only.

**Second attack (s88x, on v4):** `$WT/20261203-152847-s88x_attackv4/docs/drafts/item7_v1/ATTACK2_STEP3_STALE_CHUNK_FIX_V4_20261203.md`, scripts in `tests/attack_s88x/`. Both first-attack BREAKS are green on v4. The error-row and non-integer refusals held.

| # | Finding | Checked by the lead | In v5 |
|---|---|---|---|
| 1 | A worker that wrote an error row still exited 0 with status success, so the coordinator (which judges by return code, `scripts_coordinator.py:1285`) did not retry the chunk, and the strict merge then failed the whole of Step 3 | Yes, by reading `full_scoring_worker.py:528` and the status block | Worker removes its output file, prints one status-error line, exits 1 (`full_scoring_worker.py:836-858`) |
| 2 | Non-integer seed refusal ran only under off | By reading the patch | Moved to top level, both arms (`run_step3_full_scoring.sh:755-766`) |
| 3 | After a refused merge an earlier `survivors_with_scores.json` stayed in place | By reading | Removed at the start of the Phase 5 heredoc (`:614-619`) |
| 4, 5 | MINOR: seedless error rows and extra result files under off are ignored, not counted; an unreadable result file is refused only through the seed comparison, with an indirect message | Not checked | Not fixed. **To-do row owed** (not yet written into s87d's patch) |

No third attack was run on s89a's change; the lead read it and the seven suites passed. UNVERIFIED (s89a's own note): the coordinator retrying a chunk after the worker's new exit 1 was not run end to end with an error-row worker; gate G11 covers the same retry for the stale-chunk exit 1.

## 4. Other results today

**U-34 (s86r, by reading only): NO.** Miner workers do not serve a second trial. The coordinator sends every worker a shutdown message at the end of each trial (`miner/range_miner_coordinator.py:10706-10710`), the worker exits without reconnecting (`miner/range_miner_worker.py:2886-2891`, `:2634-2650`), and nothing relaunches the fleet; trial 2 would fail on the 180 s admission timeout. Runs 1 and 2 use `window_trials 1` (runbook `:933`) and are not affected. Run 3 as a multi-trial search needs a fleet relaunch between trials: new launch code, Beta before commit. Report: `$WT/20261203-141434-s86r_u34read/docs/drafts/item7_v1/U34_MINER_SECOND_TRIAL_20261203.md`. Not tested by a run.

**Item 4c disagreement (addendum 4, finding 13): settled.** With the `training_input` strip in, item 4c is 68/68 on v3, v4 and v5.

## 5. Pending, in order

1. Lead reads s85a.patch and s87d.patch line by line (owed, section 1).
2. **Owner's yes to send v5 to Beta.** Beta before commit: coordinator-path code. The package should name the two attack reports and ask Beta to keep to real-world cases.
3. Owner lands in one landing folder (section 1 lists what is outside the patch). Run `scripts/todo_landing_check.py` first (s87d: passes against `e67ea98`).
4. Owner powers the rigs and says so. Lead deploys the landed worker files to the three CTs and verifies by hash (runbook P01b, P02b). The fix changes `full_scoring_worker.py` and `utils/step2_config.py`, which run on the rigs.
5. Owner's fleet checks, volume gate P10 [GPU, tell the owner first], survivor-volume one-off if P10 refuses, owner's go. Run 1.

Owner choices still open: `--step2-apply` (lead recommends off for these runs; explained to the owner 14:24), Step 2 trial count, netconsole, run 2 thresholds, run 3 form (now also blocked on U-34's answer). Everything in addendum 3 section 5 is still open and unchanged.

## 6. Agents and cost

| Agent | Route | Turns | Cost | Denials |
|---|---|---|---|---|
| s83b build | DeepSeek | 1,101 | $9.37 actual | 0 |
| s84x attack | subscription Opus | 76 | $5.24 would-have | 0 |
| s85a build | subscription Opus | 37 | $1.66 | 0 |
| s85b build (tests) | subscription Opus | 82 | $3.48 | 0 |
| s86r read-only | subscription Opus | 17 | $0.69 | 0 |
| s87d docs | subscription Opus | 14 | $0.71 | 0 |
| s88x attack | subscription Opus | 48 | $2.26 | 0 |
| s89a build | subscription Opus | 37 | $1.71 | 0 |

- **DeepSeek is OFF by the owner (14:07)** until he finds the reason for the turn counts: "Lets not use DeepSeek for a while until I figure out what the reason for 1k turns -thats unacceptable." Balance $1.74, below the $2.00 floor. Launch with `--route subscription --model opus`.
- Anthropic credits: $4.00 of $215 left.
- `api-agent run` has `--cap USD` and `--max-turns N`. Every launch carries both (now also a CLAUDE.md line in the patch). The six capped Opus agents used 14 to 82 turns each. What changed against s81b/s83b: short prompts that name line ranges and search strings, an allowed-files list, "run only this suite", a turn number at which to stop and report.
- **s83b overspend.** It crossed the $5 stop line at 13:34 with no patch written. The lead's `kill -TERM` of the agent process was refused by the session's permission check, so the lead could not stop it; the owner was away. It finished at 13:57 at $9.37. A new session cannot kill a process on VM101 either: if an agent must be stopped, ask the owner to run the kill. The caps make this unlikely now.
- Prompts: `~/tfm_inbox/s85a_stalechunk_gates.txt`, `s85b_oldsuites.txt`, `s86r_u34_read.txt`, `s87d_landing_docs.txt`, `s88x_attack_v4.txt`, `s89a_attack2_fixes.txt`.
- The lead typed the v3 patch hash into two prompts with one character missing; both agents caught it and proceeded. Take hashes from a zoomed screen in 16-character groups.

## 7. Scratch on VM101 (not cleaned; the owner said wait)

Added today: `/mnt/scratch/s85_combined/` (`build`, `final`, `lane_a..d`, `v4lane_a..d`, `v5lane_a..d`, three patch files, logs); `~/tfm_worktrees/_read/s83b_*`, `s85_*`, `s85b_*`, `s88*`, `s89a_*`; eight agent worktrees under `~/.local/state/api-agents/worktrees/20261203-*`. After the landing, the standing rule applies: delete temp folders and test copies, keep logs and reports.
