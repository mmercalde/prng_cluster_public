# READY s312a: gate package, Beta R1 Q9 block_signflip recovery regression

Draft written 2026-12-12 08:07 PST (from `date`), while the mutant runs were going. Package, Mutants and
the proof list were filled at 08:25, before the last suite runs. Runs and Processes were filled after them, at 08:32.
Agent s312a, Team Alpha, build (tests only). Worktree
`~/.local/state/api-agents/worktrees/20261212-080142-s312a`, base main `74e3c8d`, with s306a's package
applied. Nothing committed, pushed, landed or launched. No GPU, ssh, scp or network. Main tree read
only. No gate code or config changed. `configs/walk_forward_gate.json` stays `"apply": "off"`.
**Nothing here measures hit rate.**

## Prior record

**Searches run** (this worktree at `74e3c8d`, `/bin/grep -rn -i`, so `.json` is included), scope
`docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`:

- `block_signflip recovery`: no hit. `Gate Q9`: no hit.
- `recovery regression`, `cross-check record`: one hit each, Beta's Q9
  (`docs/exchange/from_beta/X-WF-GATE-RETRAIN_R1_BETA_REVIEW.md:49`); `cross-check record` also
  `docs/exchange/to_beta/X-WF-GATE-RETRAIN_R1_ALPHA_REVIEW_REQUEST_case_r_retrain_try.md:263` (L1, the
  record says `run: false` above the limit; not this subject).
- `signflip_crosscheck`: `docs/TODO_CONSOLIDATED.md:297` (row B75: 16 and 1e-12; the 01:11 ruling
  raised it to 17); the R1 request `:21`, `:169`, `:188`; `X-ITEM7-LANE1_R1_ALPHA_REVIEW_REQUEST_gate_v2.md:76`.
- `reverify_sealed_pass`: `X-ITEM7-LANE1_R1_ALPHA_REVIEW_REQUEST_gate_v2.md:158` (Q5, crash recovery);
  the R1 request `:158` (C4).
- Tests (to check the gap before calling it one): `/bin/grep -rln reconcile_open_tries tests/` then
  `signflip_crosscheck` in those files: no test file before this round. Files with both
  `reconcile_open_tries` and `block_signflip`: `tests/test_walk_forward_gate_core.py:661` (a
  NO_POSSIBLE_PASS refusal at declaration, no try runs) and
  `tests/test_walk_forward_gate_fixpass3_s109p.py:203` (calibration with a fake `calibrate`). Neither
  seals a block_signflip PASS and restarts. So the gap Beta names is real on this package.

**Read:** `CLAUDE.md`; handoff `docs/TFM_SESSION_HANDOFF_20261211_COMBINED.md` A2, A5, A7, A9; Beta's
review `X-WF-GATE-RETRAIN_R1_BETA_REVIEW.md` in full; `READY_s306a.md` in full; `ATTACK_s307a.md`
(findings table and runs table); the ruling file
`/home/michael/distributed_prng_analysis/logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:823,833`
(08:00 entry, item 4).

**Documents that decide the subject:** owner 2026-12-12 08:00 verbatim: "4. Gate Q9: yes, add the
block_signflip recovery regression first, then the full fresh-copy proof." Beta R1 Q9 (SUGGESTION):
"The C4 run tests use the blind suite's `per_draw_exact` default. Add a recovery regression using the
shipped `block_signflip` setting so a change in the sealed cross-check record is visible."

**Labels.**
- The new recovery regression: ALREADY RECORDED (Beta R1 Q9; owner 08:00 item 4). Built here.
- Beta Finding 2 (a cap-only change makes a sealed case S PASS end ERROR at restart): ALREADY RECORDED
  (Beta R1 Finding 2). Not built, not tested here; the new tests use the shipped cap on both sides.
- Beta Q9's other half ("Update or replace the stale s304a tolerance controls with case R declaration
  calls"): ALREADY RECORDED (Beta Q9; `READY_s306a.md` open item 3). Not in this brief; not done.
- `tests/attack_s307a/test_attack_s307a.py` is added to the package (copied unchanged from the s307a
  worktree). Beta's checkout already held it (`X-WF-GATE-RETRAIN_R1_BETA_REVIEW.md`, status list).
  It was not in `package_files_s306a.txt`. NEW to the package file list only.

**Not searched:** the host, ser8 archives, the private repository, project files not in the
repository, the live gate state `/home/michael/tfm_gate_state`.

## Input checks

- `package_s306a.diff` sha256 `123f0df024821d27c94f96df8ae698f286a413248ebdeff78bf2c65fa1aee0b3`
  (matches the brief). `git apply --check` on `74e3c8d`: clean. Applied. `sha256sum -c SHA256SUMS_s306a`:
  27 of 27 OK. (`74e3c8d` differs from `c832b4f` in 8 files, none in the package.)
- `tests/attack_s307a/test_attack_s307a.py` copied byte for byte from
  `~/.local/state/api-agents/worktrees/20261212-021554-s307a/tests/attack_s307a/` (hash in
  `SHA256SUMS_s312a`).

## The new tests

Two files, because the u2 harness installs module doubles that break the blind environment in one
session (as s304a and s306a split theirs).

### `tests/test_gate_fix_s312a_run.py`: case R, blind doubles (7 tests)

The blind `make_cfg` sets `pass_test` to `per_draw_exact` (`tests/test_walk_forward_gate_blind.py:455-458`),
because its 2-origin scenarios can never pass block_signflip. Under `per_draw_exact` the sealed
cross-check record is only `{"run": false, "reason": ...}` (`agents/walk_forward_gate.py:1943-1944`).
Here the scenario has 8 origin blocks of 150 draws and `pass_test` is the shipped value. The
cross-check keys are not overridden; the test asserts that `pass_test`,
`signflip_crosscheck_max_blocks`, `signflip_crosscheck_tolerance`, `block_signflip_max_blocks` and
`node_alpha` equal `configs/walk_forward_gate.json`. 2^-8 = 0.0039 is below node alpha 0.005, and 8 is
within the limit 17, so the exact cross-check runs.

- `test_SF_shipped_crosscheck_runs_and_genuine_crashed_pass_reverifies`: a case R try declares
  8 × 150 under block_signflip, PASSes, and crashes after `gate_result.json` is sealed and before
  `TRY_ENDED` (`_end_try` raises). The sealed record has `run: true`, `n_blocks` 8, the shipped
  tolerance, and its p-values agree with the gate's within it. `reconcile_open_tries` (the restart)
  counts the try PASS and leaves the sealed result unchanged.
- `test_SF_changed_sealed_crosscheck_record_ends_error` [6 plants]: the same crashed PASS, with the
  sealed `statistics.signflip_crosscheck` changed before the restart: `run` set false; tolerance 0.5;
  `p_paired` halved; `n_blocks` + 1; the record removed; the record replaced by the one a
  `per_draw_exact` try seals. Each ends ERROR, with "the sealed PASS did not re-verify: the
  statistics recomputed from the sealed files differ from the result's" (`agents/walk_forward_gate.py:2742-2745`).

### `tests/test_gate_fix_s312a.py`: case S, u2 harness (4 tests)

The u2 sandbox also names `per_draw_exact` (`tests/fixtures/wf_gate/u2/harness.py`, the "[s105a owner
3q-1]" comment). Here it is set back to the shipped value, the sandbox's slice A (1200 draws) is cut at
`--block-length 150` (8 blocks), and the fake driver runs in `lift` mode with the real grader. The
same shipped-value assertions as above.

- `test_SFS_shipped_crosscheck_runs_and_genuine_crashed_case_S_pass_reverifies`: a case S try (Step 2
  doubles, no retrain record) PASSes, crashes before `TRY_ENDED`; the record has `run: true`,
  `n_blocks` 8; restart counts it PASS, result unchanged.
- `test_SFS_changed_sealed_crosscheck_record_ends_error` [3 plants]: `run` false;
  `p_chance_signflip` halved; record removed. Each ends ERROR with the same message.

### What they do not show

- They do not show Beta Finding 2 (a cap change between seal and restart). Both sides use the shipped
  cap. That finding stays as Beta recorded it.
- They plant changes in the sealed `gate_result.json` only. They do not change the grades, the
  ARMS_RESULT or the declaration; those are covered by the earlier C4 and X3-2 tests.
- The case R scenario is the blind double's (`tests/fixtures/wf_gate/blind/fake_wf.py`), not the real
  driver. No real-driver case R try under block_signflip is run here (Beta Q10 lists that as
  UNAVAILABLE).

## Mutants

Runner `evidence_s312a/mutants_s312a.sh`. Each mutant is one exact text replacement in
`agents/walk_forward_gate.py` at the sealed-statistics compare in `_reverify_sealed_pass`
(`:2742`), made in this worktree, then the new files and the old `per_draw_exact` recovery suites run
one at a time, then the file is restored and its sha256 checked (`4575c76e…`, the s306a hash, before
and after). "Old" = `tests/test_gate_fix_s306a_run.py`, `tests/attack_s304a/test_attack_s304a_run.py`,
`tests/attack2_item7/test_io_apply.py`, `tests/test_walk_forward_gate_core.py`,
`tests/test_walk_forward_gate_crosscheck_s106a.py`, `tests/test_walk_forward_gate_blind.py`.

- M1: the compare leaves the cross-check record out (both sides filtered).
- M2: the re-check copies the sealed cross-check record into its own statistics before the compare
  (trusts the sealed record).
- M3: the full sealed-statistics compare is dropped (only `n_common`, `p_chance`, `p_paired` and the
  verdict stay).

| Mutant | New files (case R / case S) | Old per_draw_exact suites |
|---|---|---|
| M1 compare leaves the cross-check record out | **killed**: case R 6 of 6 plants fail; case S 3 of 3 plants fail; both controls pass | all survive: s306a_run 9 passed; s304a_run 4 passed, 1 failed (C2, the recorded red); io_apply 16 passed, 1 failed (X3_2, the recorded red that fails on main too); core 28; crosscheck_s106a 43; blind 226 |
| M2 re-check trusts the sealed cross-check record | **killed**: case R 5 of 6 plants fail; case S 2 of 3 fail. The `record_dropped` plant survives M2 in both files, as it should: the copied record is then `None` beside a missing key, so the compare still fails | all survive (same counts and the same two recorded reds) |
| M3 full sealed-statistics compare dropped | **killed**: case R 6 of 6; case S 3 of 3 | all survive (same counts and the same two recorded reds) |

Gate sha256 before and after: `4575c76e024cb1eb7f0708fcee329557078ceb8bdead58dc69c23163a24914a7` (equals
`SHA256SUMS_s306a`). Ended 08:25:14 PST. Summary `evidence_s312a/mutants_summary.txt`; logs
`evidence_s312a/logs_mut_M1..M3/` (the FAILED names were read from them).

M3 is worth a line for the lead. Before this round, no test in those six old suites caught the loss of the
whole sealed-statistics compare at restart. They caught only changes to `n_common`, `p_chance`,
`p_paired`, the verdict or the files. The new tests are the first to catch it. This is a fact about the
tests, not a defect in the gate: the gate code makes the full compare (`agents/walk_forward_gate.py:2742`).

## Package

`docs/drafts/gate_u1b_20261211/package_s312a.diff` against main `74e3c8d`: s284a + s296a + s301a +
s302a + s306a + this round. **30 files, 5451 lines, sha256
`70052f5bf3114a339bebb911b8911f369ecc7123f0d86ed3e069b03b168cd3bc`.** File list
`package_files_s312a.txt`; per-file hashes `SHA256SUMS_s312a`.

- 27 files are s306a's, byte-identical: `SHA256SUMS_s312a` without the three new lines equals
  `SHA256SUMS_s306a` (sorted `diff`, no difference).
- 3 files are new to the package: `tests/test_gate_fix_s312a.py` (`25893e19…`),
  `tests/test_gate_fix_s312a_run.py` (`bd749b17…`), `tests/attack_s307a/test_attack_s307a.py`
  (`0d65193f…`, unchanged from the s307a worktree).
- No gate code, config or fixture changed in this round.
- Built with a temporary git index (`evidence_s312a/build_package.sh`); the worktree's own index is
  untouched. Checked: a `git clone --shared` of this worktree at `74e3c8d` (under `data/`, removed),
  `git apply --check`, `git apply`, `sha256sum -c SHA256SUMS_s312a`: 30 of 30 OK.
- Hand-landed files: none in the list (`agents/watcher_agent.py`, `gate12_launch.sh`, the parity gate
  script, `miner/`, `agent_manifests/` are not touched).

## Runs

One suite at a time, `~/venvs/torch`, `--basetemp` under `data/pt_s312a/` in this worktree (removed
after). Runner `evidence_s312a/run_suites.sh` (s306a's, renamed). Ended 08:31:24 PST.
Summary `evidence_s312a/summary_final.txt`, logs `evidence_s312a/logs_final/`. Gate file sha256 after
the runs: `4575c76e…` (unchanged).

| Suite | Result | Expected |
|---|---|---|
| `tests/test_gate_fix_s312a_run.py` (new) | 7 passed | yes |
| `tests/test_gate_fix_s312a.py` (new) | 4 passed | yes |
| `tests/test_gate_fix_s306a.py` | 22 passed | yes (s306a: 22) |
| `tests/test_gate_fix_s306a_run.py` | 9 passed | yes (9) |
| `tests/test_walk_forward_gate_retrain_s284a.py` | 7 passed | yes (7) |
| `tests/test_wf_arm_pools_s284a.py` | 8 passed | yes (8) |
| `tests/attack_s294a/test_attack_s294a.py` | 9 passed | yes (9) |
| `tests/attack_s298a/test_attack_s298a.py` | 12 passed | yes (12) |
| `tests/attack_s304a/test_attack_s304a.py` | 5 passed, 4 failed: C3; tolerance control [300], [306], [307] | yes (as s306a and s307a recorded) |
| `tests/attack_s304a/test_attack_s304a_run.py` | 4 passed, 1 failed: C2 | yes |
| `tests/attack_s307a/test_attack_s307a.py` | 24 passed, 2 failed: L1, L2 | yes (as `ATTACK_s307a.md` recorded) |
| `tests/test_walk_forward_gate_core.py` | 28 passed | yes (28) |
| `tests/test_walk_forward_gate_blind.py` | 226 passed | yes (226) |

During the mutant runs (unmutated suites in between were not run; each mutant run is on a changed gate
file): `tests/attack2_item7/test_io_apply.py` 16 passed, 1 failed (X3_2) and
`tests/test_walk_forward_gate_crosscheck_s106a.py` 43 passed under every mutant. Their unmutated
results are s306a's (16 + 1 recorded red; 43). I did not rerun them unmutated: UNVERIFIED on this base.
That is for the full proof.

**No test exposed a gate defect.** Nothing to report under brief item 2.

## Processes

Limit 6, counting children. Suites: pytest subtree sampled every 1 s with `pstree -p -T`: peak 3
(core and blind; `summary_final.txt`). Mutant runner, whole tree (bash runner, timeout, pytest, grader
child) every 1 s: **peak 5** (`evidence_s312a/mutants_procs.txt`). **Peak for the round: 5.** One suite
at a time throughout. `free -g` showed 17 GB available before each batch.

## Full proof list (for the lead)

The package touches `agents/walk_forward_gate*.py`, `configs/walk_forward_gate.json` and
`scripts/diagnostics/e2e_walk_forward.py`. These are shared paths (`CLAUDE.md`, "Full proof"), and the
owner asked for it at 08:00 (item 4). So the proof is the **full** one: every test file and diagnostic
suite, in two clean copies of main `74e3c8d`, one without and one with `package_s312a.diff`, side by
side, every core, each lane in its own clone (memory: `git clone --shared` per lane; `--basetemp` inside
the clone, never /tmp).

Expected reds in the package copy, all recorded already (anything else is new):
- `tests/attack_s304a/test_attack_s304a.py`: 4 failed (C3; `test_ctrl_retrain_declared_holds_tolerance_and_cadence`
  [300], [306], [307]; `READY_s306a.md` open item 3; Beta Q9 asks for these controls to be updated).
- `tests/attack_s304a/test_attack_s304a_run.py`: 1 failed (C2).
- `tests/attack_s307a/test_attack_s307a.py`: 2 failed (L1, L2).
- `tests/attack2_item7/test_io_apply.py`: 1 failed, `test_X3_2_reconcile_open_try_trusts_unverified_gate_result_pass`
  (`RESERVATION_INVALID`); fails on main as well (s307a checked on `c832b4f`). It should be red in BOTH copies.
- The attack and fix files new in the package do not exist in the base copy: absent there, not red.

Not run by any agent in this package and owed to the proof: `tests/test_walk_forward_gate_stats.py`
and `tests/test_walk_forward_gate_final3_s105a.py` (this brief forbade them; Beta ran final3 with 4 passed
only in a disposable runner with a changed path guard); the walk-forward self-test W and G sections
(memory: two lanes, G with `--g-workers 4`); `scripts/diagnostics/e2e_wf_retrain_selftest.py` (s306a:
25/25, peak 6); `tests/test_walk_forward_gate_e2e.py`, `tests/test_walk_forward_gate_apply.py`,
`tests/attack2_item7/test_gate_core.py`, the attack3/4/5 and fixpass suites, the u2 mutant runner; and
everything else in `tests/` (Step 1 to 6, WATCHER, miner, console) for the shared-path rule. Gate suites
refuse a /tmp basetemp (memory).

## Files

`READY_s312a.md` (this file), `package_s312a.diff`, `package_files_s312a.txt` (30), `SHA256SUMS_s312a`,
`evidence_s312a/` (`run_suites.sh`, `mutants_s312a.sh`, `build_package.sh`, `summary_final.txt`,
`logs_final/`, `mutants_summary.txt`, `mutants_procs.txt`, `mutants_runner.out`, `logs_mut_M1..M3/`) with
`evidence_s312a_SHA256SUMS.txt`. Scratch under `data/` removed. Nothing under /tmp.
