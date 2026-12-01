# READY · item 6 fix s28a · lane C regressions found by the combined proof (A fails, B passes)

2026-12-01, Team Alpha build agent. Nothing committed, pushed or launched. CPU only
(CUDA_VISIBLE_DEVICES=""), no rigs, no ssh. Nothing written to the main tree or to another lane.

**Delivery folder note.** The brief named `_land_item6_fixs27b_k3release/` and lane folder
`agent_lanes_20261201/s27b_k3release/`. That landing folder already holds lane s27b's K3 delivery
with a report of the same file name. To avoid overwriting it, this delivery is in
`/home/michael/tfm_worktrees/_land_item6_fixs28a_lanec_regress/`. The lane work is in the
subfolder `agent_lanes_20261201/s27b_k3release/s28a/`, so s27b's `clone/`, `out/` and `tmp/` are untouched.

## Prior record

- **Searches run** (main tree, read only): `/bin/grep -rlnE "rule[-_]a[-_]cap|G-R3-Q2-AUTOSELECT|RESFILE-order"`
  over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
  docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`.
  Hits: `docs/exchange/to_beta/X-ITEM6_R1_ALPHA_REVIEW_REQUEST_code.md`,
  `docs/exchange/to_beta/X-MINER-SKIP-SWITCH-2_R1_ALPHA_REVIEW_REQUEST_r3_fixes.md` (the requests that
  bring in lane C and the certified AUTOSELECT gate. Neither one records these two failures).
  Also `/bin/grep -n "M12|AUTOSELECT|max_window_size|_rule_a_pre"` over lane C's READY
  (`_land_item6_v5/docs/drafts/item6_v1/READY_ITEM6_LANE_C_20261130.md`): one hit, :167. That M12 is
  lane C's own mutant label, not brief2's M12.
- **Documents that decide the subject:** the combined proof logs
  `_proof/i6p_A_logs/L3/A_miner_skip_switch.log:29` (AUTOSELECT AttributeError) and
  `_proof/i6p_A_logs/L2/A_window_anchor_b2.log` (end: M12 NOT APPLIED count=0, SENTINEL FAIL).
- **Labels:** both failures are ALREADY RECORDED (combined proof, lead brief). Both fixes are NEW.
  CHANGES A RULING: none.
- **Not searched:** the host, ser8 archives, the private repository, project files not in the repository.

## Base

main `883f39d` + all 166 files of `_land_item6_v5/FILES.txt` (`sha256sum -c SHA256SUMS`: 166 OK, no
mismatch; the 167th line is FILES.txt itself) + fragments applied in the test clone only by
`_proof/apply_fragments_i6.py` (3 default_params fragments + lane C trse/window_optimizer).

## Changes (2 files, both are also in v5)

1. `window_optimizer_bayesian.py:644-650`. Lane C read `_rule_a_pre_max = bounds.max_window_size`
   every time, before the TRSE block. Base reads `max_window_size` only inside Rule A. Now it is read only
   when `getattr(self, '_rule_a_cap', None) is not None` (the switch is set), else `None`. The only
   user, `_rac_lift(...)` at :700, is under the same condition (:696), so the off path is unchanged.
   A default run now reads exactly what base reads. Cause confirmed: AUTOSELECT passes
   `types.SimpleNamespace()` as `bounds` (`tests/test_miner_skip_switch.py:693`).
2. `window_optimizer_integration_final.py:3795-3804`. Lane C put its `if rule_a_cap == 'off':` record
   block between `_attach_window_anchor_domain_record(results, _wad_domain)` and
   `optimizer.save_results(results, output_file)`. That split M12's two-line anchor
   (`tests/test_window_anchor_brief2.py:841-845`), giving count=0. The block now sits one step earlier,
   after the screen attach and before the anchor-domain attach, so the certified pair is adjacent again.
   The two records write separate keys (`'rule_a_cap'` vs `'window_anchor_domain'`, :1754-1759), and both
   are still written before the save. **The certified test files are unchanged.**

## Suites (once each, 6 in parallel, one clone copy and one TMPDIR/LOOP_TEST_DIR per suite)

| suite | result |
|---|---|
| test_miner_skip_switch | 32/32 gates PASS (G-R3-Q2-AUTOSELECT PASS), 48/48 mutants killed, COMPLETE, RC 0 |
| test_window_anchor_brief2 | GATES 18/18, MUTANTS 12/12 DETECTED; **M12 applied=True executed=True detected=True** (G-RESULTS-FILE[RESFILE-order]); SENTINEL PASS |
| test_step0_switches_item6c | 16/16 PASS (C-B1/B2 off path still lifts and records; C-B3 default = CONTROL; C-B7 off-only text gate), SENTINEL PASS |
| test_step0_trse_repair | 44/44 passed, SENTINEL PASS |
| test_chapter1_p0_corrections | 12/12 (6 gates + 6 mutants), SENTINEL PASS |
| test_step1_screen | GATES 16/16, MUTANTS 15/15 DETECTED, SENTINEL PASS |

(The brief lists test_window_anchor_brief2 twice. It ran once.) Logs:
`docs/drafts/item6_v1/fix_s28a_lanec/*.txt`. The tested files are byte-equal to the delivered ones (cmp).
Hygiene: each run copy's `git status --porcelain` has the same 60 entries as before the run. The main
tree's `optuna_studies/` count is 125 before and after. Free memory at launch was 12 GB.

## Walk-forward self-test

`scripts/diagnostics/e2e_walk_forward_selftest.py` does not import or run any of the six suites, by grep
over it, `e2e_walk_forward.py`, `e2e_step5_shim.py`, `e2e_step5_ranker.py`, `e2e_build_run_copy.py`,
`e2e_grader.py` and `docs/drafts/loop_v1/runH_commands/*.sh`. Nor does it import the two changed files.
The only hits are comments citing `window_optimizer.py` (`e2e_build_run_copy.py:37,266`,
`e2e_grader.py:184`). By that grep, the running walk-forward result still stands. Not checked: modules
loaded at run time through paths built from strings, which grep cannot see.

## Open points

- `window_optimizer_integration_final.py:3015` (partition worker): lane C also reads
  `_rule_a_pre_max_w = _local_bounds.max_window_size` every time, where base reads it only inside Rule A.
  `_local_bounds` comes from the real `SearchBounds.from_config()` (:3013), so no suite fails and the
  default output does not change. It is left as is, to keep the proven state. If the lead wants the same
  read-only-when-off rule there, the change is `... if rule_a_cap == 'off' else None`, followed by a
  rerun of item6c (C-B2) and step1_screen.
- No new mutant guards the placement in change 2. Brief2's M12 guards the attach-then-save order. C-B7
  checks only that the record is under `off`, not where it sits.

## Files

`FILES.txt` and `SHA256SUMS` in this folder: the 2 code files and 6 logs.
