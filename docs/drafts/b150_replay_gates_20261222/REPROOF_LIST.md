# REPROOF_LIST (s551a): test files that name `models/inference_bundle.py` or `inference_bundle`

Base: 5de7056834fc90caea8307d63edf11f127a165bf (tree = BASE + `package_b150_with_s551a.diff`)

Command, run in the s551a worktree: `/bin/grep -rlE "inference_bundle" tests/ | sort` (`/bin/grep`, not the
ugrep wrapper, so no file is skipped by .gitignore). 14 hits. The run form and arguments for each are in
`~/b150_t_inputs/PROOF_LIST_B150.md`.

tests/ll6_step6_runner.py
tests/test_1b_step6_nn_refusal.py
tests/test_b150_attack_s518a.py
tests/test_b150_fix_s512a.py
tests/test_b150_nn_nan_fill.py
tests/test_b150_r2c_s481a.py
tests/test_ch14_diag_land_defaults.py
tests/test_e2e_vote_harness.py
tests/test_hash_policy_b1_b6.py
tests/test_ll6_inference_bundle.py
tests/test_ll7_signed_attribution.py
tests/test_ll8_attribution_cycle.py
tests/test_selfplay_nn.py
tests/test_why_report_runner.py

Notes:
- `tests/ll6_step6_runner.py` is a helper, not a suite. `PROOF_LIST_B150.md` leaves it out by name; it is
  started by `tests/test_ll6_inference_bundle.py`.
- The two files this round changes are on the list: `tests/test_ll6_inference_bundle.py` and
  `tests/test_ll8_attribution_cycle.py`.
- Files that import code from the two changed files: `test_ll7_signed_attribution.py` (`ll6.build_fixtures(out)`;
  the new `nofill_nn` keyword defaults to False, so its fixtures are unchanged) and `test_why_report_runner.py`
  (`ll8.relocate_nn(fx, nn_dir)`, `ll8.planted_fixture`, `ll8.write_votes`; the new `name` keyword of
  `relocate_nn` defaults to the old folder name). Both are on the list above.
- Run `tests/test_ll8_attribution_cycle.py` with the package **staged or committed**. In a tree where the package's
  new `tests/test_b150_attack_s518a.py` is untracked, `LL8.nothing_imports_attribution_cycle` is red (READY, Limits 1).
