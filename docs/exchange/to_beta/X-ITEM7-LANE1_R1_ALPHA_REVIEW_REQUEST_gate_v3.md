# X-ITEM7-LANE1 R1 - Alpha to Beta: item 7 Lane 1 walk-forward gate, before commit (v3, short)

Date 2026-12-06. Team Alpha (lead). Owner's yes for this relay (2026-12-06 07:20, chat): "Beta for review before it lands- but keep it short and focused". This v3 replaces the unsent v1 (s103b) and v2 (s109e) drafts.

**Review class:** code, before commit (owner ruling 2: the gate decides promotion).
**Base commit:** `1637ebe`. **Tree under review:** this folder (`/home/michael/tfm_worktrees/s109t`) = `1637ebe` plus the 158 paths in `docs/drafts/item7_v1/fixt_s109t/landing_sha256.txt` (`sha256sum -c` gives all OK).

**Read these first:**
- `agents/walk_forward_gate.py`, `agents/walk_forward_gate_io.py`, `agents/walk_forward_gate_apply.py`, `agents/walk_forward_gate_stats.py`
- `utils/gate_reservation.py`, `configs/walk_forward_gate.json`, `scripts/walk_forward_gate.py`
- `scripts/diagnostics/e2e_walk_forward.py`, `scripts/diagnostics/e2e_build_run_copy.py`
- The backup patch: `docs/drafts/item7_v1/fixpass3_s109p/R1_tfm_state_backup_gate_state_v4.patch`. The owner applies it by hand to `~/bin/tfm_state_backup.sh`.

The owner's rulings that set the design are in `/home/michael/distributed_prng_analysis/logs/e2e_session/` (git-ignored, readable on this host): `OWNER_RULING_item7_19q_20261205.txt`, `OWNER_RULING_item7_3q_20261205.txt`, `OWNER_RULING_item7_s105a_3q_20261205.txt` and `OWNER_RULING_A42d_20261206.txt`.

## What happened since the plan rounds (facts only)
1. Builds: s104a, s105a, s106a (exact cross-check of the block_signflip p-value).
2. Six attack rounds, each with a failing-test file now in `tests/attack*_item7/`:
   - attack3 (s106x): 4 findings.
   - attack4 (s109y): 9 findings.
   - attack5 (s109z): 7 findings.
   - attack6 (s109s): 2 HIGH findings.
   - Fix passes: s109e, s109n, s109p, s109t.
3. The recurring defect was a caller-supplied config dict reaching governed values. Root fix (s109p, completed by s109t):
   - Every governed value comes from the committed config file as loaded (`governed_config`, `agents/walk_forward_gate.py` ~:464) or from the bound `declaration.json`.
   - The only caller-supplied key is `calibration_seed` (`DICT_FREE_KEYS` ~:456, owner rule R7).
   - Every entry point that writes gate state, publishes a verdict or reads sealed results runs F5 first; so does every CLI mode.
4. A4-2d (seed shopping), owner ruling 2026-12-06 option (a): the first calibration run in a state folder fixes the seed for every geometry, and one state folder per committed config (`:1613-1628`, `:1685-1797`, s109r).
5. Results on this tree:
   - attack6 6/6, attack5 12/12, attack3 8/8.
   - attack4: 74 passed, 2 failed. `test_C4_3a` is its own control, red by design now the leak is closed. `test_A4_2d` cannot pass unchanged because it calibrates under a named n_min twin, which F5 refuses. The seed-shopping goal is shown blocked by s109n's adapted test (`tests/test_walk_forward_gate_fixpass2_s109n.py` ~:269).
   - Gate suites: blind 226, core 28, owner_s104a 15, apply 47 + 1 xfail, stats 19.
   - Every suite runs one per process (the U2 test double clashes otherwise).

## Questions (please answer each with NO OBJECTION / OBJECTION / SUGGESTION / NEEDS EVIDENCE)
1. **Root rule.** Is there any route left by which a caller's dict, file or record changes what the gate decides or publishes, outside `calibration_seed`?
2. **A4-2d (a).** With one seed per state folder and one state folder per committed config, is there a remaining way to get a fresh calibration seed for an outcome-equivalent geometry?
3. **Backup v4.** While a slice is OPEN, can the saved backup (journal view, head mark, requests.jsonl mirror, try folders) still reveal a sealed verdict or its subtype?
4. **Crash and reconcile.** After a crashed try, does `reconcile_open_tries` (and `--test` / `--serve`) publish only what the committed `verdict_release` allows?
5. **Attack4 `test_A4_2d`.** Do you agree that it is now blocked by F5 plus (a), so that leaving it red as a recorded test-shape issue is correct?

Out of scope (owner questions still open, please do not rule): `named_config_free_keys` = [], refusal of short calibration runs with another seed, `apply` under a named config, and a dataset prefix for the vote child and grader.
