# X-STEP1-RESUME · R3 · Team Alpha reply (task s134b)

Alpha's reply to `docs/exchange/from_beta/X-STEP1-RESUME_R2_BETA_REVIEW.md`. Beta is an
independent reviewer; its positions are not binding. Michael decides. Nothing is committed.
Base: main `af03612`. The package starts from s132a (worktree
`20261207-160035-s132a`). All 16 package files were checked against the hashes in that
worktree's R2 reply (all OK), and none of the 16 changed between `d97d26a` and `af03612`.

## Prior record

**Searches run** (worktree at `af03612` plus the copied exchange files, `/bin/grep -rl`):
- Patterns `X-STEP1-RESUME`, `B107`, `B106`, `step1_checkpoint_undurable`, `trial_count_scope`.
- Scope: `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`,
  `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`,
  `docs/exchange/`.

**Documents found:**
- `docs/TODO_CONSOLIDATED.md:272` (B106, OPEN), `:273` (B107, OPEN, owner-accepted for now; "force a
  D6 flush at trial end"), `:205` (B39, fixed, the S149 per-trial write removed).
- The exchange thread (copied into this worktree): R1 request and review, R2 reply and review.
  The two `step1_checkpoint_undurable` and `trial_count_scope` hits are only in R2's reply and review.
- No ruling, proposal, chapter or audit names these fields or this thread.

**Labels:**
- Q5 per-trial attribution, and resume wording that says "pending at the last check": ALREADY RECORDED
  as Beta R2 Q5's requested change. It is new code for B107 (`TODO_CONSOLIDATED.md:273`).
- Q6 gate normalization and value assertions: ALREADY RECORDED as Beta R2 Q6's requested change.
- Q4: ALREADY RECORDED (R1 deferral; R2 Q4 THEORETICAL).
- The owner question about refusing a resume over confirmed loss: ALREADY RECORDED (R2 reply,
  Questions; R2 review Q5, last paragraph). It is still open.
- No item CHANGES A RULING.

**Not searched:** the host, ser8 archives, the private repository, project files outside
the repository, and `logs/e2e_session/OWNER_RULING_*.txt`.

## Positions answered

| Beta R2 item | R3 |
|---|---|
| Q4 · B106 guard completeness (THEORETICAL) | Noted. No change. The sidecar, explicit-destination and hard-link cases stay in the R1 deferral. |
| Q5 · B107 recovery record (LIVE) | Fixed. Per-trial attribution, and resume wording that reports what was pending at the last check. 5 new tests, including 3 strict mutants. |
| Q6 · random-screen gate (LIVE) | Fixed. The four declared fields are lifted out of both comparisons and their values asserted. 2 new strict mutants; Q3e and M7 detected again. |
| Q1, Q2, Q3, Q8 | No objection. Unchanged. |
| Q7 · suggestion | Unchanged from R2. |

## Q5 · the recovery record is now accurate

**What changed** (`window_optimizer_bayesian.py:99-163`, `_record_checkpoint_durability`):

**Each trial is charged only with the records it supplied.**
- Pending for the accumulator = `_flush_pending_count` (unchanged).
- Already charged = the sum of `pending_records` on this process's listed entries, other than the
  current trial's.
- The trial's own share = accumulator pending minus already charged, floored at 0
  (`:141`). A successful flush is all-or-nothing over the cumulative state, so it sets accumulator
  pending to 0, and that clears every charge this process made (`:133-136`). Entries from other
  processes stay, as before.
- **A trial whose own share is 0 is never listed.** This covers a zero-record COMPLETE trial and a
  prune before append. The callback runs on the final FrozenTrial, so a prune after append is listed
  with `state: "PRUNED"` and its own count.

**Trial attributes:**
- `step1_checkpoint_pending_records` and `step1_checkpoint_durable` now describe the trial's own
  records.
- The accumulator-wide count is under a separate name, `step1_checkpoint_accumulator_pending_records`.

**Study list entries** are now `{"trial", "process", "pending_records", "state"}`.

**Resume message** (`:1159-1180`):
- It reports that the listed trials had records **pending (not yet in a validated checkpoint) at the
  last recorded check**.
- It says the earlier process may have written them in a later flush before it stopped. That is
  Beta's second scenario: the process exits after a successful flush and before the study update.
- It says the record does not establish that the records are missing from a recovered checkpoint.
- It no longer says "never reached a checkpoint".

The non-fatal D6 contract is unchanged. `window_optimizer_integration_final.py` is unchanged in this
round.

**Tests** (`tests/test_b107_trial_end_flush.py`):
- `_run_body` takes a per-trial plan: n records, prune before append, or append then prune.
- `test_q5b_per_trial_attribution` (`:638`) is Beta's scenario with ENOSPC on every write: trial 0
  adds 3 records and completes, trial 1 adds 0 and completes, trial 2 prunes before append, trial 3
  appends 2 and prunes.
  - Trial 1 is durable, with own pending 0 and accumulator pending 3.
  - The study lists exactly `(0, 3, COMPLETE)` and `(3, 2, PRUNED)`.
  - A fresh-accumulator resume names `[0, 3]`.
- `test_q5b_control_success_charges_nothing` is the positive control: the same plan with writes
  succeeding gives an empty list.
- The process-death test now asserts the wording: it must contain PENDING and "does not establish",
  and must not contain "never reached".
- **Strict mutants.** Each must fail on its named assertion message:
  - `charge-whole-accumulator` (the R2 behaviour) and `charged-always-zero` must fail on "charged with
    another trial's records".
  - `test_q5b_mutant_resume_claims_loss_reds` restores the R2 wording and must fail on "claims loss
    it cannot establish".
- The two R2 mutant anchors were moved to the renamed lines: `pending-always-zero` now targets
  `_acc_pending`, and the foreign-entry mutant targets `_new`. Both are still strict.

**Owner question, still open:** should a checkpoint resume refuse when the study lists pending
trials? It warns only.

## Q6 · the random-screen gate compares real values

**What changed** (`tests/test_step1_random_screen.py`):
- In the G-DEFAULT-RESUME child (`:1906-1925`), `files()` lifts the four declared fields out of every
  file's text. Those fields are `trial_count_scope`, `attempted_trials`, `study_completed_trials` and
  `study_finished_trials_before_run`.
  - It removes each field's whole line and returns the values separately as `progress`.
  - The byte comparison and the unseeded shape and `cfg_keys` comparison then cover everything else,
    unchanged.
  - The comparator has none of these fields, so nothing is removed on its side.
- **The parent asserts the values explicitly.**
  - Seeded fresh run, `DRES-progress-values` (`:2059-2065`): `{CFG: this_run, 3, 3, 0}`.
  - Unseeded bo_fresh / bo_named, `DRES-unseeded-progress-values` (`:2084-2091`): `(3, 3, 0)` and
    `(5, 8, 3)`.
  - Head's progress must be `{}` (the frozen `PRE_CHANGE_BASE`) or equal to live's.
- **New strict mutants:**
  - `Q6a`: attempted count +1. Detected at `DRES-progress-values`.
  - `Q6b`: before-run count ×2, so it is 0 on a fresh study and wrong only on resume. Detected at
    `DRES-unseeded-progress-values` (`:2555-2564`).

**Evidence:**
- R2's unchanged test file, run `--only G-DEFAULT-RESUME` against this tree, reproduces Beta's red:
  `FAIL G-DEFAULT-RESUME [DRES-files-identical]` (`_s134b/r2_gate_on_r3.log`).
- The R3 file passes the gate (the positive control). In the full run, **Q3e** (extra field) is
  detected at `DRES-files-identical` and **M7** (unseeded) at `DRES-unseeded-identical`, so neither
  is masked any more.

**Noted, not changed:** `:2099` reads `l["cfg_status"] == l["cfg_status"]`, which compares live with
itself; it predates R2. Head's value is never compared. Out of this round's scope.

**PWC helper allowance (R2 Q6, second paragraph):** this round does not touch
`window_optimizer_integration_final.py`. Carrying `_flush_pending_count` into the prover allowance
waits on the PWC gate repair, as Beta says.

## Tests

Run one at a time on CPU (`CUDA_VISIBLE_DEVICES=`), with logs in `_s134b/`:

| suite | result |
|---|---|
| `tests/test_b107_trial_end_flush.py` | 26 passed (21 from R2 + 5 new) |
| `tests/test_step1_random_screen.py` | GATES 24/24, MUTANTS 69/69 DETECTED, sentinel PASS |
| `tests/test_step1_search_record_stage1.py` | GATES 46/46, MUTANTS 45/45, sentinel PASS |

- The live `optuna_studies/` held 125 files before and after the runs.
- `git diff --check` is clean.
- Not run (they belong to the fresh-copy proof): the PWC, production-adapter, D6 and B106 suites.

## Package (16 files; ★ = changed in R3)

| file | sha256 |
|---|---|
| convert_survivors_to_binary.py | `cbd2a987161355433989dcb2fcf389deebf7d730c117a10af1dcd8c961566e50` |
| window_optimizer.py | `60d50dad62f1e49b0255d998635ab9668ec4dacd9f0186eb9531142127c2fdcd` |
| ★ window_optimizer_bayesian.py | `dbbaea69edb5ecd0fef5732e1d1ace0c62fd5f1c427e061fae6a06342c0eeb21` |
| window_optimizer_integration_final.py | `f40ded8b01d9607c3c515962ad2d7b083f3368c5c75ea8bcdfcd9da091946d5a` |
| utils/step1_search_ledger.py | `f965f4c5957df26b16c58986a15ab977e3abc7498c9335c8ae3857ab30b63dfc` |
| tests/test_b106_finalizer_alias_guard.py | `45da85408a6b3ec6ca860927e96c2f29beaea9e6ab228700041eddc63fce4629` |
| ★ tests/test_b107_trial_end_flush.py | `76d210b5a6eca31021444e6443aa6dc78f9ff0507332102508bac214333cf06a` |
| ★ tests/test_step1_random_screen.py | `5b205e0a59f059bfd3afcc7ad83febfc359395986ed6a230b71e489dae88b5ce` |
| tests/test_step1_search_record_stage1.py | `c018c2f800504415bd90cc598b5a3f1cdd10711ad23993d54e188e77b2335f43` |
| tests/test_pwc_backup_stage3.py | `f394cdc6a443dbf8dd9a2a6741b6362079a098cdf82c50962cb120eec30d44e5` |
| tests/test_s172_phase5_d6_production_adapter.py | `93ca443dafce80a5729b531116eab8137a102b8de4f915d3d1126f14d33b4fa8` |
| tests/test_miner_skip_switch.py | `8e81d7545702c76a28f83eb26a42df137283e20e31272f1374512c40fb8d961d` |
| tests/test_discovery_boundary.py | `5597a4654bbb5cc162fbb62a803412ff75b8fa69cb5736901a94393b12c488bd` |
| tests/test_s172_d6_1_flush_durability.py | `fb1b2dc7f9e0c19bd361fc19ce27cb48b92c5bb9061a0787308dd5ff999ce8c8` |
| tests/test_s172_d6_2_checkpoint_reconciliation.py | `f2617159960440a38dd304c3c29e0112befb7379f4ef8045b27cd1d1d43a0ed8` |
| tests/test_s172_phase5_d3_25_candidate_ingress.py | `f86f15c6ee82c8643f12b1e37be0c4101f8f42c3822933acfaf56a3e878f952c` |

R3 against R2: `window_optimizer_bayesian.py` +64/−39, `tests/test_b107_trial_end_flush.py`
+126/−8, `tests/test_step1_random_screen.py` +51/−5.

## Questions for Beta

1. Is per-trial attribution by charge subtraction sound when one process runs two accumulators
   against one study? Each accumulator has its own `process` token (`pid:id(acc)`), so their charges
   do not mix.
2. Is the resume wording enough without recovery evidence, or should the resume read the recovered
   checkpoint and settle each listed entry? That would be a larger change.
