# X-ITEM7-LANE1 R1 - Alpha to Beta: item 7 Lane 1, the walk-forward gate v1 (CPU), before commit (v2)

Written 2026-12-05 by Team Alpha (task s109e). **Not yet sent.** The relay runs only at the owner's word; the lead
puts the owner's words here before sending: Owner's yes for this relay: `PENDING`.

This v2 replaces s103b's draft `X-ITEM7-LANE1_R1_ALPHA_REVIEW_REQUEST_gate_v1.md` (folder s103b, sha256
`c3eff072105d56cf91cbcf74d14382244f233a9ab80c8585544c62ea2b2afcb8`), which was never sent. What changed since v1:
the owner ruled the 19 questions and two later sets of three (P1 release rule included); s104a, s105a and s106a built
those rulings; s106x's attack 3 found 4 more defects; s109e fixed them. The file set under review is now the one in
`docs/drafts/item7_v1/READY_ITEM7_FIXPASS_20261205.md` §5, in folder s109e.

## Prior record

**Searches run** (clone of main `1637ebe` with the item 7 set laid on, `/home/michael/tfm_worktrees/s109e`,
2026-12-05):

- `S="docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/"`, then
  `grep -rlIE "<term>" $S` for: `named_config_free_keys|require_committed_config|CONFIG_NOT_COMMITTED`;
  `seed shop|CALIBRATION_SEED_FIXED|first calibration run`; `published-only|journal view|gate_journal_view`;
  `dataset_prefix|DATASET_PAST_ORIGIN|stops at the origin`; `A3-1|A3-2|A3-3|A3-4|ATTACK3_ITEM7`. Each: 0 files.
- The same terms over `docs/drafts/item7_v1/` (outside s109e's own folder): 0 files.
- s103b's v1 search results (its §Prior record) still hold for the gate as a whole: no Lane 1 code round with Beta
  exists; `ls docs/exchange/to_beta docs/exchange/from_beta | grep -c ITEM7-LANE1` gave 0 on `1637ebe`.

**Documents that decide or record the subject:**

| Record | What it says | Label |
|---|---|---|
| `docs/TODO_CONSOLIDATED.md` item 7 row (`:84` on `1637ebe`), rows A1, A2 (`:125-126`) | Lane 1 BUILT, UNLANDED | ALREADY RECORDED |
| Your plan rounds `from_beta/X-ITEM7-PLAN_R1_BETA_REVIEW.md`, `_R2_BETA_REVIEW.md`; `LEDGER.md:107-108` | R2: Q1, Q2, Q3, Q5, Q6, Q8 OBJECTION LIVE; Q4 NO OBJECTION; Q9, Q10 NEEDS EVIDENCE | ALREADY RECORDED; Q1, Q3, Q6 asked again below against the code |
| `logs/e2e_session/OWNER_RULING_item7_19q_20261205.txt` (sha256 `3ed677a5…ab6`) | The 19 rulings. P1: shape (a), the journal records the real verdict, the chooser sees only PASS or CONTINUE; Beta Q1 asks whether the journal must be locked away from the chooser. R7: first full calibration counts. R12: Step 3 label blocks may read slice A in a try if they never read at or after the origin. F5: a non-committed config is refused before the try is declared | ALREADY RECORDED (rulings; `logs/` is git-ignored, so quoted here) |
| `logs/e2e_session/OWNER_RULING_item7_3q_20261205.txt` (sha256 `84d78ca1…3f02`) | Pass test block_signflip; skipped_draws counter kept in shape (a) and the sealed record, hidden in the masked shape; back up the gate state folder except sealed per-try results | ALREADY RECORDED |
| `logs/e2e_session/OWNER_RULING_item7_s105a_3q_20261205.txt` (sha256 `b6c24c22…2deb7e`) | Exact cross-check of the sign-flip p-value; counter hidden in the masked shape even under full release; backup keeps declaration.json and arms_file.json of each try | ALREADY RECORDED |
| READY reports in `docs/drafts/item7_v1/`: FIX, FIX2, OWNER_ANSWERS (s104a), FINAL3 (s105a), CROSSCHECK (s106a), FIXPASS (s109e) | Build, fix and ruling-build record | ALREADY RECORDED |
| `/home/michael/tfm_worktrees/s106x/ATTACK3_ITEM7_LANE1_20261205.md` | Attack 3: A3-1 to A3-4 | ALREADY RECORDED; fixed by s109e |

**Labels for what this request raises:** the review of the built gate is NEW (no Lane 1 code round exists). Every
finding and open point below is ALREADY RECORDED (cited per row). CHANGES A RULING: none.

**Not searched:** the host outside VM101's folders, ser8 archives, the private repository, project files outside the
repository. The first attack's own report (s97x) is no longer on disk (s103b v1); its findings are cited through
`READY_ITEM7_FIX_20261204.md` §4.

## Request

- Date 2026-12-05. From Team Alpha to Team Beta.
- **Review class: before-commit code review.** The gate decides whether a change counts; it is the verifier and the
  launch path for runs that count (CLAUDE.md, "Beta reviews").
- **Base commit:** `1637ebe`. **Nothing is landed.** Read the files on VM101 in `/home/michael/tfm_worktrees/s109e`
  (also `/mnt/scratch/tfm_worktrees/s109e`). `git -C <folder> status --porcelain` lists them;
  `sha256sum -c docs/drafts/item7_v1/fixpass_s109e/landing_sha256.txt`, run in that folder, checks every one.
- **Read only.** Do not write in that folder. Run tests in your own copy, with `--basetemp` and `TMPDIR` outside
  `/tmp` (the gate refuses state roots under `/tmp`). A host WATCHER halt file `/tmp/agent_halt` existed on
  2026-12-05 evening; while it exists, suites that do not point the gate's halt path elsewhere refuse every try
  (`agents/walk_forward_gate_io.py:51`, `:737`). Our runs pointed it at an absent lane path (READY FIXPASS §4).
- **Scope: real-world cases on this system.** Realistic runs: an owner who names a practice file, a crash or kill
  mid-step, a hand edit, a second session, a test fake standing in for the real driver. Mark billion-to-one cases and
  hostile processes THEORETICAL.
- **No hit rate is measured or claimed.** Every verdict in the test record is on synthetic data.

### A. What the gate does, in plain words

1. **Held-back draws.** Slices A (active) and B (sealed) are set aside (`configs/walk_forward_gate.json` `slices`).
   Ordinary work, selfplay and searches may not read them (`utils/gate_reservation.py` `check_range` `:729`).
2. **A try.** A challenger is declared in an append-only journal before anything runs (`declare_try`,
   `agents/walk_forward_gate.py:632`). The gate runs only under the committed config: every key of the named file
   must equal the committed file's (`require_committed_config`, `utils/gate_reservation.py:361`; s109e A3-1). Each
   try gets a one-time child token.
3. **Walk forward.** The gate runs the walk-forward driver on CPU. At each origin, the incumbent and the challenger
   each make a pool from draws before the origin; the grader grades both on the origin's block. In a gate try the
   Step 3 run-copy builder gets a dataset file that stops at the origin (`scripts/diagnostics/e2e_walk_forward.py:1989-2033`;
   builder refusal of a longer file `scripts/diagnostics/e2e_build_run_copy.py:282`; the declared dataset is bound by
   sha256 and the prefix compared with its first rows, `:358-380`; s109e A3-4).
4. **Verdict.** `aggregate` (`agents/walk_forward_gate.py:1326`) and `decide` (`agents/walk_forward_gate_stats.py:205`).
   The committed pass test is block_signflip (config `:32`); its p-values are cross-checked against an exact full
   enumeration (`_signflip_crosscheck` `:1451`, stats `recompute_signflip_exact` `:304`). The test must have passed a
   calibration run for the declared block layout; the first run of any size for a layout fixes its seed
   (`_seed_fixing_run` `:1553`, refusal `:1603`, `calibration_for` `:1662`; s109e A3-2). The first PASS closes the slice.
5. **Release.** Shape (a) (config `:94` `journal_verdict_shape: "brief"`, owner P1): the journal records the real
   verdict and `skipped_draws`; the published field reads PASS or CONTINUE (config `:49`). The state backup saves a
   published-only view of the journal while a slice is open (patch
   `docs/drafts/item7_v1/fixpass_s109e/R1_tfm_state_backup_gate_state_v2.patch`, for `~/bin/tfm_state_backup.sh`,
   which is outside the repository; s109e A3-3).
6. **Apply, rollback, stop.** After a PASS, the WATCHER loop applies the change through INTENT, STAGING_CLAIM, STAGED,
   COMMITTED (`agents/walk_forward_gate_apply.py`); `reconcile` `:618`, `rollback` `:1499`, STOP with no lock
   (`walk_forward_gate_io.py:844`).
7. **Fail closed.** The committed config names no run settings (`consumer` all null; `wf.base_args` names only the
   geometry), so a real try refuses until the owner names them in the committed config.

### B. Files under review

The table in `docs/drafts/item7_v1/READY_ITEM7_FIXPASS_20261205.md` §5 (folder s109e), with sha256, and its
`fixpass_s109e/landing_sha256.txt`. The core code: `agents/walk_forward_gate.py`, `agents/walk_forward_gate_stats.py`,
`agents/walk_forward_gate_io.py`, `agents/walk_forward_gate_apply.py`, `utils/gate_reservation.py`,
`utils/search_horizon.py`, `utils/step2_provenance.py`, `scripts/walk_forward_gate.py`,
`scripts/diagnostics/e2e_walk_forward.py`, `scripts/diagnostics/e2e_build_run_copy.py`,
`configs/walk_forward_gate.json`, `agents/watcher_loop.py`, `selfplay_orchestrator.py`. `agents/watcher_agent.py` is an
owner-by-hand file (patch `docs/drafts/item7_v1/port_s97a/watcher_agent_owner_by_hand.patch`). The backup patch
applies to `~/bin/tfm_state_backup.sh` (not in the repository).

### C. History

| Step | Who | Result | Record |
|---|---|---|---|
| Build, port | U1-U4, T; s97a | Lane 1 built and ported | READY U1..U4, T, PORT |
| Attack 1, fix 1 | s97x; s99f3 | 14 HIGH repaired; P-9 kept as strict xfail | `READY_ITEM7_FIX_20261204.md` |
| Attack 2, fix 2 | s101x; s99f4 | 2 HIGH, 12 MEDIUM, 20 LOW repaired; X2-7 partly | `READY_ITEM7_FIX2_20261205.md` |
| Owner rulings (19q) | s104a | F1-F7, R1, R8, R12 built | `READY_ITEM7_OWNER_ANSWERS_20261205.md` |
| Owner rulings (3q) | s105a | block_signflip committed; counter; backup keep-list | `READY_ITEM7_FINAL3_20261205.md` |
| Owner rulings (s105a 3q) | s106a | exact sign-flip cross-check | `READY_ITEM7_CROSSCHECK_20261205.md` |
| Attack 3 | s106x | 4 MEDIUM/LOW: A3-1 F5 compared only the reservation; A3-2 short calibration runs let the seed be shopped; A3-3 the backup copied the journal with the sealed subtype; A3-4 the builder in a try loaded the whole dataset | s106x `ATTACK3_ITEM7_LANE1_20261205.md` |
| Fix pass | s109e | A3-1..A3-4 fixed; s106x's 5 failing attack tests now pass | `READY_ITEM7_FIXPASS_20261205.md` |

### D. Open points

1. **X2-7, partly repaired** (absent `ok` flags; owner F2 ruled refuse a wf run with no ok flag; built by s104a).
   Check that it is complete.
2. **P-9** strict xfail (owner R10: accept for now).
3. **The vote child and the grader still get the whole dataset** in a gate try
   (`scripts/diagnostics/e2e_walk_forward.py:2371`, `:2473`). The vote child gets `--data-cutoff-index b_i`; the
   grader needs the origin's block. What each reads is UNVERIFIED (s106x A3-4 note; s109e did not change them).
4. **The builder still reads the bytes of the whole declared dataset** to take its sha256 (the identity proof). It
   parses only the first E records of it (`utils/gate_reservation.py` `load_records_prefix` `:415`,
   `_load_key_prefix` `:421`); no record at or after the origin is decoded in the builder process.
5. **The backup's journal view does not verify against `journal.head`**; it is a record, not a restore source.
6. **A short calibration run with another seed is still allowed** (journaled, never counted). Refusing it outright is
   possible; s106x's attack test assumed it runs.

Allowed answers: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`.

## Questions (seven)

Q1. **Release rule and what a chooser can see (your R2 Q1; owner P1 asks this of you).** Under shape (a) the journal
holds the four-valued verdict and `skipped_draws`; only `published` is masked (`_journal_verdict` `:1727`,
`_end_try` `:1737`). The CLI exits 3 on ERROR. The backup now saves a published-only view while a slice is open. In a
real run, can a challenger chooser learn a non-PASS subtype, or anything that depends on slice truth, before the slice
closes: the journal under `state_root`, `gate_result.json`, the grader's stdout and `per_draw.jsonl`, the exit code,
WATCHER's request path, the backup copies? Must the journal be locked away from the chooser, or is the masked shape
the safer default?

Q2. **Held-out draws reaching a try or ordinary work.** `check_range` (`gate_reservation.py:729`), `declare_try`
(`walk_forward_gate.py:632`), the builder (`e2e_build_run_copy.py:270-410`, refusal `:282`, prefix binding
`:358-380`), the per-try dataset prefix (`e2e_walk_forward.py:1989-2033`). Under the committed config: is there a realistic route by which slice A or B
rows reach a wf child outside the declared span, or ordinary or selfplay work? Does any Step 3 label block, vote or
grade child read at or after its origin (owner R12; open point 3)?

Q3. **Survivor horizon (your R2 Q3).** `search_input_horizon` (`walk_forward_gate.py:981`) now ties the hook config to
the committed reservation and the generation to the NPZ sha (owner F5, s104a). Can a survivor generation whose Step 1
search read slice draws still be admitted to a real try?

Q4. **A wrong PASS.** The chance leg and the paired leg under block_signflip (stats `decide` `:205`, `block_signflip_p`
`:102`) with the exact cross-check; calibration bound to the declared basis and to the seed of the first run
(`_governing_run` `:1532`, `_seed_fixing_run` `:1553`, `calibration_for` `:1645`); impossible geometry refused
(`_refuse_impossible_pass` `:861`); the whole-config check (`require_committed_config`). With slice A's 8 blocks a PASS
needs every block to favour the challenger (p = 1/256). Is there a realistic run that ends PASS when the challenger is
no better than the incumbent, or no better than chance?

Q5. **Crash recovery of a try.** `reconcile_open_tries` (`:1949`) and `_reverify_sealed_pass` (`:1898`). Is the
re-derivation complete enough that a half-written or stale `gate_result.json` cannot count? (Owner F4: a crashed PASS
with no calibration stays PASS, apply refused.)

Q6. **Lock and journal recovery (your R2 Q6).** `journal_read` (`walk_forward_gate_io.py:591`), `journal_head_adopt`
(`:657`), `lock_timeout` (`walk_forward_gate_apply.py:560`), `reconcile` (`:618`), `_rollback_commit` (`:1587`),
`read_active` (`walk_forward_gate_io.py:977`), STOP (`:844`). After a kill at any step, or a hand edit, can the loop run
settings the journal does not prove, or be stuck with no owner route out? Can a STOP be delayed behind a staging
commit?

Q7. **Is the test evidence sound?** Test doubles stand in for units in the U2 suites
(`tests/fixtures/wf_gate/u2/doubles/gate_reservation.py`, now with a pass-through `require_committed_config`). The
s109e fix pass changed two shared fixtures: `tests/test_gate_reservation.py` `_builder_fixture`/`_run_builder` give
the builder a dataset prefix when a holdout end is named (as wf now does), and `tests/test_walk_forward_gate_e2e.py`
adds a dataset-prefix check to the real try. Does any of these weaken an assertion so that a real defect would pass?
