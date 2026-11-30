# READY · Grading link + W2 · fix pass 2 (s11g) · 2026-11-28

Team Alpha task agent s11g. Worktree `/mnt/scratch/tfm_worktrees/sub/20261128-210910-s11g_gradefix2`
(main `435a46b`). **Nothing was committed or pushed. Nothing was launched** (no pipeline, no
WATCHER, no relay, no real run). No GPU (`CUDA_VISIBLE_DEVICES=""` on every python run), no rigs,
no ssh. The main tree was only read. Synthetic draws only; no draw value was read or printed.
`TMPDIR` and all run outputs are in `/mnt/scratch/tfm_worktrees/sub/s11g_out/`, outside the
worktree. No `data/` dir and no `.py` under `data/` is left (see "Suites").

## Prior record

### Searches run (this worktree, which is main `435a46b` plus the copied files)

1. `/bin/grep -rlniE 'dry.?run.*(grade|pool_grades)|pool_grades.*dry|torn.*(grade|pool_grades)|correction lineage|exact shortcut|unhashable|_line_key'`
   over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_*
   docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`
   → 2 files: `docs/PROPOSAL_Unified_Agent_Context_Framework_v3_2_8.md` (run-ID "lineage", `:8,18,55,163`;
   an old `unhashable type: 'dict'` fix in survivor sets, `:268`) and
   `docs/exchange/to_beta/X-CACHE-POLICY_R1_ALPHA_REVIEW_REQUEST_cache_policy_v4.md`. I read the hits.
   Both are keyword collisions, not about this link (the same two hits the attack found).
2. `/bin/grep -rniE 'pool_grades|sealed_pools|grading link'` over `docs/TODO_CONSOLIDATED.md
   docs/BACKLOG.md docs/LEADS.md` → no hits.
3. `grep -n -iE 'frozen|published_utc|dry|append-only|torn|malformed'` in the plan
   (`…/20261128-163255-s10b_grading/docs/drafts/grading_v1/PLAN_GRADING_LINK_W2_20261128.md`) →
   `:176` (`ERROR_NOT_FROZEN` "when that version is the first to hold the target"), `:161`
   (ledger append-only), `:174` (`ERROR_MALFORMED`). No dry-run or torn-line rule.
4. Read in full: the second attack `…/20261128-204153-s11f_gradeattack2/docs/drafts/grading_v1/ATTACK2_GRADING_20261128.md`
   and its probe script and logs (`attack_s11f/`); the fix-1 report `READY_GRADING_FIX1_20261128.md`;
   owner records `logs/e2e_session/OWNER_RULING_grading_link_20261128.txt` and
   `OWNER_RULING_architecture_reference_20261128.txt` (main tree); Beta
   `docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md` Q3 (main tree, `:58-64`);
   `docs/DATASET_PUBLICATION_SCHEMA_v1.md` §4 (`:94-111`).

### What already records the subject

| Record | What it says |
|---|---|
| `ATTACK2_GRADING_20261128.md` B4, B5, n1-n6 | The two breaks and six notes fixed or recorded here. |
| `READY_GRADING_FIX1_20261128.md:81-93` (deviation 3) | The `exact` shortcut and its limit. B5 removes the shortcut. |
| `READY_GRADING_FIX1_20261128.md:150-170` (B3) | The counter moves only on a grade this run wrote. B4 closes the dry-run hole in it. |
| `docs/DATASET_PUBLICATION_SCHEMA_v1.md:101-108` | A correction opens a new lineage, predecessor null; the old lineage is kept. The reason B5 is real. |
| Plan `:176` | `ERROR_NOT_FROZEN` is judged against the first version to hold the target. B5 makes "first" mean any lineage. |
| `OWNER_RULING_grading_link_20261128.txt` (2) | Earliest sealed pool counts, later ones `SUPERSEDED`. Unchanged here. |
| Beta X-LOOP-OVERVIEW Q3 (`:62`) | Keep abstention, pending and missing/stale/mismatched inputs distinct from misses. The new states here keep that (no new state counts as a miss). |
| `ATTACK_GRADING_20261128.md` N1 (s11d) | Torn **ledger** line. Still open; status. |

### Labels

| Item | Label |
|---|---|
| B4 dry run writes grades | ALREADY RECORDED (attack 2 B4) — fixed here |
| B5 `exact` shortcut across lineages | ALREADY RECORDED (attack 2 B5) — fixed here |
| n1 torn last line in `pool_grades.jsonl` | ALREADY RECORDED (attack 2 n1) — fixed here |
| n2 malformed ledger line (unhashable field) | ALREADY RECORDED (attack 2 n2) — fixed here |
| N1 torn ledger line, n3-n6 | ALREADY RECORDED — status, not fixed |
| R1-R3 under "Recorded, not fixed" | NEW (found while fixing) |
| No item here changes an owner ruling | — |

### Not searched

The host outside the named trees, ser8 archives, the private repository, project files not in the
repository, rigs.

## Deviations from the brief, said first

1. **Gates for the fixes went into `tests/test_grading_link.py`** (G42-G45, mutants M47-M54), next to
   fix 1's G35-G41, not into a new file. `tests/test_grading_code_gates.py` got only the edits B5
   forces (below) and two new checks.
2. **Two existing gates changed, because B5 changes what they must see.** Both graded a direct
   successor with no publication records that hold it, which is now, by the B5 rule,
   `ERROR_SEAL_UNPROVEN`:
   - code gates U1-U5 now pass real publication records (`pubs_for`,
     `tests/test_grading_code_gates.py:102-114`); U5's grading identity is now a real published
     version, not `"f"*64` (`:239`);
   - link gate G20 now writes the history file and both grading versions as records
     (`tests/test_grading_link.py`, `test_G20_sealed_record`).
   Nothing a gate asserts was weakened. U1 gained two checks: the direct successor with no records
   is `ERROR_SEAL_UNPROVEN`, and a late seal with no records is still final `ERROR_NOT_FROZEN`
   (the U1 "frozen check skipped" mutant survived without that second check, because the records
   check now also catches a late seal).
3. **The link file's Chapter 13 reader `run_c13` skips non-JSON lines and torn-line markers**, so it
   can read a grade file that holds a kept torn line (G44). No other gate's file has such lines.
4. **Run logs are saved as `.txt`, not `.log`.** `.gitignore:11` ignores `*.log`, so a `.log` in the
   tree would not land. The same holds for the second attack's `attack_s11f/*.log` evidence (in the
   s11f tree; not copied here): it will not land as named.
5. **The `exact` label is kept.** `frozen_check: "exact"` now means "direct successor, and the
   publication records were read and passed", with `frozen_versions_checked` beside it. S4 and U1
   still assert `"exact"`.

## Setup

Copied byte for byte from `/home/michael/tfm_worktrees/sub/20261128-194800-s11e_gradefix_r2`, the
files of `git status --porcelain --untracked-files=all` without `data/`: 19 files (3 modified `.py`,
`pool_contract.py`, 2 tests, 13 drafts). Source and copy sha256 equal for all 19:
`docs/drafts/grading_v1/fix2/fix2_copyin_sha256.txt`. Then the attack-2 probe script (copied to
`s11g_out/attack/attack2_grading.py`, outside the tree) was run on the copied code: `[P1]` BREAK,
`[P2-exact]` BREAK, `[P3]` rc 99, `[P4]` rc 2 — the same as the attack log
(`fix2/attack2_before_20261128.txt`).

## Fixes

### B4 · `--dry-run` writes nothing

- `grade_sealed_ledger(..., write=True)`: with `write=False` it computes the same grades and writes
  nothing, not a grade line and not a torn-line marker (`pool_contract.py:856-906`, the write is
  only under `if write:` at `:894`).
- `load_sealed_grading(..., write_grades=True)` and `generate_diagnostics(..., write_grades=True)`
  pass it on (`chapter_13_diagnostics.py:186,216,877,905`). The CLI passes
  `write_grades=not args.dry_run`, only inside the sealed branch (`:1215-1219`). Legacy passes no new
  argument at all, as before.
- `sealed_grading` gains `grades_written` (False on a dry run) and `torn_grade_line`
  (`chapter_13_diagnostics.py:265-266`). Sealed mode only.
- Probe `[P1]` after: dry run leaves no grades, counter 4; the real run then writes `GRADED_MISS`
  and the counter goes 4 → 5 (`fix2/attack2_after_20261128.txt`).

### B5 · the publication records are read for the direct successor too

- `_grade_one` now runs `_frozen_by_publications` in every live grade
  (`pool_contract.py:659-669`). The rule is the brief's: a pool counts only if no version published
  at or before its seal, in any lineage, holds the target. If that cannot be shown (no records,
  grading version or its predecessor not in the records, a record before the seal unreadable) the
  grade is `ERROR_SEAL_UNPROVEN`, which is not final (`pool_contract.py:90-91`), so a later version
  regrades it.
- The `gen >= pub` check before it is kept (`:656-658`): a late seal is final `ERROR_NOT_FROZEN`
  even without records.
- Probe `[P2-exact]` after: `ERROR_NOT_FROZEN`; `[P2-null]` unchanged (`fix2/attack2_after_20261128.txt`).

### n1 · a torn last line in `pool_grades.jsonl`

- `_read_grades_ex` (`pool_contract.py:795-836`): a bad-JSON **last** line with **no final newline**
  (a write cut short) is skipped with a `WARNING` on stderr naming the file, line and sha256 prefix,
  and left in the file.
- On the next run that writes, `_close_torn_line` (`:843-853`) appends a newline (the torn bytes
  stay where they are) and a marker line `{"schema": "tfm.e2e.pool_grade_torn.v1", "torn_line": n,
  "torn_line_sha256": …}`. Readers then skip that line by number and sha256. Append-only: nothing
  is rewritten. Without the newline the next grade would be glued onto the torn bytes (mutant M51).
- Any other bad line (a middle line no marker names: a hand edit) still raises, as before.
- Probe `[P4]` after: rc 0, rc 0.

### n2 · a malformed ledger line

- `_line_key` (`pool_contract.py:703-713`) gives `(arm_id, date, session)` only when it is hashable;
  an unhashable line claims no target in the earliest rule (`:745`). A non-string `dataset_sha256`
  is never used as a cache key (`:763`).
- The line is then refused by `_check_shape` as `ERROR_MALFORMED` (final) with a reason naming the
  field ("target needs date YYYY-MM-DD and session midday|evening", "arm_id must be a non-empty
  string", "dataset_sha256 must be 64 lowercase hex characters"); the other lines are graded.
- Probe `[P3]` after: rc 0, the good line graded.

## Gates and mutants

### Before / after on the new gates

The four new gates were run against the s11e code (`GRADING_CODE_ROOT=<s11e tree>`) and against this
tree (`fix2/new_gates_before_20261128.txt`, `fix2/LOG_GRADING_FIX2_RUNS_20261128.txt`):

| Gate | Behaviour | s11e code (before) | this tree (after) |
|---|---|---|---|
| G42 | B4: `--dry-run` CLI changes no byte of the run dir; the real run after it writes the `GRADED_MISS`, counter 4 → 5 | FAIL: `--dry-run wrote or changed ['predictions/pool_grades.jsonl']` | PASS |
| G43 | B5: direct successor, older lineage published the target before the seal → `ERROR_NOT_FROZEN` (unit and Chapter 13); no older version → `GRADED_HIT` `exact`; no records → `ERROR_SEAL_UNPROVEN`, not final | FAIL: `('GRADED_HIT', 'exact')` | PASS |
| G44 | n1: torn last grade line skipped with a warning, kept, closed, marked; grade written; second run adds nothing; an unmarked bad middle line is refused | FAIL (CRASH): `ValueError … line 1: bad JSON` | PASS |
| G45 | n2: list date, dict session, list arm_id, list dataset_sha256: each `ERROR_MALFORMED` naming the field; the good line `GRADED_MISS` | FAIL (CRASH): `TypeError: unhashable type: 'list'` | PASS |

### Mutant table (new, fix 2)

| Mutant | Kind | Gate | Weaker version | Verdict | Gate failed with |
|---|---|---|---|---|---|
| M47 | C13SRC | G42 | B4: Chapter 13 --dry-run grades with writing on (old behaviour) | KILLED | `AssertionError: [G42] --dry-run wrote or changed ['predictions/pool_grades.jsonl']` |
| M48 | PCSRC | G42 | B4: grade_sealed_ledger ignores write=False | KILLED | `AssertionError: [G42] --dry-run wrote or changed ['predictions/pool_grades.jsonl']` |
| M49 | PCSRC | G43 | B5: the old 'exact' shortcut (direct successor skips the publication records) | KILLED | `AssertionError: [G43] unit a2_first: ('GRADED_HIT', 'exact') (want ('ERROR_NOT_FROZEN', No` |
| M50 | PCSRC | G44 | n1: a torn last grade line stops grading (raises, as before) | KILLED | `AssertionError: [G44] stopped: ValueError: predictions/pool_grades.jsonl line 1: bad JSON ` |
| M51 | PCSRC | G44 | n1: the torn line is not closed, so the next grade is glued onto it | KILLED | `AssertionError: [G44] the torn bytes were not kept in place` |
| M52 | PCSRC | G44 | n1: every bad grade line is skipped (a hand edit is no longer refused) | KILLED | `AssertionError: [G44] a bad middle line that no marker names was accepted` |
| M53 | PCSRC | G45 | n2: no hash guard on (arm, date, session): a list date stops all grading | KILLED | `AssertionError: [G45] stopped: TypeError: unhashable type: 'list'` |
| M54 | PCSRC | G45 | n2: no guard on dataset_sha256: a list there stops all grading | KILLED | `AssertionError: [G45] stopped: TypeError: unhashable type: 'list'` |
| U1 (code gates) | src | U1 | frozen check skipped (`if gen >= pub:` → `if False:`); survived until U1 gained the no-records late-seal check | KILLED | `not frozen without records` |

PCSRC / C13SRC: `pool_contract.py` / `chapter_13_diagnostics.py` run from their source text with one line weakened (`tests/test_grading_link.py` `PC_SRC_PATCHES`, `C13_SRC_PATCHES`, `pc_source`, `run_c13_cli`); in memory, or as `.src` under the run dir for a subprocess, never `.py`. A kill counts only if the gate failed on its own tag and the mutated line was found (hit > 0), as for all link mutants. A crash in a gate's own step is turned into a tagged failure (`tagged`), so M50, M53 and M54 are credited on the stop itself.


### Full runs

Run one after another by `s11g_out/chain.sh` (copy: `docs/drafts/grading_v1/fix2/chain.sh.txt`), torch venv, `CUDA_VISIBLE_DEVICES=""`, `TMPDIR=s11g_out/tmp`:

| Run | Result |
|---|---|
| `tests/test_grading_link.py` (`GRADING_SELFTEST_DIR` outside) | **45 passed, 0 failed**, rc 0 (G01-G45) |
| `tests/test_grading_link.py --mutants` | **54 of 54 KILLED** (M01-M54), rc 0 |
| `tests/test_grading_code_gates.py --out s11g_out/work_codegates` | **13/13 gates PASS, 13/13 mutants KILLED**, `ALL PASS, ALL MUTANTS KILLED`, rc 0 |
| attack-2 probe script on this tree | `[P1]` held, `[P2-exact]` held (`ERROR_NOT_FROZEN`), `[P2-null]` held, `[P3]` rc 0, `[P4]` rc 0 / 0, `[P6]` held (`fix2/attack2_after_20261128.txt`) |

Before the final chain, the eight new mutants were also run alone (`s11g_out/work_mtry`): 8/8 KILLED.


## Suites

The s11c list, the same commands as s11c/s11e, one after another, after the grading runs:

| Suite | Result |
|---|---|
| `test_1b_step6_nn_refusal.py` | 8/8 gates, 9/9 mutants, PASS |
| `test_ll6_inference_bundle.py` | 14/14 gates, 13/13 mutants |
| `test_ll_feature_settings.py` | 51/51 gates, 15/15 mutants |
| `test_ll7_signed_attribution.py` | 16/16 gates, 10/10 mutants, PASS |
| `test_ll8_attribution_cycle.py` | 30/30 gates, 23/23 mutants, PASS |
| `test_e2e_vote_ll5.py` | 3/3 gates, 3/3 mutants |
| `test_e2e_vote_ordering.py` | 6/6 gates, 3/3 mutants |
| `test_e2e_vote_harness.py` | 15/15 gates, 17/17 mutants |
| `test_selfplay_nn.py all --only G-STEP6-SAME,G-TST-DEFAULT` | 2/2 gates; 6 killed, 0 not killed, 4 skipped (credited to gates outside `--only`, as in s11c and s11e) |
| `test_step1_screen.py --only G-POOL-IDENTITY` | PASS |

Every rc 0. Four suites demand `--out` under `data/`; they ran there, and the whole `data/` (3,099 `.py` copies made by the suites) was then moved to `s11g_out/data_moved/`. No `data/` dir is left in the worktree. Nothing was written into the worktree while the chain ran (ll6 `no_write_outside_out` passed). No live `optuna_studies/` file is newer than the start marker. Summary lines and the sha256 of every full log: `docs/drafts/grading_v1/fix2/LOG_GRADING_FIX2_RUNS_20261128.txt`.

**Today's outputs unchanged by default:** G17 (Chapter 13 legacy output equals `fcd2aeb`), G18 (orchestrator legacy), G19 (Step 6 default), code gates S1 and S5 (against git HEAD) all pass. The new argument `write_grades` defaults to True and the legacy CLI branch passes no new argument (`chapter_13_diagnostics.py:1215-1219`); the new `sealed_grading` keys exist in sealed mode only.


## Recorded, not fixed

- **R1 (NEW) · a crash after the grades are written still loses the counter move.** B4 closes the
  dry-run path. If `generate_diagnostics` raises after `grade_sealed_ledger` has written (or
  `save_diagnostics` fails), the grades are on disk and `.previous_diagnostics.json` is not; the
  next run sees `grade_new` False and that miss never moves `consecutive_misses` (attack 2 B4
  "Limit"). The fix would be a "counted" mark written with the diagnostics, or writing grades after
  the save. It needs a design choice on the order of two files; not done here.
- **R2 (NEW) · B5 needs the producer's version in the publication directory.** The records check
  requires the grading version's predecessor among the records (`pool_contract.py:474-477`). For the
  direct successor that is the producer. A record sealed on a history that is a byte copy of a
  published version passes (same sha256). One sealed on a file found only through
  `--producer-dataset-dir` and never published beside the pointer is now `ERROR_SEAL_UNPROVEN`
  (before: an `exact` grade). That is fail-closed and retryable.
- **R3 (NEW) · cost.** Every live grade now hashes and reads each version file published at or
  before its seal, once per Chapter 13 run (cached in the run, `Publications.info`). The main tree
  has one version file today. UNVERIFIED at scale.
- **N1 (status)** torn **ledger** line: still open (`ATTACK_GRADING_20261128.md` N1). The n1 method
  (close with a newline, mark) would fit the ledger too, but Step 6 writes the ledger; not in scope.
- **n3 (status)** B2 counts producer rows, not distinct keys (`pool_contract.py` `_target_follows`).
  Needs a malformed producer dataset.
- **n4 (status)** a back-fill of a draw older than the history turns a still-open pool into final
  `ERROR_TARGET_MISMATCH` (`[P6b]`, unchanged after this pass). It drops a grade; it counts nothing
  wrongly. The owner may want to know, given the real schedule gap at 2019-01-25 midday
  (`READY_GRADING_FIX1_20261128.md:107-111`).
- **n5 (status)** Step 6 hashes the history file at seal time, not when it read it. Needs an outside
  writer; the grader fails closed.
- **n6 (status)** with no model loaded, Step 6 scores by the feature mean; the record says
  `model_type: fallback_mean`.

## Landing file list

| File | Status vs `435a46b` | sha256 | Origin |
|---|---|---|---|
| `chapter_13_diagnostics.py` | modified | `3edbfcd5e6c912ac43532cd3aba0efb59aad5d0f8fdd38498fcd42198ec79fb7` | changed here (s11g) |
| `chapter_13_orchestrator.py` | modified | `369af5830d1a7ff7e19e6bc1afaf486917d27c9190d87ac1877cd00d9a3ae3cd` | copied unchanged (s11e) |
| `docs/drafts/grading_v1/LOG_GRADING_FIX1_RUNS_20261128.txt` | new | `30dfa0c46cb01e60e5f6c414eb1228e689530d19636ff0e4a7177659db19ae5b` | copied unchanged (s11e) |
| `docs/drafts/grading_v1/LOG_GRADING_MUTANTS_DRY_S11A_20261128.txt` | new | `5be2db064210ed65da92df22a18741fa602dc8932151af8343ece2b787cbea12` | copied unchanged (s11e) |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_CODE_GATES_20261128.txt` | new | `21f953ad07bc986cd8c5a3b99c883721a0132759dc4a272ab2e30c290df4d951` | copied unchanged (s11e) |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_GATES_20261128.txt` | new | `99b2053d062dcb03bdfcbed3e435112740ab8f113a1d92bf4a4fab6c4e1d8aac` | copied unchanged (s11e) |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_MUTANTS_20261128.txt` | new | `8cda56bdef8244c81deea516b50d354da6224d1536df80cc161a0961eaa6d421` | copied unchanged (s11e) |
| `docs/drafts/grading_v1/LOG_GRADING_SYNC_SUITES_20261128.txt` | new | `4decf1259b453debbb73aaecc02be2fe9ccb88b65023f0fa101a555c2de20caa` | copied unchanged (s11e) |
| `docs/drafts/grading_v1/LOG_GRADING_TESTS_UNPATCHED_20261128.txt` | new | `1f58750fd68600589aee347b5ecb1c73142f12ab662c1cf2999952d6d69ef350` | copied unchanged (s11e) |
| `docs/drafts/grading_v1/READY_GRADING_CODE_20261128.md` | new | `5b5b1521e2b2bbf11001746805e0433d252c806b181d98e5dee7160ff29697b6` | copied unchanged (s11e) |
| `docs/drafts/grading_v1/READY_GRADING_FIX1_20261128.md` | new | `382eed761180265662f7c47ce2c4583f0736866293fb22ca58342c96d1fd2363` | copied unchanged (s11e) |
| `docs/drafts/grading_v1/READY_GRADING_FIX2_20261128.md` | new | this file | new (s11g) |
| `docs/drafts/grading_v1/READY_GRADING_SYNC_20261128.md` | new | `a839e380c1692450cedf72e37ee42d4a1a65ded8f794cfca14e9c64466ef2d58` | copied unchanged (s11e) |
| `docs/drafts/grading_v1/READY_GRADING_TESTS_20261128.md` | new | `4a5d1d6213281d48d7c3438d0ef509f77dd29ba674a34b56ce862346c69341a5` | copied unchanged (s11e) |
| `docs/drafts/grading_v1/fix1_copyin_sha256.txt` | new | `9b14b2e4f51719b0a83ea202219c63b34de218ceb2d104d340a1ccc03eabaf26` | copied unchanged (s11e) |
| `docs/drafts/grading_v1/fix1_repro_before_after.txt` | new | `4ff91137ac4190384bb521d694d987391308e0be700c3afa5bd78538c94e3933` | copied unchanged (s11e) |
| `docs/drafts/grading_v1/fix2/LOG_GRADING_FIX2_RUNS_20261128.txt` | new | `06875d40e015c8d92af15059183f201f6927fa4db57e23141500e529fa317ca9` | new (s11g) |
| `docs/drafts/grading_v1/fix2/attack2_after_20261128.txt` | new | `567d613d132cd62677d0370058727c709c27bf00380d5d9d8fc369080a2d1fe7` | new (s11g) |
| `docs/drafts/grading_v1/fix2/attack2_before_20261128.txt` | new | `d18f9bd64b40f4cbb20eb9b105f1588a35c64d35248993d2f3828ed4c1933655` | new (s11g) |
| `docs/drafts/grading_v1/fix2/chain.sh.txt` | new | `fba2047e449f6da1369ae42996fcaa3c6253e4d407fff02c60b1be0be04b5ce1` | new (s11g) |
| `docs/drafts/grading_v1/fix2/fix2_copyin_sha256.txt` | new | `01e53fe4800160120ba2a262e01841ed97141ef9a95d00e25ac061f1e8bc26bf` | new (s11g) |
| `docs/drafts/grading_v1/fix2/new_gates_before_20261128.txt` | new | `8a2d11a21b53db7d7b322ca66fb950f5581484f5117ba209b27b408424e6679f` | new (s11g) |
| `pool_contract.py` | new | `c9eb0bc3840b124aa812225a4c029283903e1cdf6e151447815c9c3606419174` | changed here (s11g) |
| `prediction_generator.py` | modified | `f1e464fc65e393b6af2fa3a0e69e60a69722e24333119b2f1f96db758d087b88` | copied unchanged (s11e) |
| `tests/test_grading_code_gates.py` | new | `24a4c74775166e43b8ecd3a2befe458a2a5154569ee19a5cd2cc891592dd70fd` | changed here (s11g) |
| `tests/test_grading_link.py` | new | `9e379f5143ae68159be67daf6e4f110e53ec4bb2d76b6831378d205bfbc5956a` | changed here (s11g) |

Owner-by-hand note: none of these is in the hand-landed set (`watcher_agent.py`, `agent_manifests/`,
`miner/`, `gate12_launch.sh`, governed files). Before-commit review classes (`CLAUDE.md` "Beta
reviews"): the grader and Chapter 13 are on the verifier path of a counted grade; whether this
counts as "a run that counts" is the owner's call.

