# READY · Grading link tests (Step 6 sealed pool → Chapter 13 grade, plus W2) · 2026-11-28

Team Alpha test agent (s11b). Worktree `/mnt/scratch/tfm_worktrees/sub/20261128-165839-s11b_gradetest`
at main `fcd2aeb`. Nothing committed, pushed or launched. Main tree read only. No GPU
(`CUDA_VISIBLE_DEVICES=""` on every command), no rigs, no ssh. Every draw in every test is
synthetic; no draw value from any real dataset was read or printed.

## Prior record

### Searches run

1. `/bin/grep -rlE 'test_grading_link|grading link|sealed_pools|pool_grades|pool_contract|--pool-source|survivor-source'`
   over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_*
   docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md
   docs/exchange/` (this worktree = main `fcd2aeb`). **No hits.**
2. `/bin/grep -nE 'grad|Chapter 13|item 6|W2' docs/TODO_CONSOLIDATED.md` (lines 32, 105, 109, 116,
   132-133 read; none schedules these tests).
3. `/bin/grep -nE 'P1|N1[0-5]?' docs/CLAUDE_CODE_REPORT_STEP6_CH13_GRADING_CONTRACT_STAGE_A.md`;
   §8.4 controls table read at `:476-495`.
4. Read in full: the plan (`/home/michael/tfm_worktrees/sub/20261128-163255-s10b_grading/docs/drafts/grading_v1/PLAN_GRADING_LINK_W2_20261128.md`),
   both owner records (main tree `logs/e2e_session/OWNER_RULING_grading_link_20261128.txt`,
   `OWNER_RULING_architecture_reference_20261128.txt`), Beta `docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md`
   Q3 (`:58-64`, main tree).
5. Read for the interface: `scripts/diagnostics/e2e_grader.py:150-560,731-750,1236-1260`,
   `scripts/diagnostics/e2e_vote_harness.py:1-135`, `tests/test_e2e_grader.py:1-175`,
   `tests/test_e2e_vote_harness.py:1-330`, `prediction_generator.py:559-770,960-1040,1090-1207`,
   `chapter_13_diagnostics.py:40-175,517-560,750-930,976-1087`, `chapter_13_orchestrator.py:36-57,274-320,1035-1140`,
   `holdout_quality.py:20-55`, `miner/dataset_authority.py:70-110,194-210,329-460`.

### What already decides, schedules or records the subject

| Record | What it says for these tests |
|---|---|
| Plan §4 items 1-8 | The proof list these gates implement. |
| Plan §3.2 table | The ten grade states tested here. |
| Owner ruling 2026-11-28 (1), (2) | W2 built in this link; earliest sealed pool counts, later ones `SUPERSEDED`. |
| Stage A report §8.4 (`:476-495`) | Controls P1, P3, N1-N6, N8-N12, N14 (plan §4 item 5 names them). |
| `e2e_grader.py:292-308` | The hit rule the parity gate checks against. `:235` 4-SE control tolerance. |
| `tests/test_e2e_vote_harness.py:80` (`build_fixture`) | The Step 6 fixture reused here (plan §4 item 2 named it as one option). |
| CLAUDE.md "API-credit agents" | Every gate gets a mutant; touched suites only. |

### Labels

| Item | Label |
|---|---|
| `tests/test_grading_link.py`, 34 gates, 35 mutants | NEW (implements plan §4; no earlier test file found by search 1) |
| Stage A N14 (target row without a usable value) as gate G34 | ALREADY RECORDED (Stage A `:494`); the plan's state table has no state for it, so the gate accepts any `ERROR_*` |
| ERROR_MISSING is decided for the **latest** draw only in the code agent's draft | NEW as an observation (see "Open points") |
| Switch `GRADING_CODE_ROOT` (test-only) | NEW, test harness only |

### Not searched

The host outside the two named worktrees, ser8 archives, the private repository, project files
not in the repository, rigs.

## Deviations from the plan, said first

1. **Mutants are applied at the public boundary, not inside the code.** The code did not exist
   when the tests were written. Each mutant wraps a real function (WRAP), rewrites the code's
   output the way a weaker code would (OUT), or feeds the input a weaker code would effectively
   use (IN). A mutant counts as KILLED only if its gate passes unmutated, fails mutated on its own
   tag, and the mutated path ran (hit counter > 0). Source-level mutants of the built code are
   still worth adding by the attack agent.
2. **`SUPERSEDED` and `ERROR_MISSING` are tested through Chapter 13 sealed mode**, not through
   `grade_record`. `grade_record` takes one record (plan §3.2 signature), and both states depend
   on other ledger lines.
3. **`ERROR_MISSING` is tested only as "no ledger at all"** (G15). The plan does not say which
   targets are "due".
4. **State key:** the gates read `grade["state"]`, else `grade["grade_state"]` (the plan uses
   "state" in §3.2 and `grade_state` in §3.3).
5. **Malformed vs value:** bad hashes, wrong schema, no target → `ERROR_MALFORMED`; a bad pool
   value → `ERROR_VALUE`. This is my reading of the plan's shared table row.
6. **CLI reading:** `--survivor-source scored` is run **without** `--survivors-forward`;
   `--seal-k` takes several values (`--seal-k 10 20`).
7. **Added:** G34 (Stage A N14) and the switch `GRADING_CODE_ROOT=<tree>`, which points the
   gates at another tree's `pool_contract.py`, `prediction_generator.py` and `chapter_13_*.py`.
   The grader, H6 and the fixture builder always come from this repo. Bytecode writing is off.

## Files

| File | sha256 |
|---|---|
| `tests/test_grading_link.py` | see the end of this note |
| `docs/drafts/grading_v1/LOG_GRADING_TESTS_UNPATCHED_20261128.txt` (unpatched run) | see the end |
| `docs/drafts/grading_v1/LOG_GRADING_MUTANTS_DRY_S11A_20261128.txt` (mutant run) | see the end |

No other tracked file was edited. Fixtures are built in the test; outputs go under
`data/grading_link_selftest/<stamp>/` (no `.py` there; the baseline sources from git are written
as `*.src`). Run: `CUDA_VISIBLE_DEVICES="" python3 -u tests/test_grading_link.py`
(`--only G05`, `--mutants`, `--mutants M01,M19`; or `pytest tests/test_grading_link.py`, 34 collected).

## Gates (plan §4 proof list)

| Plan §4 | Gates |
|---|---|
| 1 synthetic v1/v2 with an evening sorting before a stored midday | fixture `V0/V1/V2` (399 → 405 rows, 6 new draws; `(199 evening)` lands at index 398 and pushes `(199 midday)` to 399); `publish()` writes version files and a pointer with the `REQUIRED_MANIFEST_FIELDS` of `miner/dataset_authority.py:86` |
| 2 synthetic Step 3 rows | `tests/test_e2e_vote_harness.py:80` `build_fixture` (real worker rows, LightGBM sidecar); constant and variable skip rows made in G26 |
| 3 Step 6 CLI, scored + ledger | G20 record shape and hashes, and the record graded through `pool_contract`; G21 refusals; G22 append-only; G23 signal-gate abstain (exit 3 kept); G27 one record per `--seal-k` |
| 4 defaults unchanged | G19 Step 6 with no switch vs `fcd2aeb` (vote and skip cases: exit code, canonical file minus time stamps, file list); G17 Chapter 13 legacy vs `fcd2aeb` (no switch, and `pool_source="legacy"`); G18 orchestrator default `legacy` |
| 5 grade states and Stage A controls | G01 PENDING (N9), G02 ABSTAINED (N6), G03 hit rule (P1, N1, N2), G04 ERROR_VALUE (N3), G05 ERROR_MALFORMED (N5), G06/G07/G28 ERROR_STALE (N8), G08 ERROR_NOT_FROZEN, G09 index shift (N10), G10 draw 000 (P3), G13/G29 SUPERSEDED (N12), G15 ERROR_MISSING (N4), G32 bad ledger line, G33 new `prediction_validation` fields, G34 N14, G16 `consecutive_misses` |
| 6 idempotence | G14 (release of several back draws, second run adds nothing, one line per key), G31 (PENDING on v1, final grade after v2, reruns add nothing) (N11) |
| 7 parity | G12 `pool_contract` vs `e2e_grader.validate_pool_values`/`grade_draw`; G30 sealed records read by the landed grader, same hit count; G24 Step 6 sealed record vs H6 record at t = len(history) |
| 8 chance control | G11: 2,000 uniform random pools, hits within 4 SE of Σk_distinct/1000; known-count fixture exact |
| W2 | G25 scored source (no `--survivors-forward`, `method: scored_rows`, bare integers refused); G26 skip from `holdout_quality.get_survivor_skip`, oracle = H6 with that skip as top-level `skip`, and the oracle differs from skip 0 |

## Run on this unpatched tree (main `fcd2aeb`)

`1 passed, 33 failed` (log above). No failure is a typo in the test; each is the code not being
there yet:

| Class | Gates | Why |
|---|---|---|
| MISSING (15) | G01-G12, G28, G30, G34 | `pool_contract.py` does not exist (plan §3.2 new file) |
| INTERFACE (16) | G13-G15, G17, G29, G31-G33 | `generate_diagnostics() got an unexpected keyword argument 'pool_source'` |
| | G20-G27 | `prediction_generator.py: error: unrecognized arguments: --survivor-source ... --seal-pool-ledger ...` |
| BEHAVIOUR (2) | G16 | today `consecutive_misses` goes 4 → 5 on `PENDING` (`chapter_13_diagnostics.py:543-546` counts any `exact_hits == 0`) |
| | G18 | `chapter_13_orchestrator.py --help` lists no `--pool-source` |
| PASS (1) | G19 | Step 6 with no new switch equals `fcd2aeb` (true by construction on this tree; the gate is there for the patched tree, and mutants M19/M20 prove it can fail) |

## Dry run against the code agent's tree (in progress, not final)

To find faults in the tests themselves, the gates were run with
`GRADING_CODE_ROOT=/mnt/scratch/tfm_worktrees/sub/20261128-165838-s11a_gradecode` (its files as of
about 17:15-17:40; it was still being edited, nothing there was touched). Two faults in my tests
were found and fixed: G21 crashed on `len(None)` in a message, and G14's key did not allow
set-level `ERROR_MISSING` lines (no `record_sha256`). After the fixes: **34 of 34 gates passed**
on that tree (final run after the mutant run, `data/grading_link_selftest/dry_s11a_final`). That is a check of the tests, not a review or acceptance of that code; the lead's
fresh-copy proof must rerun the file on the final tree.

## Mutant table

Run: `tests/test_grading_link.py --mutants` with `GRADING_CODE_ROOT` = the code agent's tree.
Verdicts: KILLED as defined in deviation 1. On this unpatched tree every mutant gives
"GATE FAILS UNMUTATED" except M19/M20, because 33 gates cannot pass yet.

| Mutant | Kind | Gate | Weaker behaviour | Verdict |
|---|---|---|---|---|
| M01 | WRAP | G01 | PENDING graded as GRADED_MISS | KILLED |
| M02 | WRAP | G02 | ABSTAINED graded as GRADED_MISS | KILLED |
| M03 | WRAP | G03 | baseline from the raw pool length, not distinct k | KILLED |
| M04 | WRAP | G04 | a value outside [0,999] is wrapped into range (value not checked) | KILLED |
| M05 | WRAP | G05 | record_sha256 / pool_sha256 not checked (record re-sealed first) | KILLED |
| M06 | WRAP | G06 | producer rows trusted as an index prefix of the grading version | KILLED |
| M07 | WRAP | G07 | target already in producer history not caught | KILLED |
| M08 | WRAP | G08 | generated_at_utc not checked against published_utc | KILLED |
| M09 | WRAP | G09 | outcome looked up by row index, not (date, session) | KILLED |
| M10 | WRAP | G10 | draw 000 treated as no outcome (miss) | KILLED |
| M11 | WRAP | G11 | near hits (|v - outcome| <= 1) counted as hits | KILLED |
| M12 | WRAP | G12 | hit computed on pool[:-1] (last value dropped) | KILLED |
| M13 | WRAP | G13 | Chapter 13 sealed: ledger read in reverse (latest record wins) | KILLED |
| M14 | WRAP | G14 | Chapter 13 sealed: grade lines appended again on every run | KILLED |
| M15 | WRAP | G15 | Chapter 13 sealed: missing ledger reported as GRADED_MISS | KILLED |
| M16 | WRAP | G16 | consecutive_misses advances on every exact_hits == 0, any state | KILLED |
| M17 | OUT | G17 | Chapter 13 legacy output gains a key | KILLED |
| M18 | WRAP | G18 | orchestrator does not pass --pool-source on | KILLED |
| M19 | OUT | G19 | default Step 6 run gains a key in next_draw_prediction.json | KILLED |
| M20 | OUT | G19 | default Step 6 run also writes a ledger | KILLED |
| M21 | OUT | G20 | sealed record pool not the pool Step 6 voted (rotated by one) | KILLED |
| M22 | OUT | G21 | refused run still appends a record | KILLED |
| M23 | OUT | G22 | second run rewrites the ledger instead of appending | KILLED |
| M24 | OUT | G23 | signal-gate skip writes no abstain record | KILLED |
| M25 | OUT | G24 | sealed record pool differs from H6's (order reversed) | KILLED |
| M26 | IN | G25 | --survivor-source scored ignored: the file goes the intersection path | KILLED |
| M27 | IN | G26 | scored rows vote with the default skip, not the Step 3 rule | KILLED |
| M28 | OUT | G27 | one record for several --seal-k values | KILLED |
| M29 | WRAP | G28 | grade_record turns ERROR_STALE (producer not found) into a grade | KILLED |
| M30 | WRAP | G29 | sealed grading ignores the ledger line's identity: no SUPERSEDED for same arm | KILLED |
| M31 | WRAP | G30 | pool_contract counts near hits (as M11), seen against the landed grader | KILLED |
| M32 | OUT | G31 | Chapter 13 writes a PENDING grade as GRADED_MISS | KILLED |
| M33 | OUT | G32 | Chapter 13 grades a bad ledger line as GRADED_MISS | KILLED |
| M34 | OUT | G33 | prediction_validation without grade_state | KILLED |
| M35 | WRAP | G34 | a target row with no usable draw value is graded as a miss | KILLED (run separately, `--mutants M35`) |

**35 of 35 KILLED, 0 survived.** Before its fix G28's mutant M29 survived (the target sat inside the index prefix); the gate's target was moved, then M29 was killed. Log: `docs/drafts/grading_v1/LOG_GRADING_MUTANTS_DRY_S11A_20261128.txt`.

## Open points for the lead

1. **"Due" targets.** The code agent's draft marks `ERROR_MISSING` only for the latest draw of the
   grading version (`chapter_13_diagnostics.py:192-215` in that tree, `due_targets=[due]`). In G14,
   `(200 evening)` is a new draw in v2 with no record and got no grade line. The plan does not
   settle this. A release of several back draws (owner rule option C) may want every new draw due.
   Owner or lead call; no gate enforces either way.
2. Interface choices in deviations 4-6 hold for that draft today. If the final code changes them,
   the gates fail as INTERFACE, not BEHAVIOUR.
3. Not covered: how WATCHER fills the target (item 6), the grader's later-version flag (plan §3.5,
   not built), Stage A N7 (not in the plan list), the S2.5/S1.5 checks under `scored` (item 4).
4. The attack agent should add source-level mutants of the final code (deviation 1).
5. Runtime: about 5 minutes for all gates on CPU (the Step 6 gates build the H6 fixture once,
   about 10 s, then each CLI run takes 3-10 s); the full mutant run takes much longer because each
   mutant runs its gate in a fresh process.

## sha256

- `tests/test_grading_link.py`: `403b3e164d5db48b6f4349bc77b120e2471fcec779640a586d4b937212441fa2` (1505 lines)
- `docs/drafts/grading_v1/LOG_GRADING_TESTS_UNPATCHED_20261128.txt`: `1f58750fd68600589aee347b5ecb1c73142f12ab662c1cf2999952d6d69ef350` (35 lines)
- `docs/drafts/grading_v1/LOG_GRADING_MUTANTS_DRY_S11A_20261128.txt`: `5be2db064210ed65da92df22a18741fa602dc8932151af8343ece2b787cbea12` (34 lines)

