# Attack s692a on Gemini build g919a: M1 item 5, first package (`utils/dataset_release.py`)

**BREAK: 2, GAP: 5, NIT: 7. Files outside the brief: 0. Ready for Beta: no.**

Both breaks are in the test file. I found no input that lets a reader see a draw after the frontier under its own date.
The fixes are small. Nothing here measures hit rate.

## Prior record

**Searches run** at `b6f5e60`: `grep -rlE -i -- "<term>"` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, terms `g919a`, `dataset_release`, `check_released`, `read_pointer_identity`, `object_pairs_hook|duplicate (JSON )?(name|key)`. Only `check_released` and the last term have hits. I read the file names of those hits, not the texts. I also read the brief r2, `CHECK_s667a.md`, and the named parts of `scripts/stage_release.py`, `scripts/make_run_cut.py`, `scripts/make_loop_workspace.py`, `pool_contract.py` and `miner/dataset_authority.py`.

| Item | Label |
|---|---|
| The rules of the check (what is released, roles, frontier, torn lines) | ALREADY RECORDED (brief r2, "Prior record"; row C25) |
| An old key with a changed value is admitted | ALREADY RECORDED (brief section 6, limits) |
| B1, B2, G1 to G5, N1 to N7 below | NEW |
| CHANGES A RULING | none. G4 would change the brief's parsing rule |

**Not searched:** the ruling file and the rest of `logs/`, REV10, VM101, SER8, the private repository, any real dataset, pointer, draw or ledger file.

## Setup

- HEAD `b6f5e60`, as required. Input checksums: all pass.
- Job limit read from the system: 4 GB. One test process at a time. Nothing was killed for memory.
- Python 3.10.12 of the torch environment. Trees were `git archive HEAD` plus the package. They held no real pointer or record.
- "Tree A" is the package as delivered. "Tree B" has the fixes in `suggested_fix.diff`.

## 1. Scope

| File | Allowed by the brief |
|---|---|
| `utils/dataset_release.py` | yes, section 2 |
| `tests/test_dataset_release.py` | yes, section 2 |
| `docs/drafts/m1_item5_p1_20261223/` (`READY.md`, `run_broken_rules.py`, `broken_rules_results.txt`, `SHA256SUMS`) | yes, "Deliver" |
| `GEMINI_RUN_RULES.md` | not Gemini's. It says the lead supplies it and that it stays out of the package. Do not land it |

- `tracked.diff` is empty, so no tracked file changes. `git apply --check` answers "unrecognized input" (exit 128) on it for that reason only.
- None of the new files exists on HEAD. `git grep dataset_release` over `*.py` and `*.sh` finds nothing at HEAD or at `b11ce2f`.
- The module imports only the standard library and `utils.staged_label`. It uses no network. It opens only the given file and the fixed places under `root`.
- The **test file** does open the real pointer on a live tree. See B2.

## 2. Tests

| Run | Result |
|---|---|
| `tests/test_dataset_release.py`, module absent | red, `No module named 'utils.dataset_release'` (the red-before that Gemini could not show) |
| same, as delivered | **2 failed, 20 passed**, in pytest and script form |
| same, Tree B | 22 passed |
| `tests/test_staged_label_u0.py` | 9 passed |
| `tests/test_staged_label_attack_s526a.py` | 17 passed, 3 expected failures |
| `run_broken_rules.py`, as delivered | exit 2, **no rule was tried** |
| Gemini's 28 rules with my script, fixture fix only | 26 caught, 2 not (R10, R19) |
| My 28 rules (M01 to M28), same tree | 19 caught (M08 by a hang), 9 not |

## Findings

### BREAK

**B1. The delivered test file is red (2 of 22).** `test_no_record_current_admitted_other_version_and_late_key_refused` and `test_refusals_leak_no_secrets_and_module_writes_no_output_or_logs` write an "unreleased" version with the same rows as the current one. Same bytes give the same digest, so the module correctly admits it. The tests are wrong, not the module. Fix: use other rows (`_ROWS_A[:2]`), as in `suggested_fix.diff`.

**B2. One test opens the real pointer, the real version file and the real release record on a live tree.** `test_invalid_role_and_bad_path_or_root_refuse` passes `root=None` as a "bad root". `None` is the valid default: the repository itself. The test passes anyway, because its synthetic file is refused for another reason. The brief forbids this (section 5), and the file's own docstring says it never happens. I proved it with a planted synthetic pointer, version and record: all three were opened (`open_audit_planted.txt`). With `None` skipped, none is touched (`open_audit_after_fix.txt`). Do not run the delivered test file in a live tree before this is fixed.

### GAP

**G1. The broken-rule runner cannot work as delivered, on any machine.**
- It does not copy `prng_registry.py`, which `utils/__init__.py` needs through `utils/prng_encoding.py`. The brief's own copy list has the same hole.
- It then reports the failure as "UNAVAILABLE ... in this python environment", which hides the cause.
- With that file copied and B1 fixed it runs, but reports 20 of 28 caught. Six of the eight "SURVIVED" are false (R08, R09, R12, R14, R20, R23): it looks for `FAILED` lines, and tests that fail in a subtest are not listed that way.
- A rule that makes the suite hang would end the runner with an uncaught timeout. Dropping `O_NONBLOCK` does hang the suite.

**G2. Rules that can be broken with every test still green:**

| Rule | Ids | Why the tests miss it |
|---|---|---|
| Row 4: digest must match the version name | R10, M23 | The altered file is also refused by row 9. A released digest under a wrong name is needed |
| Current version's sha256 is compared | M06 | The altered file is blanks, so it fails as JSON. Valid rows of the same size are needed |
| Current version's row count is compared | M07 | No test |
| Row 9 looks at both the given and the real name | M12, M13 | No link to an unreleased version with old keys |
| Candidate's digest is compared | M10 | No test; row 4 still covers 12 characters of it |
| The closer must end the line; NaN is refused; no root from the environment | M20, M22, M26 | No test |

The module follows all of these today. R19 (empty version file) also survives, but the change has no effect, because the empty case is caught a second time.

**G3. Two checks of the torn-line tests prove nothing.** In `test_release_record_table_rows` the "older" version has the same bytes as the current one, so it is admitted by the pointer and not by its `released` line. M03 (a `released` line grants nothing) leaves that test green. Same fix as B1.

**G4. A damaged record line is accepted when a JSON name appears twice.** `{"phase":"withdrawn", ..., "phase":"released"}` and `"releasing"` then `"released"` both release the version, because Python keeps the last value. The same holds in a pointer. In a dataset row, `{"date":"2040-01-02","session":"evening","draw":777,"date":"2040-01-01","session":"midday"}` is admitted as `old_keys`, although the file's bytes show the late draw. No program on main that I read writes such text, and the brief prescribes plain `json.loads`. So this is a hole in the brief. `scripts/outcome_known_backfill.py:228` already refuses repeated names. Recommendation: do the same here.

**G5. The path is checked and the file opened in two separate steps.** If a link is changed in between, the bytes come from another file. I got a file from the staging folder, with the unseen marker in its name, admitted as `old_keys`, and `real_path` named the wrong file. A file with a late key was still refused, so no draw after the frontier came through. Opening the resolved path instead of the given one closes this case.

### NIT

- **N1.** NaN anywhere in a dataset or pointer refuses the file. The brief asks for plain `json.loads`. If a released version held one, every read would stop.
- **N2.** If `predictions` is a link to nothing, the record counts as missing, not unreadable. That only removes access today, but it would hide a later `withdrawn` line.
- **N3.** The candidate pointer's size, row count and `last_draw` are not compared with the file, and a candidate that is not a dataset is admitted for the grader. The brief asks for no more.
- **N4.** After pickling, as between processes, the error text is doubled. Reason and label survive.
- **N5.** A path object whose `__fspath__` raises something other than the listed errors lets that error through with its text.
- **N6.** An existing file whose name is not UTF-8 is refused as "path is invalid".
- **N7.** `READY.md` names a catching test for R10 and R19. Neither test catches it.

## 3. The release boundary

Full output: `probe_results.txt`. All files synthetic, dates in 2040.

| Attack | Result |
|---|---|
| Key equal to the frontier; same date evening after a midday frontier; next day | admitted; refused; refused |
| Late key first or in the middle; one key twice | refused; admitted (brief: not checked) |
| Nine rows with a missing or wrong-typed key | all refused |
| Unreleased version by name, by plain link, through `..` | refused |
| Staged file directly, by folder link, by hard link with a late key | refused |
| Two record lines for one version, in either order, or `released` twice | released. A `releasing` line never takes a release away |
| `released_utc` in 2099, of the wrong type, or older than the line before | no effect. The module uses no clock; only digest and phase of a line count |
| Line without digest, without schema, empty line, NaN | every read stops |
| Complete `released` line without its newline, or closed as torn | ignored, as the brief says. Once the pointer moves on, that version stays refused |
| Pointer moved back to an older version, no record line | the newer version is refused |
| Candidate for a reader, also with a `releasing` line | refused |
| `released` line for a version the pointer never named | admitted, as the brief says (4.3 point 2) |
| Late draw inside an extra field of an old row; changed value on an old key | admitted. The brief checks keys only |

## 4. Claims in `RESPONSE.txt`

| Claim | Result |
|---|---|
| Only standard library and `staged_label` imported; no tracked file changed | true |
| All 5 checksums OK | true |
| 28 rules, each target text found once; module hash `52863cba...` | true |
| Tests cover sections 4 and 5 | not fully: G2, G3 |
| Synthetic tests only | not on a live tree: B2 |
| Tests could not run because `numpy` was missing | consistent with its log. But `numpy` alone would not have helped: B1 and G1 remain |
| "Run ... `run_broken_rules.py` in the torch environment" | done; it stops with exit 2 (G1) |
| Built on `a544355` | not verifiable from the package. My copy of the brief says `b11ce2f`. No `.py` or `.sh` file differs between `b11ce2f` and HEAD |
| The refused commands and the hook's internal error | not verifiable here |

`READY.md` is open that no test ran. It makes no false claim of a green result.

## Before Beta

1. Fix B1, B2, G1 and G3. `suggested_fix.diff` covers B1, B2 and the missing file of G1. It does not cover G1's result reading or G3.
2. Add the missing tests of G2.
3. Open the resolved path (G5).
4. Lead or owner: decide whether repeated JSON names are refused (G4). I recommend yes.
5. Rerun the tests and the broken-rule runner in the torch environment, and correct `READY.md`.

## Files here

`mutate_s692a.py` with `mutations_fixed_fixtures.txt` (R01 to M07; ends in the M08 hang) and `mutations_fixed_fixtures_part2.txt` (M08 to M28); `probe_s692a.py` with `probe_results.txt`; `open_audit_s692a.py` with `open_audit*.txt`; `gemini_runner_after_two_fixes.txt`; `delivered_tests_first_run.txt`; `suggested_fix.diff`.

Proof and scratch folders: `~/s692a_tree` and `~/s692a_tree2`, both removed.
