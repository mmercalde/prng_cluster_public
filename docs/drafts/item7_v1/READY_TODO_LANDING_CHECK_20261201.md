# READY: landing check for the to-do list (2026-12-01)

Team Alpha build agent, worktree `20261201-100356-s34b_todocheck`, at `32335aa`. CPU only. No GPU, ssh, network,
commit or push. No tracked file was edited; `docs/TODO_CONSOLIDATED.md` is unchanged (reason in §4).

## Prior record

**Searches run** (worktree at `32335aa`; `/bin/grep` so `.json` is not skipped):

```
/bin/grep -rlis -E 'todo_landing|landing check|todo.*(lint|check)' \
  docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* \
  docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/ docs/drafts/item7_v1/ scripts/ tests/
/bin/grep -rnis -E 'todo_landing|landing check' docs scripts tests
ls /home/michael/distributed_prng_analysis/logs/e2e_session/ | grep -i -E 'todo|landing'
```

**Documents found that decide, authorise, schedule or record the subject:**

- `logs/e2e_session/OWNER_RULING_todo_landing_check_and_dupes_20261201.txt` (main tree, git-ignored): the owner
  chose "Landing check for the todo list" over a weekly re-check agent and a standing yes for to-do-only commits;
  those two were not taken up and are not ruled.
- `logs/e2e_session/OWNER_RULING_todo_bring_current_20261201.txt` and
  `docs/drafts/item7_v1/TODO_BRING_CURRENT_REPORT_20261201.md`: the bring-current pass that set the currency line
  to `62b3ad7`, which this check now tests (C4).
- `docs/TODO_CONSOLIDATED.md` §0, item 6 row (line 55): the PARTLY LANDED status and "Lane 3 ... is NOT BUILT", the
  case C5 is built against.
- The other hits are "post-landing check" / "four-field landing check" in unrelated work (registry repair, LL-6,
  Step 0 repair, Ch14 closing notes). Read in context; none concerns the to-do file.

**Labels for the items this document raises:**

| Item | Label |
|---|---|
| `scripts/todo_landing_check.py` and its tests | NEW (authorised by the 10:02 ruling above) |
| C5 hit on §0 item 3 row (line 38) | NEW, a check result; judged not a defect in the row (§4) |
| Root-level files count as code for C1 (would have tripped on `32335aa`) | NEW, a design consequence of the brief (§4) |
| Weekly re-check agent; standing yes for to-do-only commits | ALREADY RECORDED as not ruled (ruling file above); not built here |

**Not searched:** the host, ser8 archives, the private repository, project files not in the repository, other
agents' worktrees. `logs/e2e_session/` was listed by name and two files read; it was not searched in full.

## 1. What was built

- `scripts/todo_landing_check.py` (standard library, Python 3.10; sha256
  `4ba48f0d79055cb616c5914970268890745ee96aa294fb3320742d3d5e8cf090`). Run from the repo root. Compares the working
  tree with `--base` (default `HEAD`). Exit 0 pass, 1 findings (one `FAIL ...` line each), 2 usage error. Lines
  starting `NOTE` are information, not failures.
- `tests/test_todo_landing_check.py` (sha256 `dcd584ef299128172502af7f2e94e527f085ed1cafe11db50d3e0b40ff58abcc`).
  22 gates, each building a small git repo in a temp dir with a to-do file in the real format (title, currency
  line, `## 0.` to `## 7.`, the §0 four-column table, a §3 five-column table with a `[bracket note]` first cell).
  Runs under pytest (22 gate tests + 1 mutant test) and as a plain script. Gates and mutants run side by side on
  all cores. Temp dirs are removed.

Parser, matched to the real file: a table is a run of lines starting `|`; the first is the header, the `|---|`
line is skipped, the rest are rows. The section is the last `## N.` heading. A row's status is its `Status` cell
(§0); in tables without one (§2-§4) it is the leading `[...]` note of the first cell, which is where the real file
writes "NOT BUILT at `62b3ad7`". On the real file at `HEAD`: 329 rows, 25 in §0.

What each check does:

| Check | Rule as built |
|---|---|
| C1 | `git diff --name-only <base>` (working tree and index against base; staged new files count). Any path outside `docs/`, `logs/`, `tests/fixtures/` needs `docs/TODO_CONSOLIDATED.md` in the same list. Override `--no-todo-change-reason TEXT`: if TEXT is a file (the commit plan), its contents are the reason; the reason is printed and C1 passes. `--include-untracked` also counts untracked, not-ignored files (off by default). |
| C2 | Any table row in any section matching "this commit" (case-insensitive). If the row's exact text is not a row of the base file, it is the landing itself: `NOTE ... hash to fill in after landing`. Otherwise FAIL. Prose lines are not rows (the real file says "at this commit" twice in prose, lines 9 and 526; not flagged). |
| C3 | §0 rows only. A backticked 7-40 lowercase-hex string after `LANDED`, `landed`, `commit` or `at`, and any further backticked hashes chained after it with `,` or `and` (`LANDED `43caf0b`, `a85adb1``). Each must pass `git cat-file -e <h>^{commit}`. |
| C4 | First 30 lines must hold `Brought current <date> at `<hash>``; the hash resolves, is an ancestor of `--base` (`git merge-base --is-ancestor`) and is at most `--max-behind` (default 15) commits back (`git rev-list --count h..base`). |
| C5 | §0 rows whose status, with `**` removed, starts with `LANDED`, whose `What` cell splits on `;` into 2+ non-empty parts, and whose row text contains `NOT BUILT` or `not built`: FAIL. `PARTLY LANDED` does not start with `LANDED`, so it passes. |
| C6 | Rows whose status contains `NOT BUILT` or `NOT STARTED`. The row is split into sentences (". " and cell borders). A backticked `.py`/`.sh` path in a sentence that also has an absence word (new, absent, not built, not started, missing, owed, not landed, unlanded, does not exist, to be written, ...) must not exist in the working tree (exact path; for a bare file name, any tracked or untracked file with that name). A path cited with line numbers (`x.py:34-36`) is taken as described as existing and skipped. |

## 2. Gates and mutants

Run: `python3 tests/test_todo_landing_check.py` → `gates: 22/22 pass`, `mutants: 14/14 killed`, 5.6 s wall.
`python3 -m pytest -q tests/test_todo_landing_check.py` → `23 passed in 7.61s`.

Gates (all PASS on the real script):

| Gate | Check | What it proves |
|---|---|---|
| `clean_passes` | all | clean fixture exits 0 |
| `c1_code_without_todo_red` | C1 | code changed, to-do not: exit 1, names the file |
| `c1_code_with_other_doc_only_red` | C1 | code + another doc changed, to-do not: still red |
| `c1_code_with_todo_green` | C1 | code + to-do changed: no C1 |
| `c1_doc_and_fixture_only_green` | C1 | `docs/`, `tests/fixtures/`, `logs/` only: pass |
| `c1_override_green` | C1 | reason as text and as a plan file: printed, pass |
| `c1_staged_new_file_red` | C1 | a staged new `scripts/new.py` counts |
| `c1_base_flag` | C1 | after the landing commit, `--base HEAD~1` sees the code change |
| `c2_old_row_this_commit_red` | C2 | committed row says "this commit": red, right line |
| `c2_landing_row_listed_green` | C2 | changed row says "This Commit": pass, listed "hash to fill in after landing" |
| `c3_unresolved_hash_red` | C3 | `landed at `deadbee``: red |
| `c3_chained_hash_red` | C3 | second hash in `LANDED `good`, `abcdef1``: red |
| `c3_scope_green` | C3 | hash not after a keyword, or outside §0: not checked |
| `c4_missing_line_red` | C4 | no currency line: red |
| `c4_unresolved_red` | C4 | currency hash does not resolve: red |
| `c4_not_ancestor_red` | C4 | currency hash is a parentless commit off the branch: red |
| `c4_behind_boundary` | C4 | 3 behind: `--max-behind 3` pass, `2` red, default pass |
| `c5_landed_multipart_not_built_red` | C5 | `**LANDED**`, "Loop; lane 3", "NOT BUILT": red |
| `c5_partly_and_single_green` | C5 | PARTLY LANDED, or a one-part What: pass |
| `c6_new_file_now_exists_red` | C6 | §0 NOT BUILT row, "new `tools/new_tool.py`", file created: red |
| `c6_section3_bare_name_red` | C6 | §3 `[NOT BUILT ...]` note, bare `proposer.py`, file at `selfplay/proposer.py`: red |
| `c6_cited_lines_green` | C6 | NOT STARTED row cites `app.py:1-2` next to "not built": pass |

Mutants (each applied once to a copy of the script; all 22 gates run against the copy):

| Mutant | Change | Result | Killed by |
|---|---|---|---|
| M-C1-off | C1 not called | KILLED | 5 C1 gates |
| M-C1-any-doc | any `docs/` change satisfies C1 | KILLED | `c1_code_with_other_doc_only_red` |
| M-C2-off | C2 not called | KILLED | both C2 gates |
| M-C2-all-landing | every row treated as changed by the landing | KILLED | `c2_old_row_this_commit_red` |
| M-C3-off | C3 not called | KILLED | `c3_unresolved_hash_red`, `c3_chained_hash_red` |
| M-C3-first-hash-only | only the first hash after a keyword | KILLED | `c3_chained_hash_red` |
| M-C4-off | C4 not called | KILLED | all 4 C4 gates |
| M-C4-boundary | `>` becomes `>=` | KILLED | `c4_behind_boundary` |
| M-C4-no-ancestor | ancestor test removed | KILLED | `c4_not_ancestor_red` |
| M-C5-off | C5 not called | KILLED | `c5_landed_multipart_not_built_red` |
| M-C5-two-parts-ok | needs 3+ parts | KILLED | `c5_landed_multipart_not_built_red` |
| M-C6-off | C6 not called | KILLED | both C6 red gates |
| M-C6-ignore-cited-lines | `x.py:NN` no longer skipped | KILLED | `c6_cited_lines_green` |
| M-C6-exact-path-only | bare file names not searched by name | KILLED | `c6_section3_bare_name_red` |

The "off" mutants are the "red without the check" proof for each of C1-C6.

## 3. Findings on the real file at `HEAD` (`32335aa`)

`python3 scripts/todo_landing_check.py` → exit 1, one finding, printed in full:

```
FAIL C5 line 38: status LANDED, 'What' names 2 parts, and the row says not built; use PARTLY LANDED or split the row
todo landing check: 1 finding(s) against base HEAD
```

What the other checks saw on the real file:

- C1: working tree equals `HEAD`; nothing to check.
- C2: no row says "this commit" (two prose lines do; not rows).
- C3: 15 distinct landing hashes in §0 (`43caf0b`, `a85adb1`, `8128dcb`, `689bc2b`, `14815a7`, `2b03fe8`, `5c0e8d2`,
  `fcd2aeb`, `435a46b`, `4135951`, `e29271d`, `883f39d`, `d1dfa3f`, `2eb65de`, `62b3ad7`); all resolve.
- C4: `62b3ad7` is an ancestor of `HEAD`, 2 commits back (limit 15). With `--max-behind 1` it is reported.
- C6: rows in scope are lines 45, 55, 57, 58, 59 (§0) and 186, 187, 243, 300 (§3). Two paths qualified for the
  absence test: `scripts/stage_release.py:34-36` (line 59, cited with lines, skipped) and `selfplay_proposer.py`
  (line 186, "NOT BUILT at `62b3ad7`"); it does not exist anywhere in the tree. No finding.

## 4. The C5 finding, and what was not edited

Line 38 is the §0 item 3 row. `What`: "Selfplay trains the NN (lane 1). Lane 3 (LL-12, LL-13, LL-14, CD-17) moved
to item 6; the NN is judged by item 7" (two `;` parts). Status: "LANDED `5c0e8d2`. ... Lane 3 is not built at
`62b3ad7` (item 6 row)".

Measured fact: the row meets the C5 rule exactly as specified. Read against the record, the LANDED status is right:
`OWNER_RULING_item3_scope_20261127.txt` decision 1 sets "Item 3 = lane 1 of origin/selfplay-nn only" and moves lane 3
to item 6. The `;` parts are "lane 3 moved to item 6" and "the NN is judged by item 7", which are not parts of item 3
still owed. So I do not count it a defect in the to-do file, and `docs/TODO_CONSOLIDATED.md` was **not edited**.

Consequence for the lead: as built, the check exits 1 on the current file, so the next landing will stop on this row
until one of these is chosen (the lead's or owner's call; I did not choose):
1. Reword the item 3 `What` cell so it names one part (for example "Selfplay trains the NN (lane 1). Lane 3 ... moved
   to item 6. The NN is judged by item 7"), a to-do-only edit at the next landing.
2. Keep the row and change the rule (for example, C5 ignores parts that say "moved to"). Not built: the brief fixed
   the rule, and loosening it is how the item 6 mistake would get through.

A second consequence of the brief's path rule: root-level files (`*.md` at the repo root) count as code for C1.
`python3 scripts/todo_landing_check.py --base HEAD~1` reports C1 on `32335aa` (the removal of the three root
`READY_ITEM6_*` files), plus the C5 line above. Under the check, that landing would have needed
`--no-todo-change-reason`. Stated as fact, no change made.

## 5. How the lead runs it at a landing

Before committing, with the landing staged or in the working tree, from the repo root:

```
python3 scripts/todo_landing_check.py
```

If the landing is already committed locally, name the commit it sits on: `--base HEAD~1` (or the main commit
before a multi-commit landing). With no to-do change on purpose:
`--no-todo-change-reason "<why>"` or `--no-todo-change-reason <commit-plan-file>`. Any `NOTE ... hash to fill in
after landing` line is a row to update with the real hash in the next to-do edit. To run the tests:
`python3 tests/test_todo_landing_check.py`.

## 6. Limits (what it cannot catch)

- It reads text, not meaning. A row marked LANDED whose `What` names several parts joined by commas or "and"
  instead of `;` passes C5 (the §0 "— / 4b" row, K1/K2/K5, is written that way and mentions "NOT BUILT: K4..."; it
  passes). A LANDED row that leaves out "not built" for an unbuilt part passes. Nothing checks that a status is true.
- C1 only asks that the to-do file changed, not that the right row changed or that the change is correct. Untracked
  files are not counted unless `--include-untracked`, so an unstaged new file is missed by default.
- C2 compares exact row text; any edit to a stale "this commit" row makes it look like part of the landing.
- C3 checks only that a hash is a commit somewhere in the local object store, not that it is on `main`, nor that it
  is the commit that landed the thing described. Hashes after other words ("on", "Driver exists (...)") and
  uppercase hex are not checked; nor are hashes outside §0.
- C4 allows 15 commits of drift; a to-do file can be stale within that. The currency line must be in the first 30
  lines.
- C6 depends on the absence word list and sentence splitting, and treats a path cited with line numbers as
  existing. Only `.py` and `.sh` are checked. In tables without a Status column only the leading `[...]` note counts
  as status.
- It does not check sections 1 counts, ruling-file names, or that a cited `logs/e2e_session/` file exists (git-ignored).

## 7. Not done

No commit, push, GPU, ssh or network. No tracked file edited. The check is not wired into any landing script or
hook; that is the lead's.
