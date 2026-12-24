# Read s710a of fix round 2 (s708a), M1 item 5, first package

**Safe to land: yes. Ready for Beta: yes, with the six sentences in section 6.** I found no fault in the changed code. Two of the eight stated limits need new wording. One kind of good record line is now refused; no program on main writes it.

## Prior record

**Searches run** at `665e8b4`: `grep -rlEi -- "<term>"` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`. `TB_RULING_*` also covers `TB_RULING_REQUEST_*`.

| Term | Files with hits |
|---|---|
| `dataset_release` | 0 |
| `s697a\|s700a\|s708a\|s710a\|g919a` | 0 |
| `check_released` | 3 |
| `release_record` | 5 |
| `(duplicate\|repeated\|look-alike) (JSON )?(name\|key)\|object_pairs_hook` | 5 |
| `casefold\|lower-cas` | 1 |
| `zero-width\|homoglyph\|look-alike\|confusable` | 5 |

I read the text around the repeated-name hits (none is about the release record) and the start of row B201. For the other hits I read file names only. I also ran `git grep release_record` over the code and read the writer, `scripts/stage_release.py`, and parts of `pool_contract.py`. In the inputs I read the documents of fix round 2, the module, the three deltas and `ATTACK_s700a.md`.

| Item | Label |
|---|---|
| Look-alike names refused; the other look-alikes still pass | ALREADY RECORDED (`READY_s708a.md`, `BRIEF_CORRECTION.md`; not on main) |
| Good lines with free-form names are refused (section 2) | NEW |
| Seven more rules without a test (section 3) | NEW |
| Limits 6 and 8 are not true as worded; limits 1 and 4 leave something out | NEW |
| CHANGES A RULING | none |

**Not searched:** `logs/` and the ruling file, REV10, the build brief, VM101, SER8, the private repository. No real dataset, pointer, draw or ledger file was opened.

Base: 665e8b4d3be0a844cdf8df8539c74acdbad36d39
Proof and scratch folder: one under `/tmp/s710a_*`, removed.
Nothing here measures hit rate.

## 1. The delta

- The lead checksums and the builder's checksums all pass. `package.diff` applies to HEAD and gives the same three files. The three delta files hold every changed line.
- **It is the only change in behaviour.** With comments and docstrings removed, one of the module's 56 top-level code units differs: `_reject_repeated_names`.
- 200,000 random objects went through both versions. They differ only on look-alike names. Nothing refused before is accepted now, and accepted objects are identical (`probe_results.txt`, part 2).

| Test run (one test process at a time) | Result |
|---|---|
| Fixed test file, pytest and script form | 39 passed in both |
| `test_staged_label_u0.py` | 9 passed |
| `test_staged_label_attack_s526a.py` | 17 passed, 3 expected failures |

The last file first gave one failure in my small scratch tree, which lacked most of the repository. In a full HEAD tree it passes with and without the new module. Both runs are in `test_runs.txt`. Nothing was killed for memory, and Gemini's delivered test file was not run.

## 2. Can a good line now be refused?

**Not one that a program on main writes.** Made-up lines with the field names of `stage_release.py` are admitted: normal, recovered, and with seal-damaged keys. None of the 72 names in that writer, and in the functions it copies from, match each other after lower-casing and trimming.

**One kind of good line is refused: free-form names inside a note.** All of these were accepted before:

- environment variables: `http_proxy` and `HTTP_PROXY`
- file names: `README` and `readme`
- command options: `-n` and `-N`
- formula names: `m` and `M`

This also holds for a line under another schema, and one such line stops every read. In 20,974 dict literals of the tracked Python code, one has such a pair (`M_i`, `m_i`), in a test that has nothing to do with the record.

## 3. The tests

- **The 14 rules of the last attack: 14 of 14 go red,** each in a test meant for it. All 92 of the builder's rules go red. Of the last attack's other rules, only the five already stated stay green; A24 to A26 no longer apply because their line is gone.
- **Yes, tests can still be green with a rule broken.** I tried 18 further breaks. Nine were caught. Two (S05, S06) stay green but only make the module refuse more. These seven change the answer and stay green; the module follows all seven rules today:

| Id | Broken rule that no test notices | Effect when broken |
|---|---|---|
| S09 | Look-alike names are found also when other names stand between them | line accepted, version released |
| S10 | A NUL inside a name counts as a space | line accepted |
| S13 | `real_path` of a **candidate** names the resolved file | the link is named |
| S14 | Rows after the first 10,000 are checked | late key admitted |
| S15 | A bad key in a **middle** row refuses the file | file admitted |
| S17 | A phase that is a **number** is damaged | line ignored |
| S18 | A `releasing` line of **another** file takes no release away | older release lost |

S18 matters most: in normal use a `releasing` line of the next version follows each release. Evidence: `break_rules_results.txt`, `green_breaks_results.txt`.

## 4. The eight stated limits

| # | True as worded? | Evidence |
|---|---|---|
| 1 | Yes, but it leaves out look-alikes: a row with `"Date"` late and `"date"` old is admitted | `probe_results.txt`, part 4 |
| 2 | Yes. See section 5 | part 3 |
| 3 | Yes. One swap and back is refused. A second folder swap at the right moment gets a staged file with old keys admitted; one with a late key is still refused | `limit3_swap.txt` |
| 4 | Yes, but it names only `stat`. The seal also does not see `readlink`, `utime`, `rename`, `unlink` or a child process | `limit4_seal.txt` |
| 5 | Yes. Added tests that use `getattr`, `import *` or a private helper all escape; a direct call is caught | TS0 to TS3 |
| 6 | **No.** The five are right, but they are not all: section 3 adds seven | `break_rules_results.txt` |
| 7 | Yes. As root of a user namespace: 38 passed, 1 skipped | `test_runs.txt` |
| 8 | **No.** Another game's file is refused only when it has a date after the frontier or lacks a valid date and session. With old dates it is admitted as `old_keys`. The second half is true: a `bootstrap`, `pending_root`, `root` or `withdrawn` line stops every read | part 5 |

## 5. Look-alike names that still pass

Each line said `withdrawn` under the name below and `released` under `phase`. Each one **still releases the version**:

- zero-width space (at the end or inside), byte order mark, soft hyphen
- inner space, inner NUL, control character, backspace
- Cyrillic a, full-width p, long s, combining accent
- another word (`status`), or `phase` inside a nested object

The name alone releases nothing: `phase` plus a zero-width space, without a real `phase`, is refused.

**My recommendation: keep it as a limit.** The one writer uses fixed plain names, and a list of look-alike characters is never complete. The rule that would close it is "refuse any name this module does not know". Its cost: each new field in the writer stops every read until the module knows it.

## 6. Sentences for the request to Beta

1. **Question, refuse or limit:** "A record line that says `withdrawn` under a name that only looks like `phase` (a zero-width space, an inner space, a Cyrillic or full-width letter) and `released` under the real `phase` still releases the version, because names the module does not know are ignored. No program writes such a line. Should the module refuse every unknown name in a line of its own schema, or is this an accepted limit?"
2. **False refusals:** "A record line is also refused, and stops every read, when a note in it holds free-form names that differ only in case or surrounding white space, such as `http_proxy` and `HTTP_PROXY` or `README` and `readme`, also under another schema. No program on main writes such a line; a future writer must not put free-form names into this file."
3. **Replaces limit 6:** "At least twelve rules the module follows have no test: A19, A21, A22, A30 and A34 of attack s700a, and S09, S10, S13, S14, S15, S17 and S18 of read s710a."
4. **Replaces the first half of limit 8:** "Another game's file is refused when it holds a date after the frontier or a row without a valid date and session; with old dates only, it is admitted as `old_keys`."
5. **Adds to limit 4:** "The seal in the tests also does not see `readlink`, `utime`, `rename`, `unlink` or the start of a child process."
6. **Adds to limit 1:** "Look-alike names in a dataset row or a pointer are ignored, so a row with a late `Date` and an old `date` is admitted as `old_keys`."

## 7. Does the fixed test file open anything planted?

**No.** I planted a made-up current and candidate pointer, two versions, `daily3.json`, a release record and a staged file in the scratch tree, and traced every file-name call (`open_audit.txt`, with the last attack's script).

| Run | Planted files opened | Touched in any other way |
|---|---|---|
| pytest, from the tree | 0 | looked up by name (`stat`) while pytest starts and collects |
| script form | 0 | no |
| pytest, started from `/` | 0 | no |
| Control: a direct call of the module | 4 | yes, so the method sees such opens |

There were no network connections. The tests also open Python's own files, source files of the tree and nameless temporary files in `/tmp`.

## Files here

- `probe_s710a.py`, `probe_results.txt`: sections 1, 2, 4 and 5
- `break_rules_s710a.py`, `break_rules_results.txt`: all broken rules (B the builder's, A the last attack's, S and TS mine)
- `green_breaks_s710a.py`, `green_breaks_results.txt`: what the green breaks change; the writer's 72 names
- `seal_events_s710a.py`, `limit4_seal.txt`, `limit3_swap.txt`, `test_runs.txt`, `open_audit.txt`
