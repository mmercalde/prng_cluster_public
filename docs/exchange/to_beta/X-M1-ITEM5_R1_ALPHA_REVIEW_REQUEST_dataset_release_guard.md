# X-M1-ITEM5 R1: Alpha review request. CODE review before commit (M1 item 5, first package: the release check for dataset files, `utils/dataset_release.py`, after fix round 2 of 2)

Drafted by s712a, 2026-12-23. Nothing in this request measures hit rate, and nothing here is judged by whether a seed is found.

## Prior record

**Searches run** (s712a, at `665e8b4`). Command: `grep -rlEi -- "<term>" S`, with S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`. `TB_RULING_*` also covers `TB_RULING_REQUEST_*`.

| Term | Files | What the hits are |
|---|---|---|
| `dataset_release` | 0 | |
| `read_pointer_identity` | 0 | |
| `g919a\|s692a\|s697a\|s700a\|s708a\|s710a\|s712a` | 0 | |
| `http_proxy` | 0 | |
| `M1-ITEM5\|M1 item 5` | 1 | the to-do list, where it matches "M1 item 51", another subject. This thread is new |
| `check_released` | 3 | row B201 of the to-do list; the requests X-U0-LABEL R1 and X-6P2-SCRAPER R2 |
| `release_record` | 5 | the to-do list, three requests to Beta, one Gemini review. File names only |
| `(duplicate\|repeated\|look-alike) (JSON )?(name\|key)\|object_pairs_hook` | 5 | the to-do list and four Beta reviews. None is about the release record |
| `zero-width\|homoglyph\|look-alike\|confusable` | 5 | requests of two B123 threads. File names only |
| `casefold\|lower-cas` | 1 | X-U5A-VERIFIER-OUTPUT R1. File name only |

Also `git grep -n dataset_release -- '*.py' '*.sh'`: no hit. **No program on main calls this module.**

**What already records the subject**

- `docs/TODO_CONSOLIDATED.md:473`, row B201: "Left of U0: the release check `check_released`; every caller ...".
- `docs/exchange/to_beta/X-6P2-SCRAPER_R2_ALPHA_REVIEW_REQUEST_rev7.md:131`: `check_released` inside the resolver, "route A, decided by the owner 2026-12-10". Files of other games are scoped out there.
- `docs/exchange/from_beta/X-6P2-SCRAPER_R2_BETA_REVIEW.md:65` and `X-6P2-SCRAPER_R3_BETA_REVIEW.md:99`: your earlier points on person-made roots. An old-key root copied to an ordinary name passes the content rule. Roots are not in this package.
- `docs/exchange/from_beta/X-NOTICE-WRITER_R1_BETA_REVIEW.md:68`: Python keeps the last value of a repeated name (another module).

**Rulings.** The text is taken from the job briefs and from `R/fix1/BRIEF_CORRECTION.md` and `R/fix2/BRIEF_CORRECTION.md`. I did not see the ruling file.

- Advisor, 2026-12-23 4:17 PM: "Repeated names in a record line: refused (a line that says both withdrawn and released is damaged); the brief's parsing rule is corrected in the same round and the change is named in the request to Beta."
- Advisor, 2026-12-23 5:17 PM: "Item 5 gap 2: refuse". Names that differ only in case or surrounding white space count as repeated.
- Advisor, 2026-12-23 (from the brief of this job, not word for word): two fix rounds are done, so nothing more is fixed; what the last read found goes to Beta as stated limits with evidence.

| Item | Label |
|---|---|
| The release check, its roles, the frontier, the record | ALREADY RECORDED (row B201; X-6P2-SCRAPER R2 Q6) |
| A record line with a repeated name, or with names that differ only in case or surrounding white space, is refused | ALREADY RECORDED (the two advisor rulings above). It changes the build brief: see "The changed rule" |
| Limits 1 to 8 | ALREADY RECORDED in the records of the clone, not on main. NEW to Beta |
| Limit 9 (good lines refused), limit 2 (names still told apart), the seven rules without a test | ALREADY RECORDED in `R/read/READ_s710a.md`, not on main. NEW to Beta. Open: Q1 to Q3 |
| CHANGES A RULING | none |

**Not searched:** `logs/` and the owner's ruling file, VM101, SER8, the private repository, REV10 and the build brief (`GEMINI_BUILD_BRIEF_item5_r2.md`). The brief is not in the clone either; the records quote parts of it. No real dataset, pointer, draw or ledger file was opened.

## Request

- **Review class: BEFORE COMMIT.** The module will decide which dataset bytes a program may read.
- **Allowed answers:** `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL` and one sentence why) · `SUGGESTION` · `NEEDS EVIDENCE`.
- **Base commit:** `665e8b4d3be0a844cdf8df8539c74acdbad36d39`.
- **Where to read:** `~/tfm_worktrees/i5-beta-r1-20261223` on VM101. HEAD is the base, there is no remote, and the package is applied and not committed. Records are under `docs/drafts/m1_item5_beta_r1_20261223/`, written `R/` below.
- **Boundary:** write nothing except your review file. Run tests only in a scratch tree under `/tmp`, made with `git archive HEAD` plus the module and the test file, holding only made-up files. Open no real dataset, pointer, draw or record file. Start no pipeline step.
- **Gemini's first test file is not in the clone, on purpose.** It opened the real pointer, version file and record when run in a live tree (B2 of the first attack). Only the fixed file is here.

**Who built and who fixed.** Gemini built it (run g919a). A Claude agent fixed it in two rounds (s697a, s708a), so the final code is not Gemini's alone. The landing record will say so. Other Claude agents, which wrote none of it, attacked and read it (s692a, s700a, s710a).

### The package

All three files are new; no tracked file changes. The module and the test file are to land. The runner is in the package for review; by the build brief it does not land.

| File | Lines | sha256 |
|---|---|---|
| `utils/dataset_release.py` | 671 | `0bdba7f79c7f71c4ebbed56cd8295013e401efd388b2fe0fc21e855208668152` |
| `tests/test_dataset_release.py` | 1539 | `a8a77e04cd85372402860bcb171105d4a4532434a4e56218684204a70bce5d9b` |
| `docs/drafts/m1_item5_p1_20261223/run_broken_rules.py` | 746 | `4b65b73265987a713971ac71eea9ec08e3247f6159dcd334cb9c6baa60775ee5` |

### The records

These are the ones to read. Each folder's `SHA256SUMS` covers its other files.

| File | Lines | sha256 |
|---|---|---|
| `R/fix2/package.diff` | 2974 | `84fd49c95534ccba23e82464461628b3d3976a6b59a6bc9d94e1582017642d25` |
| `R/fix2/READY_s708a.md` | 91 | `37bafc4c66d55dc8f8885460c462d260e0c95f7e14c7f9ba1ad37bda264d456d` |
| `R/fix2/DELTA_FOR_ATTACK.md` | 45 | `792e102309ea59d03118dfd16d77931ecb7cc1068aa0be876421494fc8255642` |
| `R/fix2/BRIEF_CORRECTION.md` | 11 | `977a06575806be7639614c7acc0fb995e369826631bfe54df2737120ecbacdff` |
| `R/fix2/limits_evidence.txt` | 14 | `4456cfd99bd9663f43f852023224b36c3031740c0475fdf6d13aa6983d65f199` |
| `R/fix2/broken_rules_results.txt` | 106 | `88c3c5b73c99ecc570ed9ec99ac2829e6964b1fbe36370749ff0cf32ea8fbcf5` |
| `R/fix2/test_runs.txt` | 24 | `453ea7763a2dc3ba42222d33528d82c4f996f00ebf582a5a96db10ff6ff88b90` |
| `R/fix2/SHA256SUMS` | 18 | `d384778db83cacc5a8cb62ea009b88c692317aab2bb4b7cd47a09d7a3750e32e` |
| `R/read/READ_s710a.md` | 132 | `e741195853d677327ebb8d01ddbcf4dea3e91383f7907f1bcdc33d18ffa8cb07` |
| `R/read/probe_results.txt` | 47 | `bc3ddac97d8e50435ff51f86469c986a2f9510cd8e2a36c2e02eb52f6c53463d` |
| `R/read/break_rules_results.txt` | 143 | `aa2c47f13c1e081a679a4d394842ff798ded1d4ccb201cb613e90afeb1585ee1` |
| `R/read/green_breaks_results.txt` | 28 | `199e7e8f3ed5769ea7695f56401694e770b53e28a9c4c028d824fbe2f6435dba` |
| `R/read/limit3_swap.txt` | 7 | `f5ea169a11c3e0a7bc1edb5e5ecaa613c9c0f93641f283d3e7d4304ba5351640` |
| `R/read/limit4_seal.txt` | 9 | `876893931534a6b4270c7c2d232efc2687bb3f94ac8a3ef9e8d4d0a37e841f4c` |
| `R/read/test_runs.txt` | 26 | `3d9bc8cee7a9079650abea85aa819ab988418eb564ef8c115ac6afc1f832f7ed` |
| `R/read/open_audit.txt` | 97 | `8ca78f9bfd3753d12ad8e5650293d7002d384a8d5e272793243dec765063a4eb` |
| `R/read/SHA256SUMS` | 12 | `8143b5c0194c4a7685e49e5076959cdb7ccfe435753698cda695fb5a9a1217b3` |
| `R/attack2/ATTACK_s700a.md` | 126 | `bfe9ae734c905588d18c67207e1ced5405fa75785e1275fda25062c40c4fb6e8` |
| `R/attack2/SHA256SUMS` | 10 | `aafcff6db2d9b7813c8e288846e18499a2e597d3f5a8a1aa332879f894273f73` |
| `R/fix1/READY.md` | 68 | `569e85ab093cc5e5b91d446da8d0419080d5e2232048cb0d179fb4ab4e25e4d1` |
| `R/fix1/CHANGES.md` | 17 | `d1350ac76887e6d2e04ef7a751e19238af25834b474561196be381811ede5a5b` |
| `R/fix1/BRIEF_CORRECTION.md` | 17 | `b2cce3324a0bccac57a36537faacf1be4664ae4f9aecf7d29ff0bd6bf0a62b77` |
| `R/fix1/SHA256SUMS` | 16 | `c9630d68d9abf17572e3fed94df1a7eaf9b9436c78372d0289fc322d373e92aa` |
| `R/attack1/ATTACK_s692a.md` | 148 | `e8668ea1e203e505de1a9f7f6e28201694c42037be6236b81dd0e593f0c4a5e7` |
| `R/attack1/SHA256SUMS` | 13 | `71423c1466dbfc0b12e9771af614010e1cb18ec12973bf3cd8b9a2d9a2af13bf` |

## What the module does

N = `utils/dataset_release.py`. It uses the standard library and `utils/staged_label.py` only.

| Step of `check_released` (N:539) | Rule |
|---|---|
| Role | `reader`, `grader` or `release`; anything else is refused |
| Place and name | A file in `data/dataset_staging`, or with `CONTAINS_UNSEEN` in its given or real name, is refused before it is opened |
| Open | Opened once. The path is resolved before and after the open, and the open file must be the one checked (N:236) |
| Version name | A file with a version name must have the digest its name gives |
| Current version | The current pointer and its file must agree in size, sha256 and row count, else every read stops. The latest date and session in that file's rows is the frontier |
| Release record | `predictions/release_record.jsonl` (N:403). A missing record is allowed. One damaged closed line stops every read |
| Admitted as `released` | The current version, or a file whose sha256 has a `released` line |
| Admitted as `candidate` | The candidate version, for `grader` and `release` only |
| Any other version file | Refused |
| Admitted as `old_keys` | An ordinary file whose rows all have a valid date and session at or before the frontier |

`read_pointer_identity` (N:318) reads a pointer without opening the version it names.

### The changed rule

The build brief said that a closed record line which is not ASCII JSON, not an object or nested too deep cannot be read. It was silent on repeated names, and Python keeps the last value, so `"phase":"withdrawn"` followed by `"phase":"released"` released the version. **The brief's parsing rule was corrected after the build:** a closed line is also damaged, and stops every read, when one object in it gives a name twice, at any depth and under any schema. Names are compared after lower-casing and removing surrounding white space; a NUL counts as white space (N:204-209). Counting NUL that way was the fixer's reading, not part of the ruling. A last line without its newline, and a line closed with `#TORN-TAIL-CLOSED`, are still ignored.

## The rounds

| Step | Verdict line or result | What was done |
|---|---|---|
| Build, g919a (Gemini) | No test had run: its Python had no numpy | Module, tests, runner with 28 rules |
| Attack 1, s692a | "BREAK: 2, GAP: 5, NIT: 7. Files outside the brief: 0. Ready for Beta: no." | Both breaks were in the test file: two red tests, and one test that opened the real pointer |
| Fix round 1, s697a (Claude) | 32 tests passed; 67 of 67 broken rules caught | B1, B2 and G1 to G5 fixed: calls sealed in the tests, runner repaired, missing tests added, exact repeated names refused, the path checked again after the open. N1 to N6 left; N7 corrected |
| Attack 2, s700a | "BREAK: 0, GAP: 3, NIT: 5. Opens outside its temp folder: none of the planted files (pointer, version, record, staged). Ready for Beta: yes, with the three gaps fixed or named in the request." | 14 effective rules without a test, look-alike names, one untrue sentence in the module's text |
| Fix round 2, s708a (Claude, the last) | 39 tests passed; 92 of 92 broken rules caught | The three gaps, N1, N2 and N4 fixed; N3 in part (limit 6); N5 stated (limit 5) |
| Read, s710a | "Safe to land: yes. Ready for Beta: yes, with the six sentences in section 6." | Nothing changed after it. Its six sentences are in the limits below |

## Evidence

| Run on the package | Result | Who |
|---|---|---|
| `tests/test_dataset_release.py`, pytest and script form | 39 passed, 0 failed, in both | s708a, s710a, s712a |
| `tests/test_staged_label_u0.py` | 9 passed | the same three |
| `tests/test_staged_label_attack_s526a.py` | 17 passed, 3 expected failures. One failure in s710a's first tree, which lacked most of the repository; green in a full tree | the same three |
| New tests on the module of fix round 1 | 10 subtests fail, all in the look-alike test | s708a |
| The runner: each of 92 rules broken in turn | 92 caught | s708a; s710a with its own script |
| 200,000 random objects, module of round 1 against round 2 | They differ only on look-alike names; nothing refused before is accepted now | s710a |
| Every file-name call traced, with planted made-up pointers, versions, record and staged file | No planted file opened by the tests. The control run opened four, so the method sees such opens | s710a |

## Stated limits

The wording is copied by script from `READY_s708a.md` ("Stated limits") and from the read (`READ_s710a.md`, section 6). Limit 6 and the first half of limit 8 were not true as first worded; the read's sentences replace them. **Limits 2, 6 and 9 describe the code as it is. Whether they may stay is open: Q1 to Q3.**

1. **Pointers and dataset rows:** a repeated JSON name is still read with its last value. Look-alike names in a dataset row or a pointer are ignored, so a row with a late `Date` and an old `date` is admitted as `old_keys`.
   *Evidence:* `R/read/probe_results.txt`, part 4. The module's text says so at N:7-13.
2. **Look-alike names:** only case, surrounding white space and NUL are covered. A name with a zero-width space, an inner space, a Cyrillic letter or a full-width letter is a different, unknown name and is ignored, so such a line still releases (`limits_evidence.txt`). The same holds for `phase` inside a nested object.
   A record line that says `withdrawn` under a name that only looks like `phase` (a zero-width space, an inner space, a Cyrillic or full-width letter) and `released` under the real `phase` still releases the version, because names the module does not know are ignored. No program writes such a line. Should the module refuse every unknown name in a line of its own schema, or is this an accepted limit?
   *Evidence:* `R/read/probe_results.txt`, part 3; `R/fix2/limits_evidence.txt`. See Q2.
3. **Path check:** someone who swaps a folder link and puts it back at exact moments between the steps is not stopped (`ATTACK_s700a.md`, section 4).
   *Evidence:* `R/read/limit3_swap.txt`. One swap and back is refused. A second folder swap at the right moment gets a staged file with old keys admitted; one with a late key is still refused.
4. **Seal in the tests:** it watches opens and folder listings, not `stat` calls, and covers calls of the module, not the test's own set-up code. The seal in the tests also does not see `readlink`, `utime`, `rename`, `unlink` or the start of a child process.
   *Evidence:* `R/read/limit4_seal.txt`.
5. **Check that every call goes through the seal:** it sees only the form `X.check_released`. `getattr`, `import *` or a private helper would escape it. No test does this today.
   *Evidence:* `R/read/break_rules_results.txt`, TS0 to TS3: a direct call is caught, the three others are not.
6. At least twelve rules the module follows have no test: A19, A21, A22, A30 and A34 of attack s700a, and S09, S10, S13, S14, S15, S17 and S18 of read s710a.
   *Evidence:* `R/read/break_rules_results.txt`, `R/read/green_breaks_results.txt`, `R/fix2/limits_evidence.txt`. The first five: a file handle left open on refusal (A19); the second look skipped for version names (A21); `stat` in place of `lstat` (A22); a version link inside the root (A30); `RecursionError` in the second look (A34). The other seven are in Q3.
7. **The closed-folder test is skipped when run as root,** because root can enter the folder.
   *Evidence:* `R/read/test_runs.txt`: 38 passed, 1 skipped.
8. Another game's file is refused when it holds a date after the frontier or a row without a valid date and session; with old dates only, it is admitted as `old_keys`. The module must not be used on real data before the `bootstrap`, `root` and `withdrawn` lines are added: until then one such line stops every read.
   *Evidence:* `R/read/probe_results.txt`, part 5. The module's text says only that another game's file with later dates is refused (N:17-18).
9. A record line is also refused, and stops every read, when a note in it holds free-form names that differ only in case or surrounding white space, such as `http_proxy` and `HTTP_PROXY` or `README` and `readme`, also under another schema. No program on main writes such a line; a future writer must not put free-form names into this file.
   *Evidence:* `R/read/probe_results.txt`, parts 1, 1b and 1c; `R/read/green_breaks_results.txt`, last line: the 72 names of the one writer hold no such pair. See Q1.

## Questions

Q1 to Q3 are open. Alpha has not settled them. The two fix rounds are used up, so a "fix now" goes to the advisor or the owner first.

**Q1. Good lines that are refused (limit 9).** A line whose note holds free-form names such as `http_proxy` and `HTTP_PROXY` is refused, and one such line stops every read, also when it stands under another schema. Fix round 2 brought this in: before it, such lines under our schema were accepted. No program on main writes one. Should this be fixed now, or is it acceptable as a stated limit while nothing calls the module? If it should be fixed, which rule: for example, compare look-alikes only among the names the module reads (`schema`, `phase`, `sha256`), and keep refusing exact repeats everywhere? The present tests hold the wider rule in place, so they would change too.

**Q2. Names that still pass (limit 2).** The read tried 13 names that say `withdrawn` beside a real `"phase":"released"`, and each line still releases the version: a zero-width space at the end or inside, a byte order mark, a soft hyphen, an inner space, an inner NUL, two control characters, a Cyrillic a, a full-width p, a long s, a combining accent, and another word (`status`). `phase` inside a nested object passes too. Refuse, or limit? The rule that closes it is "refuse every name this module does not know, in a line of its own schema". Its cost: each new field in the writer stops every read until the module knows it. The read (s710a) recommends the limit.

**Q3. Seven rules with no test (limit 6).** The module follows all seven today; a later edit could break one with every test green.

| Id | Rule | If broken |
|---|---|---|
| S09 | Look-alike names are found also when other names stand between them | line accepted, version released |
| S10 | A NUL inside a name counts as a space | line accepted |
| S13 | `real_path` of a candidate names the resolved file | the link is named |
| S14 | Rows after the first 10,000 are checked | a late key is admitted |
| S15 | A bad key in a middle row refuses the file | the file is admitted |
| S17 | A phase that is a number is damaged | the line is ignored |
| S18 | A `releasing` line of another file takes no release away | an older release is lost |

The read calls S18 the most important: in normal use a `releasing` line of the next version follows each release. Must any of these tests exist before this package lands, or before the first caller is wired, or can they stay a limit?

**Q4. The module.** Outside the stated limits, is there an input for which `check_released` (N:539-671) returns bytes of a staged file, of an unreleased version under its own name, or of a file with a row after the frontier? Can a `reader` get the candidate? Can a damaged closed record line be skipped (N:403-478)?

**Q5. The tests.** Can the fixed test file open a real pointer, version, record or staged file when it runs in a live tree, outside limits 4 and 5? Does any test pass for another reason than the one it names?

**Q6. The limits.** Is any stated limit worded wrongly, or missing? Is any of them, other than those in Q1 to Q3, a live objection for this landing, in which nothing calls the module?

## Not asked

The two advisor rulings on repeated names, the callers, person-made roots and withdrawn versions, and the list that exempts other games' files: all later packages. Your review is independent and not binding; the owner decides.
