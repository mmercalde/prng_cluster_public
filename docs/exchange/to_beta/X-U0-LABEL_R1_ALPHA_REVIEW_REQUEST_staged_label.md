# X-U0-LABEL R1: Alpha review request. CODE review before commit (scraper unit U0-label, the one function that names a staged version in output)

## Prior record

**Thread check.** X-U0-LABEL is a new thread. The design thread is X-6P2-SCRAPER R1 to R3 (`docs/exchange/LEDGER.md`). The rule itself came after it: owner, 2026-12-11 09:17.

**Governing brief: REV9**, sha256 `d249f7ed897e326c630fb77f87d9a0b549b611bc498350b82ae8a4bdf775a39a`, not on main; row C25 (`docs/TODO_CONSOLIDATED.md:476`) names it as current. A read-only copy is in the records folder.
- Section 5.8.1 (REV9:2056-2100): rule 1, what counts as an unreleased value; rule 2, none of it goes to a backed-up path or to printed output before release; rule 3, the label `staged-<time stamp>Z`, "unique, comes from the clock and not from a draw, and after the release leads straight to the version. One function makes it"; rule 6, a released name may be printed, practice streams keep today's output.
- Section 9.1 (REV9:2483-2496): the function belongs to unit U0. Gate `G-STAGED-NAME-HIDDEN` (REV9:2757) covers the callers.

**Owner rulings** (ruling file `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, git-ignored; cited as RF:<line>):
- RF:575 (2026-12-11 09:17): "A staged file's name counts as holding an unreleased draw value. Keep it out of backed-up logs until the draw is released."
- RF:4211 (12-21 5:23 PM block, item 4): U0-label accepted as Gemini's second job. RF:4226: the Claude attack.
- RF:4280 (12-22 9:25 AM block, item 4): GAP-1 is a stated limit.
- RF:4306 (12-22 10:05 AM block, item 6): GAP-2, 3, 4 and 6 are stated limits. The brief for U3 gets the line "refuse a stage whose label is already in the folder". The briefs for the rest of U0 get the line "a caller prints a fixed code when no label can be made, never the name". Where the label is imported from is decided with row B191.

**Master-list rows.** B139 and B140 (`docs/TODO_CONSOLIDATED.md:389-390`): the backup and the WATCHER loop message, both need this function. B191 (`:441`): `VERSION_FILENAME_RE` in `miner/dataset_authority.py` takes non-ASCII digits and a trailing newline.

**Searches run by the lead** (2026-12-22, main `381be53`), scope `S` = catalog, TB rulings and requests, proposals, chapters, audits, TODO, BACKLOG, LEADS, `docs/exchange/`; each `grep -rlE "<pattern>" $S`:

| Pattern | Files | What they are |
|---|---|---|
| `U0-label\|U0-LABEL`, `staged_label\|staged-label\|staged label`, `StagedLabelError\|name_for_output\|label_matches`, `_VERSION_NAME` | 0 | The code is new |
| `G-STAGED-NAME-HIDDEN`, `5\.8\.1` | 1 (TODO, row B139) | The backup's use of the same rule |
| `VERSION_FILENAME_RE` | 1 (TODO, row B191) | Above |
| `unreleased` | 4: X-6P2-SCRAPER R1, X-GRADING-LINK R1, X-OUTCOME-K125 R1 (Beta); TODO | X-6P2-SCRAPER R1 is the output rule for draw values in logs. The other two are about grade order. File list read; the two grading reviews were not read in full for this request |
| `survivor_loader` | 7 (catalog, one proposal, chapters 3 and 4 and their audits) | None mentions the eager import in `utils/__init__.py` as decided |
| `X-6P2-SCRAPER` | 20 | The design thread and references to it |

The attack's own searches are in `ATTACK_s526a.md`, "Prior record".

**Labels.** The label rule: ALREADY RECORDED (RF:575, REV9 5.8.1). The function, its tests and the attack's tests: NEW. GAP-1, 2, 3, 4, 6: ALREADY RECORDED as limits (RF:4280, RF:4306). GAP-5 (five surviving mutants): closed by the attack's tests, which ship. NIT-1 to NIT-4: stated limits (lead). CHANGES A RULING: none.

**Not searched:** hosts other than VM101, the ser8 archives, the private repository, project files outside the repository.

## Request

- **Review class: BEFORE COMMIT.** Every program that will stage, release or check a version calls this function. A leak here is a leak everywhere.
- **Base commit:** `381be5316c9bdb1930c4517639637445ac6bb8c1`. Main is now `e0b341c`, one exchange landing later, only files under `docs/exchange/`. The unit adds three new files and changes none.
- **Where the work is:** `/home/michael/tfm_worktrees/u0label-beta-r1-20261222`, uncommitted. Records in `docs/drafts/u0_label_beta_r1_20261222/`, read-only: this request, `READY_U0_label.md`, `ATTACK_s526a.md`, the Gemini brief, the REV9 copy, `LEAD_RERUN.md`, `SHA256SUMS`.
- **Boundary:** write nothing in that clone or in main except your review file. Run anything under `/tmp`. Fixtures are synthetic names. Open no real pointer, alias or version file.

| File | Lines | sha256 |
|---|---|---|
| `utils/staged_label.py` | 50 | `96e9c1d0589e0764dbc01bd4ef5f5f9df9f87ee1a0818105aa81a682a78690f3` |
| `tests/test_staged_label_u0.py` | 228 | `b346b6d392d6baec7494e9fa29d6c40323b40f474d0237026a9775040d0d7ea8` |
| `tests/test_staged_label_attack_s526a.py` | 319 | `a7048517bb4ea689d3c0f48a54db6517a5f9bfa37c9f9936109e7b87408e7a1d` |

## What was built

Gemini built `utils/staged_label.py` (run g909a, 2026-12-21). A Claude agent that did not write it attacked it (s526a, no BREAK). No fix round was needed. Standard library only (`re`).

| Name | What it does |
|---|---|
| `staged_label(name)` | Takes a version id or its `.json` file name. Full match, ASCII. Returns `staged-<8 digits>T<12 digits>Z`, from the time stamp only |
| `name_for_output(name, released)` | Checks the name first. Returns the name unchanged only when `released is True`. Every other value gives the label |
| `label_matches(label, name)` | True when `label` is a `str` equal to the label of `name` |
| `StagedLabelError` | A `ValueError` with the fixed text `NOT_A_VERSION_NAME`. The input is never in it |

The grammar is a copy of `utils/dataset_publication.py:58`. Importing it from there would pull in `pool_contract` and `miner.dataset_authority`.

**Nothing calls the function yet.** The rest of U0 (`check_released`, the callers in `miner/dataset_authority.py`, practice output) and `G-STAGED-NAME-HIDDEN` are later units.

## Evidence

- **Lead's rerun** (`LEAD_RERUN.md`, VM101, in the review clone): `tests/test_staged_label_u0.py` rc 0, 9 passed, 277 subtests passed in 0.28s; `tests/test_staged_label_attack_s526a.py` rc 0, 14 passed, 5 xfailed, 51 subtests passed in 0.95s.
- **Mutants** (s526a, 21): the unit's own tests kill 13. With the attack's tests 20 of 21 are killed. The one left (K17, a slice in place of the group) gives the same result on every valid name.
- **Attack:** a 500-name property test; 13 kinds of value for `released` that look true but are not `True`, each gives the label; exception text, chain, attributes, `logging` and `faulthandler` output hold no input.

## Questions

**Q1. Leak.** Is there an input to any of the three functions for which the return value, the exception (text, `args`, chain, attributes) or anything printed holds a hex character of the version, a digest or the input text, while `released` is not `True`? GAP-1 (a traceback formatter that prints locals) is a known limit.

**Q2. The safe side.** `name_for_output` decides on `released is True`. A value from numpy, a mock or JSON's `1` gives the label. Is there a way for a caller's "not released" or "unknown" to arrive as `True`?

**Q3. Grammar.** The function refuses what `miner/dataset_authority.py` still accepts (row B191: a trailing newline, non-ASCII digits). The later callers will print a fixed code. Is refusing right, or must an unlabelled name still give some label? It also labels a stamp that is no real instant (month 13), as the other two grammars do.

**Q4. Unique.** Two names with the same microsecond stamp share a label, and `label_matches` says True for both. The writer refuses a stage not later than the released version (`scripts/stage_release.py`), and U3 will refuse a label that is already in the folder. Is that enough for rule 3, "leads straight to the version"?

**Q5. Practice streams.** Rule 6 says practice output stays as it is. The function has no stream argument. Should a later caller skip the function for practice versions, or pass `released=True`? The lead's view: skip it, so that `released` keeps one meaning.

**Q6. Tests.** `tests/test_staged_label_attack_s526a.py` carries strict xfails for GAP-1 (two), GAP-3, GAP-4 and NIT-1. Is each one a true statement of its limit, and does any of them pass or fail for a reason other than the one written?

## Stated limits

- **GAP-1.** The input stays in the raising frames' locals. A traceback formatter that prints locals would show it. `git grep` found none on main in non-test code. The gate `G-STAGED-NAME-HIDDEN` gets one line for it.
- **GAP-2.** Unique only through the writer and the clock (Q4).
- **GAP-3.** `utils/__init__.py:4` imports `survivor_loader`, so importing the label through the package needs numpy.
- **GAP-4.** When `miner/dataset_authority.py` imports it, gate 12's import closure goes red until the file is added there. Decided with row B191 and its rig redeploy.
- **GAP-6.** No label for a path, a digest, a size or a pointer digest; and none for a name row B191 lets through. The caller prints a fixed code.
- **NIT-1.** A `str` subclass whose `__eq__` always says yes matches any name. **NIT-2.** After release a `str` subclass prints by its own rules. **NIT-3.** The unit test's import fallback handles a missing numpy only. **NIT-4.** Month 13 and the like are labelled.

## Not asked

The callers, `check_released`, the backup (row B139), the loop message (row B140), the redeploy. Nothing here measures hit rate.
