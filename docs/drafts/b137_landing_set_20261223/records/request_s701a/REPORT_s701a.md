## Prior record

**Searches run** (in this worktree, at `b6f5e60`, before I wrote any file):

| Command | Scope | Count |
|---|---|---|
| `grep -rlE 'B137\|dead.rig\|rescore.margin\|X-B137'` | `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/TODO_CONSOLIDATED.md` | 1 file, the to-do list |
| `ls ... \| grep -i b137` | `docs/exchange/to_beta`, `docs/exchange/from_beta` | 2 files, the R1 request and the R1 review |
| `grep -n -E '^\| *B137 '` | the to-do list | 1 row, `:407` |
| `grep -rn 'B208'` | `docs/` | 2 lines (the draft said none) |
| `grep -rliE 'zero byte\|NUL byte'` | `docs/` | 11 files; matching lines read, none about this reader |
| `grep -rlE 'B145\|P-Q3'` | the first search's files and `docs/exchange/` | 2 files |

**Documents that decide or record the subject:** row B137 (`docs/TODO_CONSOLIDATED.md:407`), row B145 (`:415`), `docs/exchange/DEFERRED.md:48`; the inputs `READY_b137_r4c.md`,
`ATTACK_s691a.md` and `BRIEF_cx-i36_checked.md`; the advisor's ruling of 2026-12-23 4:48 PM, as quoted in my brief.

| Item | Label |
|---|---|
| `## Prior record` first; the rule C sentence; the zero byte; N1 to N3 | ALREADY RECORDED (s691a) |
| Item 36's question 0 | ALREADY RECORDED (row B145) |
| "It cannot hide other draws" holds only for a zero byte that is added | NEW (the effect is the recorded marker limit) |
| Main's reader accepts an added zero byte too | NEW (s691a measured r4b) |
| CHANGES A RULING | none by me; the 4:48 PM ruling settles the zero byte against the wording of 2:22 PM |

**Not searched:** the host, ser8 archives, the private repository, the rigs, `logs/e2e_session/`, and the papers of s556a, s562a, s567a, s613a, s626a, s634a and s661a. I did not read `scripts/beta_relay.py`, so I did not check
whether the relay accepts the file's layout.

# REPORT s701a: B137 round 2 request corrected

Base: b6f5e60f32ebf1e0a4fb5e0bbe83dd460153a2a5 (HEAD checked first: equal). STOPPED-MEMORY: none. `SHA256SUMS_lead`: all OK.
No code and no test changed. Nothing here measures hit rate.

## For the lead, before the relay

1. **The ruling's reason needs one qualifier.** "It cannot hide other draws" is true for a zero byte that is **added**. A zero byte that **replaces** the line end before the marker, or the space after it, spoils the marker: when the reply
   breaks off there, 30 characters of other draws are ignored, and a clean answer then gives exit 0 with the rig's rows merged. Any other damage at those places does the same (s691a N1), and a whole hash there still stops. The request says this inside the same question.
2. **The folder `docs/drafts/b137_r4c_20261223/` is not on `b6f5e60`.** The request sends Beta there for the package, so it must be in place before the relay. `ATTACK_s691a.md` is not in it; the request copies its evidence in.
3. The brief cited by row B145's note (`docs/drafts/codex_draft_check_b_20261223/`) is not on `b6f5e60` either. The request does not point to it.
4. Item 36's question 0 has options (a) to (c), as an owner question. It is copied word for word; Beta's own answer words are different (`AGENTS.md` section 5).

## What changed in the request

Lines changed, not counting lines that only moved: 17 old lines out, 60 new lines in. `DIFF_vs_r4c.txt` shows 47 out and 98 in, because the Prior record section moved.

| Point of the brief | Change |
|---|---|
| 1 | `## Prior record` comes right after the title, with "Searches run" directly under it. The former header lines follow under a new heading, `## What is under review`. The B208 count is corrected. Two searches, three documents and three label rows are added for the new points |
| 2 | "We know of no reply that the ruled rule stops and C does not" is replaced, "in these replies only" is corrected, and the table has the missing row: a line that holds 64 hex characters but does not start with the marker |
| 3 | The zero byte is in the rule C question, with s691a's text and table copied, why bash drops it, the old reader, and what the limit does not cover. Limit 4 follows it |
| 4 | Question 0 added as the last question, with one line naming M1 item 36 (row B145) |
| 5 | N1: limit 4 also names the line end before the marker. N2: the last fix's changes to older tests are listed. N3: the base line and the B208 count |
| Also out of date | "DRAFT, not sent" removed; limit 8 now says that s691a read the last fix; "see the top" now names the section |

**Statements found untrue or out of date, and corrected: 6.** (1) no reply that only the ruled rule stops; (2) "they differ in these replies only"; (3) B208 "none"; (4) limit 4, a zero byte unseen only as the last byte;
(5) limit 4, only a damaged marker; (6) limit 8, the attack still to come.

## Checks on trees with the package applied

`git archive HEAD` plus `package_b137_r4c.diff` (applies cleanly; the five code and test files match `logs/code_under_test.sha256`). r4b's code is that tree minus `r4c_only.diff`. One test file at a time.

| Run | Result | Statement it bears on |
|---|---|---|
| `tests/test_b137_fix_r4c.py` | 55 passed | the hash rule; a line before the probe's first line; 55 cases, 11 mutants |
| `tests/test_b137_fix_r4b.py` | 57 passed | a line that starts with the marker, damaged or cut; the two changed cases and the group `named`; 57 cases, 13 mutants |
| `tests/test_b137_fix_r4.py` | 47 passed | the F5 rule (64 hex characters); `len63` |
| `tests/test_step2_recheck_inputs_s109f.py` | 41 of 42 on main and with the package; red: `I-RUNTREE` only; `R-SAME` green | the two scripts' blocks are the same |
| s691a's `reader_s691a.py` | output equal to the attack's log, byte for byte | the zero byte at 65 places, both fields, both scripts, r4b and package |
| s691a's `e2e_s691a.py`, 3 zero-byte replies and 3 marker replies | the same answers as in the attack | the copied table; N1 |
| `probe_s701a.py`, the reader alone | see `logs/probe.log` | main, r4b and package: the added zero byte (213 of 213 accepted with right draws; with other draws stopped 213, 107 and 53 times, all); the replaced one; a line of 64 hex characters without the marker |

The first run of `test_step2_recheck_inputs_s109f.py` gave 37 of 41, because my tree has no git history. I ran it again, on both trees, with the worktree's history readable; that is the result above.

Full Step 3 runs for the zero byte (`e2e_s701a.py`, which is s691a's script plus four replies), each followed by a clean answer:

```
nul_ins_complete, then clean | exit 0 | rigA matched | rigA rows merged: True
nul_for_line_end_other30, then clean | exit 0 | rigA matched | rigA rows merged: True
nul_for_space_other30, then clean | exit 0 | rigA matched | rigA rows merged: True
nul_for_line_end_other_whole, then clean | exit 3 | rigA mismatch | rigA rows merged: False
nul_added_other, then clean | exit 3 | rigA mismatch | rigA rows merged: False
```

## Limits I report and did not change

- N1 and the zero byte are about code: the marker limit and the zero-byte limit stay as they are.
- From s691a, also about code: the localhost branch's end mark has no mutant of its own.
- Rule C was never run. The table's C column, and "the one kind of reply we know of", come from reading the reader's lines (`run_step3_full_scoring.sh:725-732`).
- For main I ran the reader alone. Main cannot load the package's test files, so there is no full Step 3 run of the zero byte on main.
- Not checked: "three cases that asserted the old answer now use the right hash" (round 4's earlier part; its older test file is not in the inputs), and every statement I did not touch.

Scratch folder: `/tmp/s701a_kvBI`, removed at the end of this job.
