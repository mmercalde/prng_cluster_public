## Prior record

**Searches run** (in this worktree, `b6f5e60`):
- `grep -rlE 'B137|dead.rig|rescore.margin|X-B137'` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/TODO_CONSOLIDATED.md`: one hit, the to-do list.
- `b137` in the file names of `docs/exchange/to_beta`, `docs/exchange/from_beta`, `docs/drafts`: the R1 request and the R1 review.
- `grep -rlE '_ramdisk_recheck_node|S109F_|R-SAME' docs`, `grep -rl 'B208' docs`, `grep -rliE 'zero byte|NUL byte' docs`: first ten file names each. I read the B208 lines; I did not open the zero-byte hits.

**Documents that decide or record the subject:** row B137 (`docs/TODO_CONSOLIDATED.md:407`); `docs/exchange/from_beta/X-B137-DEAD-RIG_R1_BETA_REVIEW.md`; the advisor's rulings of 2026-12-23 10:40 AM, 11:17 AM and 2:22 PM, as quoted in the inputs; `ATTACK_s661a.md` and `READY_b137_r4c.md` (inputs, not on main).

| Finding | Label |
|---|---|
| B1 an extra zero byte in the hash field | NEW (READY limit 2 and request limit 4 name only a zero byte that is the last byte received) |
| G1 the request does not open with `## Prior record` | NEW |
| G2 a sentence in the rule C comparison is not true | NEW |
| N1 to N3 | NEW |
| CHANGES A RULING | none |

**Not searched:** the host, ser8 archives, the private repository, the rigs, `logs/e2e_session/`, and the papers of s556a, s562a, s567a and s626a.

# ATTACK s691a: B137 fix r4c

`BREAK: 1, GAP: 2, NIT: 3; READY FOR BETA: no`. The fix itself held against other draws; the request needs G1 and G2 corrected, and the zero byte (B1) stated or fixed.

Base: b6f5e60 (worktree HEAD checked first: equal). STOPPED-MEMORY: none.
Kamrui, CPU only. I wrote none of B137 and changed none of it. Every rig, ssh and reply is a stub. **Nothing here measures hit rate.**
`SHA256SUMS_lead`: all OK. The builder's own `SHA256SUMS`: all OK. `package_b137_r4c.diff`: `git apply --check` clean on `b6f5e60`, and none of its files changed on main since the builder's base `d1ec02e`.

**Both breaks s661a found are closed.** One kind of damage still ends in exit 0 with the rig's rows merged: an extra zero byte in a hash that is otherwise right. It cannot hide other draws.

## Findings

### B1, BREAK by the brief's wording. An extra zero byte in the right hash is accepted

Bash drops zero bytes from a captured reply before the reader sees it. So the right hash plus one zero byte reads as the right hash.

| Reply after the jobs | Full Step 3 run |
|---|---|
| complete, right hash with a zero byte after character 30 | **exit 0, `matched`, rows merged** |
| 30 right characters and a zero byte, cut; then clean | **exit 0, `matched`, rows merged** (this one is a stated limit) |
| complete, right hash with a zero byte **in place of** character 31 | exit 3, `mismatch` |

- The reader accepts it at all 65 places in the field, in both files' lines and in both scripts. r4b does the same.
- **What it costs:** in my cases with a whole line, never a wrong pass. Removing an added zero byte gives back the characters the rig sent, so a hash of other draws still differs and still stops.
- It breaks the 2:22 PM ruling as worded ("not exactly the expected characters"). The stated limit covers only a zero byte that is the last byte received.
- **Two ways out:** state it as a limit in full ("a zero byte anywhere in the reply is dropped by bash and not seen"), or turn zero bytes into a visible character before the capture. I recommend the limit, because no other draws get through and the second way touches the launch path again.

Reproduce: `reader_s691a.py` (B1a to B1e); `e2e_s691a.py TREE nul_ins_complete nul_last_cut nul_for_char_complete`.

### G1, GAP. The request does not open with `## Prior record`

The draft opens with "Read this first" (line 11); `## Prior record` is at line 36. CLAUDE.md asks for it before anything else, and a document without that is not accepted. The section itself is complete: a "Searches run" block, the documents, the labels and what was not searched. Moving it up is enough.

### G2, GAP. One sentence of the rule C comparison is not true

The draft says: "We know of no reply that the ruled rule stops and C does not." It defines C as "stop whenever a line that starts with `S109F_SHA ` is not whole". A line that does **not** start that way but holds 64 hex characters (a login text, or a damaged marker) stops the run under the built rule, and not under C as defined. The draft's own first table lists such a line for Step 2.
Either say that C includes the 64-character rule (F5), or add the row. "They differ in these replies only" has the same fault.

### N1, NIT. The marker limit is narrower than what happens

Limit 4 says a short hash is ignored if the marker is damaged. The same happens when the marker is intact but the line end **before** it is damaged (`S109F_READY S109F_SHA <30 characters of other draws>`, cut): then a clean answer gives exit 0 and merged rows. A whole hash there still stops.

### N2, NIT. The request does not name the last fix's changes to older tests

It names three changed cases in `test_b137_fix_r4.py`, which are r4b's. It leaves out r4c's own: two cases in `test_b137_fix_r4b.py` and `len63` in `test_b137_fix_r4.py`. READY has them.

### N3, NIT. Two lines to bring up to date

The base is `d1ec02e` (main is `b6f5e60`), and `grep -rn 'B208' docs/` is given as "none": `docs/TODO_CONSOLIDATED.md:5` now says B208 is not on the list. The number is still free.

## What held

**Damaged hash fields.** I replaced, inserted or removed one character at every position, with twelve byte values (space, line end, tab, carriage return, zero byte, `?`, `*`, `g`, `0xff`, `0xe2`, `A`, `0`), and tried upper case and a second hash on the line. Both scripts and both language settings gave the same result every time.

| Train field, about 1640 kinds of damage each | r4b: not stopped | r4c: not stopped |
|---|---|---|
| right draws, then the reply breaks off | 321 | 65, all an added zero byte |
| right draws, complete reply | 319 (65 accepted, 254 rig discarded) | 65, all an added zero byte |
| other draws, then the reply breaks off | 2 | **0** |
| other draws, complete reply | 2 | **0** |

The holdout field gives the same 65. Full Step 3 runs, each followed by a clean answer: a space, line end, tab, missing character, extra character, upper case and second hash all end in exit 3.

**Text before the probe's first line.** I could not hide a real mismatch with any reply the probe can send.
- The text `S109F_SHA is my name`, then other draws (whole, cut at 30, or with a space): exit 3.
- First line cut off, damaged, glued to a text, or ending in a carriage return, then other draws cut at 30: stopped. Nothing is cleared in these cases.
- A whole hash of other draws before the first line still stops.
- The one way through: 30 characters of other draws printed **before** `S109F_READY`. r4b stopped it; r4c goes on and merges after a clean answer. The probe prints `S109F_READY` first, so this can only be a login text. The request says such a line is not evidence.
- Not new: a login text that holds the right train line, followed by `S109F_MISSING train_history.json`, passes on r4b too.

**The localhost branch** has the same end mark but no mutant of its own. Six replies through it, in both scripts, gave the right answers, and the exit code is kept.

## The older test cases that were changed

| Case | Before | After | Right? |
|---|---|---|---|
| r4b `empty` / `named`: marker, no hash, whole name | not a failed check | failed check | Yes. The field is empty and the line was not cut there |
| r4b `named` / `holdout_first`: 63 right characters, whole name | not a failed check | failed check | Yes. One character is missing |
| r4 `len63`: 63 right characters and a whole name after `S109F_READY`, then silence | exit 0, `no_answer` | the same answer, but the line now comes **before** `S109F_READY` | Yes. The old input must now stop, and r4c's `too_short_with_name` tests that at 63 characters. The new input still serves its mutant |

The anchors of eight r4b mutants follow the new code. The `named` group is stricter: it also checks which file's hash the message names.

## Tests, one file at a time

`R-SAME` is green: the 158-line block is byte for byte the same in Step 2 and Step 3, on main and with the package.

| File | Main | r4b's code | With the package |
|---|---|---|---|
| `tests/test_b137_fix_r4c.py` (new) | does not load | 39 failed, 16 passed | 55 passed |
| `tests/test_b137_fix_r4b.py` (as changed) | does not load | 12 failed, 45 passed | 57 passed |
| `tests/test_b137_fix_r4.py` (as changed) | does not load | 47 passed | 47 passed |
| `tests/test_step2_recheck_inputs_s109f.py` | red: `I-RUNTREE` only | not run | red: `I-RUNTREE` only (it needs a run folder this machine does not have) |

These are the counts READY gives.

"Main" is `b6f5e60` plus the package's test files. They cannot load there because they import `utils/step3_results.py`, which the package adds. So the tree that shows the new tests red for their own reason is r4b's code with r4c's tests.

## The request draft

| Asked | Found |
|---|---|
| opens with `## Prior record` | **no** (G1) |
| a "Searches run" block | yes |
| states the comparison with rule C | yes, with a table of cases and the cost of each rule; one sentence is wrong (G2) |
| both rules put to Beta as one question | yes: "Is it the right choice, or does case (c) call for C?" It also says that Alpha recommends the ruled rule |

The package's sha256 in the draft is right, and so are the to-do line numbers and the eleven changed Step 2 lines.

## Not attacked

The earlier rounds, except through these tests; the other suites in READY's table (not rerun); real rigs and real damaged replies; the counts in READY that rest on s661a's 4000 random replies.

Scratch folder: `/tmp/s691a_Ji7b`, removed at the end of this job.
