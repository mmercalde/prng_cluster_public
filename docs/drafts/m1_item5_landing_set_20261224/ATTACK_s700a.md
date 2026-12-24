# Attack s700a on fix round 1 (s697a) of M1 item 5, first package

**BREAK: 0, GAP: 3, NIT: 5. Opens outside its temp folder: none of the planted files (pointer, version, record, staged). Ready for Beta: yes, with the three gaps fixed or named in the request.**

I found no way to release a version with a line that repeats a name exactly, and no real fault in the changed module code. The gaps are rules without a test, look-alike names in a record line, and one untrue sentence in the module's text. Nothing here measures hit rate.

## Prior record

**Searches run** at `b6f5e60`: `grep -rlEi -- "<term>"` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`.

| Term | Files with hits |
|---|---|
| `g919a`, `dataset_release`, `s697a`, `s700a` | 0 |
| `check_released` | 3 |
| `object_pairs_hook\|(duplicate\|repeated) (JSON )?(name\|key)` | 5 |
| `samestat\|O_NOFOLLOW` | 1 (row s360a, another subject) |

Of these hits I read the first 900 characters of row C25 and the `O_NOFOLLOW` passage; for the rest only file names. In the inputs I read the fix (module, tests, `READY.md`, `CHANGES.md`, `BRIEF_CORRECTION.md`), most of its runner, and `ATTACK_s692a.md`.

| Item | Label |
|---|---|
| Repeated names in a record line are refused | ALREADY RECORDED (advisor, 2026-12-23 4:17 PM; `BRIEF_CORRECTION.md`) |
| A late draw behind a repeated name in a dataset row is admitted | ALREADY RECORDED (`ATTACK_s692a.md`, G4). That the module's text says otherwise (G3 below) is NEW |
| The gap left in the path check | ALREADY RECORDED (`fix/READY.md`, limit 2) |
| G1, G2, N1 to N5 | NEW |
| CHANGES A RULING | none. Refusing look-alike names (G2) would widen the ruling, so it needs the advisor or the owner |

**Not searched:** `logs/` and the ruling file, REV10, VM101, SER8, the private repository. The build brief was not in my inputs, so I quote it only through the fix and the first attack. No real dataset, pointer, draw or ledger file was opened.

Base: b6f5e60f32ebf1e0a4fb5e0bbe83dd460153a2a5
Proof and scratch folder: one under `/tmp/s700a_*`, removed.

## 1. The delta

- Lead checksums and the builder's checksums all pass. The three `delta_*.diff` files hold every changed line, and `package.diff` applies cleanly to HEAD.
- Gemini's delivered test file was not run at all.
- Fixed tests: 32 passed (178 subtests), in pytest and in script form.
- The builder's runner, rerun: 67 of 67 caught, the same verdict for every rule.
- One test process at a time. Nothing was killed for memory.

## 2. Does the test file open anything outside its temporary folder?

No planted file was opened. I planted made-up current and candidate pointers, two version files, `daily3.json`, a release record and a staged file in the scratch tree, and traced every file-name call with `strace`, child processes included (`open_audit_s700a.sh`, `open_audit_s700a.txt`).

| Run | Planted files opened | Planted files touched in any other way |
|---|---|---|
| pytest, from the tree | none | looked up by name only (`stat`), by pytest while it collects tests |
| script form, from the tree | none | none |
| pytest, started from `/` | none | none |
| Control: a direct call of the module on the planted root | pointer, version, record and given file | yes. The method sees such opens |

What it does open outside its temporary folders:

- Python's own and installed files, and system files
- source files and import folders of the scratch tree: `pool_contract.py`, `prng_registry.py`, `miner/`, `utils/`, `tests/` (and compiled copies)
- the source text of the module and of the test file itself
- nameless temporary files of Python and pytest in `/tmp`

There were no network connections.

## 3. A name given twice in a record line

Every exact repeat I built (14 forms) is refused, for the older version, the current version and an ordinary file:

- same value twice, different values in either order, three times
- spaces, tabs or a carriage return around the names
- one name written with escapes
- schema or digest twice; empty name twice; a repeat deep inside a list
- null as the first value

As the correction says, a repeat in a last line without newline, or in a line closed as torn, is ignored and grants nothing.

**Names that differ in case or by a space are not refused.** See G2.

## Findings

### GAP

**G1. Rules can still be broken with all 32 tests green.** I tried 41 new breaks (37 in the module, 4 in the test file). 24 of the 37 module breaks stayed green. The module follows all these rules today; only the tests are missing. These 14 change what the module does (`green_breaks_results.txt`):

| Id | Broken rule that no test notices | Effect when broken |
|---|---|---|
| A01 | Files in a **subfolder** of the staging folder are refused | staged file admitted |
| A35 | The staging folder may itself be a link | staged file admitted |
| A10 | A record that cannot be reached (closed folder) stops every read | treated as no record |
| A14 | A damaged record also stops **ordinary** files | ordinary file admitted |
| A11, A12 | A record line with an empty or non-text schema is damaged | line ignored |
| A13 | A phase that is not text is damaged | crash with `TypeError` |
| A15 | A later `releasing` line takes no release away | release lost |
| A16 | All `released` lines count, not only the last | release lost |
| A17, A18 | `real_path` names the resolved file, not the link | wrong file named |
| A20 | A very deeply nested dataset file is refused | crash with `RecursionError` |
| A32 | Every row is checked, also in a long file | late key after row 1000 admitted |
| A33 | A bad key in a later row refuses the file | file admitted |

A01, A10, A14 and A33 matter most: each lets something through that must be refused. One small test per line closes this.

**G2. Look-alike names still let a line say both withdrawn and released.** `"Phase":"withdrawn","phase":"released"` releases the version. So do `"PHASE"`, `"phase "`, `" phase"` and `"phase\u0000"`. In JSON these are different names, so the code does what the correction says. But the ruling's reason ("a line that says both withdrawn and released is damaged") fits these lines too. The cause is wider: unknown names in a record line are ignored, and neither `READY.md` nor the module says so. No program writes such lines today. Decide: refuse names that match after trimming and lower-casing, or state the limit. I recommend refusing; it is a small change in `_reject_repeated_names`. A break in that direction (A24) also leaves all tests green.

**G3. One sentence in the module's text is untrue.** The first stated limit (lines 8-10) says a file admitted as `old_keys` "holds no unseen draw". A row that gives late date, session and draw first, then an old date and session, is admitted, and the bytes handed over contain the late date and its draw. The same is true for a late draw in an extra field. The first attack recorded both. The module's next limit mentions the "last value" but not this result. Fix the sentence: only the keys as read are checked.

### NIT

- **N1.** An ordinary atomic rewrite (new file renamed over the old one) at the moment of the open is now refused as "dataset path changed". Safe, and a retry works, but no text says so.
- **N2.** The runner copies file modes. If the module file is read-only, it stops with `PermissionError` before the first rule.
- **N3.** Eight further green breaks: path text that is not UTF-8 (A02), depth limit 100 for 128 (A03), file handle left open on refusal (A19), second look skipped for version names (A21), `stat` for `lstat` (A22), result not frozen (A23), a version link inside the root (A30), `RecursionError` in the second look (A34, which the builder states). A24 is under G2. A37, changing the file's timestamps, also stays green.
- **N4.** The seal's folder comparison without the separator (TA4) stays green: a neighbour folder whose name starts the same would pass.
- **N5.** From reading, not run: the test that looks for calls without the seal sees only the form `X.check_released`. `getattr(...)`, `import *` or a call of a private helper would escape it. No test does this today.

## 4. The two stated remainders

| Statement | True? |
|---|---|
| "A repeated JSON name in a pointer or a dataset row is still read with its last value" | **Yes, but the result is not told** (G3). In a pointer the last value also decides: a pointer naming the old version and then the current one releases the current one |
| "Someone who swaps a folder link and puts it back at exact moments between the steps is not stopped" | **Yes.** A single swap and back is refused, for a folder and for a plain link. A **second** folder swap, between the second resolve and the file comparison, gets a staged file with old keys admitted, and `real_path` then names the wrong file. With a plain link the second swap is refused too |
| "A file with a late key was refused even without this fix" | Consistent: with the double swap a staged file with a late key is still refused |

The second look did not refuse any normal path I tried: relative, with `..`, through a link chain, a hard link, a double slash, `/proc/self/fd/N`.

## Files here

- `open_audit_s700a.sh`, `open_audit_s700a.txt`: section 2
- `probe_s700a.py`, `probe_results.txt`: sections 3 and 4
- `mutate_s700a.py`, `mutations_s700a.txt`: the 41 breaks
- `green_breaks_s700a.py`, `green_breaks_results.txt`: what the green breaks change
- `builder_runner_rerun.txt`: the builder's 67 rules, rerun
