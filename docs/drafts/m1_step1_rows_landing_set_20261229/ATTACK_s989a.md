**0 BREAK, 0 GAP, 0 NIT. The correction can go on.** Only the whole-file run is still to do: the task named `test_discovery_boundary` on its forbidden list, so I did not run it (see "Not tried"). The lead runs the whole file, with its 87 planted faults.

# ATTACK_s989a: an independent read of `test_only.diff`, the correction of `tests/test_discovery_boundary.py`

## Prior record
Searches run (in my worktree at 6fabcee, read-only):
- `grep -n "step1-rows\|Step 1.s rows\|B242" docs/TODO_CONSOLIDATED.md`, and `grep -n "Step 1's rows\|STEP1-ROWS" docs/TODO_CONSOLIDATED.md`: row B166 (line 588) holds "Open for the lead: replace `_D4_THIS_COMMIT` in `tests/test_discovery_boundary.py` with the full sha of `aafa0c0` in a later commit". I found no row of its own for Step 1's rows.
- `grep -ln X-M1-STEP1-ROWS docs/exchange/*.md docs/exchange/*/*`: found `docs/exchange/LEDGER.md` and `from_beta/X-M1-STEP1-ROWS_R1/R2_BETA_REVIEW.md`. I did not read them; they fall outside this one question.
- `grep -rn _D4_THIS_COMMIT docs/ --include=*.md`: found `docs/drafts/b161_landing_prep_20261223/records/READY_b161_refit.md:19,56`. Those are earlier uses of the same placeholder.
- `ls docs/drafts | grep -i 'rows\|step1'`: found `step1_land_20261208` only.
- I did not search `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md` or the catalog. The job is a narrow read of one test file, and those cover nothing in it. I also did not search the host, the ser8 archives, the private repository or project files kept outside the repository.

Labels:
- The 39 registered hunks of Step 1's rows, and their three line hashes: NEW (this package).
- Changing the three d4 entries from `_D4_THIS_COMMIT` to the sha `aafa0c0`: ALREADY RECORDED (TODO row B166, line 588, "Open for the lead"). The correction carries it out, so that row's open line can be closed at landing.
- Nothing here CHANGES A RULING.

## Inputs and setup
- Base 6fabceee. `git rev-parse --short=7 HEAD` gave `6fabcee`.
- `sha256sum -c --quiet SHA256SUMS_lead` in `~/s989a_inputs` printed nothing and returned rc=0: every input matches.
- Both diffs applied cleanly to my worktree, the package first and the correction second. For the runs I used a `git archive HEAD` tree at `/tmp/s989a_tree` with both diffs on it and its own git folder from `gitenv16.sh` (`core.worktree` was not set there).

## Part 1: does the correction register exactly what the package changes? Yes. (Shown by script: `cmp.py`, `h.py`)
- I took the package's zero-context hunks (`git diff -U0 HEAD`, converted to zero-based) and compared them with the 39 `_ROWS_THIS_COMMIT` entries:
  - `window_optimizer.py`: 5 of 5 match.
  - `window_optimizer_bayesian.py`: 19 of 19 match.
  - `window_optimizer_integration_final.py`: 15 of 15 match.
  
  In every entry the removed count, the landed start and the added count are identical to the package. There is no extra entry and none is missing.
- The pin starts are shifted, as the comment at test line 2098 says they should be, because the pin excludes the text-registered blocks:
  - `integration_final`: no shift.
  - `window_optimizer.py`: -1, -1, -6, -6, -6.
  - `bayesian`: 0 for the first three, -1 for the next ten, -19 for five, -28 for the last two.
  
  The whole-text comparison confirms them: the stand-in is green and every planted fault turns it red.
- The three values of `_ROWS_LINES_SHA256` equal the sha256 of the package's `+` lines taken straight from `git diff -U0`, independently of the test's offsets. All three match.
- d4 is now read from `aafa0c0`. `aafa0c0` is older than `c7571b6` (items 43 and 35), so that commit's `window_optimizer.py` has no item 43 text. Dropping `_strip_item43` from the old placeholder path is therefore consistent with the old note ("its offsets are those of the file before items 43 and 35").

## Part 2: planted faults (shown by running the stand-in `textgate.py` through `plant.sh`)
`textgate.py` executes only the test's own definitions (`check`, `_NONSCREEN_HUNKS`, `_register_nonscreen_hunks`, the strip functions, `BASE`), taken from the file by `ast`. It then repeats the text part of `gate_nonscreen` line for line.

Sanity check first. With the package and main's test it is red on all three files; with the package and the correction it is green on all three. That reproduces what the lead saw.

Each fault appends `  # s989a` to one line. The file is restored after every run.

| Where | File : line (1-based) | Result |
|---|---|---|
| inside a line the package changed | window_optimizer.py:180 | RED, "registered lines of Step 1's rows are not the ones that landed" |
| inside a line the package changed | window_optimizer_bayesian.py:2280 | RED, same |
| inside a line the package changed | window_optimizer_integration_final.py:4270 | RED, same |
| first line after a range (zero-based 1222) | window_optimizer.py:1223 | RED, "differs outside s95f blocks" |
| gap between two ranges (zero-based 2274) | window_optimizer_bayesian.py:2275 | RED, same |
| the single line between ranges 4267+5 and 4273+5 | window_optimizer_integration_final.py:4273 | RED, "differs outside block" |
| far away | window_optimizer.py:50, bayesian:3000, integration_final:100 | RED each |
| inside a d4 range, now read from `aafa0c0` | integration_final:810; window_optimizer.py:1220 | RED each |

Two of my first "outside" plants (window_optimizer.py:1222 and bayesian:2273) fell on the last line of a range by mistake. They were caught by the hash and are not counted as outside. The two lines that follow them were then planted correctly.

## Part 3: does any rule become weaker? No. One rule becomes stronger.
- **Stronger.** On main, with main's files and main's test, an edit inside a d4 range is NOT caught: the stand-in stays GREEN with integration_final:810 changed. Main's own note says so: "a later edit inside one of d4's listed ranges would be replayed from the live file". With the correction the same edit is RED, because the d4 lines now come from `aafa0c0`.
- **The new placeholder is pinned.** For `_ROWS_THIS_COMMIT` the lines are still read from the disk file, as d4's were. The difference is that their content is now fixed by sha256, so an edit inside the rows ranges reds the test (row 1 of the table). The old d4 placeholder had no such pin.
- **A read failure stays a failure.** The disk read (`open(..., "rb")`) lets an `OSError` through, so the test stops with an error. It is never read as an absent file, which keeps hard rule 12.
- **The planted faults (mutants) on the three Step 1 files** (`mut2.py`, counted, not run):
  - W1 to W9, Q2d, L3, L4, Q4a, Q4b, Q4d, Q4e and Q4f each find their target text exactly once, both at HEAD and with the package.
  - L1 and L2 aim at `_B161_LINES[1]`. `_strip_b161` requires those lines exactly once, and the stand-in is green, so they are present.
  - Q2a and Q2e use `ADM_BLOCK`, which the test cuts out of the file itself. I did not evaluate it in my script (shown by reading only).
- Nothing else in `test_only.diff` changes test logic: no check was removed, no tolerance added and no gate skipped.

## Findings
None. No `proposed_s989a.diff` is written, because no correction is needed.

## Not tried, left to the lead
- **The whole `tests/test_discovery_boundary.py`, with its ~87 planted faults, was NOT run.** The task asks for "Run the file once whole" but also lists `test_discovery_boundary` under "Forbidden to run". I kept to the forbidden list and did not run it another way. My stand-in covers only the text part of `gate_nonscreen`, not its runtime parts, the CLI part or any other gate. The path grep before a run found no `/home/michael` or `distributed_prng_analysis` hits. `REAL_SETTINGS` is `ROOT/configs/discovery_boundary.json`, inside the tree.
- `test_hash_fields_b7_b9_b10_b11` was not run, as instructed. It is left to the lead.
- I did not read or run the package's other test files (`test_s935a`, `test_s947a`, `test_s956a` and the rest); they are outside this question.
- Row B166's line "Open for the lead: replace `_D4_THIS_COMMIT`" can be closed by the landing that carries this correction. I did not edit it.

## Files in this folder
`ATTACK_s989a.md`, plus my scripts: `cmp.py` (hunk list), `h.py` (hashes of the added lines), `textgate.py` (stand-in for the text check), `plant.sh` (plants one fault and restores the file), `mut2.py` (counts mutant targets). The logs are the outputs quoted above. No test log files were written.
Temporary folders: `/tmp/s989a_tree` and `/tmp/s989a_scr` are removed at the end of the job.
