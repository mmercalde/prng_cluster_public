# X-M1-ITEM19B R1 - Alpha review request to Gemini: item 19, the command that sets up a stream's empty seal files once

Drafted by one Team Alpha agent (Claude, s840a), 2026-12-25; it wrote no code under review. By the job names, Codex built the command (`la19`, `lc19`) and corrected it (`ma19`) after one Claude agent attacked it (`l132a`, on `lc19`). **Gemini has not seen the command.** Yesterday's round `X-M1-ITEM19 R1` was on Package A, K4's header reader, and left the command and its state module out. **By my inputs, no independent reader has read the correction (`ma19`, `delta_since_lc19.diff`).**

## Prior record

**Searches run**, 2026-12-25, on `e08f9ba644ac26539ce91c08cf7dad38e92a5394`. "The record set": `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (holds `TB_RULING_REQUEST_*`), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`.

- S1 `grep -nE '^\| *(B176|B129|B183) ' docs/TODO_CONSOLIDATED.md`: `:509`, `:462`, `:516`. B176 read in full, the other two in part.
- S2 `git grep -lE 'B176|outcome_known_setup|outcome-known-setup|K4 part 2' HEAD -- <the record set>`: 11 files: the to-do list, Beta threads (B133, B183, NOTICE-WRITER, U2) and yesterday's Gemini round; read as names except B176 and parts of that round. **None is a request, review or ruling for the command.**
- S3 `git grep -lE '\b(la19|lc19|ma19|l132a)\b' HEAD -- docs`: none.
- S4 `git grep -n 'ITEM19' HEAD -- docs/exchange/GEMINI_LEDGER.md`: `:10`, Package A, 2026-12-24 10:38 PST.
- S5 `grep -nw 19 docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md`: `:45`, `:65`.

| Document | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:509`, B176 | The requirement; Package A landed (`f6f5ec3`); the command, its preflight and the check in the loop's binding still open |
| `:462`, B129 | The activation checklist this one-time step belongs on |
| `:516`, B183 | The header line; a 0-byte file means damage |
| Four-Track handoff `:45`, `:65` | "finish the necessary minimal setup route" |
| `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192` | The review route |

If a governing document is missing here, please name it.

| Item | Label |
|---|---|
| The command, its refusals, its record, the header line | ALREADY RECORDED (B176, B183) |
| Findings of `l132a`; what `READY_ma19.md` leaves open | ALREADY RECORDED in the two reports |
| Two remarks by s840a, marked below | NEW |
| The package | NEW to review |
| Anything that changes a ruling | none found |

**Not searched:** VM101 beyond this worktree, the Kamrui's other folders, SER8, the rigs, the private repository, `logs/` with the owner's ruling files (his words are copied from the lead's brief, the to-do list and the model request). No real stream file was opened.

## Request

- Owner approval: Michael, 2026-12-25 10:31 AM, "yes", to the advisor's question "May Gemini review items 19, 26, 35 and 43?" (passed on by the advisor at 10:33 AM)
- (a) The route: on 2026-12-23 10:31 AM he answered "yes to both- after sending post the m1 list" to the advisor's proposal, word for word: "Let Codex build Beta-class items too, with a different reviewer. A Claude agent attacks the code, and Gemini reviews it in Beta's place. The builder and the reviewer stay different models, which is what your rule protects." The second part of "both" (the number of Codex jobs) does not concern this review. Ruling file lines 5416 to 5426.
- (c) The same route stands in the workflow v1.4a, which the owner approved on 2026-12-23. `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192`, word for word: "Preserve the reported review routes: Codex-built code receives independent Claude attack and Gemini review (not Beta); Gemini-built code receives independent Claude attack and Beta review; other packages follow their existing authorized review classification. Do not silently substitute a reviewer to clear a queue."
- The owner on item 19, 2026-12-24, 8:07 PM: "Item 19: Yes. Complete the small corrective round for the four identified faults. Keep the existing scope."
- The route in (c) covers Codex-built code, and the advisor named this package for it.
- **Review class:** BEFORE COMMIT. Gemini's review is not binding and holds nothing. The lead verifies each finding; the owner decides.

### What the command does

C is `scripts/outcome_known_setup.py`, S `utils/outcome_known_setup_state.py`, K `scripts/outcome_known_backfill.py` (K4), P `prediction_generator.py`; TC is `tests/test_outcome_known_setup_command.py`, TK `tests/test_k4_outcome_known_backfill.py`. Lines are those of the applied package.

**When:** once for a stream, by the owner's hand, before the first seal; the page says before the first stage (`docs/drafts/m1_item19_setup_20261224/ACTIVATION.md:1-9`). Nothing else starts it.

1. **Look.** Without `--write` it prints the folder, lists old prediction output, says what it would do, and writes nothing (C:242, C:259-267).
2. **Refusal.** It stops and names the file on a sign of a seal, a grade or a first stage (C:106-196), or when one of the four files is there without its own record (S:195-201).
3. **Write.** Under the stage lock and the ledger lock it looks again, then makes the ledger, the receipts file, the floor log and the ledger lock, each with the one header line (C:279-300, S:303-345).
4. **Record.** `predictions/outcome_known_setup.json` holds who, when, the revision and the four hashes (S:372-381).
5. **Again.** A stopped setup is resumed under its first record; a finished one answers "already done" (S:195-248, C:262-264).
6. **K4** refuses a half or damaged setup as soon as any setup record is there (K:310-314, K:386-395, S:162-177). Without a record it goes on as before.

There is no switch.

### Base and copy

Base `e08f9ba644ac26539ce91c08cf7dad38e92a5394` plus `package_i19.diff`: 9 hunks in 7 files, five of them new, nothing committed. It is byte for byte the builder's `package_ma19.diff`, made on `63c72d7`. Checked by s840a in a `git archive` tree: it applies with `--whitespace=error-all`, no refit, and the seven files hash as `READY_ma19.md` lists them. Of the files the command relies on, only `agents/watcher_loop.py` changed between the two commits; the final cycle states and the workspace schema still agree with C:36-43. Its line numbers in the two reports are older than this copy.

### Records, in `docs/drafts/item19_setup_gemini_r1_20261225/`

| File | sha256 |
|---|---|
| `package_i19.diff` | `60c21b84d4d585efb24e298d5ed8902845548437a0a2bfbc2d40dbcef8f362a9` |
| `delta_since_lc19.diff` | `c0780faaf8ae1cd91e87c9fb8c85b285e3b4705459fd6744ffc61ba75838f21b` |
| `READY_ma19.md` | `c4d0aa4efe14b70ae322d8eeabc2b0b054dc36e32041818461d2107548908bd7` |
| `ATTACK_l132a.md` | `4aee2ce82e84d7a2ff369c06d1ff258e1f62a11a7db3496cc4e29b225422c62d` |

Please reach your own answers from the code first; each report is one reader's opinion.

## The attack, one line each

**`l132a`** (on `lc19`): BREAK 4, GAP 6, NIT 5. "Fixed" is the builder's word, with the place.

- BREAK 1, a finished cycle that names its sealed pool is not seen: **fixed** (C:115-116; TC:366).
- BREAK 2, the scraper's marks of the seal files are not seen: **fixed** (C:130-147, C:174-176; TC:383).
- BREAK 3, old Step 6 output makes main's folder refuse for good: **fixed**; it is listed and left as it is, and refused if it names a sealed pool (C:184-191; TC:405).
- BREAK 4, K4 does not start under plain `python3` without numpy: **fixed** (C:25-31, K:23; TK:612).
- GAP 1, binder, sealer and stage go on beside a half setup: **left, stated**.
- GAP 2, a receipts file with only the header closes the scraper's backlog: **left, stated** (`utils/scraper_guards.py:575-585`; the fault is on main, the command brings it out).
- GAP 3, few readers notice damage after setup: **left, stated**.
- GAP 4, the owner's page names neither folder nor venv: **fixed** (`ACTIVATION.md:2-7`; an empty folder name is refused, C:239-240; TC:423).
- GAP 5, 25 of 41 planted faults not caught: **in part**; five new faults for the corrections are caught, "wider planted-fault coverage remains open".
- GAP 6, nothing writes the loop's binding before the first grade: **left, stated**.
- NIT 1, wording after K4 or a first seal (S:246-248); NIT 2, local changes not recorded, and a failed `git` leaves the folder and the stage lock (C:269-289); NIT 5, a copied list of states (C:40-43): **left, not named in READY**. NIT 3, tests that need git data: no later word found. NIT 4, no base line: **fixed**.

**Open by the builder's own word.** The first line of `READY_ma19.md` is `BUILT: partly`: the completion record has no list of the old prediction outputs; the look and the write only print it (C:259-261, C:281-282; the record S:372-381). The builder says his brief allowed only the import fix in S.

**Two remarks by s840a, from reading, not run:**

- Step 6 writes its plain output first and seals after it (P:1431-1438, P:2283-2294), so a plain output looks the same whether or not a seal followed. The command judges it by field names, not by date (C:187-191). If such an output is the only thing left of a stream that sealed, it now counts as old output; before the correction it was refused.
- `l132a` also lists the notice `ERROR_FIRST_SEAL_UNKNOWN` as a sign about a seal that goes through. It still does unless it names a pool or a grade (C:192-195). I found no program on main that writes it; `utils/owner_notice.py:94` only knows the name.

## Proof

All numbers are the builder's (`ma19`, on `63c72d7`, one test file at a time). s840a ran no test.

| Check | Result |
|---|---|
| `test_outcome_known_setup_command.py` | 71 passed; the new tests on `lc19`: 8 failed, 4 passed |
| `test_k4_outcome_known_backfill.py` | 117 passed; the new test on `lc19`: 1 failed |
| Five planted faults, one for each correction | each caught |
| Probes: four old layouts, two Step 6 outputs | accepted, bytes unchanged |
| K4 and the look: plain, without site packages, in a venv | six runs, exit 0, same output for each command |

`l132a` ran `test_outcome_known_setup.py` on `lc19`: 90 passed. The builder names no run of it after the correction. By my inputs, not run by anyone: the landing proof, any test on `e08f9ba` with the package, the command on the real folder. Streams in the tests are made up.

## Scope

In scope: `package_i19.diff`. It can be answered by reading. Out of scope: Package A, K4's three stubs, the loop's binding and item 16, the scraper, the pipeline steps, any hit rate.

TFM is judged only by whether its prediction pools hit more often than `k/1000` on draws the sieve never saw. Nothing here measures that. Please apply no state-recovery test.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`. Please give a `file:line` for each claim about the code.

**Q1. Is a stream that ever had a seal always refused, as long as any trace of the seal is left?** Which trace is missed? C:97-99, C:106-116, C:130-147, C:150-196, S:195-201; the two remarks above; tests TC:36-56, TC:366, TC:383.

**Q2. Is an old folder with Step 6 output from before the stream accepted without a byte of that output changed?** Could a genuine old file be refused, by a field name or by its form? C:65-99, C:184-191, C:269-300; the writer P:1409-1438 and P:1443-1458; test TC:405.

**Q3. Does a stop at any moment leave a half set that is later taken for an empty stream, beyond what GAP 1 states?** And does the next setup always finish it? C:269-289, S:195-248, S:259-281, S:303-345; K4's side S:162-177, K:386-395; test TC:86.

**Q4. Does the reading command K4 work with plain `python3`, without numpy, on every path it can take?** K:20-23, C:23-31, K:310-314; `scripts/stage_release.py:270`, `:324`; `miner/__init__.py:19`; test TK:612.

**Q5. Is the missing list of old outputs in the completion record a fault to correct before landing, or a limit that can be stated?** C:259-261, C:281-282, S:100-116, S:372-381. The requirement asks for "a record of who ran it and when" (`docs/TODO_CONSOLIDATED.md:509`).
