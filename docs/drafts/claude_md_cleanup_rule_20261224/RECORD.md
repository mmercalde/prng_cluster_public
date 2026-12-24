# Record: two owner rules written into CLAUDE.md (2026-12-24)

Lands at `docs/drafts/claude_md_cleanup_rule_20261224/RECORD.md`. Documents only. Built by task s750a on base
`c7f34e3`.

## Prior record

1. **Searches run** (all on `git grep -n -F <phrase> HEAD` at `c7f34e3`, scope `docs/`, `AGENTS.md`, `CLAUDE.md`;
   phrases "Finished work lives", "lives in GitHub", "delete everything of that item", "outside git",
   "on every machine", "copies, moves or deletes", "full paths", "`/home/michael` itself",
   "this will not happen again", "removed at landing"; and `/bin/grep -rlE` of the same phrases plus
   "set -euo pipefail" and "byte check passes" over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`,
   `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
   `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`, `docs/drafts/`,
   `AGENTS.md`, `CLAUDE.md`).
2. **Documents found that decide or record the subject:**
   - `CLAUDE.md:434-438`, proof routine item 5: proof and scratch folders removed at landing (owner
     2026-12-19 5:18 PM, 6:12 PM, 7:11 PM).
   - `docs/TODO_CONSOLIDATED.md:460` (at HEAD), row B178: the same rule; DONE 2026-12-19 `b8a6dd4`.
   - Neither text of this record is on main: no hit for any of their phrases. The hits for
     "set -euo pipefail" are shell scripts and READY files that use the option; none states a rule.
     `docs/CLAUDE_CODE_REPORT_MINER_ADMISSION_STALL.md:381` and
     `docs/drafts/step06_v1/READY_STEP23_BATCH_V2_20261202.md:312` mention `/home/michael` itself in other
     contexts.
   - `AGENTS.md`: no proof routine and no item 5 (no hit for "removed at landing", "byte-check, then delete",
     "proof clone", "proof routine", "scratch folders").
3. **Items:**
   - TEXT 1, clean-up rule (owner 2026-12-21): NEW on main. It widens item 5's scope (every machine; inbox
     deliverables, evidence copies, agent worktrees; proof logs kept until the landing commit records the
     result). Approved by the owner 2026-12-21 per the advisor's file; added beside item 5, item 5 unchanged.
   - TEXT 2, copy, move and delete rule (2026-12-23 11:08 PM, after the owner's 11:05 PM words): NEW on main.
   - The owner's order to record both (2026-12-24 8:29 AM, "PLEASE MAKE A NOTE OF THIS AND CONFIRM ITS
     COMPLETED"): NEW.
   - Row B178: ALREADY RECORDED (DONE `b8a6dd4`); gets a dated note only.
4. **Not searched:** the host machines, the Kamrui and SER8, ser8 archives, the private repository, project
   files outside the repository, and `logs/e2e_session/` (git-ignored; the owner's words here are quoted from
   the advisor's file `~/s750a_inputs/texts/TEXTS.md`, sha256 checked against `SHA256SUMS_lead`, not from the
   ruling file).

## What changes

| Path | Change |
|---|---|
| `CLAUDE.md` | TEXT 1 added to proof routine item 5 as its last sentences, with "(owner 2026-12-21)" (lines 439-442); TEXT 2 added as item 6, with "(owner 2026-12-23 11:05 PM; advisor 11:08 PM)" (lines 443-446). 8 lines added, none removed or changed. |
| `docs/TODO_CONSOLIDATED.md` | Row B178 (line 462): one dated note at the end of its status cell. New "Brought current 2026-12-24 at this commit" line at line 5; the previous line's "this commit" becomes `b7c5e93` (line 7). |
| `docs/drafts/claude_md_cleanup_rule_20261224/RECORD.md` | This file. |

Both texts are word for word as in the advisor's file; only line breaks and the item's indentation differ.

## Owner words

- 2026-12-24 8:29 AM, on the rule missing from `CLAUDE.md`: "PLEASE MAKE A NOTE OF THIS AND CONFIRM ITS
  COMPLETED".
- 2026-12-23 11:05 PM: "this will not happen again" (TEXT 2 follows it; advisor's block 11:08 PM, point 5).
- 2026-12-21: TEXT 1 approved.

## Proof

Documents only: every changed path is a `*.md` file, so the cached BASE results for main stay valid
(`CLAUDE.md` proof routine item 2). Targeted proof by item 1: `docs/PROOF_CORE_LIST.md` (which includes
`scripts/todo_landing_check.py`) plus every test file that names a changed path. The list is in the s750a
report. No test was run by s750a.

## Proof and scratch folders

None kept. s750a's `git archive` trees were in a temporary folder outside every repository and were removed.

## Refitted by the finisher, 2026-12-24

Made on `c7f34e3`; item 5 landed before it as `684a012`. `CLAUDE.md` is byte for byte the set's. The to-do edit is remade on main's list: the same note on row B178, and the landing hash `684a012` for row B222 (row B202 has had its hash since item 5), so the line numbers above are two higher. No test on main reads `CLAUDE.md`: every mention of it in `tests/` is a comment, a docstring or a text of the test's own (searched 8:56 AM). The files that name the to-do list and the core list ran on 2026-12-24, 8:20 to 8:35 AM (`docs/drafts/m1_item5_landing_set_20261224/PROOF_RECORD.md`). `scripts/todo_landing_check.py` passed on this tree.
