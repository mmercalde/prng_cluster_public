# Record: the owner's permanent directive in CLAUDE.md and AGENTS.md (2026-12-24)

Documents only. Made by the Alpha lead on `1b618e0bde8a5a4752203b67549a982239a3d367`.

## Prior record

- Searched on this base: `git grep -n -i -F` for "PERMANENT OWNER DIRECTIVE", "Functionality over landings", "Reuse before building", "working toward functionality" over the whole tree. Only "reuse before building" has a hit: Beta's v1.4a strategy, `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:151` (and its landing copy). The directive itself is NEW on main; it agrees with that line.
- Near it, unchanged: `CLAUDE.md` "Necessity before development" and "Prior record first"; `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md`; `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md`.
- Changes a ruling: row B139 (owner 2026-12-24 6:51 PM), and the Kamrui's six jobs (owner 6:07 PM).
- Not searched: the hosts, SER8 archives, the private repository. The owner's words come from the advisor's page `claude/ADVISOR_TO_LEAD_PART2.md` (7:18, 6:54, 6:12 and 6:09 PM blocks) and stand in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`.

## What changes

| Path | Change |
|---|---|
| `CLAUDE.md` | the directive before "The yardstick" (25 lines, sha256 of the section `d6c59c13953f2de45840d790eb9a69a2320a716613c2f1a7eeee1b2fc751f265`); section 3a: five jobs on the Kamrui instead of six, with his words |
| `AGENTS.md` | the same section before "1. What this project is" |
| `docs/TODO_CONSOLIDATED.md` | the top line; one paragraph at the head of section 0; a note on row B139; the landing hash `1b618e0` |
| this file | new |

Lines of `CLAUDE.md` below the section move down by 25.

## What TFM can do now that it could not before

Nothing by itself: these are rules, not a function. Every session and agent reads them at its start.

## Proof

Every changed path is a `*.md` file; the cached results of main stay valid. To run: `docs/PROOF_CORE_LIST.md` with `scripts/todo_landing_check.py`, and the test files that read the to-do list. No proof or scratch folder is kept.
