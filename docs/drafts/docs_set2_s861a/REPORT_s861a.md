## Prior record

REPORT, documents set 2, made anew by s861a on `53f2404` (before it: s817a on `7569cf9`, s845a on `e08f9ba`).

**Base check:** `git rev-parse --short=7 HEAD` gave `53f2404`. **Inputs:** `sha256sum -c --quiet SHA256SUMS_lead` in `~/s861a_inputs`: exit 0, no output.

**Searches** (worktree, `53f2404`): `git grep -n -i -E` for the words of point 3 over `docs/`, `CLAUDE.md`, `AGENTS.md` (this scope takes in the catalog, TB rulings and requests, proposals, chapters, audits, the to-do, `BACKLOG.md`, `LEADS.md` and `docs/exchange/`), then narrower ones by file; `git grep -l <name> -- tests scripts '*.py'` for each changed path; `git grep -l <first figures of the sha256>` for each reworded file; `git apply --check` of the four old diffs. Searched for these points only; s817a's wider searches on items 61 and 62 were not run again.

**Labels:** the table in `READY_docs2.md`. No item changes a ruling.
**Not searched:** the hosts, the rigs, the Kamrui, SER8, the private repository, `logs/`, the record files themselves, the web.

## The old diffs on `53f2404`

| Diff | Applies | Now |
|---|---|---|
| `repo_line`, `runbooks_edit` | yes | kept, same bytes; the two sums in the Stage 4 runbook worked out again: right |
| `todo_rows_edit` | yes | in `todo_edit_docs2.py`, same text |
| `todo_edit` | no: the top line and row B234 have moved | in `todo_edit_docs2.py`. Rows A15, A26, B97, B139 come out as in the old set, apart from the folder's name and one date |

## Checks

- **Both orders:** the to-do script behind 26, join, 27 and before them; also between 26 and the join, and between the join and 27. All went through, and all 757 table rows come out alike, apart from the order of notes within a row and the made-up hashes. A second run is refused, and so is `--final` with an open mark.
- `scripts/todo_landing_check.py` on the edited tree (this set alone on `53f2404`): pass. `bash -n` on the two installer scripts: pass.
- `add_late.py` with made-up files: two texts and a record of two files gave 29 paths, right sums, no mark left, and the to-do script then passed `--final`. A second run stopped.
- No test file was run.

## Point 3: wording

**Changed, 7 places:** `docs/TODO_CONSOLIDATED.md:499` (row B158); `docs/TFM_SESSION_HANDOFF_20261120.md:16-17`; `docs/TFM_SESSION_HANDOFF_20261205_ADDENDUM_15.md:35`; `docs/TFM_HANDOFF_ARCHIVE_20261211_20261219.md:992` and `:1030` (the rule after a restart stays, now "Restart rule"); `docs/drafts/item7_v1/READY_STEP2_RECHECK_INPUTS_20261205.md:4`; `docs/drafts/step2_repair_v1/READY_STEP2_WIRING_20261124.md:267`. `docs/TFM_SESSION_HANDOFF_20261130.md` names none: its shutdown was planned.

Two recorded sums now name the older bytes: `docs/SESSION_CHANGELOG_20261206.md:53` (the item 7 report), and `READY.md` and `CHANGED_SENTENCES.md` of `documents_landing_set_s763a` (the archive).

**Left, 12 places, for the lead:**

| Place | What it is | Advice |
|---|---|---|
| `docs/drafts/documents_landing_set_s763a/archive/TFM_HANDOFF_ARCHIVE_20261211_20261219.md:992`, `:1030` | landed copy, held by that set's `SHA256SUMS` | leave |
| `docs/drafts/b156_landing_set_20261223/todo_edit.diff:21` | landed diff | leave |
| `docs/drafts/b161_landing_set_20261223/todo_edit_b161.diff:15` | landed diff | leave |
| `docs/drafts/b179_landing_set_20261223/todo_edit.diff:15` | landed diff | leave |
| `docs/TFM_SESSION_HANDOFF_20261121.md:115`, `:141`; `docs/SESSION_CHANGELOG_20261121_PWC_BACKUP_STAGE4.md:146` | the owner's own words on a BIOS setting; no cause of a restart | leave |
| `docs/drafts/item7_v1/REPORT_STEP0_6_TEST_RUN_READINESS_20261201.md:121`, `RUNBOOK_STEP0_6_TEST_RUN_20261201.md:144` | how a rig is started again, in general | leave |
| `docs/RIG_CRASH_FORENSIC_20260822.md:288-299`, `:356` (H2, open; also in the 2026-08-28 changelog `:275`, the to-do `:1047` and the GPU fault register) | an open hypothesis on a rig freeze, not a restart | the owner's call; not touched |

Not counted: texts that say which faults a test covers, and row B47 (Zeus's own power supply, the owner's words).

## Open for the lead

- **`CONVERSATIONS_20261225.md` has the old wording too**, in section 4b: its heading, its first sentence, and "before the cut". Suggested: "## 4b. The restart and his direction (11:16 to 11:45 AM)"; "Zeus, VM101 and the three rigs restarted at about 11:16 AM."; "four minutes before the restart." The owner's words there stay. s861a did not see the chat file or the record: look there as well.
- The same file has two headings "## 5"; the first ("The advisor adds it: ...") is filled by the second and can go.
- `FINDING_TRIGGERS.md` is neither on main nor in `RECORD_FILES.txt`. Row B129 therefore names section 7 of the conversations, which holds the finding. To land the file too, put it in the record folder.
- Item 59's four test results, the cutover, the backup's installing and the nine test files are written from the briefs; not checked here.

Nothing here measures hit rate.
