# Apply report: 2026-12-07 recount of `docs/TODO_CONSOLIDATED.md` (task todoE, main `f2da380`)

Documents only. Nothing committed or pushed, no code changed, no suite run apart from
`scripts/todo_landing_check.py`, no GPU, no rigs. Files changed: `docs/TODO_CONSOLIDATED.md` and this report.

## Prior record

**1. Searches run.** This is an apply task over five status files that each carry their own prior record, so the
wide search was not repeated:

- The five inputs, read by section: `STATUS_A.md` (status table, counts), `STATUS_B.md` (result table, counts),
  `STATUS_C1.md` (rows, counts), `STATUS_C2.md` (rows, counts), `STATUS_D.md` (prior record, rows, counts), each
  under `~/.local/state/api-agents/worktrees/20261207-17*-todo{A,B,C1,C2,D}/docs/drafts/todo_recount_20261207/`.
- The s126d draft named by STATUS_D: `git diff` of `docs/TODO_CONSOLIDATED.md` in worktree
  `API/20261207-122907-s126d` (base `d97d26a`), the rows STATUS_D reuses.
- `docs/TODO_CONSOLIDATED.md` on `f2da380` by `grep -n` and line ranges only (section map; rows 71-128, 135-368,
  448-644; section 1, lines 370-415).
- Commits: `git merge-base --is-ancestor` and `git show --stat` for `c265d3c`, `d97d26a`, `af03612`, `f2da380`,
  `ccb1d75`, `1af34ab`, `75b4e8c`, `5fe26c7`, `fcd2aeb`, `7b10d2d`, `406c889`; `git show af03612` on the hash-fields
  and Brief I mutant suites; `git show d97d26a:meta_prediction_optimizer_anti_overfit.py` line 1712.
- Code and doc lines opened on `f2da380` for every applied change (listed per row below).
- The ten `logs/e2e_session/OWNER_RULING_*20261207.txt` files in the main checkout (all read in full; each under
  1.3 KB).
- Agent records outside the repository: the result files of s119a, s120a, s122a, s122d, s128a, s134b, s135a
  (searched for the claimed item); `.done`/`stderr.log` of s129a and s134a; the Beta reviews
  `X-R22-FINALFIT_R1` (s134a worktree) and `X-STEP1-RESUME_R1..R3` (s134b worktree), by their positions tables.
- `git -C ~/claude-api-agents log --oneline -3` (launcher `12ed355`).
- `python3 scripts/todo_landing_check.py` before and after.

**2. Records found that already decide or record the subject.** `docs/TODO_CONSOLIDATED.md:3-35` (the dated
currency and update paragraphs; the last before this task is s112d, 2026-12-06), section 1 (the 2026-11-11 and
2026-12-01 counts); `docs/drafts/item6_v1/RECHECK_SECTION3_ABC_20261204.md` and
`RECHECK_SECTION3_DEF_AND_4_20261204.md` (the 12-04 re-checks the status files start from); the s126d draft
(never landed; superseded by this file for the rows reused).

**3. Labels.** Every status change below is `ALREADY RECORDED` (a row exists; the change is a status update from a
commit or a line opened). The 12 new rows are `NEW` (each says "NEW 2026-12-07 (recount)"). The section 1 split of
OWNER into QUESTION, HAND and CLEANUP and the "Owner questions open" list are `NEW` (asked for by the task).
`CHANGES A RULING`: none. (The Gemini-builder row records the owner's 2026-12-07 14:14 ruling, which itself
supersedes `OWNER_RULING_gemini_role_20261126` on code writing; this file only records it.)

**4. Not searched.** The host (Zeus Proxmox), the rigs, ser8 archives, the private repository, project files outside
the repository, `~/tfm_inbox/`, the 2-hourly state backup and `~/bin/tfm_state_backup.sh`, the run trees
`~/run06r*`. `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`,
`docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md` and `docs/exchange/` were not searched by
this task beyond the lines cited below; the status files searched them for their ranges.

## Applied: 39 status changes, 12 new rows, 22 dated notes, 20 anchor fixes

Each changed row carries `[2026-12-07 recount: …]` at the front of its status cell (§0, §0b) or item cell (§3, §4);
the old text stays after it. Changed anchors keep the old value as "(2026-12-07 recount; was: …)".

**Status changes (39).**

| Row | New status | Evidence opened |
|---|---|---|
| §0 R-22 | IN REVIEW, NOT LANDED | Beta `X-R22-FINALFIT_R1` positions table (Q1, Q2, Q4, Q5 LIVE); rulings r22_r1_no_halt, r22_package_finish, gemini_r22_and_builds |
| §0 item 7 | PARTLY (Lane 1 gate v1 landed) | `c265d3c` stat; `agents/watcher_loop.py:1163-1172`; `configs/walk_forward_gate.json:6` |
| §0 H2, S5, A6, non-path checkpoint (4) | DONE, LANDED `f2da380` | `prediction_generator.py:85-86`, `:118-135`, `:519-550`, `:1309-1350`; `f2da380` stat (test file) |
| A1 | LANDED | `c265d3c`, `d97d26a` |
| A13 | DONE | `5fe26c7` subject; `AGENTS.md:99-102` |
| B21 | DONE, LANDED | `watcher_policies.json:120-121`; `git log -S` → `ccb1d75` |
| B39 | DONE, LANDED | `75b4e8c` subject; `tests/test_b39_s149_no_alias_write.py` exists |
| B43 | PARTLY | `af03612` diff of the three suites ("TEMP COPY ... the tracked tree is never written") |
| B44 | owner answered Q1-Q4; waits on NONE | `OWNER_RULING_b44_selfplay_questions_20261207.txt` |
| B57 | DONE, LANDED | `docs/REMOTE_NODE_SETUP_CHECKLIST.md:51`; `preflight_check.py:13-14`, `:63` |
| B64, B65, B66, B70 | DONE | the four test files and READY records in `c265d3c` stat; `configs/walk_forward_gate.json:35-36` |
| B67 | PARTLY (runs 1, 2 ran) | `docs/SESSION_CHANGELOG_20261206.md:112` |
| B68 | DONE | runbook `:1733`, `:1748` |
| B71, B72, B73, B74 | DONE, LANDED (B73: repo side) | `tests/test_walk_forward_gate_fixpass_s109e.py:3-9`, `:55`, `:166`, `:283`, `:390` |
| B76 | DONE, LANDED | `scripts/make_run_cut.py`, `tests/test_make_run_cut.py` exist |
| B79 | PARTLY | `watcher_policies.json:136` |
| B81, B90 | DONE | `ccb1d75`, `1af34ab` subjects |
| B83 | DONE | `preflight_check.py` linger check; `tests/test_step2_recheck_inputs_s109f.py` exists |
| B88 | DONE | `ccb1d75` subject ("s109v docs") |
| B92 | DONE, LANDED | `c265d3c`, `d97d26a` |
| B99 | PARTLY | `agents/watcher_agent.py:3760` |
| B108 | DONE, LANDED | `tests/test_why_report_auto.py:51`, `:255`, `:275` |
| B109 | HIGH (still OPEN) | `OWNER_RULING_run3_decisions_b109_high_20261207.txt` |
| §3 :483 selfplay promotion seam | PARTLY | `chapter_13_acceptance.py:242`, `:258`, `:80-83` |
| §3 :522 Run Step 2 | PARTLY, waits on FLEET | `RESULT_STEP0_6_RUN1_20261205.md:153`; changelog `:112` |
| §3 :533 Phase 3A vmap | SUPERSEDED | `fcd2aeb` subject; §0 row and §3(b) vmap row |
| §3 :541 accumulator backup | SUPERSEDED by C18 | C18 text "`.s172_accumulator/` added" |
| §3 :545 `.gitignore` | PARTLY | `.gitignore:42`, `:75-78` |
| §3 :588 walk-forward simulation | DONE, LANDED `c265d3c` | `c265d3c` stat; `agents/watcher_loop.py:1163-1172` |

**New rows (12).** §0: R-22 CatBoost, R-22 LightGBM, R-22 attack R-4, R-22 attack R-2 (after R-22); Step 1
progress JSON and Step 1 R3 Finding 1 docs (after the Step 0-6 row); reds measured 2026-12-07 (after the hash rows;
the s126d text with item (b) moved to B117 and item (c) re-worded); LL-15/LL-16 study identity (after LL-1..LL-18).
§0b (B): Gemini X-B43-TESTFIX F1 docs (after B43); B117 hash-fields B9 gates, DONE `af03612` (after B116). §3 (e):
Gemini as a builder; launcher notes. Each was checked against the record it cites (s113a/s114a/s119a/s120a/s122a/
s128a/s134b result text; the R3 review `:42-44`; `af03612` diff of the hash-fields suite; ruling files).

**Dated notes (22), status unchanged.** §0 Step 0-6 (Run 3 decisions), LL-1..LL-18, the "Not numbered" paragraph
(R-22); B10 (seeded split in the package; unseeded-split note, `docs/CHAPTER_6_AUDIT.md:140` and line 1712 on
`d97d26a` opened), B87 (Q5 answered), B106, B107 (Beta R1-R3 positions opened), B110 (no change for B110-B115);
§3 :454, :477, :488, :499, :527, :544, :555, :565, :567, :573, :576; §4 :634, :636, :637.

**Anchor fixes (20), the stale references STATUS_B names and those STATUS_C1/C2 name.** :477
(`watcher_agent.py:3512`, `:4748-4756`), :489 (`:3562-3565`, `:3483`), :490 (`:3567-3572`), :491 (`:3525-3532`,
`:3381-3388`), :492 (`:3534-3539`, `:3396-3401`), :493 (`:3522`), :494 (`watcher_agent.py:1843`), :527, :531,
:532, :533, :535, :544, :549, :550, :555, :556, :565, :573, :579. Each new line was opened and matches.

## Not applied, with why

1. **:113 reds on `71fc169`, "UNKNOWN for P5"** (STATUS_A): needs `tests/test_loop_entry_replay.py` re-run; no suite
   run here. Row unchanged.
2. **B101 → UNKNOWN** (STATUS_A): the evidence is a host file in `~/run06r1b_20261205`; not checked.
3. **C18 → "UNKNOWN for the land-2 part"** (STATUS_A): whether the owner applied the v4/v5 backup patch is a host
   fact; not checked.
4. **C61, C73, C79 → UNKNOWN** (STATUS_A): "in-flight" labels on host folders; host not checked.
5. **B43 → DONE** (STATUS_D): applied as PARTLY instead. The row's scope is every suite without strict credit;
   `af03612` fixes the three that wrote into real source files, and the 14 + 94 remain (STATUS_A agrees).
6. **R-22: "All four LIVE fixed in the package (s129a, s134a)"** (STATUS_D): not confirmed. Both agents ended
   `exit 143` with an empty `result.json`; the s134a worktree holds the R1 review, the s129a worktree only a probe
   script. The row says the fixes are not confirmed.
7. **Gemini builder: "Trial of 3 builds IN PROGRESS (g1v/g2v/g3v)"** (STATUS_D): no record opened; dropped from the
   row. The two owner questions are kept, marked as the lead's (they are not in the ruling file).
8. **§3 :522 waits on OWNER** (STATUS_C1): kept FLEET. The remainder is a fleet run; that the owner launches it is
   true of every fleet row.
9. **§4 :636, :637 → SUPERSEDED** (STATUS_C2 candidates): need the owner's yes; recorded as notes, still UNKNOWN.
10. **§3 :499 S179 overlap with the sealed-pool ledger** (STATUS_B): not checked (needs a read of
    `TB_RULING_S179_IMPLEMENTATION_AUTH.md` §2.5/§6); recorded as an open question in the note.
11. **§3 :544 fold into B79** (STATUS_C1): a suggestion for the owner; written into the note, not done.
12. Informational evidence on rows that stay CURRENT, not written into the file: §0 :80 (its "(no later commit
    touches …)" is out of date, `ccb1d75` touched the file; option 2 still not built), §3 :564, :572 (related to
    B106/`07e018b`), §4 :633 (host re-check), :639 (Phase A documents on main, also said in :555 and A24). No
    status depends on them.

Pre-existing, not touched: §0 row "B-2 (attack s54x)" (line 98 on `f2da380`) has 3 cells in a 4-column table.

## Counts

Rows are counted once each (a multi-entry row counts once). OWNER is split: QUESTION (owner decision on design or
behaviour), HAND (owner-only file edit or action: governed or hand-landed file, host, ser8, his own record), CLEANUP
(keep, back up or retire folders, branches, git objects; B46).

| | FLEET | OWNER | (QUESTION / HAND / CLEANUP) | REVIEW | NONE | DONE | SUPERSEDED | UNKNOWN | Rows |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Before (`f2da380`, as written) | 25 | 130 | not split | 71 | 98 | 58 | 0 | 11 | 393 |
| After (this file) | 24 | 129 | 46 / 14 / 69 | 65 | 90 | 84 | 2 | 11 | 405 |

After, by section (the table in section 1 of the list):

| Section | FLEET | QUESTION | HAND | CLEANUP | REVIEW | NONE | DONE | SUPERSEDED | UNKNOWN | Rows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5 | 1 | 1 | 0 | 5 | 24 | 21 | 0 | 0 | 57 |
| 0b (A) | 1 | 7 | 1 | 3 | 0 | 6 | 7 | 0 | 0 | 25 |
| 0b (B) | 6 | 27 | 4 | 5 | 2 | 33 | 41 | 0 | 0 | 118 |
| 0b (C) | 0 | 1 | 0 | 60 | 0 | 4 | 14 | 0 | 0 | 79 |
| 3 (a)-(c) | 10 | 1 | 3 | 1 | 25 | 13 | 0 | 0 | 0 | 53 |
| 3 (d)-(e) | 1 | 5 | 1 | 0 | 16 | 8 | 0 | 2 | 0 | 33 |
| 3 (f) | 1 | 4 | 4 | 0 | 17 | 2 | 1 | 0 | 0 | 29 |
| 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 11 | 11 |
| **Total** | **24** | **46** | **14** | **69** | **65** | **90** | **84** | **2** | **11** | **405** |

How the classes were read. §0 and §0b: STATUS_A's per-row class, with these exceptions: the rows under "Not
applied" 1-4 keep their pre-recount class; R-22 → REVIEW; B44 → NONE (questions answered; Q2 puts the NN on CPU).
§3: the waits-on column, with STATUS_B/C1/C2's changes as applied above. OWNER split, by row: HAND = §0 `.gitignore`
lines, A14, B20, B34, B77, B100, §3 :513, :515, :516, :551, :574, :576, :580, :581; CLEANUP = A20, A23, A25, B46,
B53, B54, B56, B102, C13, C14, C17, C18-C24, C26-C61, C65-C69, C71-C79 and §3 :514; every other OWNER row is QUESTION
(the 46 lines of the "Owner questions open" list). Sections 5 and 6 (38 and 53 table rows, closed earlier) are not in
the 405.

## Landing check

- Before (on `f2da380`, unedited): `FAIL C4 line 5: currency hash f66b534 is 22 commits behind HEAD (limit 15)`, rc 1.
- After: `todo landing check: pass against base HEAD`, rc 0 (new currency line "Brought current 2026-12-07 at
  `f2da380`").
