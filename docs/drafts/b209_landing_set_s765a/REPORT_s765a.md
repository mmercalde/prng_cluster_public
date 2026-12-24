## Prior record

**Searches run** (worktree at `16b1e35c5f96b47183c636a2ac045a73233a0820`, 2026-12-24):

- `git rev-parse --short=7 HEAD`: `16b1e35`, as ordered. `sha256sum -c --quiet SHA256SUMS_lead` in `~/s765a_inputs`: nothing printed, exit 0.
- S1 `git grep -lE 'B209|s753a|l062a|s746a|s765a' HEAD -- docs/PROJECT_FILE_CATALOG.md 'docs/TB_RULING_*' 'docs/PROPOSAL_*' 'docs/CHAPTER_*' 'docs/*_AUDIT.md' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` (`TB_RULING_*` covers the requests): `docs/TODO_CONSOLIDATED.md` and `docs/exchange/from_beta/X-U4-SCRAPER_R1_BETA_REVIEW.md`. Nothing in the others.
- S2 `git grep -nE 'utils\.owner_notice|utils import owner_notice|owner_notice\.py|import owner_notice' HEAD -- '*.py' '*.sh'`: the module's own three test files and two files under `docs/drafts/`. No program on main imports the module.
- S3 `git grep -nE 'B209|owner_notice' HEAD -- docs/exchange/DEFERRED.md`: no hit by name; read `:64-70` (X-NOTICE-WRITER R1 Q1, Q2, Q4, Q5).
- Read: the to-do at line 26 and rows B135, B137, B205, B206, B208, B209; `X-U4-SCRAPER_R1_BETA_REVIEW.md:61`; `scripts/todo_landing_check.py` (all checks, `:1-60`, `:150-347`); `scripts/owner_land.py:75-95`, `:525-560`; `scripts/gate12_parity_gate.py:174-185`; `docs/PROOF_CORE_LIST.md`; the patched module at the lines cited in the READY.

**Documents that decide or record the subject:** rows B205, B206, B209 of `docs/TODO_CONSOLIDATED.md` (`:497`, `:498`, `:501`) and its line 26; `X-U4-SCRAPER_R1_BETA_REVIEW.md:61` (B209 before U4); `docs/exchange/DEFERRED.md:67`, `:69` (Beta Q2, Q5, closed by this package); in the inputs, not the repository: `READY_s753a.md`, `ATTACK_s746a.md`, `ATTACK_b209_fix1.md`, the model set `READY_i25_land.md`.

| Item | Label |
|---|---|
| The package and its limits 1 to 10 | ALREADY RECORDED (`READY_s753a.md`; now in `records/`) |
| s746a's findings | ALREADY RECORDED (`ATTACK_s746a.md`, `READY_s753a.md`) |
| l062a's G1, G2, N1 to N5 | ALREADY RECORDED in `ATTACK_b209_fix1.md` (inputs); NEW to the READY and the row |
| G1 sentence corrected to the code: at the path look and the folder creation only, not "in the middle of a call" | NEW (read at `utils/owner_notice.py:1189`, `:1294`, `:1368-1370`, `:1503-1505`) |
| Rows B135, B137, B208 get `16b1e35` | NEW (required by check C2) |
| B209 lands before U4 | ALREADY RECORDED (`X-U4-SCRAPER_R1_BETA_REVIEW.md:61`) |
| DEFERRED.md `:67`, `:69` describe holes this closes | ALREADY RECORDED (`todo_rows_s753a.txt` section 4); not edited here, the lead's call |

Nothing here CHANGES A RULING. No gate, wait, authority mechanism or definition of success is added.

**Not searched:** `logs/` (the ruling files; RF:5641 is cited from Beta's review, not read), VM101 outside this worktree, SER8, the Kamrui, the rig hosts, the private repository, project files outside the repository, U4's package (not on main, not in the inputs).

# s765a: B209, the landing set (documents only)

Base `16b1e35`, main `16b1e35`. Machine: VM101 (`zeus-ubuntu-vm`). No test, no program of the repository was run.

## 1. The READY (`READY_b209_land.md`)

- l062a's two gaps and five nits, each with file and line on `16b1e35` + package. The module is byte-identical to l062a's, so its line numbers hold.
- **G1, read at its lines first.** The order's sentence said "in the middle of a call". The code hides a caller's `RuntimeError` or `TypeError` only at two steps: the path look (`_lstat_or_none`, `utils/owner_notice.py:1189`) and the folder creation (`_ensure_parent_dir`, `:1294`). At open, read, write and parse the `in_open` flag lets it out raw (`:1368-1370`, `:1503-1505`). l062a's output agrees: hidden at `lstat`, `mkdir` and one `stat` (inside `mkdir`), never at `open`. The sentence used, in the READY and the row: "If a caller sets its own time limit and that raises a `RuntimeError` or `TypeError` while the module looks at a path or makes a folder (`utils/owner_notice.py:1189`, `:1294`), the caller sees `NOTICE_WRITE_FAILED` and not its own error; nothing on main does that, and no notice is lost or doubled." "Nothing on main does that": S2 finds no program that imports the module.
- s746a's findings: B1, G1, G2 and N3 closed; N1, N2, N4 are limits 3, 4, 1.
- N3 and N5 corrected sentences of `READY_s753a.md` are written in.
- **The three expected failures** are F9 (`tests/test_owner_notice_attack_s572a.py:228`), A2 and A4 (`tests/test_owner_notice_attack_s581a.py:115`, `:158`), pinned with `@unittest.expectedFailure` on main and with the package. They are not reds. The proof list names them so the counts are read right; it needs no exception for them.

## 2. The to-do (`todo_edit.diff`, 43 lines, three hunks)

- **Row B209:** s753a's NEW text (`records/s753a_fix1/todo_rows_s753a.txt`) with its placeholders filled (`DONE this commit (2026-12-24)`, the record, "attacked again by l062a (BREAK 0, GAP 2, NIT 5; ready to land); landing set s765a") and two sentences added after "can still raise raw.": G1 as above, and G2. Every OLD text of s753a's file is on `16b1e35` exactly once (`records/s765a_checks/apply_check.txt`).
- **Rows B205, B206:** s753a's sections 2 and 3, as written there.
- **Rows B135, B137, B208** said "this commit" from the last landing. `scripts/todo_landing_check.py` C2 (`:172-184`) fails any unchanged row that says it, so each gets `16b1e35`, in the form row B119 uses (`DONE \`6f70b93\``). The old header line 5 gets `16b1e35` too (C2 reads table rows only, so this follows the habit, not the check).
- **New header line** at line 5. C4 (`:203-225`) takes the first "Brought current … at \`<hash>\`" in the first 30 lines: after the edit that is line 7, `16b1e35`, 0 commits behind.
- Read against the other checks: C1 passes (code and to-do both change); C3 resolves `16b1e35`; C5 and C6 do not apply (no LANDED status; B206 stays OPEN, not NOT BUILT). Expected result by reading: pass, with one NOTE for row B209. Not run.

## 3. The landing set

- `package_b209_land.diff` is byte-identical to `package_s753a.diff`: the five paths did not change between `684a012` and `16b1e35`. Its changed lines are therefore the package's own, byte for byte. Both diffs pass `git apply --check` on a `git archive 16b1e35` tree; the five files then equal s753a's `files/`.
- `landing_paths.txt`: 6 repository paths (5 package + to-do) and 23 files of this folder; 29 in all. **By hand: 0.** `scripts/owner_land.py` refuses a path only if it is in `GOVERNED_FILES` (read from `scripts/gate12_parity_gate.py:174-185`), in `HAND_LANDED_FILES` (`agents/watcher_agent.py`, `gate12_launch.sh`, the parity gate itself; `:86`) or under `HAND_LANDED_DIRS` (`miner/`, `agent_manifests/`; `:87`); the check is `check_governed`, `:535-550`. None of the 29 is.
- `PROOF_LIST_b209.md`: 27 files (A 4, C 9, core 14, D none), with machine notes. Three need git history.
- `records/`: s753a's READY, delta and to-do text; both attack reports; l062a's G1, G2, N1, N3 outputs, its suite summary and its G1 script (as `.py.txt`); s765a's apply check and its two text scripts (as `.py.txt`).

## 4. What the next landing needs (U4, M1 item 1's collector)

U4 lands directly behind this one and its to-do edit is refitted on this one. After this edit, the lines of `docs/TODO_CONSOLIDATED.md` it touches are:

| Line after the edit | What | What U4's refit does |
|---|---|---|
| 5 | New header "Brought current 2026-12-24 at this commit" (B209) | becomes "at \`<B209 hash>\`"; U4 adds its own header above it |
| 6 | blank line added | none |
| 7 | the old header, now "at \`16b1e35\`" | none |
| 429, 431, 502 | rows B135, B137, B208, now `16b1e35` | none |
| 499, 500 | rows B205, B206 | none unless U4 wires the grader or the release (row B206); it does not by its description |
| 503 | row B209, "DONE this commit" | must get the B209 hash, or C2 fails |

The diff's hunks on `16b1e35` are `@@ -2,7 +2,9 @@`, `@@ -424,9 +426,9 @@`, `@@ -494,11 +496,11 @@`. Rows U4 is likely to change (C25 at 548 after the edit, B78 at 372) are not touched here.
G1's sentence says "nothing on main does that". U4 is the first program to call the module. Its refit should check whether it sets a time limit whose handler raises `RuntimeError` or `TypeError` around a notice call. I could not check this: U4 is not on main and not in the inputs.

## 5. If item 20 or item 6 lands first

Run from a clone at the new main:

```
git diff --quiet 16b1e35 HEAD -- utils/owner_notice.py tests/test_owner_notice.py tests/test_owner_notice_attack_s572a.py tests/test_owner_notice_attack_s581a.py tests/test_owner_notice_b209.py && echo PACKAGE-PATHS-UNMOVED
git diff -U0 16b1e35 HEAD -- docs/TODO_CONSOLIDATED.md | grep -E '^@@|^[-+]\| B(135|137|205|206|208|209) /'
```

If the first prints nothing, the package moved and must be regenerated. In the second, any `@@` hunk shows a line that moved. Every landing adds a header line at the top and fills the previous "this commit", so `todo_edit.diff`'s first hunk will need a refit after any landing (the header and those rows). If no `+`/`-` line names B135, B137, B205, B206, B208 or B209, the row edits only shift by the inserted line count and can be reapplied with `records/s765a_checks/edit_todo.py.txt`. Its OLD texts stay valid except the B135/B137/B208 "this commit" cells and the header, which the earlier landing will already have filled.

## 6. Limits of this job

- No hit-rate claim; nothing here is judged by a seed.
- **One read refused:** a `grep` of the item 25 model's `PROOF_LIST_i25.md` for its machine notes was denied. I did not retry it another way. The machine notes in `PROOF_LIST_b209.md` come from `CLAUDE.md` section 3a and my own reads of the test files, not from the model's list.
- The proof list's counts for groups B and C, and the expected landing-check result, come from reading, not running.
- Nothing was killed for memory. No commit, push, branch or stash. No network. No data, pointer, draw, ledger or key file was opened.
- Scratch: `/tmp/s765a.5QHw8g`, `/tmp/s765a.UHKAJu`, a third archive tree for the apply check (removed in the same command), `/tmp/s765a_tools`, `/tmp/s765a_pkg.diff`, `/tmp/s765a_todo.diff`. All are removed at the end of the job.

## Files

See `SHA256SUMS` (every file in this folder except itself).
