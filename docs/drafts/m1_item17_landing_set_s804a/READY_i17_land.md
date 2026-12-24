## Prior record

**Searches run** (task s804a, 2026-12-24, worktree HEAD `ebb6f68`), with Q = `X-M1-ITEM17|M1-ITEM17|ITEM17|item 17\b|B232|release_status|test_b140_loop_staged_name|m1_item17`:

- S1 `/bin/grep -rlE Q docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`: five hits. Four are Beta's round X-M1-ITEM17 R1, on main since `e221909` (`docs/exchange/to_beta/X-M1-ITEM17_R1_ALPHA_REVIEW_REQUEST_release_status.md`, `docs/exchange/from_beta/X-M1-ITEM17_R1_BETA_REVIEW.md`, `docs/exchange/LEDGER.md:193`, `docs/exchange/DEFERRED.md:77-79`, the relay's deferral of Q1, Q3, Q6). The fifth, `docs/exchange/to_beta/X-6P2-SCRAPER_R2_ALPHA_REVIEW_REQUEST_rev7.md:65`, is "REV7 §14 item 17", another list (s793a read it). Row B232 is free on main.
- S2 `/bin/grep -rlE Q docs/drafts`: one hit outside this folder, `docs/drafts/selfplay_u34_20261210/ATTACK_s408a.md:321`, read: a selfplay gate, not this item.
- S3 `/bin/grep -nE '^\| (B140|B201|B204|B222|B226|B230|C25) ' docs/TODO_CONSOLIDATED.md`: `:445`, `:506`, `:509`, `:521`, `:529`, `:530`, `:562`; B140, B201, B222 read in full and the same bytes as on `4128f4f`; B204's status cell read; B230 is the table's last row.
- S4 `/bin/grep -nE 'items? 16 and 17|16/17|item 17|item 45|item 25' docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md`: `:49`, `:65`, `:109`, as s793a found.
- S5 `scripts/owner_land.py:1-56`, `:80-92`, `:240-248`, `:513-600`, `:700-712`; `scripts/gate12_parity_gate.py:170-185`.
- S6 the inputs (`~/s804a_inputs`, 41 files, `sha256sum -c --quiet SHA256SUMS_lead`: exit 0, no output).

**Documents that decide or record the subject**

| Document | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md:445` (B140) | The loop's two refusals print the label; owner 2026-12-11 09:52: "The watcher_loop message change is its own small package; it must land before the loop's real mode, no sooner needed." |
| `:506` (B201) | The label function; `agents/watcher_loop.py` is one of its callers to come |
| `:521` (B222) | Item 5: the reader stops every read on the four kinds; "the brief of M1 items 16 and 17 closes it before the first caller" |
| `:529` (B226), `:562` (C25) | Item 6's first part, real writes refused; REV9 is not on main |
| `docs/exchange/from_beta/X-M1-ITEM17_R1_BETA_REVIEW.md` (on main, `e221909`) | Beta R1 on the l077a form: no LIVE objection |
| `docs/drafts/m1_item5_landing_set_20261224/PROOF_RECORD.md:14-18`; `docs/exchange/from_beta/X-M1-ITEM5_R1_BETA_REVIEW.md:56-64` | Item 5's Q4 goes to the brief of items 16 and 17; open, item 16's |
| `land_elsewhere/READY_i17_s801a.md` (lands at `docs/drafts/m1_item17_behind_s801a/READY_i17_s801a.md`) | The builder's last READY: files, tables, 24 limits, work named for other items |
| `records/` (this folder) | The attacks, rounds and reads before it (list below) |

**Labels**

| Item | Label |
|---|---|
| The package, its rounds, attacks, reads, Beta's review, the 24 limits | ALREADY RECORDED (`land_elsewhere/READY_i17_s801a.md`, `records/`, Beta's review on main) |
| Row B232 and its notes on B140, B201, B222 | NEW (to-do text; nothing new in substance) |
| Item 25's module imports the loop, so three files join the proof list | NEW (records only, `PROOF_LIST_i17.md`) |
| The logs of s801a stand in `records/s801a/run_logs/` (named `logs/` in its REPORT and sums), because `.gitignore` leaves out every `logs/` | NEW (landing mechanics, `landing_paths.txt`) |
| The last round s796a beyond two rounds, on the owner's yes of 2026-12-24 1:36 PM | ALREADY RECORDED as the lead's brief states it; the ruling text is not read here |
| Anything that changes a ruling | none |

**Not searched:** `logs/` (git-ignored, not in this worktree; the owner's 1:36 PM yes and Beta's RF:5593-5600, RF:5626 are not read), the host beyond this worktree, the Kamrui, SER8, the rigs, the private repository, REV9, project files outside the repository, the landing sets of items 25, 7 and 45 (only their packages were given).

## READY

**Last delta attack s791a** (on round 2, s788a's package, base `4128f4f`): **BREAK 0, GAP 5, NIT 4**. "Ready to land: yes, if limits 11, 19 and 20 are corrected." E1 to E5, N1 to N4 (`records/ATTACK_s791a.md`). Planted faults: 3 of 10 caught.

**Last round s796a** (on `e221909`, the owner's yes of 2026-12-24 1:36 PM): E1 and E2 closed, the planted faults 10 of 10 and 7 of its own caught; E4 not closed (it cannot hold together with E1 for what the loop notes; limit 11). Grid: 0 of 54,432 held sums printed (108 before). Replay: 199 of 211 calls the same, the 12 others the damaged markers Q3 asks for. 0 red only with the package (`records/READY_i17_s796a.md`, `records/REPORT_s796a.md`).

**Last read s800a** (on `ebb6f68` with the s796a package): **BREAK 0, GAP 2, NIT 4. "Ready to land: yes."** G1 and N1, N2, N3 went into limits 11 and 20 and the landing path of the READY (`records/READ_s800a.md`).

**This fit s801a** (on `ebb6f68` with items 25, 7, 45 and lw45): 0 program lines changed, only the test file (51 lines in, 5 out); item 45's new print `_halted` covered; the read's 4 faults caught, 4 of 4, and 4 of its own at `_halted`, 4 of 4; 7 suites, 0 red. Limit 24 new (`land_elsewhere/READY_i17_s801a.md`, `records/s801a/REPORT_s801a.md`).

**E4 is a stated limit (owner, 2026-12-24 2:39 PM, his yes to it through the advisor)**, limit 11; the builder's READY says so in place of its open mark. After one damaged block, a released version's own pointer sum can stay hidden for the rest of the process, so `SNAPSHOT_CHANGED` gives the short text. The read wrote a rule in words that would keep both E1 and E4; it is not built and not tested. s800a: "It need not hold up the landing."

Base: `ebb6f688efc8799fb95d4d133ac5dfed2c719c78` (main, item 49), and the package belongs on it **after items 25, 7 and 45** (`package_i25_on_item20.diff`, `package_i7_on_item25.diff`, `package_i45_land.diff`, `package_lw45.diff`). Proof and scratch folders: none left (s804a's archive trees under `/var/tmp/s804a_t` are removed at the end of the job).

Order: items 25, 7 and 45 land first. **Then one commit**, this set: the package, the to-do, the builder's READY at its own path and this folder (`landing_paths.txt`, 42 paths). Beta's exchange of item 17 is already on main (`e221909`). The targeted proof (`PROOF_LIST_i17.md`, 49 lines, 6 to run again) is not run here.

## The limits to read first

- **Limit 24, new, must be closed before real mode.** The loop's last check covers what the loop prints, not what item 45's halt probe sends itself. With `TFM_WATCHER_HALT_LEGACY=off` and a stop file at the old path, `probe_halt` writes the whole stop reason to its log and hands it to `cluster_notify.sh` (`agents/safety/kill_switch.py`). A staged name in that reason gets out there, while the loop's own line shows the label. s801a showed it with made-up files and did not start the alert program.
- **Limits 1 and 2, must be closed before real mode**, as before (below).

## What lands

**M1 item 17** (row B232): the loop's messages never name an unreleased draw file. `utils/dataset_release.py` gains `release_status` (released, not released, unknown, from the pointer and the release record only) and reads the four record line kinds. `agents/watcher_loop.py`, outside replay, shows the label for any version not found released in its two B140 refusals and every line it prints, item 45's halt line among them; only the whole name of a version found released is shown; a noted digest is hidden from 5 hex digits on. Replay is unchanged. The loop still refuses every mode but replay. Items 6 and 16 wait for it.

| Changed file | sha256 after items 25, 7, 45 (before this package) | sha256 after this package |
|---|---|---|
| `agents/watcher_loop.py` | `fe94eff43b289b33c8d207c1a301336e3deedc01833b7c4aca2b62b4059cceda` | `247a886c58555f9b9f289bd8c12d3f40042176b0ca9c2753ba232633ca8c575a` (2,374 lines) |
| `utils/dataset_release.py` | `0bdba7f79c7f71c4ebbed56cd8295013e401efd388b2fe0fc21e855208668152` | `cf8c536b554308657e4288141be623280d0f49faf48437ee54857d5fa8f42922` (796 lines) |
| `tests/test_dataset_release.py` | `889f6f6032558c29d8f9aa539dbdf99a62ee93683d465056566d8ef30aeb8d06` | `9e5bea50d37d6bcf3087f632393cec72f12b004d921091d58e4f44b459cd943a` (1,721 lines) |
| `tests/test_release_status.py` | new | `30d79176837c129986da20092ce5c4a40484ef6ffc2856ec5c0edf8b8d3f28e2` (253 lines) |
| `tests/test_b140_loop_staged_name.py` | new | `c9f439d20e26f123ebf9d6eaa93bed8ae2d104a37f860ab2c20f099db4f33dff` (906 lines) |

On `ebb6f68` itself `agents/watcher_loop.py` is `47984dd5…` (the hash on main before item 45); item 45's seven lines make it `fe94eff4…`.

`package_i17_land.diff` is s801a's `package_i17_s801a.diff` byte for byte (`cmp` equal; sha256 `1fca1630f28d2a8dd3b3fadcfa60ce56039d6c5b4f1a9fcd907168c5a43fed1c`, 97,577 bytes). On a `git archive ebb6f68` tree after `git init`, with the four patches applied in order, `git apply --check -v` passes for all five files with no offset, and also with `--whitespace=error-all`; after `git apply` the five files hash as the last column, the values of READY_i17_s801a; the reverse check passes. **On bare `ebb6f68` it also applies, with offset -7 in five hunks of the loop**; that tree lacks item 45's `_halted` and is not the tree tested. So the check on the landing day is the sums, not `--check` alone.

## Who built, attacked and reviewed

- **Built:** l058a on `231006a`; fix round 1 in two pieces, l072a on `36c0a3b` and l077a on `1965846` (the advisor's ruling of 2026-12-24 11:03 AM: a repaired `bootstrap` line stops no read); fix round 2 s788a on `4128f4f`, after Beta R1; the last round s796a on `e221909`, on the owner's yes of 2026-12-24 1:36 PM; the fit behind items 25, 7 and 45, s801a on `ebb6f68`, the test file only.
- **Attacked:** l068a on the build (BREAK 0, GAP 8, NIT 5); l079a on round 1 (BREAK 0, GAP 4, NIT 4); s791a on round 2 (BREAK 0, GAP 5, NIT 4). **Last read:** s800a on the last round (BREAK 0, GAP 2, NIT 4, ready to land: yes).
- **Reviewed:** Team Beta, X-M1-ITEM17 R1, 2026-12-24, before commit, on `4128f4f` with the l077a package: **no LIVE objection.** Q1, Q3, Q6 OBJECTION, THEORETICAL (done in round 2, Q1 but for limit 19); Q2, Q4, Q5 NO OBJECTION; Q7, Q8 SUGGESTION (done). Beta has not read the rounds after l077a; s791a and s800a did. Not binding; the owner decides.

## Stated limits (READY_i17_s801a "Limits", one sentence each)

1. The freeze log and error texts of `miner/dataset_authority.py` still name a staged version when the loop freezes it; item 5's callers close it. **Must be closed before real mode.**
2. WATCHER's `EXEC CMD` log, its echo of what a step prints (a Step 6 error with the version file's path) and the owner notice's display still name it. **Must be closed before real mode**, on item 16's brief.
3. Two tests (`tests/test_b140_loop_staged_name.py:685`, `:702`) assert the name as it leaks today and turn red when item 5's callers close limit 1, so they are turned round in that package.
4. Digests are withheld only for versions the loop has read in that process, so a bare digest printed before that passes, a stop reason before the first pin among them.
5. Parts of 4 hex digits or fewer of a withheld digest pass, and so does a digest written another way (base64, decimal, backwards).
6. The version file's size counts as its name and the last check does not look for it; no message carries a size today.
7. A pending root or withdrawn version is refused to the grader and release roles too; how item 6 reads such bytes and grades a root on the backlog branch is item 6's.
8. `release_status` believes the pointer's digest and says "released" for an older released version while the current file is missing or altered; `check_released` refuses then.
9. The publication root is the folder of the marker's pointer; with no release record the pointer keeps its authority; a missing pointer or an unreadable existing record gives unknown.
10. The site test counts sites, so a version added to a site already listed as "cannot carry one" is not noticed.
11. What the loop noted about a version holds until it notes it again; a pointer sum paired in a damaged block with another name or sum stays hidden until the process ends or that pair is found released (E4, a stated limit (owner, 2026-12-24 2:39 PM, his yes to it through the advisor)); a sum in capitals hides too much, not too little.
12. `STREAM_OUTSIDE_WORKSPACE` shows the label without the folder, though the folder is what is wrong.
13. A misspelt `kind` with an invisible or foreign letter beside `phase: released` reads as a plain release.
14. A version name the loop has not looked up itself shows as a label outside replay, also after its release, and so does a released name that is not whole.
15. A withdrawn digest is refused even if the current pointer names it.
16. Only errors of `load_rows` are caught in `pin`; another error leaves the loop with its own text.
17. A `root`, `pending_root` or `withdrawn` line that is the last line of the current version, copied by main's repair step, stops every read; work for item 6.
18. Four planted faults no test catches (digits after a time stamp and a dash, two error classes around `load_rows`, a bad `placement` on an `intent` line, look-alike `sha256` and `schema` keys); the code does all four right.
19. A digest is held back only once this process has seen it beside a version not found released, so in a fresh process a damaged context of a released version is printed whole with any staged digest it holds.
20. Before a workspace exists, a version name in a damaged marker is a label even when released; a digest under 64 digits passes; a name glued behind another name, or that lost its front, keeps its 12 digits; a 64-digit folder in the loop's own path is shown as the fixed word.
21. When `context.json` cannot be read, a stray process's line shows the label even for a released version.
22. After a release, a name is shown only whole and beside a blank, a quote, `/`, `=`, `(`, `[` in front or a blank, a quote, `, : ; ) ]` behind; else the label.
23. A version id with a released sum's 12 digits but another time stamp counts as whole; a half-built workspace object without `watch_pointer` raises `TypeError`, which `load_workspace` refuses first.
24. (above) Item 45's halt probe logs and sends the whole stop reason around the loop's last check. **Must be closed before real mode.**

**Closed by other items:** item 5's callers close limit 1 and turn limit 3's two tests round. Item 6's next package closes limit 17 (its repair step takes only `releasing` lines without a `kind`, and every `root` line goes before the `releasing` line) and settles limit 7; its writer follows Table 1, which bears on limit 13. Item 16 closes limits 2 and 24, and takes Beta's linked-metadata finding (`_isolated_file`, `scripts/stage_release.py:212-222`) and item 5's Q4. Limit 11 (E4) stays, on the owner's word, and the others stay stated limits.

## Before landing, on the main of that moment (`M`, after item 45)

1. `git diff --stat ebb6f68 M -- utils/dataset_release.py tests/test_dataset_release.py tests/test_release_status.py tests/test_b140_loop_staged_name.py` must be empty, and `sha256sum agents/watcher_loop.py` on `M` must be `fe94eff4…` (item 45 landed as given). Then on a fresh `git archive M` tree after `git init`: `git apply --check -v package_i17_land.diff` must pass with no offset, and the five files must hash as the table above. If any of this fails, the set stops and goes back to the lead.
2. `git diff --stat ebb6f68 M -- agents/watcher_agent.py miner/dataset_authority.py scripts/stage_release.py agents/safety/kill_switch.py` will show item 45's change to `agents/watcher_agent.py` and `agents/safety/kill_switch.py`; any other change there means limit 1, 2, 17 or 24's line numbers may need new values.
3. The to-do: `todo_edit.diff` applies to `ebb6f68` only. After items 25, 7 and 45 it fails; use `ROW_B232.md` (its head says how). `git diff ebb6f68 M -- docs/TODO_CONSOLIDATED.md | grep -E '^[-+]\| B(140|201|204|222|230|232) '` shows whether a row this set touches moved; the top lines always will.
4. For the proof list: `git diff --name-only ebb6f68 M -- tests/ scripts/todo_landing_check.py` against the 49 lines, and the greps of `PROOF_LIST_i17.md` "How the list was made" again on `M`, if the landed 25, 7 or 45 differ from the packages given.

Nothing here measures hit rate.
