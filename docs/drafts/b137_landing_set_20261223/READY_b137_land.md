# READY s723a: B137 landing set (the dead-rig re-score)

## Prior record

**Searches run** in worktree `20261223-191552-s723a` at `ea7e1b2`, before any file here was written:

| Command | Scope | Hits |
|---|---|---|
| `/bin/grep -lE 'B137\|dead.rig\|rescore.margin\|X-B137'` | `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md` | 0 |
| the same | `docs/TODO_CONSOLIDATED.md` | 1 file: rows B135 (`:407`), B137 (`:409`), B145 (`:417`), and others that name B137 |
| `/bin/grep -rlE` the same | `docs/exchange/` | 12 files: the B137 R1 and R2 requests and reviews, `LEDGER.md:175`, `:187`, `DEFERRED.md:64`, `:73`, and X-ONE-DATASET, X-B35-PIN-DEFAULT, X-U2-DRAW-SOURCE R2, X-U34B-DESIGN, which name B137 in passing |
| the same | `docs/drafts/` | 4 files: two proof records (B143/B144, B167), the one-dataset proof, a selfplay row draft; none decides B137 |
| `grep -oE '^\| *B[0-9]+'` and `/bin/grep -rnoE '\bB(208\|21[0-9]\|22[01])\b'` | the to-do list; `docs/`; the inputs | highest row B215; B208 named only in the to-do header `:7` ("not on this list") and B137's papers; B216-B218 used only by the transport set (s717a, staged, not on main); B213 and B214 held by other sets (`READY_transport_land.md:114`); B219-B221 found nowhere |
| `/bin/grep -rn -iE '(by hand\|hand-land).{0,120}agent_manifests'` | `docs/` | the B35 and Stage 3 precedents: the owner lands manifests by hand, the rest goes through `owner_land.py` |

**Documents that decide, schedule or record the subject:**
- Row B137 (`docs/TODO_CONSOLIDATED.md:409`); owner 2026-12-11 08:57 and 12:11 (RF:494-524, :633-634), quoted in the row.
- Row B135 (`:407`): "closed by **B137** when that lands (owner 08:57, RF:517 ...)".
- Row B145 (`:417`) and `docs/exchange/DEFERRED.md:48`: the run-specific job file, deferred.
- Beta R1 `docs/exchange/from_beta/X-B137-DEAD-RIG_R1_BETA_REVIEW.md`; Beta R2 `docs/exchange/from_beta/X-B137-DEAD-RIG_R2_BETA_REVIEW.md` (sha256 `d9d75f60…`,
  `LEDGER.md:187`); the R2 request `docs/exchange/to_beta/X-B137-DEAD-RIG_R2_ALPHA_REVIEW_REQUEST_dead_rig_rescore.md` (sha256 `3900fee9…`).
- `docs/exchange/DEFERRED.md:73`: Beta R2's THEORETICAL objection, deferred by the relay.
- `scripts/owner_land.py:86-87`: `agent_manifests/` is hand-landed.
- The inputs (not on main): `READY_b137_r4c.md` (s672a), `ATTACK_s691a.md`, `REPORT_s701a.md`, `REPORT_s706a.md`; the advisor's rulings of 2026-12-23
  (10:40 AM, 11:17 AM, 2:22 PM, 4:48 PM) as those papers quote them; the advisor's answer to item 36 question 0, as brief s723a states it.

| Item here | Label |
|---|---|
| The package, its rounds, attacks and limits | ALREADY RECORDED (row B137; the papers above) |
| Row B208 | ALREADY RECORDED (s672a `todo_rows.txt` block 2; owner 2026-12-22 3:56 PM; Beta R2 Q6(iii)) |
| Row B135 closed with B137 | ALREADY RECORDED (row B135; owner 08:57, RF:517) |
| Item 36 question 0 is (a), one line in B145 | ALREADY RECORDED as Beta's recommendation (R2 `:104`); the advisor's ruling as given in the brief |
| Beta R2's four suggestions and its THEORETICAL objection | ALREADY RECORDED in the reply; rows B219, B220, B221 are **NEW** as rows |
| `agent_manifests/full_scoring.json` must be hand-landed, and one test is red between the two landings | **NEW** (found here) |
| CHANGES A RULING | none |

**Not searched:** the host, ser8 archives, the private repository, the rigs, `logs/e2e_session/` (not in this worktree; read only as the brief's copy for
`RF2485_POINTS.md`), and the papers of s444a, s556a, s562a, s567a, s613a, s626a, s634a and s661a (not in the inputs).

---

LANDING SET: ready yes. Base: `ea7e1b2747ce2eff98e9a336b73ea8d9e6a7b38c` (worktree HEAD checked first: `ea7e1b2`). Main when made: `ea7e1b2`.
Proof and scratch folders of this job: `/tmp/s723a_idx.*` and `/tmp/s723a_gen/` (removed at the end of this job); none left. STOPPED-MEMORY: none.
2026-12-23, VM101, team Alpha (s723a). No commit, push, branch, test, pipeline or GPU. **No test was run here.** Nothing here measures hit rate.

## What lands

**B137** makes Step 3 finish when a rig dies or cannot be proven: the dead rig's results are discarded, its jobs re-scored on localhost, the after-jobs
check runs again, within the re-score margin (`--rescore-margin-s`, registered, default 180 s). A rig on which other draws were seen stops the run. Step 2's
copy of the rig check is made identical to Step 3's (`R-SAME`). Row B208: a clean reply after a conflicting one no longer clears it.

| Part | Files | How |
|---|---|---|
| The package `package_b137_land.diff` (byte-equal to `docs/drafts/b137_r4c_20261223/package_b137_r4c.diff`, sha256 `cc710ad8…`) | 20: 10 changed, 10 new | 19 by `owner_land.py`; **`agent_manifests/full_scoring.json` by the owner by hand** |
| The to-do edit `todo_edit.diff` | `docs/TODO_CONSOLIDATED.md` | `owner_land.py` |
| The reviewed folder `docs/drafts/b137_r4c_20261223/` (where the R2 request sent Beta) | its 6 tracked files, from `~/tfm_inbox/kr/s672a/...` by sha256 | `owner_land.py` |
| This folder | 107 files | `owner_land.py` |

**Paths: 134. Hand-landed: 1, `agent_manifests/full_scoring.json`** (`scripts/owner_land.py:87`, `HAND_LANDED_DIRS = ("miner/", "agent_manifests/")`). Its hunk
adds one key, `"rescore_margin_s": null`, to `default_params`. **Governed (`GOVERNED_FILES`, `scripts/gate12_parity_gate.py:174-185`): none.** No path is
`agents/watcher_agent.py`, `gate12_launch.sh`, `scripts/gate12_parity_gate.py` or under `miner/`. `landing_paths.txt` holds the 133 paths for `owner_land.py`.

## Checks made here (step 1 of the brief)

- `git apply --check package_b137_land.diff` on `ea7e1b2`: exit 0.
- Main's commits since the review base `d1ec02e`: 8. None touches a package path (`git log d1ec02e..HEAD -- <the 20 paths>` prints nothing). Outside
  `docs/` they changed only B156's seven files (`scripts/proof_lane.py`, its policy and five test files).
- A throwaway index (`GIT_INDEX_FILE`, `git read-tree HEAD`, `git apply --cached`; no checkout): each of the 20 files after applying has the sha256 in
  `stage_b137.sh` step 3. The five in the request's table (`fix/logs/code_under_test.sha256`, the request's clone script `mk_b137_beta_r2.sh:37-42`)
  match. All 20 are byte-equal to the files in Beta's review clone `~/tfm_worktrees/b137-beta-r2-20261223` (HEAD `d1ec02e`, read only, with
  `GIT_OPTIONAL_LOCKS=0`); its `git status` shows exactly the 20 package paths and the folder `docs/drafts/b137_r4c_20261223/`.
- `docs/drafts/b137_r4c_20261223/` in that clone, in `~/tfm_inbox/kr/s672a/`, and in the inputs: the same 60 files, sha256 for sha256.
- `todo_edit.diff`: applies to `ea7e1b2` (`git apply --check`). `bash -n stage_b137.sh`: exit 0. The staging script was not run.

## Landing

1. The finisher runs the proof of `PROOF_LIST_b137_land.md` on the staged tree (`bash stage_b137.sh` makes it and prints both commands).
2. **Landing 1:** the owner runs `owner_land.py --worktree b137-land-20261223 <133 paths> -m "..."` (printed by the script).
3. **Landing 2, right after:** the owner copies `agent_manifests/full_scoring.json` from the staging folder by hand, commits and dual-pushes.

**Between 1 and 2, one test is red on main:** `tests/test_b137_fix_r2.py::test_margin_is_registered` asserts the key is in the manifest (`:92-93`). What
WATCHER does in that gap was not checked: the key's value is null, and the test's own words are "null: not on argv unless set". The reverse order was
not checked either. The owner may instead land all 134 paths by hand as one commit; the script does not print that form.

**The to-do diff has a fixed base.** It was made on `ea7e1b2`'s list (sha256 `604638f7…`), and the script refuses if the list on HEAD differs. The
transport set (s717a) edits the same top line and adds rows after B215, so **if it lands first, `todo_edit.diff` must be refitted by hand** (then
update `TODO_BASE_SHA`, `SHA256SUMS` and this file). The row numbers do not collide: transport B216-B218, here B208 and B219-B221.

## The to-do edit (`todo_edit.diff`, 5 lines out, 10 in)

- The top line: the old "at this commit" line gets `665e8b4` (the last commit that changed the list); a new "Brought current ... at this commit" line above it.
- **B137:** `DONE this commit (2026-12-23)` with the package hash, Beta's verdict word for word (`X-B137-DEAD-RIG_R2_BETA_REVIEW.md:64`), the builders and
  attackers, the hand-landed manifest and pointers here; then s672a's record block of rounds 3 and 4 (`todo_rows.txt` block 1, unchanged).
- **B135:** `DONE this commit, with B137` (RF:517).
- **B156:** its `DONE this commit` gets `665e8b4`, the commit that landed it (landing check C2: a row this landing does not change may not say "this commit").
- **B145:** one line: item 36 question 0 is (a), as Beta recommends (`:104`, quoted). Nothing built; still OPEN.
- **B208** (new, after B207): s672a's row, with `DONE this commit, with B137` and Beta R2 Q6(iii) NO OBJECTION (`:58`).
- **B219, B220, B221** (new, after B215): Beta's three concrete changes, each quoting the reply with file and line.

## Who did what

| Round | Built by | Attacked by | Beta |
|---|---|---|---|
| 1-2 | s420a, s444a (registry, margin) | s438a (its attack tests ship as `tests/attack_s438a/`) | R1, 2026-12-22 14:53: four LIVE points (Q1, Q3, Q6, Q9) |
| 3 (owner 2026-12-22 3:56 PM) | s562a | s567a | |
| 4 (owner 2026-12-23 8:54 AM; advisor 10:40 AM, 2:22 PM) | s613a, s634a, s672a | s626a, s661a, s691a (read only the last fix) | |
| request | s701a corrected it after s691a; s706a built Beta's clone | | R2, 2026-12-23 18:25: 9 NO OBJECTION, 4 SUGGESTION, 1 OBJECTION THEORETICAL; "**No LIVE objection remains.**" |
| landing set | s723a (this) | none: this job built no code | |

## Beta R2: the four suggestions and the THEORETICAL objection

| Point | Beta's words (`docs/exchange/from_beta/X-B137-DEAD-RIG_R2_BETA_REVIEW.md`) | What this landing does |
|---|---|---|
| Q3(a), SUGGESTION | `:72`: "Accept the existing fit check as a documented cost for this round. ... At the next change, compare against remaining time at admission and report the headroom after setup." `:74`: "Qualify “no job starts” as a check at entry to job execution. ... For a stronger guarantee, check the monotonic deadline again under that lock immediately before Popen." | Limit 3 and 4 below state it; the two code changes are row **B219** |
| Hash rule (a-d), SUGGESTION | `:92`: "Narrow the claim at request:208. ... A bare third `S109F_SHA ` cut at EOF followed by a clean retry matched. A duplicate right line or extra MISSING line with END also matched. ... Document the boundary or check slot existence explicitly." | Documented as limit 6; the slot check is row **B220** |
| Q7, SUGGESTION | `:102`: "Narrow the sentence once more. ... In an isolated continuation with an invalid JSON manifest, I got exit 3 and **two** ERROR lines. ... Also exclude general input errors such as missing jobs or config, which can exit 1" | Text only: limit 7 is the narrowed sentence. No row |
| Item 36 Q0, SUGGESTION | `:104`: "Choose **(a)** as a separate B145 change. ... This remains the deferred B145 exposure, independent of B137." | The advisor's ruling: (a); one line in row B145, nothing built |
| Additional finding 2, OBJECTION, THEORETICAL | `:108`: "NODIR can suppress a full conflict in a complete reply. ... Prefer checking for any complete conflicting named digest before returning directory missing. Keep a genuine NODIR-only control." `:62`: "The probe cannot emit both in one reply and I found no current source of the extra protocol line." | Limit 8; row **B221**; deferred by the relay (`DEFERRED.md:73`) |

Also from R2, no row: Q1 (`:70`) "describe the restriction as CLI syntax" (negative zero is refused as a word, not as a number); the six Step 2 suites on
the final bytes in the landing proof (`:116`), which is in `PROOF_LIST_b137_land.md`.

## Stated limits (all of them)

1. **Nothing here measures hit rate.** All of B137's runs are synthetic: stub ssh and scp, a CPU worker, no rig. No real cut or damaged reply was seen.
2. **F3** (owner's word): "A real Step 3 start refused for a missing, empty or option-like `--rescore-margin-s` (exit 2) changes nothing: the earlier
   aggregate and its history record stay. Exit 2 from this refusal does not mean the old result was removed."
3. **The fit check** uses the original budget before set-aside work; a marginally fitting re-score can use up the rest of the run and give no usable
   result (Beta `:72`; row B219). The deadline check and the stop are the guarantee.
4. **"No job starts after the deadline"** is a check at entry to job execution: in Beta's probe a delayed command build reached the process call 0.293 s
   after the deadline and the late result was rejected (Beta `:74`; row B219).
5. **The zero byte** (advisor 2026-12-23 4:48 PM): an extra zero byte anywhere in a rig's reply is dropped by bash before the reader sees it, so the right
   hash with a zero byte added is accepted as the right hash. A hash of other draws with one added still stops (213 of 213, s701a and Beta `:96`). A zero
   byte that **replaces** the line end before `S109F_SHA ` or the space after it spoils the marker: if the reply breaks off there, fewer than 64 characters
   of other draws are ignored, and a clean answer then gives exit 0 with the rig's rows merged (s701a, full Step 3 runs); a whole hash there still stops.
6. **The cut reply and the marker.** A line where the reply broke off inside the hash is no answer while every character received is right. If the marker
   itself, or the line end before it, is damaged, a hash of fewer than 64 characters behind it is ignored. After the expected lines, a bare extra marker
   cut at the end, a duplicate right line, or an extra MISSING line with END is read as no answer or matched (Beta `:92`; row B220). A text that starts
   like a reply line still stops the run after the probe's first line, or when the reply breaks off before it. Any line with 64 hex characters in a row
   that is not an expected line stops the run, even when something else on the rig printed it.
7. **One ERROR line**, narrowed as Beta asks: with a readable record and working diagnostics, a handled re-score refusal or stop gives one operator ERROR.
   A manifest that cannot be read during the continuation gives exit 3 and two ERROR lines; general input errors (missing jobs or config) can exit 1.
8. **NODIR** (THEORETICAL): a reply holding both `S109F_NODIR` and a complete wrong hash is classed `copies_gone`; with B137 the rig is discarded and its
   jobs re-scored (Beta `:108`; row B221). The probe cannot print both.
9. **The localhost branch's end mark has no mutant of its own** (s691a).
10. **Short line complete:** a complete reply whose train line has 30 right characters and then ends is now a failed check (exit 3), not `copies_gone`
    (`READY_b137_r4c.md`, "One consequence").
11. **The 30 right characters and a zero byte, then a break,** is read as a cut (`READY_b137_r4c.md` limit 2).
12. **Rule C** (the stricter rule) was never run; the comparison is by reading.
13. Not changed: Q2 (the pid-reuse comment), Q5 (`docs/TODO_CONSOLIDATED.md:206`), Q8, round 2's limits.
14. **The landing order** (above): one test red between the two landings; WATCHER in that gap not checked.

## Deferred

- Rows B219, B220, B221 (Beta's concrete changes), B145 (item 36, option (a), not built), `DEFERRED.md:64` (R1 Q5) and `:73` (R2 finding 2).
- The scraper note `RF2485_POINTS.md` (brief point 8; not about B137) lands in this folder as a record only.

## What the finisher still owes

1. Read `stage_b137.sh`, then run it on VM101 as michael (`bash stage_b137.sh`), after deciding the order with the transport set (see "Landing").
2. **The proof** of `PROOF_LIST_b137_land.md` on the staged tree: 63 entries, NEW only, BASE from the cache; **BASE and NEW for Beta's six Step 2
   suites on VM101** (rows 32, 42, 47, 48, 50, 51 of the list). s723a ran none of them.
3. The owner's two landings; then the hash of landing 1 into rows B137, B135, B208 and the top line, at the next to-do edit.
4. Remove the staging folder `~/tfm_worktrees/b137-land-20261223` and the dry-run clone `~/s723a_dry/b137` after landing (byte-check, `chmod -R u+w`, `rm -rf`).

## Files that git would ignore

- `docs/drafts/b137_r4c_20261223/logs/` (54 files; `.gitignore:93`, `logs/`): taken in renamed, as `ignored_records/b137_r4c_20261223/run_logs/<name>.txt`.
  The folder's own `SHA256SUMS` still lists them under `./logs/`; the script checks the rest of it.
- `ATTACK_s691a` `logs/` (15 files) and s701a's `logs/` (12 files): `ignored_records/attack_s691a/run_logs/`, `ignored_records/request_s701a/run_logs/`.
- `clone/fix_request_X-B137-DEAD-RIG.py` (`.gitignore:125`, `fix_*.py`) and its `.out` (`.gitignore:102`, `*.out`): `ignored_records/clone_s706a/`, with `.txt` added.
- **Left out:** s706a's X-FETCH-TRANSPORT files (they belong to the transport set) and its `SHA256SUMS` (it covers them); each B137 file of s706a is
  in `RECORDS.tsv` with its own sha256.
- `git check-ignore --no-index` on every path of this folder and of `landing_paths.txt` prints nothing. It does match `agent_manifests/full_scoring.json`
  (`.gitignore:41`, `*.json`), which is tracked; the script leaves that one path out of check B and checks that it is tracked.

## Papers in this folder

`READY_b137_land.md` (this), `PROOF_LIST_b137_land.md`, `stage_b137.sh`, `landing_paths.txt`, `package_b137_land.diff`, `todo_edit.diff`, `RECORDS.tsv`
(104 records: path where it came from, path on main, sha256, source), `RF2485_POINTS.md`, `records/` (s691a, s701a, s706a), `ignored_records/`, `SHA256SUMS`.

## Refitted by the finisher, 2026-12-24

Landed on `6f70b93c201bb898f055499b6dd2f2122d0befb3` as one commit by the owner's hand, not in the two steps described above: `agent_manifests/full_scoring.json` is in the package and `owner_land.py` refuses it, and one commit leaves no moment in which `tests/test_b137_fix_r2.py::test_margin_is_registered` is red on main. `stage_b137.sh` in this folder is the set's own script and was not used. The to-do edit is remade on main's list (rows word for word). No line of the package changed. One test of B35, `tests/test_b35_step2_pin_default.py`, gains B137's one manifest entry (six lines, `test_entry_s758a/`). Proof: `PROOF_RECORD.md`.
