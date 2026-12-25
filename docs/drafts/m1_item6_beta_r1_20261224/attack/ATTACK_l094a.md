# ATTACK l094a: item 6 (M1), the real stage and the real release

## Prior record

Base `ebb6f68` (checked first). Inputs: `sha256sum -c --quiet SHA256SUMS_lead` gave no error. No memory stop.

**Searches.** `grep -rlE 'STREAM_ISOLATION|real_stream|RealStager|LOCK_WAIT_S'` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`, `docs/drafts/m1_item6_land_20261224`: only the last folder has hits. `grep -nE 'nlink|hard link|link.*unlink|\.part'` over the to-do list, backlog, leads, catalog and audits: two rows, of which B226 matters. Read: rows B139, B201, B206, B222, B226; both briefs; the launch order; READY l091a; the top of READY i17; three lines of `ATTACK_l054a.md` and one of `PROOF_RECORD.md` in the item 6 landing folder.

| Item | Label |
|---|---|
| B1: a kill inside our own write shuts the stream | NEW. Recorded already: a leftover second link makes the *status* refuse (`docs/drafts/m1_item6_land_20261224/PROOF_RECORD.md:16`; row B226). Not recorded: this package makes such a link itself, and stage and release stop too |
| G4, a left-out day | ALREADY RECORDED for the status (row B226, "a draw left out by mistake looks like a cancelled one"). NEW: it is staged and released, and the right day is then refused for good |
| `--backlog` does not end | ALREADY RECORDED: READY limit 1 |
| G1, G2, G3, G5 to G8, N1 to N5 | NEW |
| Changes a ruling | none |

**Not searched:** `logs/` (the owner's words are taken from the brief), REV9 (not in the repository), other machines, archives, the private repository. The packages of items 8 A, 16, 18, 24 and 41 were not among my inputs.

## Result

**Not ready for Beta: one BREAK.** Everything else asked for by the requirement held: no lost or doubled release in 360 races, no name or value outside the root, practice equal in 260 of 260 runs.

### BREAK

**B1. A kill between two steps of the version-file write shuts the real stream until a person deletes a file.**
- `_write_new_file` (`scripts/stage_release.py:584`) links the `.part` file to its final name, then unlinks the `.part` file. A process killed between the two leaves one file with two names.
- `_isolated_file` (`:361`) refuses a file with two names. Every later stage, release and status answers `STREAM_ISOLATION`.
- Run: 950 kills (before, after and inside every write, fsync, link, unlink and rename), five orders of following commands. This point failed in **every** order, for the first stage, a later stage and a stage that repairs the record. No other point of the crash left the stream shut (`out/p1_kill.txt`).
- The scraper does not notice. Each later `--stage` run fetched 5 pages again, ended in `STAGE_REFUSED`, and wrote no owner notice (`out/p8_scraper.txt`).
- After the `.part` file was deleted by hand, the next stage and release worked (`out/p2_isolation_detail.txt`).
- Practice has the same leftover after the same kill, and goes on.
- READY's crash table says of "inside a write": "writes again; the `.part` file stays". That is not true for this window. READY does say that cuts inside a write were not planted.

### GAP

- **G1. A release that looks during that same short window is refused, not told to wait.** Status and `--release` check the files before they ask for the lock (`admit`, `:1085`). Run: both gave exit 2, `STREAM_ISOLATION`, while a healthy stage was at work; a moment later all was well. A caller that takes exit 2 for a fault stops for nothing (`out/p10_window.txt`).
- **G2. A damaged `released` line can shut the stream, and limit 10 says otherwise.** If the only `released` line cannot be read and the next version is staged already, the graded release gives `RELEASE_NOT_AUTHORISED`. With a correct approval it gives `REAL_STATUS_INVALID`, because the current version is no longer the reserved one (`:1133`). READY says only that the approval is asked for again. If the damage comes before the next stage, the repair heals it. A torn line from a crash is no such damage: all 950 kills were read well by both readers.
- **G3. Taking the config away does not stop a run that waits for the lock.** The config is read before the lock (`:825`, `:1298`), and that wait has no end by time. Run: config deleted, or its arm changed, while release or stage waited. All four went through on the old config.
- **G4. The bounds do not ask whether a day is missing or lies in the future.** `_append_bounds` (`:465`) let through a version with a whole day missing, and one dated 2096. Both were released. The right day was then refused for good (`REAL_LINEAGE_UNPROVEN`). Only the scraper's own decision stands before this; READY does not say so.
- **G5. If the stage report is lost or changed, the candidate can never leave.** Release: `STAGE_REPORT_MISMATCH`. Stage of the same rows: `NO_CHANGE`. With more rows: `CANDIDATE_NOT_RELEASED`. Nothing on main deletes these reports. READY names the missing withdrawal (limit 3), not this result.
- **G6. The approval shows that a file fits, not who wrote it.** A file my probe made from the candidate pointer released the first version. A link, a file outside the repository and a file anyone may write are taken too. This may be what the owner wants; READY does not state it.
- **G7. Half of my planted faults were caught by no test:** 13 of 26, listed below. The heaviest: the grade lock let go too early (N18), a left file's bytes not compared (N13), the re-read of the released version skipped for `--stage` (N24).
- **G8. The reason for a refused stage is kept nowhere.** The scraper drops the stage's code (`daily3_scraper.py:682`); its run report says `REFUSED`. The word stands on stderr only.

### NIT

- **N1. "Off" has more differing cases than READY's five, in text only.** See point 8.
- **N2. The delay file's content is first read at the release.** With `{}` in it the config loads and a stage goes through.
- **N3. The config may be a link or a file anyone may write.** Both were accepted.
- **N4. The image look is only as good as the marker.** A mark made without the stage lock, between look and write, is not seen: the version was staged. Nothing on main makes the mark yet (row B139).
- **N5. A version file changed between check and pointer move** leaves the pointer on a file that no longer fits, and every command refuses after that. It takes someone who changes the file.

## The points, one by one

**1. The earlier attack.** There is none, so there is no table of its findings.

**2. Names and values.** Searched after a stage, and after a release killed before the pointer moves: version id, file name, digest whole, first 12, first 8, last 12, upper case, two base64 forms, bytes and text reversed; draw values in the printed text.
- Printed: none. Outside the root: none. File sizes were not searched for.
- Inside the root: the version file and its name, `daily3_candidate.json`, and from the `releasing` line on `predictions/release_record.jsonl`.
- Limit 5 (a notice the grader wrote earlier) was not run; it lies in `predictions/`, inside the root.
- Limit 6: the check misses shortened or re-coded forms, but no line I saw prints one.
- **Further reach:** git ignores all of these, the `.part` file included (`out/p3_gitignore.txt`). No program I found on main sends owner notices on; `owner_notices` is named only in `pool_contract.py`, `scripts/stage_release.py`, `scripts/proof_select_measured.py`, `utils/owner_notice.py` and one draft test. The state backup lies outside the repository. Row B139 says it copies `daily3*.json` of the top folder every two hours and that its skip rule is not built, so it must be in place before the first real stage. That is already recorded.

**3. Crash everywhere.** B1 is the only fault. 25 further "stuck" results are G4: my probe staged the next day in place of the lost one. No doubled release, no missing line, one `bootstrap` line each time. `--compare` was not run after a crash; by reading, it opens only the stage reports it is given.

**4. Checked and released.** Six kinds of race, 60 rounds each: release twice, first release twice, release beside stage, stage beside stage, two releases beside a stage, and release beside stage beside the scraper's own reader. No fault. The third process was that reader, not a whole scraper run. After the check, a changed report, grade file or swapped root did not change which version was released. The version file: N5. The config: G3.

**5. Append rule.** Refused: a corrected, doubled or moved row, a midday alone, a draw as text, as `1000`, `True` or `1.0`. Allowed: an evening without its midday, as in the years before 2003. Summer time and the year's end play no part, because only dates are compared. A second root or lineage is refused. Wrongly let through: G4. Refused for good: B1, G2, G5.

**6. First release.** Another version, another sum, a folder and an unreadable file are refused (another version: the package's own test). The approval cannot be used for a second version. On the same version it answers "nothing to release". See G6.

**7. Grades.**

| Governing state | Graded release | `--backlog` after the first release |
|---|---|---|
| hit, miss, abstained, missing, not frozen, target mismatch, value error | released | |
| seal damaged, malformed | released as not counted, with notice | |
| stale, seal unproven, pending, unknown word, no line | waits, with no end | **released** |

So `--backlog` releases what the rule holds back, with no approval, until item 18's call stands at `:1140`. READY limit 1 says so. By mistake it needs only that one option; no program on main passes it.

**8 and 15. Off.** 76 calls on both trees. The files left were equal in all of them. 46 differ, in text only and with the same exit code:
- Any new option, whole or shortened (`--b`): from the parser's error to a `REFUSED` line. READY names this for `--real --backlog` only; it is also so for **practice** and for `--owner-approval`.
- `--o`, now "ambiguous".
- `--help`, and the usage text above every parser error.

A broken link, a folder or an empty file as config: `REAL_BINDING_INVALID`. A config in the working folder only: `REAL_DISABLED`. **Practice: 260 made-up runs with crashes, equal in output and in every byte.** The first comparison differed because my probe left a random run id in; with that fixed, a repeat on the same tree is equal too.
The other two behaviours that change while off (the re-read, the 30 seconds) are named by READY.

**9. The scraper line.** Config gone or damaged during the fetch: 5 requests, then the stage refuses, no candidate. Another arm: staged. Absent at the start: 0 requests. A run on another root cannot get past `REAL_BINDING_MISMATCH`. No test on main calls the command without its own surroundings, apart from those with a made-up repository.

**10. The image look.** Under the stage lock it answers rightly. A marker that takes the stage lock first has to wait, so nothing starts in between; one that does not is N4. A mark that stays: every stage waits, nothing is written.

**11. His two points.** The notice lock: with two writers and a third holding it, one line was written; past the limit both failed and no line was written. The scraper keeps such a notice and sends it later (its own test). The grader and the release use the same lock file through the older writer, which still waits without end. The filter: a stored draw is compared only if a release lands after the re-read (READY names that window). For `--stage` the re-read has no test (N24 of the faults).

**12. Departures.**

| | Right? | Breaks something on main? |
|---|---|---|
| 1 second `releasing` line when facts changed | yes | no: both readers take it |
| 2 `bootstrap` after the checks | yes | no |
| 3 evening asked in time order | yes, the literal rule would refuse every whole day | no |
| 4 approval on a later release refused | yes, the brief's own fault asks it | no |
| 5 left file taken only if its time fits | yes | no |
| 6 reservation through its reader | yes | no |
| 7 config digest in the record | yes | no: unknown fields are passed over |

**13. Neighbours** (from the briefs and the code; I did not have their packages).

| Item | Effect |
|---|---|
| 17, last round | changes `agents/watcher_loop.py` only: no shared line |
| 24 | its place moved to `_release_checks`, at `missing` (marked in the code) |
| 18 | its place is `:1140`; it needs one real call there |
| 16 | must call `--real --release` without delay or arm options, and must not take G1's exit 2 for a lasting fault |
| 8 A, 41 | not judged: their packages were not here |

**14. For Beta's request.**
- What it does: it stages a real draw from the scraper as a candidate and releases it after grading, or the first time with the owner's approval file; both are refused while `configs/real_stream.json` is absent.
- What it cannot do yet: it has no transport, no end to `--backlog`, no withdrawal of a candidate, no new root or lineage.
- The question of its own: is it right that `main` gives the scraper the real stager as soon as the config is there, for `--stage` only, after asking the config once before the fetch?

**16. Withdrawn test.** No added line of the package and no line of READY rests on it. The three hits for "counted" are the plain `not_counted` fields.

**17. Planted faults: 13 of 26 caught** (`out/p9_faults.txt`; `out/p9b.txt` corrects N23 and N25 and reruns N24 on the whole file).

| Fault | Caught by |
|---|---|
| N7 a released digest stays hidden | `test_i6_first_release_then_a_graded_one` |
| N8 digest cleaned in lower case only | `test_i6_nothing_leaves_before_the_release` |
| N11 base version id not compared | `test_i6_stage_bounds[base]` |
| N14 reservation count not asked | `test_i6_the_first_version_must_be_the_reserved_one` |
| N15, N16 approval: version id, digest | `test_i6_first_release_needs_the_owners_approval` |
| N17 report's run id not asked | `test_i6_stage_report[run]` |
| N19 last piece of output unchecked | `test_i6_nothing_leaves_before_the_release` |
| N20 `--source` accepted | `test_i6_release_takes_nothing_from_the_command_line` |
| N21 image look after the version file | `test_i6_stage_looks_for_an_image_under_its_own_lock` |
| N23 `look()` without its lock | `TestImage::test_cannot_tell` |
| N25 any lock error counts as busy | `test_owner_notice_attack_s581a.py` |
| N26 real stager for a dry run | `test_a_dry_run_does_not_ask_the_config` |
| N1 a config field given twice | not caught |
| N2 delay file outside the repository | not caught |
| N3 bound root holds a link | not caught |
| N4, N5 files not checked again under the lock (stage, release) | not caught |
| N6 successor not asked under the lock | not caught |
| N9 the pointer's digest not hidden | not caught |
| N10 the end line keeps its own run id | not caught |
| N12 same time as the last publication | not caught |
| N13 left file compared by 12 digits only | not caught |
| N18 grade lock let go before the `releasing` line | not caught |
| N22 candidate not read back | not caught |
| N24 re-read skipped for `--stage` | not caught |

**18. READY's sentences.** Not true as worded: the crash table's "inside a write" row (B1), limit 10 (G2), and "five differ" if read as all cases (N1). Its suite counts were met: `out/suites.txt`.

What is left, on this base:
- `scripts/stage_release.py:584` with `:361`: B1, G1.
- `:1133` with limit 10: G2.
- `:825`, `:1298`: G3.
- `:465`: G4. `:489`: G5. `:1145`: G6.
- `daily3_scraper.py:682`: G8.
- READY's own list "Still missing" stands.

**19. The smallest part that does the job.**

| Part of the diff | Needed | Why |
|---|---|---|
| Config loader, settings, binding field | yes | the one switch |
| `_LastCheck`, `_CheckedLines`, `clean_notice` | yes | nothing known before the release |
| `_append_bounds`, `_check_stage_report` | yes | what is released is what was staged |
| `RealStager` | yes | the only door for a real draw |
| `_left_by_a_crash` | yes | without it a crash leaves a second version file |
| `_RealRelease`, changes in `do_release` | yes | the release itself |
| `standing()` | for a clean record only | a second `releasing` line harms no reader |
| Repair takes `releasing` lines only | yes | else the record becomes unreadable |
| `_version_of`, `_write_candidate`, `_require_known` taken out of the practice code | yes | one copy for both; practice bytes equal |
| Scraper: `real_stager` and the line in `main` | yes | the scraper has no stager without it |
| Scraper: early question to the config | no | the stage asks again; it saves the requests |
| Scraper: second reading, `look_held`, notice lock | yes | the owner's two points; the look could never answer |
| Tests, corrected fault texts | yes | |

## Runs

All tests ran one at a time. READY's counts were met, except that `s572a` has 1 skipped here.

| File | Result |
|---|---|
| `test_stage_release_u3.py`, `test_scraper_u4.py`, `test_owner_notice_b209.py` | 125, 158, 12 pass |
| `test_owner_notice.py`, `_attack_s572a`, `_attack_s581a` | 23 pass; 17 pass, 1 skipped, 1 expected failure; 19 pass, 2 expected failures |
| `test_dataset_release.py`, `test_release_status.py`, `test_b140_loop_staged_name.py`, `test_dataset_histories.py` | 46, 13, 31, 60 pass |
| `test_stage_release_k3.py` | 13 of 13, its control fails; READY says it needs git history |
| `test_seal_damaged_b133.py` | 54 of 56; SD13 and SD15 need git history, as READY says |

- **Highest memory measured:** 205 MB.
- **Fixed paths:** no file I ran holds `/home/michael`. Pointer, ledger and seal names sit under temporary folders: `tmp_path` in U3 (class `World`); `test_scraper_u4.py:191`; `test_owner_notice.py:406`; `_s572a:93`; `_s581a:45`; `test_dataset_release.py:105` (also used by `test_release_status.py:48`); `test_b140_loop_staged_name.py:68`; `test_dataset_histories.py:6`; `test_seal_damaged_b133.py:104`; K3 through `K3_SELFTEST_DIR`. For `test_owner_notice_b209.py` I checked only for the fixed repository path. All ran in a scratch tree that held no draw file at its top.
- **Not run:** `test_attack_s4*`, `s5*`, `test_lost_receipt_b193`, `test_b179…`, `test_walk_forward_gate_core.py`, `test_practice_streams.py`, the scraper's own 173 faults; and, never on this machine, `test_discovery_boundary.py`, `test_grading_link.py`, `test_ll6_inference_bundle.py`.
- **Trees:** two `git archive` trees (without `docs/exchange`), item 17's package first, then this one on the second. Both applied cleanly. They stood in `/tmp/l094a_s`, scratch files in `/dev/shm/l094a`. Both folders are removed. Other `/tmp/b133_*` folders on this machine are not mine and were left.
- Nothing here measures hit rate.
