# M1 item 6 landing set (s816a): the real stage and the real release, off as shipped

## Prior record

**Searches run** (task s816a, 2026-12-24, worktree HEAD `7569cf9`). The record set is `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md` and `docs/exchange/`. The command form was `/bin/grep -rlE '<Q>' <the record set>`.

| Q | Found in |
|---|---|
| `l120a\|l127a\|s816a` | nothing. No record of the last round, the last attack or this set is on main |
| `m1_item6_landing\|m1_item6_fix2\|m1_item6_beta_r1` | Beta's request and review X-M1-ITEM6 R1 only. Both cite `docs/drafts/m1_item6_beta_r1_20261224/`, which is not on main |
| `real_stream\.json` | the X-M1-ITEM6 R1 request only |
| `dataset_staging/approvals` | Beta's X-M1-ITEM6 R1 review only (Q2) |
| `RELEASE_NOT_AUTHORISED` | the X-M1-ITEM6 R1 request only |
| `DRAW_NOT_ACCEPTED\|SLOT_NOT_WRITTEN_DOWN\|DRAW_BEFORE_ITS_TIME` | nothing |

I also ran these searches:
- In the to-do I searched `/bin/grep -nE '^\| B226 \|^\| B139 \|^\| B181 \|^\| B196 '` and `'M1 item 6[^0-9]'`. The hits are rows B226 `:545`, B139 `:460`, B181 `:502`, B196 `:518`, B230 `:548`, and the top line at `:29`. I read each of these rows in full.
- `docs/exchange/LEDGER.md:195` holds X-M1-ITEM6 R1, REVIEW RECEIVED (landed `a2341e6`).
- `git log --oneline` gives `36c0a3b`, item 6's first package (the read-only status, row B226), already on main.
- I ran `git diff --stat a2341e6 7569cf9 -- <the nine package paths>`. It printed nothing.
- I searched for item 24, 25, 27, 54 and B196 (see "Landing order").
- I read the inputs. They are `~/s816a_inputs` (11 files), and `sha256sum -c --quiet SHA256SUMS_lead` gave exit 0 with no output.

| Item | Label |
|---|---|
| The package, its rounds l088a to l120a, the attacks l094a and l103a | NEW to main (no record on main; Beta's request names them, `X-M1-ITEM6_R1_ALPHA_REVIEW_REQUEST_real_stage_release.md:17`) |
| Beta R1, Q1 to Q7b and finding 2 | ALREADY RECORDED (`docs/exchange/from_beta/X-M1-ITEM6_R1_BETA_REVIEW.md`); what became of each is NEW (section "Beta R1") |
| The read-only status (row B226) | ALREADY RECORDED, DONE `36c0a3b` |
| Limits 1 to 21 | ALREADY RECORDED in `READY_l120a.md` (it lands with this set), NEW to main |
| Q7b and the exit-3 rule | ALREADY RECORDED as for items 18 and 16 (READY_l120a "For the next items") |
| Row B230's sentence "U3's writer ... not on main" stops being true at this landing | NEW. It is outside this set's to-do edit; it is open for the lead |
| Changes a ruling | none |

**Not searched:** the host beyond this worktree and its temporary trees, the Kamrui, SER8, the rigs, the private repository, `logs/` (the owner's ruling file), and project files outside the repository. I also did not search l120a's own folder and probes, READY_l100a (Beta cites it as "READY:46", ":83-93", ":99"; it was not given), the attacks' `out/` files, l127a (it is still running), or any package of items 24, 25, 27, 50, 54 and B196.

## What lands

**Base: `7569cf9`** (main; `git rev-parse --short=7 HEAD` gave `7569cf9`). There are no proof folders. The scratch trees of s816a were under `/var/tmp/s816a_t.*` and were removed at the end of the job.

**One commit, 22 paths** (`landing_paths.txt`): the package's nine files, the to-do, the four records, and the eight files at this folder's top level. Beta's request and review are already on main (`a2341e6`). No path is refused by `scripts/owner_land.py`. **By hand: 0.**

**The package on `7569cf9`.** `package_i6_land.diff` is `package_l120a.diff` byte for byte (sha256 `e3cd3708…d214`, 167,256 bytes). It was built on `a2341e6`; item 9 (`35531b1`) and one exchange (`7569cf9`) landed since. Neither changes any of the nine files: `git diff --stat a2341e6 7569cf9 -- <nine paths>` is empty. On a `git archive 7569cf9` tree after `git init`, `git apply --check -v --whitespace=error-all` passes for all nine files, and `git apply -v` reports "Applied patch … cleanly" for each. There is no offset and no fuzz. The same holds on a `git archive a2341e6` tree. On both trees the nine files then hash as below:

| File | sha256 after the package |
|---|---|
| `daily3_scraper.py` | `d618ab7d07e28cf92f3f55530ef49a532a242eedb2858535ab1dea6a0c431e75` |
| `scripts/stage_release.py` | `491d222d178b4bbf6dcf1c2c145dce64288242c7fd2a44ac8ad54eab8230e756` |
| `tests/scraper_u4_mutants.py` | `5bd5d54a4aae71460ead746cda8f0ceb847597867705f30e20f2578b8cc72677` |
| `tests/test_dataset_release.py` | `ea9a4f4e306743f50328c48da63cd13ce542d5dd5d123d3ae623f7e2e52f1de4` |
| `tests/test_owner_notice_b209.py` | `c76e43454e905649e24ab06f383cad60aad0dd671ad7a2d33ea5cc65403f906f` |
| `tests/test_scraper_u4.py` | `6145caefcdb5ce64b79eeefb77a6ebf0a38b6f30ab40ae977e7e9e92ec15d1bd` |
| `tests/test_stage_release_u3.py` | `8257b4b8d93497b9ae6728bde89e2afd923b01aecc8e875edef0a554cea236da` |
| `utils/owner_notice.py` | `c05034e87e0956e5191c8e60b59e7296d0f19b21d5ac2f2190ddd143298dc707` |
| `utils/scraper_guards.py` | `6daf356e6f1f87f265175aa326bd1c9f4a57b8b151cbddab0459ac72d213dbc7` |

The package and `todo_edit.diff` together also apply on one fresh `7569cf9` tree (`--check -v --whitespace=error-all`). The to-do then hashes `8c18fa6ad26a66ce47efaefacd717cf1b24fe5c2944d0ded4117d2d42abad981`.

**The last attack, l127a (Claude, wrote none of it; on `35531b1`; filled in by the lead, 2026-12-24): BREAK 0, GAP 5, NIT 4, "Land it."** Beta's Q1 and Q2 are closed. 44 contradicting reports were refused at the stage, at the adoption and at the release, and no file changed. 15 made-up seasons went through the real scraper command, stage and release: 863 releases, no good day refused, no wrong value, no draw passed over. 45 changes during the wait for the grade lock: the unchanged one went through, 44 were refused. 1,588 double kills and 360 races: none bad. Off: 94 cases, files and exit codes equal to main. The attack lands as `docs/drafts/m1_item6_fix2_l120a/ATTACK_l127a.md`.

## It ships off

- **The switch is a file that does not exist.** `configs/real_stream.json` is not in the package, and it is not on main (checked on the tree: `No such file or directory`). `scripts/stage_release.py` refuses `--real` on the command line with `REAL_DISABLED`, exit 2, before it loads a project module (`:127-129`). The binding loader refuses in the same way (`:230-232`). The scraper gets no real stage while the file is missing (`daily3_scraper.py:760-762`, `real_stager` returns `None`).
- **`--real --stage` on the command line** is refused with `REAL_WRITES_DISABLED` even with the file there (`scripts/stage_release.py:629-630`). The real stage is called in process by `daily3_scraper.py --stage` only (`:782-783`).
- **The one exception (Beta Q6):** a binding handed over in Python together with its settings skips the file checks (`scripts/stage_release.py:1237-1239`, `config_was_read`). No program of the repository does this. The test `test_i6_fix1_a_binding_handed_in_by_python_has_no_file` (`tests/test_stage_release_u3.py:1385`) states it.

**Three behaviours differ from main while it is off:**

| # | Behaviour | Place (tree with the package) |
|---|---|---|
| 1 | The scraper reads the released version again after the fetch. A release that lands during the fetch is then the base of the run, and a read failure ends the run there | `daily3_scraper.py:611-617` |
| 2 | The owner-notice writer gives up its lock after 30 seconds, where main waits without end | `utils/owner_notice.py:1521` (`LOCK_WAIT_S = 30.0`), `:1540-1547` |
| 3 | The practice repair copies only a line that has no `kind` (a `bootstrap` line is never copied as an end line) | `scripts/stage_release.py:1205-1208` |

Some help and usage texts also differ, and the scraper's run report gains a `stage_code` field when a supplied stage answers with a word of its own (`daily3_scraper.py:686-690`).

## Who built, attacked and reviewed it

- **Built:** Claude agents l088a and l091a (the build). l100a ran fix round 1. l120a ran fix round 2, the last (base `a2341e6`). READY_l120a lands as a record.
- **Attacked:** Claude l094a attacked the build and found BREAK 1, GAP 8, NIT 5. The break was a kill between the two names of a version file, which shut the stream; it was closed in l100a. Claude l103a attacked fix round 1 and found BREAK 0, GAP 6, NIT 3. l120a closed its G1, G3 and the three planted faults M13, M16 and M22. Neither attacker wrote any of the code. The last attack, l127a, on the difference of l120a, found BREAK 0, GAP 5, NIT 4 (end of "What lands"; limits 22 to 28).
- **Reviewed:** Beta X-M1-ITEM6 R1, 2026-12-24 16:31 PST, on l100a over `cbe9799`. Q1 and Q2 were OBJECTION, LIVE. Q3 was NO OBJECTION. Q4, Q5, Q6 and Q7a were SUGGESTION. Q7b was OBJECTION, THEORETICAL. Finding 2 was NEW. The review is not binding, and Michael decides.
- **Nobody has run a test on `7569cf9`** with the package. l120a ran its files on `a2341e6` (READY_l120a, "Tests"). The landing proof (`PROOF_LIST_i6.md`) is the first run here.

## What it does, in six sentences

While `configs/real_stream.json` is absent, none of the writes below can take place. The sentences say what the code does once the owner adds that file at his final go.

1. `daily3_scraper.py --stage` hands the draws it fetched to the real stage in `scripts/stage_release.py`, and only when the owner's file is there and names this root and lineage.
2. The stage reads the stage report the scraper wrote and checks three things before it writes a new version file and the candidate pointer under the stage lock. Every added draw must have one accepted decision under the source rules. Every slot in between must be added or written down as never drawn. No draw may come from pages asked for before its draw time.
3. `--real --release` asks the same questions of the same report three times: before the lock, under it, and after the wait for the grade lock. Only then does it release the candidate, after its grades and its delay, or without grades under `--backlog`.
4. The very first release needs `--backlog` and an approval file of the owner's own, directly in `data/dataset_staging/approvals/`. The file holds his words and the candidate's three values. Later releases need no approval.
5. The read-only status answers in three ways. A stage at work gives exit 3. What a killed stage left gives exit 0, with the command that clears it. A damaged pointer is refused.
6. A crash at any point leaves one of three things: the old state, a state the next command finishes, or a named left-over. In real mode every printed line passes a last check that hides the names and noted digests of unreleased versions.

## Stated limits (l120a's 21), one plain sentence each, with the code place

The places were opened on a `git archive 7569cf9` tree with the package applied. `S` is `scripts/stage_release.py`.

| # | The limit in one sentence | Place | Reads so? |
|---|---|---|---|
| 1 | `--backlog` keeps releasing without grades after the first real seal, until item 18's first-seal check is placed | `S:1287-1291` (comment, the one place), `S:1111` (`to_grade = []` under `--backlog`) | **Yes** |
| 2 | Sources that disagree do not stop a release. Only the accepted decision is asked, as the owner's rule since 2026-12-21 says | `S:573-577` (only `code == ACCEPTED` and the agreeing sites count) | **Yes** |
| 3 | A root, a new lineage and the withdrawal of a waiting candidate are not built, and a stage of a new lineage is refused with `REAL_LINEAGE` | `S:963-964`; `S:456-457` | **Yes**. The date 2026-02-26 is named in `utils/draw_source_decide.py:47`. I read no data to see whether that evening exists |
| 4 | How a root's bytes are read at its release is still an open question | `S:247` (the reserved digest is the only root digest); no root code | **Yes**: nothing is built |
| 5 | An owner notice that the grader wrote earlier holds the version's name and digest, and it lies inside the root | `S:348` (`notices` under the root), `S:1380-1383` | **Yes**, for the place. The grader's text was not opened |
| 6 | The last check on output knows names, the noted digests and their first 12 digits, so other shortened or re-coded forms would pass, and draw values stay out only because they are never printed | `S:258-273` (`_LastCheck`) | **Yes** |
| 7 | A file left by a crash whose bytes differ, a cut `.part` file, and the pointers' `.part` files stay in the folder, unnamed | `S:719` (`_write_new_file`); `S:1009-1013` (a left-over is taken over only when its bytes fit) | **Yes** |
| 8 | A stage that ends as "image running" may already have written the repair's `released` line | `S:999` (repair) before `S:1015-1016` (image look) | **Yes** |
| 9 | The stage lock and the grade lock wait without end, and so does the wait for the notice file at the grader and at the release | `pool_contract.py:393-400` (`flock LOCK_EX`, no time limit) | **Yes** |
| 10 | "First release" means that no `released` line can be read, so a damaged one can make a later release ask for the owner's approval again, or stop it | `S:1274` | **Yes** |
| 11 | The real tree was not looked at, so whether its files pass these checks is unknown | none | (no place) |
| 12 | If the config is damaged between the fetch and the stage, the pages are fetched and then the stage refuses | `daily3_scraper.py:756-758`; `S:960` (the stage loads the binding again) | **Yes** |
| 13 | After the last re-read nothing is asked again, so a change of config, report or approval after it does not stop the few writes that follow | `S:1372-1374` (config, successor, approval under the grade lock), then `S:1375-1383` | **Yes** |
| 14 | A fault in the stream's files shows only at the stage, after the fetch, and a wrong `primary_arm` or a bad delay file shows only at the release | `S:240-244` (the delay file is checked to be a file), `S:1186` (`_load_delay` at the release), `S:1450` | **Yes** |
| 15 | A `.part` name of exactly our form that a person makes on a version file is taken for ours and removed, except on a version a pointer names, where every command refuses until a person removes it | `S:386-395` (`_own_part`: the name form, the same file, two names) | **Yes** |
| 16 | The report does not say which page of a site showed a draw, so one read page of that site that covers the date and was asked for after the draw is enough | `S:585-587` | **Yes** |
| 17 | The waits (24 hours, 7 days) and the pages read for a skipped slot are not worked out again, because the scraper's written decision counts | `S:565` (`BACKUPS_AFTER_WAIT` taken from the report's log) | **Yes** |
| 18 | The draw times are those in the settings file under the root now, so a change while a candidate waits can refuse it until set back, and a run with another `--config` is still judged by that file | `S:557` (`SCRAPER_CONFIG_REL` under the root) | **Yes** |
| 19 | If the stage report is lost or changed, no program lets the candidate go, and a person must put the same bytes back or move `daily3_candidate.json` away while nothing runs, after the steps under "A lost report" | `S:1256-1258` (`STAGE_REPORT_MISMATCH`) | **Yes** |
| 20 | The approval shows that words stand in the file, not who wrote them or what they say | `S:1304-1307` (`words` is text and not blank) | **Yes** |
| 21 | If a whole release and the next whole stage fall into one look, the status or `--release` can answer `REFUSED` once | `S:648-660` (the pointers are read one after another) | **Yes**, by reading. l103a G4 measured it once in 8,640 looks |

**Added from l127a (the lead):**

| # | The limit in one sentence | Place |
|---|---|---|
| 22 | Limits 9 and 13 meet: when a draw has a damaged seal, the release waits for the owner-notice file after its last re-read, and a report, decision or config that changes during that wait no longer stops it | `S:1383` |
| 23 | Any fault in the scraper's settings file refuses the stage and the release with `SCRAPER_CONFIG_INVALID`, also one that has nothing to do with the draw times; when the file is right again, the same candidate goes | `S:557` |
| 24 | Every mistake in the owner's approval gives the same answer, `RELEASE_NOT_AUTHORISED`, without naming the mistake; `APPROVAL_PAGE.md` lists what to look at | `S:1292-1309` |
| 25 | A `waiting` value that is one text naming the added draw, and a `request_time` of `NaN` or `Infinity`, pass; the report's `mode`, `base_records` and `frontier` are not compared. The scraper writes none of these wrongly | `S:548-598` |
| 26 | The status says "pending" also when the release would refuse; it never says "ready" | `S:627-660` |
| 27 | Tests only: the guard against taking a person's file for our left-over is right in the code, but its test lost its force in l120a (`U3:1247` needs a version file that no pointer names), and 8 of 27 newly planted faults are caught by no test | `S:386-395`; l127a G1, G5 |
| 28 | The comment at item 18's place says "one call"; `authorise` runs twice, the first time without the grade lock | `S:1287` |

## Beta R1, answer by answer

T is `tests/test_stage_release_u3.py` with the package.

| Beta | Became | Place | Test |
|---|---|---|---|
| **Q1 (LIVE)**: the release believed the report without its decision; slots between and the released day's evening were not asked | **fixed** (l120a point 1) | `S:548-598` (`_check_source_decision`), asked at the stage `S:975`, under the lock and for a left-over `S:985`, at the release `S:1258` | `test_i6_fix2_a_report_that_does_not_carry_the_draws` (T:1735), `…a_good_day_goes_through` (T:1641; 14 kinds of day, with an older intent too, Beta's positive control), `…a_hole_between_two_draws` (T:1765), `…the_evening_of_the_released_day` (T:1773), `…a_backup_page_asked_for_too_early` (T:1780), `…the_draw_times_cannot_be_read` (T:1793), `…the_report_is_read_again_under_the_stage_lock` (T:1807) |
| **Q2 (LIVE)**: the first release took any file with three identifiers | **fixed** (l120a point 2) | `S:1292-1309` (`_approved`: directly in `approvals/`, `_isolated_file`, ASCII, `words`, the three values and the file's sum) | `test_i6_fix2_the_approval_is_his_own_file_with_his_words` (T:1825) |
| **Q3** (no objection; narrow the READY) | **limit, in words**: a closed but damaged completion is not healed; only a missing completion with its intent is recovered | READY_l120a "Words the lead asked for"; limit 10; `S:1207-1208` | none new |
| **Q4** (suggestion): pointer temporaries | **limit, in words**: the pointers' `.part` files are left and harmless (row B139); l103a's exception for a pointed version is kept | limits 7 and 15; READY_l120a crash table | none new |
| **Q5** (suggestion): status says "wait" without end | **fixed** (l120a point 4): held lock means at work (exit 3), free means it reads the pointers and names the command, or refuses a damaged pointer | `S:627-660`, `_stage_at_work` `S:495` | `test_i6_fix2_the_status_tells_work_from_what_was_left` (T:1912), `…the_command_the_status_names_clears_it` (T:1974). The note "exit 3 is no permission" goes to **item 16's brief** |
| **Q6** (suggestion): qualify "off" by caller | **limit, in words** ("It ships off", the exception); limit 9 names the notice wait; the three differences are listed with their places | `S:1237-1239` | `test_i6_fix1_a_binding_handed_in_by_python_has_no_file` (T:1385) |
| **Q7a** (suggestion): lost report | **limit, in words**: keep the evidence, look for a standing intent first, a new stage makes a new report and the old approval no longer fits | limit 19; READY_l120a "A lost report" | none new |
| **Q7b** (THEORETICAL): item 18's ledger lock | **for another item**: item 18's brief. The ledger lock is taken after the grade lock and held through the pointer move and its folder sync, in the order stage, grade, ledger, also with no ledger file yet | the place kept: `S:1287-1291` | none here |
| **Finding 2** (NEW): the grade-lock wait outlives the checks | **fixed** (l120a point 3): config, report with its decision, and approval are read again after the wait | `S:1372-1374` | `test_i6_fix2_what_changes_while_the_release_waits_for_the_grader` (T:1871) |

The three planted faults that l103a's tests did not catch now have tests. M13 is caught by `test_i6_fix2_a_changed_reservation_is_noticed_under_the_lock` (T:1985). M16 is caught by `…a_release_takes_nothing_away_when_the_config_is_gone` (T:2006). M22 is caught by `test_the_stages_own_word_is_in_the_run_report` (`tests/test_scraper_u4.py:2470`).

## Still missing before a real draw can be staged

| Missing | Where |
|---|---|
| `configs/real_stream.json` and the delay file it names | the owner, by hand, at his final go |
| A transport for the scraper (none is given) | `daily3_scraper.py`, `main`; the owner's own yes |
| Page addresses, limits and the look interval (all `null`) | `configs/scraper_6p2.json` |
| Backup and image rules before the first real stage | row B139 (row 7d is due before the first real stage) |
| Item 18's first-seal answer | `S:1287-1291` |
| Item 24's wait, refitted on this package | `S:1109-1128` |
| The loop's real mode | item 16, `agents/watcher_loop.py` |
| The first real release | the owner's own yes (item 13); `APPROVAL_PAGE.md` |

## The to-do

`todo_edit.diff` (valid on `7569cf9`) makes three changes:
1. It adds this set's top line ("at this commit"), and it turns item 9's top line into "at `35531b1`".
2. It fills `35531b1` into row B181 ("DONE `35531b1`").
3. It adds a bracket at the end of row B226's status cell. The bracket is READY_l120a's "Text for the to-do list", made true: "LANDED this commit" stands where the model leaves the hash open, the last attack is named l127a, and "21 stated limits" becomes "21 stated limits of l120a, with those of l127a if any". It also says that the text before it describes `36c0a3b`. Row B226 stays DONE.

Row B139 gets no change. Its sentences stay true with the package: nothing is staged on the real stream while the switch is off. Its citations `scripts/stage_release.py:318-322`, `:335` were already stale on `7569cf9`; they point at the practice dry run there. Row B230 says "U3's writer … not on main", and that stops being true at this landing. The brief limits this set to rows B226, B139 and the top lines, so that row is left to the lead ("Open").

## Landing order and what to check first

Landings named to come first: B196, item 50, item 25 part b, item 24, item 54 and item 27. Before this one lands, on the main of that moment (`M`):

1. **Code lines.** Run `git diff --stat 7569cf9 M -- daily3_scraper.py scripts/stage_release.py tests/scraper_u4_mutants.py tests/test_dataset_release.py tests/test_owner_notice_b209.py tests/test_scraper_u4.py tests/test_stage_release_u3.py utils/owner_notice.py utils/scraper_guards.py pool_contract.py utils/draw_source_decide.py utils/scraper_evidence.py configs/scraper_6p2.json`. If it prints nothing, no line that the package changes or that the limits cite has moved. Then, on a fresh `git archive M` tree after `git init`, run `git apply --check -v --whitespace=error-all package_i6_land.diff`. It must pass, and the nine files must hash as above.
2. **What touches the same files.** This was read from `docs/` on main only.
   - **Item 27** (`docs/exchange/to_beta/X-M1-ITEM27_R1_ALPHA_REVIEW_REQUEST_regime_day.md:90-97`) changes `agents/watcher_loop.py`, `tests/test_watcher_loop_lane_a.py`, `tests/test_loop_entry_replay.py`, `watcher_policies.json` and `tests/test_b140_loop_staged_name.py`. None of these is a package file. `test_b140_loop_staged_name.py` is on this proof list (line 32).
   - **Item 50** (its landing set s809a, given as the model) changes `.gitignore`, `models/model_factory.py`, `prediction_generator.py` and four test files. None of these is a package file or on this proof list.
   - **B196** changes Step 5's compare mode in `meta_prediction_optimizer_anti_overfit.py` (row B196). That is not a package file.
   - **Items 24, 25 part b and 54**: no record on main names their files. Item 24 is the only one known to meet this package: it is refitted behind it (step 3).
   - **Every one of them** rewrites the to-do's top line (step 4).
3. **Item 24's meeting place.** No row or record of item 24 is on main. READY_l120a's table names `S:1124`. The package itself marks the place in a comment at `S:1109-1110`: "Item 24's wait for a missing grade belongs to the graded route: here, where `missing` is asked". The lines it will meet are `S:1111` (`to_grade = [] if getattr(a, "backlog", False) else new`), the loop that collects `missing` at `S:1112-1120`, and the `NotReady("no grade line made …")` at `S:1121-1125`. Item 24's package was not given, so I could not see what it changes there.
4. **The to-do.** `git apply --check todo_edit.diff` fails as soon as any earlier landing rewrites the top line, and each of them does. Then redo it by hand:
   - the earlier landing's "at this commit" becomes "at `<its sha>`";
   - its hash is filled into its row;
   - this set's top line is added unchanged, with its last sentence naming that landing's row in place of "B181";
   - the B226 bracket is added unchanged.

   If `git diff 7569cf9 M -- docs/TODO_CONSOLIDATED.md | grep -E '^[-+]\| B226 '` prints nothing, the row itself is untouched. If B181's hash is already filled, drop that hunk.

## Open

- **The tests of limit 27** (the guard's test and the uncaught faults): not in this set; the advisor decides when they are written.
- **Row B230** (`:548`) says "U3's writer, the real pages and the limits are not on main". After this landing U3's writer is on main, off. The lead decides whether a hunk is added.
- **Beta's citations** "READY:46", ":83-93", ":99" are lines of READY_l100a in the review folder `docs/drafts/m1_item6_beta_r1_20261224/i6/`. READY_l100a was not given, so it does not land, and those citations stay unresolved on main. The attacks land where Beta's request says they lie (`attack/`). READY_l120a lands in `docs/drafts/m1_item6_fix2_l120a/`. I took that folder name by analogy with l100a's `m1_item6_fix1_l100a` (lead's points, line 3); l120a's own folder name was not given. The lead may change it.
- **The proof list's column scan** was refused by auto mode, so its columns come from records (`PROOF_LIST_i6.md`, top).

## READY

The package is ready to land on `7569cf9` after the targeted proof in `PROOF_LIST_i6.md` (not run here). The two marks for l127a are closed.
- It lands as one commit; the paths are in `landing_paths.txt`. By hand: none.
- Base: `7569cf9`. Proof and scratch folders: none (s816a's `/var/tmp/s816a_t.*` removed).
- It ships off: `configs/real_stream.json` is absent and not in the package.

Nothing here measures hit rate.
