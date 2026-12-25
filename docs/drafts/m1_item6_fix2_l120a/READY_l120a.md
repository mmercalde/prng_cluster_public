BUILT: yes

Base: `a2341e600` (`git rev-parse --short=7 HEAD` gave `a2341e6`). The package holds the whole of item 6 and replaces `package_l100a.diff`.
Proof and scratch folders: `/dev/shm/l120a`, removed. Three early runs used folders under `/tmp`; also removed.

## Prior record

**Searches,** `grep -rlE Q` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`, `docs/drafts/m1_item6_land_20261224`:

| Q | Found in |
|---|---|
| `stage report\|stage_report` | the to-do list; the request X-M1-ITEM6 R1; five other files of the scraper's reviews |
| `key_decisions\|never_drawn` | the to-do list; X-M1-ITEM6 R1 (request and review); the X-U2-DRAW-SOURCE R2 request |
| `owner-approval\|owner_approval\|dataset_staging/approvals` | Beta's X-M1-ITEM6 R1 review only |
| `STAGE_AT_WORK` | the X-M1-ITEM6 R1 request only |
| `SOURCE_DECISION\|DRAW_NOT_ACCEPTED\|SLOT_NOT_WRITTEN_DOWN\|DRAW_BEFORE_ITS_TIME\|SCRAPER_CONFIG_INVALID` | nothing |

Of these files I read Beta's review and row B226. Also read: `POINTS_LEAD.md`, `RULINGS_EXCERPT.txt`, the named lines of `REV10b_CHANGES.md` and `REV9_EXCERPT.md`, `ATTACK_l103a.md`, `READY_l100a.md`.

| Item | Label |
|---|---|
| Points 1, 2, 3 | ALREADY RECORDED: Beta X-M1-ITEM6 R1, Q1, Q2, finding 2 |
| Points 4, 5 | ALREADY RECORDED: the same review, Q5; `ATTACK_l103a.md` G1, G3 |
| The four refusal words of point 1; the release now needs the scraper's settings file | NEW |
| Changes a ruling | none |

**Not searched:** `logs/`, the full REV9 and REV10b, other machines, archives, the private repository.

## The points

`S` is `scripts/stage_release.py`. Against l100a this round changes three files: `S` (+106 −16), `tests/test_stage_release_u3.py`, and one line of `tests/test_scraper_u4.py`.

| Point | State | What it does now | Where |
|---|---|---|---|
| 1. The report's decision | done | Read at the stage (under its lock, before a left-over file is taken over) and at the release (before the lock, under it, and after the wait for the grade lock) | `S:548`, `:985`, `:1258` |
| 2. First approval | done | Must lie directly in `data/dataset_staging/approvals/`, be a plain file with one name and no link on the way, and hold his words in the field `words`. The sums are checked as before. Otherwise `RELEASE_NOT_AUTHORISED` | `S:1292` |
| 3. After the wait for the grade lock | done | Config, report with its decision, and approval are all read again | `S:1373` |
| 4. Status | done | See "The status" | `S:627` |
| 5. Three planted faults of l103a (M13, M16, M22) | done | Each has a test that catches it | table below |

### Point 1: what the report holds

The report lacks nothing that the rule asks for.

| Asked | Field | Written at (`utils/scraper_evidence.py`) |
|---|---|---|
| One accepted decision for each added draw | `key_decisions`: `key`, `code`, `sources`; against `append`, `held`, `waiting`, `deferred` | `:277`, `:280`-`:283` |
| Why two backups were enough | `log`, code `BACKUPS_AFTER_WAIT`; or a date before the first official page's `first_date` | `:291`, `:274` |
| Each slot between | `never_drawn` | `:284` |
| The moment of the request | `pages`: `source`, `outcome`, `first_date`, `last_date`, `request_time` | `:273`-`:274` |

- **The draw times** (13:00 and 18:30) are a setting, not a finding. They are read from the scraper's own `configs/scraper_6p2.json` under the root, and compared by `scheduled_epoch` of `utils/draw_source_decide.py`.
- **`known_utc` is not used as the cut-off.** A good fetch with an older adopted intent passes.
- **The released day's evening:** the walk starts at the last released draw in time, so if that is a midday, its evening must be written down too.

### New refusals

Every one leaves files and pointers as they were; a refused stage may leave an empty lock file.

| Word | When |
|---|---|
| `DRAW_NOT_ACCEPTED` | no decision, two decisions, one that is not accepted, or one the source rules do not allow |
| `SLOT_NOT_WRITTEN_DOWN` | a slot between is neither added nor named as never drawn, or is named and has a decision too |
| `DRAW_BEFORE_ITS_TIME` | the pages were asked for before the draw |
| `SCRAPER_CONFIG_INVALID` | the draw times cannot be read |
| `STAGE_REPORT_MISMATCH` (old word) | also: one of the fields above is missing or of the wrong kind |

| Refused at | Who is told | How often | The next step |
|---|---|---|---|
| Stage | The run report (`stage_code`) and the run's output, exit 2. No owner notice | each run | The next ordinary run fetches again and writes a new report. A good one is staged |
| Release, by the report | The output of `--release`, exit 2 | each call | The candidate waits. The stage asks the same questions of the same bytes first, so this needs a report or pointer changed by hand, or changed draw times |
| Release, draw times not readable | the same | each call | With the file back, the same candidate is released |
| First release, by the approval | the same | each call | The owner puts the file right. Later releases need none |

**Good days are unchanged.** 14 kinds of day go through the stage, the adoption of a left-over and the release, on reports made by the scraper's own `decide` and `stage_report`. Each runs with an intent of its own and with an older one:
- one evening draw; midday and evening; evening-only days; a day never drawn; the evening of the released day never drawn;
- official only; with a backup that agrees; with one that differs;
- a day late from the official site; from two backups; with the official page failed; with a third site that differs;
- older than the official page; asked for in the very second of the draw.

Beta's probe, a hole, a draw after its request and two decisions are refused at all three places.

### Point 2: the approval as the owner writes it

In `/home/michael/distributed_prng_analysis/data/dataset_staging/approvals/`, for example `first_release.json`:

```
{"words": "Yes, release this first version.",
 "version_id": "<version_id of daily3_candidate.json>",
 "sha256": "<sha256 of daily3_candidate.json>",
 "stage_report_sha256": "<notes.stage_report_sha256 of daily3_candidate.json>"}
```

- Plain characters only: a curly quote or an accent is refused.
- He gives the path with `--owner-approval` and the file's `sha256sum` with `--owner-approval-sha256`, beside `--real --release --backlog`.

### The status

| State | Answer | Exit |
|---|---|---|
| A stage holds the lock while its file has two names | `NOT READY: STAGE_AT_WORK` | 3 |
| A killed stage's second name, nobody at work | the usual line, then that a killed stage left it and which command clears it: the next stage or release; with a candidate waiting, the next release | 0 |
| The same, and a pointer is damaged | `REFUSED: REAL_STATUS_INVALID` | 2 |
| Such a name on a version that a pointer names | `REFUSED: STREAM_ISOLATION`; a person must remove it | 2 |

**It changes no byte:** in ten states the list of all files with sum, size and time of change is equal before and after. In two more another stage begins or ends during the look; there the answer is tested, not the list. To ask the lock, the status holds it for an instant, as `--release` did already.

## Words the lead asked for

- **Damaged completion (Q3).** A `released` line that is closed but damaged is not healed. The status of that version stays "unknown", and a person must reconcile it. Only a missing completion whose intent (`releasing` line) is still there is recovered.
- **Temporary pointer files (Q4).** A kill just before a pointer is replaced leaves a complete `.daily3_candidate.json.<pid>.part` or `.daily3_current.json.<pid>.part`. It is harmless and is not cleaned up; row B139.
- **"Off" (Q6)** holds for the command line and for settings read from the file. A binding handed over in Python with its settings can still release after the config is gone. No program does that.
- **A lost report (Q7a).** Before a repair by hand: keep the evidence, look for a standing intent first, and finish or recover that release. A new stage makes a new report, so the old approval no longer fits.

## Tests

- **New: 129.** 90 of them were red on l100a's code, 39 green; all are green now. The green ones guard what must stay: the 28 good-day runs, untested right behaviour, and the tests for M13 and M16. Three old tests, changed for point 4, were red there too: 93 red of 305 in all.
- **Old tests changed** (`test_stage_release_u3.py`):

| Changed | Reason |
|---|---|
| The made-up report has the scraper's fields; the made-up root has the scraper's settings file | point 1 reads them |
| The made-up clock stands at 12:00, not 00:00, on 5 January | the evening of 4 January is drawn at 02:30 UTC on the 5th |
| The made-up approval lies in `approvals/` and has `words`; `…first_release_needs_the_owners_approval` looks there | point 2 |
| `…a_kill_between_the_two_names…`: the status after a kill gives 0 and names the command | point 4 |
| The same test: skipped days are named as never drawn | point 1 |
| `test_scraper_u4.py`: one more made-up stage answer | M22 |

| File | Result |
|---|---|
| `test_stage_release_u3.py`, `test_scraper_u4.py` | 305, 161 pass |
| `test_owner_notice.py`, `_b209`, `_attack_s572a`, `_attack_s581a` | 23; 12; 17 pass, 1 skipped, 1 expected failure; 19 pass, 2 expected failures |
| `test_dataset_release.py` (scratch tree), `test_release_status.py`, `test_b140_loop_staged_name.py`, `test_dataset_histories.py` | 46, 13, 35, 60 pass |
| `test_stage_release_k3.py` | 13 of 13. Its control fails against its default `2eb65de`, as recorded, and passes against `cbe9799` |
| `test_seal_damaged_b133.py` | 56 of 56 |
| `test_practice_streams.py` (scratch tree) | exit 1: its two checks that need git history fail, as in l100a and l103a |
| `test_attack_s474a`, `s490a`, `s495a`, `s503a`, `s514a`, `s519a`, `test_lost_receipt_b193` | 11, 4, 6, 7, 14, 7, 14 pass; 7 expected failures, 1 skipped |
| `test_b183_reader_survey`, `test_b189_attack_s529a`, `test_b189_stream_id_newline`, `test_k3_lineage_ascii_digits`, `_s485a`, `test_staged_label_attack_s526a`, `test_u1_attack_s476a` | 16, 57, 13, 124, 24, 17, 113 pass; 7 expected failures |
| Older fault lists: scraper; K3; the 12 of B133 in this script | 173 of 173; 22 of 22; 12 of 12 |

- **Highest memory of a test file:** 205 MB. No memory stop. One test process at a time.
- **One slip:** a run of `test_scraper_u4.py` passed the tool's two-minute limit, and the tool moved it to the background by itself. I waited for it and started no other test meanwhile. Later runs had their temporary folders in memory, where a disk sync costs nothing; this file had already passed on disk.
- **Fixed paths:** no file I ran holds `/home/michael`. Pointer, ledger and seal names sit under temporary folders: `tmp_path` in U3 (class `World`); `test_scraper_u4.py:191`; `test_owner_notice.py:406`; `_b209:231`; `_s572a:93`; `_s581a:45`; `test_dataset_release.py:105`; `test_b140…:69`; `test_dataset_histories.py:6`; `test_seal_damaged_b133.py:104`, which the seven files of the `s474a` row import; K3 through `K3_SELFTEST_DIR` (`:71`); `test_practice_streams.py:49`. For `test_release_status.py` I rely on the line the attack l094a names (`:48`). For the seven files of the `b183` row I checked only for the fixed path and that they use temporary folders; `test_k3_lineage_ascii_digits.py` names none, and I did not look further.
- **Not run:** `test_walk_forward_gate_core.py`, `test_b179_no_final_before_target.py`, and the files named in the brief. The attacks' kill, race, practice and off probes were not run again; their made-up reports lack the fields point 1 reads.

### Planted faults

**The three of l103a:** M13 (only the config's own sum compared) by `a_changed_reservation_is_noticed_under_the_lock`; M16 (release tidies up before it reads the config) by `a_release_takes_nothing_away_when_the_config_is_gone`; M22 (a stage's word matched at its start only) by the scraper's `test_the_stages_own_word_is_in_the_run_report`.

**Mine: 32 of 32 caught.** P6, P7 and P30 were missed at first, because my made-up reports had no pages for those sites; the tests were sharpened.

| Fault | Caught by (`test_i6_fix2_…`) |
|---|---|
| P1 code not asked; P2 two decisions pass; P3 `held`, `waiting`, `deferred` not looked at; P4 backups before the wait; P6 without lottery.net; P7 one backup; P8 a page not read counts; P9 page dates not asked; P10 draw time not asked; P13 holes pass; P14 a skipped slot with a decision; P16 not asked at the stage; P30 official row differs; P31 a site missing | `a_report_that_does_not_carry_the_draws` |
| P17 not asked at the release | the same test, its part at the release |
| P5 older than the official page refused; P11 the exact second refused; P15 the walk starts at the last stored row | `a_good_day_goes_through` |
| P12 one of the two backup pages is enough | `a_backup_page_asked_for_too_early` |
| P18 words not asked; P19 blank words; P20 any folder; P21 a folder below; P22 links and second names | `the_approval_is_his_own_file_with_his_words` |
| P23 report, P24 approval not read after the wait | `what_changes_while_the_release_waits_for_the_grader` |
| P25 always "at work"; P26 never; P27 the status tidies up; P28 no second look; P32 the wrong command named | `the_status_tells_work_from_what_was_left` |
| P29 no word of its own for the settings | `the_draw_times_cannot_be_read` |

## What a crash leaves

This round adds no write. One row differs from l100a's table: the status.

| Crash after | On disk | The repeat |
|---|---|---|
| **Stage:** the repair's `released` line | the old release is complete | sees it, writes none; stages |
| inside the write of the `.part` file | a cut `.part` file, one name | writes again; that `.part` file stays, unused |
| **link made, `.part` name not yet gone** | one whole file with two names | **status: exit 0, names the command.** The next stage or release takes the `.part` name away; the stage takes the file over, if the new report carries its draws |
| version file, pointer not moved | one file no pointer names | takes that file over, on the same condition |
| just before a pointer is replaced | a complete pointer `.part` file | writes again; that file stays (B139) |
| candidate pointer | staged | `NO_CHANGE`, nothing written |
| **Release:** owner notice of a damaged draw | the notice, with the label | same notice key, no second line |
| `bootstrap` line | that line | not written again; the approval is needed again |
| `releasing` line, pointer not moved | that line | all checks again; the line is reused if the facts are equal |
| pointer moved, no end line | released in fact | `--release` or the next stage writes `released` with `recovered: true` |
| `released` line | complete | "nothing to release" |
| inside the write of a line | a torn tail | closed first; both readers go on |

## Unchanged from l100a, in short

- **It is off.** `configs/real_stream.json` does not exist and is not in the package. Without it every real call on the command line ends with `REAL_DISABLED` before a stream file is opened.
- **Practice:** no practice line of `S` was changed this round.
- **While off,** three behaviours differ from main, on purpose: the released version is read again after the fetch; the notice lock gives up after 30 seconds in the scraper; practice's repair no longer copies a `bootstrap` line. Some help and usage texts differ.
- **Config fields:** `schema` (`tfm.e2e.real_stream.v1`), `root`, `stream_id`, `lineage`, `delay_config`, `primary_arm`. Git ignores `*.json`: `git add -f`.
- **Scraper:** `main` gives it the real stage only for `--stage` and only when the config is there and fits. No transport is given.
- **`--release`** still answers `STAGE_AT_WORK`, exit 3, when it sees two names and the lock is held.

## Limits

1. `--backlog` does not end by itself. After the first real seal it still releases without grades, until item 18's call stands at `S:1288`.
2. Disagreeing sources stop no release; that old veto is no longer the owner's rule since 2026-12-21. What is asked at release is point 1.
3. A root, a new lineage and the withdrawal of a waiting candidate are not built. If the evening of 2026-02-26 exists, the stage refuses with `REAL_LINEAGE`.
4. How a root's bytes are read at its release stays an open question.
5. An owner notice the grader wrote earlier holds the version's name and digest. It lies inside the root.
6. The last check knows names, the noted digests and their first 12 digits. Other shortened or re-coded forms pass. Draw values are kept out by never being printed.
7. A file left by a crash whose bytes differ stays in the folder, unnamed. So do a cut `.part` file and the pointers' `.part` files.
8. A stage that ends as "image running" may already have written the repair's `released` line.
9. The stage lock and the grade lock wait without end, and so does the wait for the notice file at the grader and at the release.
10. "First release" means that no `released` line can be read. A damaged one can therefore make a later release ask for his approval again, or stop it.
11. The real tree was not looked at. Whether its files pass the checks is unknown to me.
12. If the config is damaged between the fetch and the stage, the pages are fetched and the stage refuses.
13. After the last re-read nothing is asked again: a change of config, report or approval then does not stop the few writes that follow.
14. A fault of the stream's files shows only at the stage, after the fetch. A wrong `primary_arm`, and a bad content of the delay file, show first at the release.
15. A `.part` name of exactly our form that a person makes on a version file is taken for our own and removed, except on a version that a pointer names: there every command refuses until a person removes it.
16. The report does not say which of several pages of one site showed a draw. One read page of that site that covers the date and was asked for after the draw is enough.
17. The length of the waits (24 hours, 7 days) and which pages were read for a skipped slot are not worked out again. The scraper's written decision counts.
18. The draw times are those in the settings file now. If they are changed while a candidate waits, it can be refused until they are set back. A run with another `--config` is still judged by the file under the root.
19. If the stage report is lost or changed, no program lets the candidate go. A person must put the same bytes back, or move `daily3_candidate.json` away while nothing runs, after the steps under "A lost report".
20. The approval shows that words stand in the file, not who wrote them or what they say.
21. If a whole release and the next whole stage fall into one look, status or `--release` can answer `REFUSED` once.

## For the next items

- **16:** exit 3 alone is no permission to release, and not to be asked again without end.
- **18:** the ledger lock is taken after the grade lock and held through the pointer move and its folder sync, in the order stage, grade, ledger; also when there is no ledger file yet. `authorise` now runs twice, before and after the grade lock; only the second call holds that lock.

## What the landing proof still owes

- Every test file that names a changed path, plus the core list, on a clean tree; among them the files under "Not run".
- `test_practice_streams.py` in a clone with git history, and K3's control with `K3_BASELINE_REV=cbe9799`.
- One attack on the difference by a Claude agent that wrote none of it, then the owner's landing.

## Still missing before a real draw can be staged and released

| Missing | Where |
|---|---|
| `configs/real_stream.json`, and the delay file it names | the owner, by hand, at the final go |
| The scraper gets no transport | `daily3_scraper.py`, `main`; the owner's own yes |
| Page addresses, limits and the look interval are `null` | `configs/scraper_6p2.json` |
| Item 18's first-seal answer | `S:1288` |
| Item 24's wait, refitted on this | `S:1124` |
| The loop's real mode (item 16) | `agents/watcher_loop.py` |
| Backup and image rules before the first real stage | row B139 |
| The first real release | the owner's own yes (item 13) |

## Text for the to-do list

Row B226 holds the read-only status and is DONE; it stays. Added at its end:

> [2026-12-24: the real stage and release are built on this (M1 item 6, package l120a, landing `<hash>`), off while `configs/real_stream.json` is absent. A release reads the source decision in the bound stage report: one accepted decision for each added draw, every slot between added or written down as never drawn, no draw before its time. The first release needs the owner's words in a file under `data/dataset_staging/approvals/`; later ones need none. The status names what a killed stage left and the command that clears it. Built by l088a, l091a, l100a, l120a; attacked by l094a, l103a and `<the last attack>`; Beta X-M1-ITEM6 R1 (Q1, Q2 LIVE, both fixed). 21 stated limits. Open: items 16, 18, 24, row B139, the owner's config and first yes. Record `<landing folder>`]

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
