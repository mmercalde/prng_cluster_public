# s275a: Console O2 package, the s271a breaks fixed, ready for the lead

2026-12-11, 10:00, agent s275a, on main `336063b`. Not committed. SER8 was not contacted. Nothing here measures hit rate.
Replaces the s266a package; `package_s275a.diff` is the whole package against main.

## Result

- **All four code breaks are fixed, the size limit included.** Each has a test that failed on the s266a files and passes now.
- **Nine console suites: 466 passed, 0 failed.** The attack files pass unchanged: s263a 6, s271a 3.
- **All 44 real records rebuild and verify,** on the server and on the page.
- **`o2_validate.py` was not changed further.** It is byte for byte the s266a file.
- **No file is on the hand-landed list** (`scripts/owner_land.py:86-87`, and `GOVERNED_FILES`).
- **Not attacked yet:** the lock (`cache_swap.sh`, `copy_to_ser8.sh`, the runbook block) is new code, tested only by me. The house rule asks for an attack by an agent that did not write it.
- **One text for the lead:** a sentence for contract rule 7, below. I did not edit the contract.

## Prior record

Searches, 2026-12-11:

- `/bin/grep -rlE 'cache_swap|copy_to_ser8|tfm_observation_cache'` over `docs/TB_RULING_*` (this covers the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/PROJECT_FILE_CATALOG.md`, `docs/exchange`: no hits.
- `B111` in `docs/TODO_CONSOLIDATED.md`; `live/`, rule 7 in the contract; `tfm_console_code` and `O2-A` in the lane board and the ruling file.

Deciding documents: owner ruling 2026-12-11 08:20, item B (`OWNER_RULING_four_track_lanes_20261209.txt:436-446`); contract v1.3 rule 7; row B111 (`docs/TODO_CONSOLIDATED.md:323`); `BOARD_LOG.txt:350`, `:354`; `ATTACK_s271a.md`; `READY_s266a.md`.

| Item | Label |
|---|---|
| The four breaks, the size limit, the runbook text | ALREADY RECORDED (`ATTACK_s271a.md`) |
| A `live/` that links outside the cache is now refused too | NEW |

Nothing changes a ruling. Not searched: SER8, the private repository, files outside the repository.

## What changed

**1. A `live` that is a link** (`cache_swap.sh:61-72`). If `live/` is a link, or holds one, every command stops, changes nothing and says what to do.

- Tested: a link into the cache (relative and absolute), into `.prev`, to a folder outside, to nothing, and a link inside `live/`. Each was run through copy, undo and dry run, and with the shell really killed at each of its first three file commands.
- **New behaviour:** a link to a folder outside the cache worked before and is now refused. It was safe, but one rule is simpler, and `live/` on another disk was already refused.

**2. The page** (`app.js:1989-1991`). "Given on the command line" appears only when the source is exactly `cli --` plus that setting's own name. That is what the trainer writes (`cli --dropout`).

**3. One copy at a time** (`cache_swap.sh:133-141`, `:188-198`; `copy_to_ser8.sh:133-160`; the runbook block).

- **The lock is held from before the first file arrives until the swap is done,** rsync included, in the copy script and in the runbook block. An undo holds it for its whole run.
- **A second copy, an undo or a dry run is refused** with "another copy or undo is working on ...".
- **How it clears:** there is no lock file. The lock ends when the last process of the copy ends, also after `kill -9` or a closed window. While a killed copy's rsync still runs, the lock stays. A transfer that stands still ends after 5 minutes. With the push script, if the network is lost, SER8 gives up after at most one hour. `pgrep -af 'cache_swap|rsync'` shows a left-over.
- **Second guard:** the files that arrive are copied into `NAME.next`, checked there, and that folder is put in place. A stray process that still writes to `.incoming` cannot reach the cache in use. This needs room for the cache once more during the swap (1.7 MB today, 100 MB at most).

**Correction to `READY_s266a.md`.** "Two runs at once are refused" was true only inside each step. It is now true for a whole copy with the script or the runbook block. It is not true for someone who runs `begin`, rsync and `swap` by hand without `9<.`; then only the second guard protects the cache. The old script on main takes no lock.

**4. The size limit** (`serve.py:691-697`). The top-level `live/` is left out of the count. The limits still hold for everything else, also for a folder named `live` further down. It was small and safe, so no new row is needed.

**5. Runbook** `RUNBOOK_SER8_CACHE_s275a.md`. It has the state of SER8, the folder `~/tfm_console_code` and its rules, the pull after the landing, and the two rules "one copy at a time" and "do not start the receiver during a copy". It also says: do not undo after `COPY FAILED`.

## Evidence

| Suite | s275a | s266a package |
|---|---|---|
| `test_console_o2_ingest` | 69 | 69 |
| `test_console_o2_metric_receiver` | 24 | 24 |
| `test_console_o2_metric_receiver_s161r` | 23 | 23 |
| `test_console_o2_metric_receiver_s164r` | 76 | 76 |
| `test_console_o2_serve` | 88 | 87 |
| `test_console_o2_split_seed` | 5 | 5 |
| `test_console_o2_trust` (with the real records) | 57 | 57 |
| `test_console_o2_view` | 67 | 67 |
| `test_observation_console_o1` | 57 | 57 |
| **Nine suites** | **466** | **465** |
| `test_console_o2_cache_swap` | 25 | 16 |
| `test_s263a_console_o2_attack` | 6 | 6 |
| `test_s271a_console_o2_attack` | 3 | 0 (3 failed) |

No failures in the s275a column. The s266a column is from `ATTACK_s271a.md`.

- **Kill test:** the shell killed before and after every `mv`, `rm` and `mkdir` of a copy and of an undo, and each command also made to fail. One copy of the data each time, never in `.prev`.
- **Race, real 44-record builds, 60 pairs of copies:** in 0 did the cache in use belong to a copy that had not succeeded (s271a counted 8 wrong in 60). In 8 pairs the second copy was refused; in 52 the two ran one after the other.
- **Random kills:** 120 copies and undos, 110 killed, with a writer running through both tests. 43,150 lines written, 43,150 found, in order. The lock was free again within 0.01 seconds.
- **Planted faults in `cache_swap.sh`:** 6 of 6 caught.
- **Real records:** 44 rebuilt, 0 failures; 44 shown, 0 left out. They equal `~/tfm_observation_build` except for the read-out time, the commit and two config fields.

**Tests of s266a I changed:**
- The kill test now expects `live/` in `.next` instead of `.incoming` after a cut.
- The "two runs" test also checks the dry run.
- The runbook test reads the new runbook.
- The command-line test has more cases.

## Not fixed (small, from the attack's list, not in the brief)

- A rename that fails during the swap has already deleted `.prev`, so no undo is left. The cache in use and the data stay.
- A read-only source folder leaves an `.incoming` that must be made writable by hand.
- A push copy killed with `kill -9` leaves its temporary folder in `/tmp` on VM101.

## How I worked

- The brief asks for the Edit tool. I made the first change to the two shell scripts with a Python replace script instead; the other code and test changes used Edit.
- Suites ran one after another. The new lock tests start two copy scripts (bash and rsync) at the same time. I did not measure a peak process count.

## Files to land

| File | Beta saw an earlier version | Change against main |
|---|---|---|
| `observation_console/ingest/cache_swap.sh`<br>`f5c0417a5e5b656004a057eb259b4b4d8120e6a99e628bfcc46a52ef0d9acf25` | no | new |
| `observation_console/ingest/copy_to_ser8.sh`<br>`7d9ba49db2196634a5be429b80997feb1fe61b2f580d35030d5882524d354872` | no | modified |
| `observation_console/o2_validate.py`<br>`1749c4bc011cfe3e9239564d2a6e29f8d762fcd393b62fdaaaf40d644ef01a64` | yes | modified (s266a only) |
| `observation_console/serve.py`<br>`b304ceea1f7ad066a6c71c1ac1066d4b1558c08cc6231bd71fb70a74ab180087` | yes | modified |
| `observation_console/static/app.js`<br>`7d813db0235c3034d58b241190562a8ee007b85db788cb60da6689bacf8999d8` | yes | modified |
| `tests/test_console_o2_cache_swap.py`<br>`05c2f399ab83dbed9285aa708bb9e3efee3a774ded909ab06553072a000e1127` | no | new |
| `tests/test_console_o2_ingest.py`<br>`ac9a9c4976ca43c78c471c06fedee7fcb69aa1b94a077cb554f26aee83564301` | yes | modified (s266a only) |
| `tests/test_console_o2_metric_receiver_s164r.py`<br>`48154a046ae3dad485aa25e687ba8c062856a0424734c68fc6003554008b133b` | yes | modified (s266a only) |
| `tests/test_console_o2_serve.py`<br>`694e05ff51a940bdeddce08cafa327c7b938778dd691a950ef2d30b22045dea5` | yes | modified |
| `tests/test_console_o2_trust.py`<br>`dc33451fb5e4398495d05bf8ef6248c0cbaf8d9ae3df8baf78a5fce19244b36e` | yes | modified |
| `tests/test_s263a_console_o2_attack.py`<br>`c159f52af0d39ad849d821f6f75e8248b5731b38c552e089b31a2a855f3eef0d` | no | new |
| `tests/test_s271a_console_o2_attack.py`<br>`bc45716ade7897c72a5012982ee64e1194366a3cdef65c954b342f416d002144` | no | new |
| `docs/drafts/console_o2_20261211/RUNBOOK_SER8_CACHE_s275a.md`<br>`48be10b050673ae961769ae19e3eb4787f6abc364e805f3aa1acdfe1579b1c8c` | no | new |
| `docs/drafts/console_o2_20261211/READY_s275a.md`<br>its hash is in `SHA256SUMS_s275a` | no | new |

Beta's trust reviews (X-CONSOLE-O2-TRUST) name the files marked "yes". Beta has not seen today's bytes of any of them. Console code is after-commit review.

## Landing

Steps for the lead first, from this worktree's root:

```
L=~/tfm_worktrees/_land_console_o2_v1
mkdir -p "$L"
cp --parents observation_console/ingest/cache_swap.sh observation_console/ingest/copy_to_ser8.sh observation_console/o2_validate.py observation_console/serve.py observation_console/static/app.js tests/test_console_o2_cache_swap.py tests/test_console_o2_ingest.py tests/test_console_o2_metric_receiver_s164r.py tests/test_console_o2_serve.py tests/test_console_o2_trust.py tests/test_s263a_console_o2_attack.py tests/test_s271a_console_o2_attack.py docs/drafts/console_o2_20261211/RUNBOOK_SER8_CACHE_s275a.md docs/drafts/console_o2_20261211/READY_s275a.md docs/drafts/console_o2_20261211/SHA256SUMS_s275a "$L"/
(cd "$L" && /bin/grep -v -e package_s275a.diff docs/drafts/console_o2_20261211/SHA256SUMS_s275a | sha256sum -c -)
```

`SHA256SUMS_s275a` is copied for the check only and does not land. Every line must say OK. If main has moved, check that none of these files changed there since `336063b`.

For the owner:

```
python3 scripts/owner_land.py --worktree _land_console_o2_v1 observation_console/ingest/cache_swap.sh observation_console/ingest/copy_to_ser8.sh observation_console/o2_validate.py observation_console/serve.py observation_console/static/app.js tests/test_console_o2_cache_swap.py tests/test_console_o2_ingest.py tests/test_console_o2_metric_receiver_s164r.py tests/test_console_o2_serve.py tests/test_console_o2_trust.py tests/test_s263a_console_o2_attack.py tests/test_s271a_console_o2_attack.py docs/drafts/console_o2_20261211/RUNBOOK_SER8_CACHE_s275a.md docs/drafts/console_o2_20261211/READY_s275a.md -m "Console O2: copy to SER8 keeps the receiver's live/ folder and runs one at a time; live/ not counted in the cache limit; page says command line only when the record does; s178a items 9 and 11"
```

After the landing: the runbook, parts 1 to 3 (rebuild, copy, pull on SER8, restart the page).

## Text for contract rule 7 (the lead's to enter; changes go through the lead)

> The folder `live/` at the top of the cache root belongs to the metric receiver. It is not part of the cache and does not count toward the 100 MB; the receiver has its own limits.

## Row text, B111 (front of the status column; fill in the commit)

> [2026-12-11 (s275a)] Package s258a + s266a + s275a landed `________` (`docs/drafts/console_o2_20261211/READY_s275a.md`). CLOSED by it: s178a items 9 and 11; the copy script's default source (a source that would show no record is refused); the `live/` fault (owner 08:20 item B, RF:436-446: fixed in the package, no own row): no copy, undo or crash moves the receiver's data aside or deletes it, and a `live/` that is a link is refused; one copy at a time, by a lock over the whole copy; the console no longer counts `live/` in its 100 MB and 5,000-file limits; the page says "command line" only when the record does. Console suites 466 passed, 0 failed. `o2_validate.py`, `serve.py` and `app.js` changed: after-commit review owed. DONE before it: the cache was copied to SER8 08:13, the console code was cloned to `~/tfm_console_code` 08:22 to 08:24 at `6ccc4f3`, and **O2-A was met at 08:23** (44 records, 0 excluded, fingerprint `eb770570...`; `logs/lane_board/BOARD_LOG.txt:354`). LEFT, in this order: (1) on SER8 a fresh copy and a pull of `~/tfm_console_code` with `RUNBOOK_SER8_CACHE_s275a.md`, and record the new commit; (2) O2-F side-by-side comparison, which needs a check for a changed `unit` (`ACCEPTANCE_s196b.md`, O2-F); (3) O2-E replay view. Still OPEN

The new row in `ROW_B111_s266a.md`, part 2 (the size limit), is not needed any more. Do not add it.
