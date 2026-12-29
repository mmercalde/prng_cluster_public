**BREAK 0, GAP 2, NIT 7. The package can go on.** Neither gap changes a grade or loses a draw. One small correction is offered for both, tried, in `proposed_s961a.diff`.

# s961a: short read of the seal-time check (items 52 + 53), landing switched ON, with its route to the real stream's folder

Base: `ee8dfd413e671a0a739aa02b7d0a491e074ab5df` (first command: `ee8dfd4`, as required). Main at the start: the same.
Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s961a_inputs`: nothing printed, exit 0 (all match).
Package: `package_item52_53_on.diff`, laid on this worktree as the brief asks (`git apply`, clean). It is not changed.
Tests ran in `git archive HEAD` trees under `/tmp/s961a_*` with the package applied. Each tree had its own git folder from `gitenv16.sh`. All of them are removed. Proof and scratch folders: none left.
I wrote none of this code.

## Prior record

**Searches run** (worktree at `ee8dfd4`):
- `grep -rl -e 'items\? 52\|item 53\|items 52' -e 'grade_draw_time' -e 'stream_settings\|STREAM_SETTINGS' -e '_made_up_stream\|made-up stream' -e 'seal.time check\|draw.time check'`. Scope: `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`.
- `grep -n` in `docs/TODO_CONSOLIDATED.md` for rows B176, B226, B230, B237 and B238, and line 889. `grep -n ITEM52 docs/exchange/DEFERRED.md`.
- I read `X-M1-ITEM52_R1_BETA_REVIEW.md` (Q3/Q4, Q5), `_R2_` (lines 70-90) and `_R3_` (whole Q1 to Q3).
- Code: every reader of `watcher_policies.json` and of `configs/scraper_6p2.json` (`grep -rn` over `*.py`, tests excluded). Every program that lists the stream's root (`iterdir`/`glob`) in `scripts/stage_release.py`, `scripts/outcome_known_setup.py` and `agents/watcher_loop.py`. `git log --since=2026-11-28` on the two files.

**Found:**
- TODO line 889: items 52/53 are "in no row", "released for building, off by default (owner 2026-12-27, 2:16 PM)". The landing's record must change this to on (NIT 7).
- Row B238: the real loop is OFF. It turns on only after: the B176 set-up; `configs/real_stream.json`; the owner's first release; then a workspace made with `create --real`.
- Row B176 / `scripts/outcome_known_setup.py` (`73cac8b`): the set-up command writes only the seal files under `predictions/`.
- Row B230: `configs/scraper_6p2.json` has values still `null`, and 11 owner points are open.
- DEFERRED rows 82-85: Beta R1 to R3, the marker bypasses, all THEORETICAL.
- Beta R3 Q1 asked for `samefile`. Beta R3 Q2 and finding 2 asked to stop on an unreadable marker and to record its sha256. The delta does these three.
- Beta R1 Q5: a grade that is already final is not graded again when the switch changes.
- `docs/scraper_6p2/daily3scraper.service.txt`: the reviewed scraper unit runs in the checkout with no `--root`. `daily3_scraper.py:763`: `--root` defaults to the checkout.

**Labels:**
- Q1. No other road lays the two files in a separate stream folder; nothing else reads them there by location: NEW (reading).
- Q2. The ordinary checkout now applies the check (probe p1): NEW measurement. It is the intended effect of the switch being on. Beta R1 Q5 already records that final grades stay as they are.
- Q3. STREAM_SETTINGS_DIFFER after later landings; the operator is not told what to do (GAP 1): NEW.
- Q5. An unreadable marker now stops grading (KE12): ALREADY RECORDED (Beta R3 Q2, asked for). That this also holds above a real stream (NIT 4): NEW.
- The test gap on the source-checkout case (GAP 2): NEW.
- No item here CHANGES A RULING.

**Not searched:** the host, other machines, ser8 archives, the private repository, `logs/e2e_session/` (git-ignored; I did not open it), project files that are not in the repository, and any real stream folder. I do not know where the owner will put the real stream's folder: `configs/real_stream.json` does not exist on main.

## Tests run (each one alone, under a 4 GB limit with no swap, in the foreground)

Before each run I grepped the test files for absolute paths into the clone and for real dataset, pointer, ledger or seal paths. Every hit was a made-up fixture root (`stream.root`, `real.root`, `d`, `f["led"]`), a `REPO`/`CODE` that is the archive tree, or a comment. None of the files was refused. No file sends a Telegram text (grep for `telegram` and `cluster_notify`: no hits). Nothing came near 3 GB, and nothing was killed.

| Test | Result | Log |
|---|---|---|
| `tests/test_create_real_stream_settings_s950a.py` | 9 passed | `logs/t1_create_real_stream_settings.log` |
| `tests/test_loop_real_cycle.py -k items_52_53` (off, on and "as created", run by the loop and by both Chapter 13 programs) | 9 passed | `logs/t2_loop_real_cycle_52_53.log` |
| `tests/test_stage_release_k3.py --only KE10` / `KE11` / `KE12` | each `GATES 1/1 PASS` | `logs/t3_k3_KE1[012].log` |
| `tests/test_watcher_loop_lane_a.py --only G58` | PASS | `logs/t4_lane_a_G58.log` |

I did not run `test_hash_fields_b7_b9_b10_b11` or any forbidden file. I also did not run `test_loop_real_mode.py` as a whole; the lead runs it (the new test file imports its fixture).

## 1. Who reads or writes in the stream's folder today

All from the code at `ee8dfd4` plus the package. "R" is the stream's root.

| Program | Reads in R | Writes in R |
|---|---|---|
| Item 6, stage (`daily3_scraper.py --stage` → `RealStager`) | `R/configs/scraper_6p2.json` (`daily3_scraper.py:801`, root = `--root`, default the checkout, `:763`); the pointer and versions | `data/dataset_staging/…`, notices, and the version files |
| Item 6, release (`stage_release.py --real --release`) | `R/configs/scraper_6p2.json` (`stage_release.py:602`, `SCRAPER_CONFIG_INVALID` if it is missing); the version files (the listings at `:444`, `:1118`, `:1148`, `:1315`, `:1328` match only `daily3-…` names) | the pointer, `predictions/release_record.jsonl` and notices |
| Draw times | the loop: `R/configs/scraper_6p2.json` (`agents/watcher_loop.py:2830`, `_scraper_config`, refused if it is missing); Chapter 13 (new): the same file | none |
| Item 24's wait | `configs/release_wait.json` **of the checkout** (`stage_release.py:1182`), not of R | the release record and notices |
| WATCHER's real mode | through `stream_home` = R (`watcher_loop.py:542-544`): the ledger, receipts, known log and binding. Its steps run with the working folder set to the **workspace** (`cwd=self.ws.root`, `:2613`, `:3147`), and its policies come from `ws.root/watcher_policies.json` (`:1769`, `:2607`) | the binding file, the ledger, the grades |
| Set-up command (`scripts/outcome_known_setup.py`, B176) | `predictions/`, `loop_runs/`, staging | the first lines of the seal files under `predictions/` |
| **New:** Chapter 13 (`stream_draw_times`, `chapter_13_diagnostics.py:305-327`) | `R/watcher_policies.json` (block `grade_draw_time` only) and `R/configs/scraper_6p2.json` | none |
| **New:** `create --real` (`make_loop_workspace.py:223-245`, `:352-361`) | the two files | the two files, only where they are absent, plus `configs/` if it is missing |

**Is `stream_settings` a duplicate?** No.
- **The checkout as the stream.** This is the layout of the reviewed scraper unit: its working folder is the checkout and it gives no `--root`. Both files are already there as tracked files of main; that is the existing road. `stream_settings` steps aside there (`:229`, `samefile`), so nothing is copied, and the check follows main's file after every pull.
- **A separate stream folder.** No program lays either file there today. `configs/scraper_6p2.json` must already be there before the first stage and release, because both refuse without it (B238 puts the owner's first release before `create --real`). So in that order, `create --real` only compares that file; it copies only `watcher_policies.json`. The probe `test_p_stream_already_holds_scraper_config_after_first_release` shows the same thing in item 6's made-up world: the scraper config is there and the policy file is not.

**Does any OTHER program act differently because the whole policy file now lies in R?** None that I found.
- Every other reader of `watcher_policies.json` reads either a path relative to its working folder (`watcher_agent.py`, `watcher_dispatch.py:415/1399`, `training_health_check.py`, `meta_prediction_optimizer_anti_overfit.py:817`, the KPI tools, `synthetic_draw_injector.py`), or the file beside the program (`chapter_13_triggers.resolve_policy_path`), or `ws.root`.
- None runs with R as its working folder: the scraper unit runs in the checkout, and the loop's steps run in the workspace.
- The folder listings of item 6 and of the set-up command match only version names and seal names.
- Only if a person `cd`s into a separate R and runs a tool with its default `--policies watcher_policies.json` would that tool now find R's copy, where before it found nothing. That is by hand, and not a road of the design.

## 2. Who meets the check

| Caller | Acts now? | Where its two files come from | One file missing |
|---|---|---|---|
| Real mode, run by the loop | yes (test t2, "as created") | the checkout's own tracked files (checkout layout); or the copy that `create --real` laid (separate R) | policy missing: no check, and no notice (by design since R1: absent = off); the sealed block then has no `draw_time_policy`. Scraper config missing: the loop refuses earlier, `SCRAPER_CONFIG_INVALID` |
| `chapter_13_diagnostics.py` and `chapter_13_orchestrator.py` by hand on the real stream | yes, the same decision, taken from the ledger's folder (test t2, `by=…`) | as above | as above. With the switch on and no draw times: `ValueError`, nothing graded |
| Practice (`<ws>/data/practice/<s>/predictions`) | no. The marker at `<ws>` is found first. There is also no policy file in `<s>` | none needed | the marker read fails (not "absent"): an error, nothing graded; a later look grades (KE12) |
| Replay (ledger in `<ws>/loop_ledger`; `<ws>` holds the clone's policy, now **on**) | no, through the marker alone. The exemption now carries weight: without it every replay would apply the check | the clone's files are there, and not used | as for practice |
| An ordinary checkout with main's own ledger (`predictions/sealed_pools.jsonl`) | **yes, new** | the checkout's tracked files (switch on) | as for the real stream |
| A test's made-up folder | only when the test puts an "on" policy beside its ledger without a marker. The policy is copied beside a ledger in `test_loop_real_mode`, `test_loop_real_cycle`, `test_ll8_attribution_cycle` and `test_practice_loop_item54`; I did not run the last two, and the lead runs them | what the test writes | as above |

**The ordinary checkout, one run on made-up files** (`probes/probe_checkout.py`, `logs/p1_ordinary_checkout.log`). The folder holds main's policy and scraper config (draw time 13:00 Los Angeles = 21:00 UTC on 2000-01-11). A pool was sealed at 21:00:30 UTC, its outcome known at 22:00, and it was published at 23:00.
- HEAD `ee8dfd4`: `GRADED_HIT`, counted.
- Package: `ERROR_NOT_FROZEN`, "the durable seal time is not before the draw time 2000-01-11T21:00:00Z (sealed at or after the draw)". The sealed block gains `draw_time_policy` and `draw_times_config`, each with its path and sha256.

So grading by hand in a checkout now refuses a pool sealed at or after its draw's scheduled time, where before the grader's other rules counted it. A grade already final stays as it is (Beta R1 Q5). I did not measure hit rate.

**The pre-release preview, by reading.** READY s923a listed the `--pre-release` preview as a limit: it did not get the check. In this design it does: `_pre_release_preview` calls `load_sealed_grading` (`chapter_13_diagnostics.py:1407`), and that takes the stream's decision. Not run.

## 3. Later changes

Main's `watcher_policies.json` changed in 10 commits since 2026-11-28, and `configs/scraper_6p2.json` in 2 (`git log`).

**A workspace that is already there** reads the stream's copy at every grade, and each sealed block names that copy by its sha256. Nothing switches it off by itself or changes a grade. The other side of this: if the owner later turns `grade_draw_time` off, or edits the scraper config, **on main**, a separate stream folder does not follow. Its copy stays as it was, and nothing says so. The policy's description says the file is read "in the folder of the stream", but not that later changes on main do not reach a separate folder's copy (NIT 3).

**`create --real` after such a change** refuses: `STREAM_SETTINGS_DIFFER: <R>/watcher_policies.json is not the clone's watcher_policies.json; nothing was copied` (probe `test_p_older_copy_differs_message`: a one-byte edit in another block was enough).
- It is told clearly, and nothing is written.
- It does not say what to do. The repair a person reaches for first is to delete the stream's file and run `create` again. While the file is gone, every grade on that stream is made with no check and no word (an absent file means off) → **GAP 1**.
- It does not stand in the way of autonomous operation: the loop never runs `create` (`watcher_loop.py:332`), and a workspace that is there goes on. It stops only a person making a new real workspace, which is how new code reaches the real loop. So after most landings that touch the policy file, that person needs a hand step.
- The comparison covers the whole policy file, although Chapter 13 reads only one block there. See Q7.

## 4. Order and failure in `create --real`

All by probe (`probes/test_probe_create_s961a.py`, `logs/p2_create_real_probes.log`, 8 passed) and the package's own tests.

| Case | What happens |
|---|---|
| Checked before written | Both files are read and compared before anything is written (`:352`, before the offline check). The writes come after it, before the rename. |
| Whole files, never over one | item 6's `_write_new_file`: a temporary file, fsync, `os.link`. No `.part` file is left (test). |
| A create that fails behind the copy | The files stay, whole, with the clone's bytes; a second create sees the same bytes and goes on (test). |
| Two creates at once | The second gets `STREAM_SETTINGS_NOT_WRITTEN: …watcher_policies.json (FileExistsError)`, although the bytes are the same; a rerun goes on (probe). NIT 5. |
| A link in place of the file, same bytes | Accepted; it stays a link, and Chapter 13 reads through it (probe). |
| A dangling link | `STREAM_SETTINGS_NOT_WRITTEN … (FileExistsError)`, and no workspace is made (probe). Chapter 13 would raise on it, and nothing is graded. NIT 5 (the words). |
| No `configs/` folder | Made; the file is written with the clone's bytes (probe). |
| `configs` is a file | `STREAM_SETTINGS_UNREADABLE: …/configs/scraper_6p2.json (NotADirectoryError)` (probe). |
| A read-only stream folder | `STREAM_SETTINGS_NOT_WRITTEN … (PermissionError)`; no workspace, no file (probe). |
| An unreadable file or folder there | `STREAM_SETTINGS_UNREADABLE`, by name (package test). |
| The order of the two writes | The scraper config first and the switch last. If the second write fails, the policy is absent (off), and the create is refused, so no workspace is made. |

## 5. The marker (`_made_up_stream`)

- **One read error grades nothing, and a later look grades.** KE12 shows it for EIO and EACCES: no grade line, then `GRADED_HIT`.
- **Planted fault F2** turned that back into "unreadable = absent". KE12 fails: `graded with the marker unread`.
- **`samefile` in place of the spelling.** KE12: `/.` and `//` spellings and a link of the same folder are exempt. `missing/..`, `file/..`, `alias/..` and a path that leads nowhere free nothing (`ERROR_NOT_FROZEN`).
- **Above a REAL stream.** Now an object named `loop_workspace.json` that cannot be read **stops** the grading of a stream that has no marker of its own, and names the file. That holds at R, and at the third ancestor of R/predictions (the practice position), because the search runs for every stream. Probe `probes/probe_marker_above.py`, `logs/p3_marker_above_stream.log`: a directory at R, a directory at the third ancestor, and a mode-000 file there each give `RAISED …`. Before the delta such an object was ignored. It never frees a stream: freeing still needs a valid replay marker that names both folders by `samefile`. For the checkout layout, the third ancestor is `/`. NIT 4: no layout puts such an object there, so no change is offered.
- **Practice and replay, byte by byte.** KE12 compares the grades and the sealed block with `9691f25`, after normalising the paths. They are equal except for the new `draw_time_policy` = the marker's path and sha256. PASS.

## 6. Untrue sentences now

- `scripts/make_loop_workspace.py:60`, "writes only inside --workspace": untrue for `--real`, which now writes in the stream's folder (NIT 1).
- `:31`, "Nothing else of the stream is opened or written": it can also create `configs/`. The `--real` help (`:786`) says "the draw-time switch" but copies the whole policy file (NIT 2).
- `watcher_policies.json:241`, the description: every sentence in it is true. It leaves out that a separate folder's copy does not follow later changes on main, and that `create --real` then refuses (NIT 3).
- The sealed block's key `draw_time_policy` holds the marker for a made-up stream (`chapter_13_diagnostics.py:573-574`; the comment says so). The name says "policy" (NIT 6).
- `docs/TODO_CONSOLIDATED.md:889`, "off by default": outside the package; the landing's record must change it (NIT 7).
- I found nothing else untrue in the comments, help text, notices or test docstrings.

## 7. By the owner's own question

- **A temporary limitation:** none. The switch ships on. The real stream stays off for reasons outside this package (B238).
- **A duplicate function:** none. `stream_settings` is the only writer of these files in a stream folder. It reuses item 6's writer and `SCRAPER_CONFIG_REL`, and steps aside where the checkout is the stream.
- **An unnecessary restriction:** one, for the owner to weigh. The whole-file comparison of `watcher_policies.json`, and of `configs/scraper_6p2.json`, whose clone copy nothing reads in real mode, refuses a new real workspace after any unrelated landing to either file (10 of them in the last month). Comparing only the `grade_draw_time` block would change the design, so it is the owner's call. I propose no code for it; GAP 1's correction only makes the refusal say what to do.

## 8. Size

Added program lines beyond `package_before_off.diff`, without blanks, comments or docstrings (`probes/count_lines.py`, `ast` plus `difflib`): `chapter_13_diagnostics.py` 11, `pool_contract.py` 0, `scripts/make_loop_workspace.py` 27. **Total 38** (7 removed). That is within the limit of 40. Against HEAD the whole package adds 104.

## Findings

**GAP 1. STREAM_SETTINGS_DIFFER does not say what to do, and the natural repair switches the check off for a while.**
- Where: `scripts/make_loop_workspace.py:239`.
- Inputs: a separate stream folder made by an earlier `create --real`; main's `watcher_policies.json` (or the scraper config) changes in a later landing; a person runs `create --real` for a new workspace.
- What happens: the create is refused, naming the file. It gives no sums and no repair. If the person deletes the stream's file and runs `create` again, any grade made in between (by the workspace that is there, or by hand) has no check, and nothing says so.
- Shown by: probe `test_p_older_copy_differs_message` (run); the window, by reading (`stream_draw_times`: absent = off).
- Correction: the refusal names both sha256 values and says to replace the file whole (a new name, then a rename over it), never by removing it first. Tried: `proposed_s961a.diff`, first hunk; the package's tests pass (10 with GAP 2's test) and the message reads as intended (`logs/fix_differ_message.log`). It adds about 4 program lines, so the total would be about 42 against the limit of 40. A shorter form, without the sums, keeps it within 40.

**GAP 2. The step-aside where the stream is the source checkout (the scraper unit's own layout) has no test that tells it apart.**
- Where: `scripts/make_loop_workspace.py:229`; `tests/test_create_real_stream_settings_s950a.py`, `test_the_stream_in_the_source_checkout_itself_gets_nothing`.
- Inputs: planted fault F3, `if False:` in place of the `samefile` test.
- What happens: all 9 tests still pass (`logs/f3_source_not_skipped.log`). The test hands in the source as the clone, so its bytes are always equal. With the fault, a checkout stream whose working files differ from the clone's committed bytes would be refused with DIFFER.
- Correction: one test with a clone of other bytes. Tried: `proposed_s961a.diff`, second hunk. It passes on the package and fails on F3 (`logs/f3_with_proposed_test.log`: 1 failed).

NIT 1 to 7 are as stated in sections 4 to 6. None changes a grade.

## Planted faults

| Fault | Caught by |
|---|---|
| F1: other bytes in the stream folder accepted silently (`if f.read() != want and False`) | caught: 2 tests fail (`logs/f1_differ_accepted.log`) |
| F2: an unreadable marker taken as absent | caught: KE12 BEHAVIOUR (`logs/f2_marker_read_error_absent.log`) |
| F3: the source checkout not skipped | **survives** the package's tests; caught by the proposed test (GAP 2) |

## What I tried and found right

- The switch's decision is the same for the loop and for both Chapter 13 programs.
- The marker exempts replay and practice with grades equal to base, and records the marker by its sha256.
- A marker read error stops, then a later look grades.
- `samefile` works for spellings and links.
- `create --real` checks everything before it writes; it writes whole files and never over one; it refuses an unreadable file, a file that differs, a read-only folder or a dangling link; it creates a missing `configs/`; a create that fails behind the copy can be run again.
- In the checkout layout, nothing is copied.
- No other program reads these files in the stream's folder by location.
- The ordinary checkout applies the check, as the switch says.

## What I did not try

- Every other test file (the lead runs them), including `test_loop_real_mode.py` as a whole, `test_ll8_attribution_cycle` and `test_practice_loop_item54`.
- A whole loop cycle in replay mode with a marker read error (the cycle's reaction to a failed grader is B238 open point 3).
- Bind mounts, network filesystems, two real `create` processes truly at once (simulated only), and any real stream folder.

## Files here

- `ATTACK_s961a.md`: this report.
- `proposed_s961a.diff`: GAP 1 and GAP 2, tried. The package is not changed.
- `probes/`: `probe_checkout.py`, `probe_marker_above.py`, `test_probe_create_s961a.py`, `count_lines.py`.
- `logs/`: every run named above.
- `SHA256SUMS`.

The package is still laid on this worktree's files outside this folder, as the brief asked (`git apply`). `git checkout -- . && rm tests/test_create_real_stream_settings_s950a.py` takes it off. pytest's own temporary folders from my first three runs went to `/tmp/pytest-of-michael/` and have already been rotated out by pytest; later runs used `--basetemp` inside my own trees, which are removed.
