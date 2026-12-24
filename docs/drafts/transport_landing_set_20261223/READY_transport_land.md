# READY: the fetch transport (M1 item 1), landing set (s717a, 2026-12-23)

## Prior record

**Searches run**, at `665e8b4`:

- `grep -nEi 'FETCH.TRANSPORT|fetch transport|fetch_transport' docs/TODO_CONSOLIDATED.md`: no line. The transport has no row of its own.
- `grep -rlE 'FETCH-TRANSPORT|fetch_transport' .` (whole tree, `.git` left out): six files, all under `docs/exchange/`: the R1 and R2 requests and
  reviews, `LEDGER.md`, `DEFERRED.md`.
- `grep -nE 'M1 item' docs/TODO_CONSOLIDATED.md`: one line, row B215 (M1 item 51).
- Row numbers: `grep -rnoE '\bB(20[234]|20[89]|21[0-9]|22[0-9])\b' docs`, and `grep -rnE '\bB(210|216|217|218|219|22[0-9])\b'` over all
  `.md`, `.txt`, `.diff` and `.py` files.
- `git diff --stat b6f5e60 HEAD` and `git log b6f5e60..HEAD -- utils/scraper_fetch_transport.py 'tests/test_scraper_fetch_transport*'`.
- The proof list's searches (in `PROOF_LIST_transport_land.md`).

| Found | What it holds |
|---|---|
| `docs/TODO_CONSOLIDATED.md`, row C25 | the scraper track; the R3 request (lines 45, 279-280) calls it the transport's row |
| `docs/exchange/LEDGER.md:176-178`, `docs/exchange/DEFERRED.md:65` | rounds 1 and 2; Q4 of round 2, deferred |
| `docs/exchange/to_beta/X-FETCH-TRANSPORT_R1_…`, `_R2_…`; `from_beta/` the same | rounds 1 and 2 |
| `docs/drafts/b156_landing_set_20261223/` | the last landing set in this form |

| Item | Label |
|---|---|
| The module, its six test files, their limits | ALREADY RECORDED: the R2 and R3 requests |
| Beta's two THEORETICAL objections and the profiler note | ALREADY RECORDED: Beta's R3 reply, lines 48, 52, 114. As rows B216, B217, B218: NEW |
| The wide sentence in the module, a line in row C25 | ALREADY RECORDED: advisor, 2026-12-23 10:56 AM, point (b); R3 request lines 40-43, 275-280 |
| Row C25 is noted and stays open, and is not closed | NEW; see "The to-do edit" |
| Ignored record files land under another name | NEW; see "The records" |
| CHANGES A RULING | none |

**Not searched:** the owner ruling file, REV9, VM101, SER8, the private repository, item 10's set, and five record folders that are not in this job's
inputs (named below). `DEFERRED.md` and `LEDGER.md` on `665e8b4` do not have round 3 yet, so the relay's lines were not seen.

**SET READY TO STAGE: yes, once item 10 and the R3 exchange round are on main. READY TO LAND: not until the proof below is run on the staged tree.**

Base: 665e8b4d3be0a844cdf8df8539c74acdbad36d39. `stage_transport.sh` reads main's HEAD when it runs, because item 10 lands first.
Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s717a_inputs`: rc 0, no output.
Proof folder: none yet. Scratch: `/tmp/s717a.*` on the Kamrui, removed. Once the script runs, on VM101: `~/tfm_worktrees/transport-land-20261223/` and
`~/s717a_dry/transport/`; remove both at landing.
STOPPED-MEMORY: none. Nothing here measures hit rate.

## Who built it, who checked it

Built by Gemini: a first build (round 0, g910a) and fix rounds 1 to 5 (g911a, g912a, g913a, g915a, g917a). A Claude agent made the row 55 edit (s591a), and Claude agents made the round 3 test changes (s630a, s639a, s655a, s673a, s695a).

| Attack | On | Result |
|---|---|---|
| s536a, s545a, s553a, s565a | rounds 0, 1, 2 and 3 | their test files are in the package |
| s579a | round 4 | one BREAK, fixed in round 5 (R2 request, line 99) |
| s587a | round 5 | no BREAK |
| s597a | the row 55 edit | holds; one gap, stated as limit s597a-A1 |
| s645a | R3's test delta | BREAK 0, GAP 5, NIT 2 |
| s665a, s684a | the first and second restorations | BREAK 0, GAP 1 each; both restored |
| s699a | the third restoration | holds; one more lost fault, a stated limit |

| Beta round | When | Result |
|---|---|---|
| R1 | 2026-12-22 18:18 (an earlier try at 18:08 was UNAVAILABLE) | REVIEW RECEIVED; four LIVE: Q2, Q5, Q6 and additional finding 2 (R2 request, line 9) |
| R2 | 2026-12-23 09:56 | REVIEW RECEIVED; Q5 and Q6 LIVE (test evidence); Q4 THEORETICAL, deferred |
| R3 | 2026-12-23, first read 17:40 | REVIEW RECEIVED; no LIVE objection; Q2 and Q6 THEORETICAL; Q1, Q3 no objection; Q4, Q5 suggestions |

A Beta review is not an approval. Whether to land is the owner's decision.

## The package

`package_transport_land.diff`, sha256 `34af44d8fe8111f27b443a9dcb755955d7435216e4d06acbb1b005ace8ba52eb`: seven new files, no other path. It passes
`git apply --check --whitespace=error` on a tree of `665e8b4`.

| File | Lines | sha256, equal to what Beta read |
|---|---|---|
| `utils/scraper_fetch_transport.py` | 1816 | `c20c8d18eb0e1744ccfb46280aa2c09d399180f7736556ecfe5ce94e51ed6d82` |
| `tests/test_scraper_fetch_transport.py` | 3952 | `286166a68332b5e6683ff20d9c042b88f0dd641a67eecdc82f128af7d120bde7` |
| `tests/test_scraper_fetch_transport_attack_s536a.py` | 517 | `1c2e771c9b60258e3c684bc8ab7e6181f27765040d643d8f98b718832a4d1e43` |
| `tests/test_scraper_fetch_transport_attack_s545a.py` | 825 | `a39580c56d8c1236ac25738f3a9e93edc11e7337fa5eb638977001e3b16902d0` |
| `tests/test_scraper_fetch_transport_attack_s553a.py` | 1358 | `cb77a826a2d54a77c62067531f9e9c6b04c61341948aa95288544088fb2f8c77` |
| `tests/test_scraper_fetch_transport_attack_s565a.py` | 864 | `d88e2f57c80b335598767a709f8b285e5bf9a00de07786a756fbca4cbaaee064` |
| `tests/test_scraper_fetch_transport_mutants.py` | 1508 | `2defb0864f818e12559a9422722db32a397b94cdf0498aab4c519d10da31b8d8` |

**How the reviewed tree was rebuilt:** the steps of `mk_ft_beta_r3.sh`, on a `git archive` tree of `665e8b4`: the seven R2 files, then
`package_tests_r3_restored3.diff`, then the records. The request's table rows and its Scope lines name 37 files:

- **All seven package files equal their sha256 and line count.** So do 16 of the 30 records.
- **The other 14 records could not be checked here.** They are in the folders of s655a, s665a, s673a, s684a and s699a, which this job was not given.
  `stage_transport.sh` takes them from `~/tfm_inbox/kr` on VM101 and refuses if one has another sha256.
- Between `b6f5e60` and `665e8b4` there are two commits, `9b2fe33` and `665e8b4`. Neither touches a transport file; the package is not on main.

**Hand-landed or governed paths: none** of the 128 (`GOVERNED_FILES`, `miner/`, `agent_manifests/`, `agents/watcher_agent.py`, `gate12_launch.sh`,
`scripts/gate12_parity_gate.py`).

## The records

`landing_paths.txt` has 128 paths: 7 package files, the to-do list, 111 records, and 9 files of this folder. `RECORDS.tsv` gives for each
record its path in Beta's clone, its path on main, its sha256 and its source. `RECORDS_SHA256SUMS` can be checked from the repository root.

- **80 records land at the path Beta read them at,** so the request's references work on main.
- **31 are hidden by `.gitignore`** (`logs/` and `*.log`), and `owner_land.py` cannot add an ignored file. They land under
  `docs/drafts/transport_landing_set_20261223/ignored_records/`, with `logs/` renamed `run_logs/` and `.log` given a `.txt` ending. The bytes are the
  same. They are 2 gate logs of rounds 4 and 5, 13 of s645a, 13 of s695a and 3 of s673a.
- A folder's own `SHA256SUMS` still names its `logs/` files by the old path, so run from that folder it reports them missing. Use `RECORDS_SHA256SUMS`.
- **Left out:** from the five folders not given here, only the files in the request's table and each folder's `SHA256SUMS` land. Their other files (for example
  `delay.txt`, `sweep_stage1.txt`, `logs/probe_new_mine.txt`, which the request mentions) stay in `~/tfm_inbox/kr`, traceable through that `SHA256SUMS`. The two clone
  tars, the R2 and R3 working reports, and `package_transport_land.diff` (the seven files themselves land) are left out too.
- The records are kept as written and are out of date in places. Where one differs from the R3 request, the request is right (its lines 130-131).

## The to-do edit

`todo_edit.diff` is the edit on `665e8b4`. **It is not expected to apply after item 10,** whose own to-do edit should change the same top line. So `todo_edit.py` makes the same edit
on whatever main holds when the script runs; the result lands as `todo_edit_applied.diff`.

- **Row C25 is not closed.** The brief says to close the transport's row. The only such row is C25, which is the whole scraper track, and units U3 to U6 in it are
  not built. The transport is marked DONE inside it ("this commit" is the placeholder for the hash), with the line on the module's wide sentence. The row stays open.
- **New rows B216, B217 and B218:** Beta's Q2, Beta's Q6 and the profiler note, each with Beta's words, file and line. All three are test-only and OPEN.
- **Numbers:** B215 is the highest in use. B202 to B204, B208, B213 and B214 are held by other sets. B216 to B229 were found nowhere. If item 10 took one, `todo_edit.py`
  refuses, and the numbers are changed in it, in `stage_transport.sh` and here.
- Row B156 still says "this commit" on `665e8b4`. If item 10 has not filled it in, this edit does; the landing check requires it.
- **Landing check** (`scripts/todo_landing_check.py --base 665e8b4 --include-untracked`, on a tree of `665e8b4` plus the package and this edit): rc 0,
  "todo landing check: pass against base 665e8b4". One note: line 517 (C25) says "this commit", hash to fill in after landing.

## What was run here

On the Kamrui, Python 3.10.12, one test file at a time under the 4 GB cap, on a tree of `665e8b4` plus the seven files. Results: `OWN_TESTS_s717a.txt`.

| File (script form) | Result |
|---|---|
| `tests/test_scraper_fetch_transport.py` | rc 0, 65 run |
| `…_attack_s536a.py` | rc 0, 26 run |
| `…_attack_s545a.py` | rc 0, 41 run |
| `…_attack_s553a.py` | rc 0, 47 run, 5 expected failures |
| `…_attack_s565a.py` | rc 0, 22 run, 1 expected failure |
| `…_mutants.py`, the whole runner | rc 0, control green (65, 26, 41, 46); 75 rows: 74 killed, row 55 declared; 552 s. The 75 lines equal those of s695a's `runner_all.txt` |

**The staging script:** `bash -n` passes. `--dry-tree` on `665e8b4`: rc 0; 92 records match their sha256, 19 are on VM101 only; no landing path is ignored,
hand-landed or governed; no conflict marker. The dry tree differs from `665e8b4` in 109 paths, all of them in `landing_paths.txt`; the other 19 are the missing records.
**`todo_edit.py`** was also tried on a to-do list changed the way item 10 may change it (new top line, a new last row): it applied. The plain diff did not.

## Deferred

| What | Where |
|---|---|
| R2 Q4, a sleep callback that raises its own chained transport error (THEORETICAL; needs a module change) | `docs/exchange/DEFERRED.md:65`; the C25 line |
| R3 Q2, the short successful lookup (THEORETICAL) | row B216; `DEFERRED.md` once the R3 round lands |
| R3 Q6, a limit raised only if the socket has `gettimeout` (THEORETICAL) | row B217; the same |
| R3 additional finding 1, the thread profiler | row B218 |
| The module's sentence at `utils/scraper_fetch_transport.py:69-74` | row C25, when the module is next opened |

## What the finisher still owes

1. Wait for item 10. Land the exchange round (`owner_land.py --exchange X-FETCH-TRANSPORT`, the owner's command): the new rows cite Beta's reply and `DEFERRED.md`.
2. Read `stage_transport.sh` and run it on VM101. It was not run in full: only its syntax check and its dry-tree mode were. The scratch clone, the tree tie and the
   pid check have never run.
3. Run rows 7 to 28 of the proof list on the staged tree, and rows 1 to 6 again there. `tests/test_step23_auto_proof.py` needs VM101.
4. Give the owner the landing command the script prints. After landing: put the hash in C25 and the top line with the next to-do edit, and remove the staging folders.

## Stated limits

**Three corrections from Beta's R3 reply** (Q4 and Q5, suggestions). They are taken here as text; no code changed.

- **The F2 pair can be red with F2 present** (reply, line 89). Its test resolver lets go after ten seconds (A565:156-159). A stall of more than ten seconds
  in the calling thread at that point turns both tests red. Beta needed a planted 10.25 s pause to see it.
- **F2, "gets through"** (reply, line 94). Read the limit below as: a lookup that has already answered skips this overflow. The page can still fail later, for example on a
  failed lookup or connection.
- **Limits given with `settimeout`** (reply, line 95). Main's lookup test sees only the calls that are really made on its fake socket (see B217). And the count at A565:164-168 shows that
  the wait function was entered, not that it blocked; A565:225-233 compares with the full 30 s, not with the time left.

**The R3 request's limits, word for word** (its lines 284-337; sha256 of the request `a3887b901e849bfe6643b94675d879487e03d3907a85bfc8e5d6fb854dc7bd66`). Main,
A536, A553, A565 and M are the package's test files, in the order of the table above with M last. "R2" is round 2.

- **B1, lost Disallow lines.** Two more ways, with no Allow line needed. For the listed page `/p`, after `User-agent: *`: (1) an empty line and then
  `Disallow: /p`: the empty line ends the group, the rule belongs to nobody, and the page is fetched; (2) an empty `Disallow:` and then `Disallow: /p`: the
  empty rule allows everything and is met first, and the page is fetched. Also, `Allow: /?` opens the site only for the group that applies to us, and only
  for paths that no earlier rule matches: with `Disallow: /p` placed first, `/p` stays blocked.
- **B2, the property test.** It draws no path longer than 58 characters. A rule applied only up to 58 characters passes it; `/`, then 56 `a`, then `%41`
  shows the difference. The submitted rule has no length limit and refuses that path.
- **F2.** "Every page" means every page whose lookup has not already answered when the wait begins. If the answer is there, Python skips the timed wait and
  the page gets through.
- **The runner, delays.** A slowdown that hits both mutant runs of a test that still depends on a clock, and misses the clean run between them, can still
  give a kill. The order checks have a margin: about 4.5 s for the lookup, 3.5 s for the drip, 4 s for the handshake. A longer pause exactly there, on
  every mutant run, would still print `killed`.
- **The runner, delays: measured.** On an unchanged transport, a 0.55 s pause on every mutant run still prints `killed`, rc 0, in two s553a tests whose
  deadline is 0.5 s: the handshake test (A553:808), when the lookup thread starts late, and the cut-off lookup test (A553:655), when the certificate store is
  slow to load. Both are places named in the next point. A repeated pause of that size there is therefore not told apart from a fault. The name and docstring of
  A565:772 ("never a kill", "all spots in one run") are too wide: it plants five pauses and not these two. R2's runner printed `killed` for both pauses
  too, each time by the cut-off lookup test.
- **Covered by the confirmation rule only** (they still have time limits): the thread tests at Main:501 and Main:521-530, A536:287-294 and s545a:635-641; the
  server joins; A553's handshake test when the lookup pauses over 0.5 s; the cut-off lookups, if a pause as long as their 0.25 to 0.5 s deadline comes before the lookup.
- **The runner, overruns.** A lookup wait 2 s too long, and a cut-off lookup reported 2 s late, are killed by the runner again (Q6). A handshake
  *limit* 2 s too long is green in A553 now, where the R2 form was red, wherever the wrong number is set. For a limit given to the connection object or set with `settimeout`, the main suite is what kills it: its sender test checks the number given to the connection object, and its
  lookup test the numbers set on the socket (Main:3187). The second check works on a fake socket, so it sees limits set with `settimeout`; A longer limit reached in another way can pass: with that line replaced by a default limit of 4 s (`socket.setdefaulttimeout`), your R2 runner killed the fault, by A553's handshake test, and this one lets it through (`REREAD_s699a.md`, `logs/probe_new_mine.txt`). It is a stated limit.
- **The check on waits (Q6).** It sees calls made from Python code, by name, in the calling thread and the lookup's. **An extra wait made in one of three ways gets past it, and past the
  runner; R2's clock limits caught it.** The reason is the kind of wait and not the place, so expect the same anywhere in the call. Tried with 2 s at four places: between the TCP connect and the TLS handshake, after a cut-off lookup, after the handshake stop, after the body stop. All 12 cases were
  killed by R2's runner and pass this one (`cases.txt`, `extra2.txt`; `KILL_LIST.md`, part 4):
  - a `with lock:` on a lock that is held and was not taken with `acquire()`: Python reports no call for taking it. It does report the release (`__exit__`), and that name is not on the check's list;
  - a loop that reads no clock: it makes no call;
  - a C function that is not on the check's list, tried with `os.system('sleep 2')`: a name can be added, but the list is never complete.

  We know of no simple check for the loop without a clock limit, which is what your R2 Q5 objected to. For the lock there is one: a trial on a copy that also notes a lock's `__exit__` called from the transport's own code was red on all four lock cases and green on the unchanged transport (one run; `REREAD_s699a.md`). It is not in this package: the third restoration is the last, and the trial was not tested for false kills. `KILL_LIST.md`, part 4, still has the older wording. Counting executed lines might catch the loop; it was not tried.
  The part that looks only after the stop (`late()`) has nothing to judge if no TLS call is recognised or the deadline runs out before the handshake;
  the part that judges the whole call still works then. If the last TLS call did not raise, a further TLS read counts as the stop itself. A finaliser that Python happens to run under the
  transport's code, and that takes a lock, would be noted; this was not seen in any run.
- **The runner, names.** It checks the names of tests that started, not that their bodies ran, and not which file they came from. All of these keep the control
  green at rc 0 (all measured on this package, the last three on R2's too):
  - a test emptied under its own name;
  - two tests of one class that trade names; both still run;
  - the same method defined a second time, empty, further down the class; the diff then only adds lines;
  - a `run` method on the class that starts and stops each test and runs nothing. **One line at the end of a file does this for all 26 tests of s536a**;
  - a class of the same name, with empty tests, imported from another file: the name kept is only `Class.test` (M:1153).

  So a green control shows that tests of these names started. That the bodies are intact has to be seen in the diff.
- **The runner, a test not on the list.** Names are compared only when a run would otherwise pass (M:1305 comes after the failure exit at M:1303). A test that
  exists only in mutant runs and fails there is credited with a kill, rc 0 (measured). R2's runner did the same.
- **The F2 pair.** The expected-failure test (A565:302) alone stays green with F2 gone in three measured cases: 1e10 refused at the settings, and the wait capped
  with another fault planted after it (two forms). In the first, the test calls the sender directly, past the settings; in the other
  two, an expected failure accepts any failed assertion. The pin test (A565:309) was red in all three, and at least one of the pair was red in all nine cases
  tried with F2 gone. The two have to be read together.
- **s565a, one tight deadline.** A565:281 uses a 0.02 s deadline. If setting up a request takes longer than that, no lookup starts and the test is red on an
  unchanged transport. Seen under load, and every time with a planted 0.03 s pause. The test is the same in R2. It is outside the runner, so it cannot make a kill.
  One of s653a's runs shows it red under both faults of Q6 (`check_s653a/late_return.txt`). We put that down to this deadline, not to the faults: the message was
  not kept, but it was red in none of 144 further runs under those faults (`hang.txt`, `hang2.txt`).
- **The runner, left out.** `test_GAP3_` in A553 is outside the runner. R2's B5 shortcut stands:
  asked to run a test-file change on a suite other than main, the runner prints `PASS` without running it; its own loop never asks.
- **Later Pythons** were imitated for row 55, not run.

**The module's sentence that is too wide, word for word** (the request, lines 277-280):

> `utils/scraper_fetch_transport.py:69-74` says in effect that no outside text ever reaches an error. **That is too wide.** It holds for errors the
> transport itself makes, in a clean calling context. A sleep callback that raises its own chained transport error passes through with its context (your R2
> Q4), and a fetch called inside a caller's own active exception carries that outer context. The module is left alone in this change. The sentence is corrected
> the next time the module is opened; a line saying so is added to the transport's to-do row (C25) at landing.

**The R2 request's limits, which stand** (short form; full text in `docs/exchange/to_beta/X-FETCH-TRANSPORT_R2_ALPHA_REVIEW_REQUEST_transport_round5.md`, lines 231-290):

- **B1. The path rule covers the listed side only.** Python's robots reader also decodes each robots line, so an escaped `Allow` line can open a listed page that a plain
  `Disallow` blocks. The worst case: `Allow: /?` becomes `Allow: /` and opens the whole site.
- **B2 to B4.** Shapes the property test never draws; one red with a weak reason; row 55 cannot be killed on Python 3.10.12 and is declared.
- **B5, B6.** Two small points of s579a (A5, A6); "F5" means two different things in older texts.
- **The rule copies Python's first step.** Run the property test after any Python upgrade. Row 55 is not an equivalent under 3.11.17's rule (s597a-A1).
- **The page list** must be checked for escapes, a final `?` and a lone `;` before the dry run.
- **`/a/../b` is fetched as listed.** A server may resolve the dots to a page its robots file disallows.
- **Wall time.** 60 s is an estimate for one request, not an enforced bound.
- **Request records are not redacted;** the caller must do it before logging.
- **N1 to N5:** `gzip, chunked` framing returned as the page; two different `Content-Length` headers, the first is taken; `Content-Encoding` not checked; a custom
  `BaseException` from a sender escapes uncoded; a TLS cut before the headers end is never retried.
- **F2, F3.** A deadline above `threading.TIMEOUT_MAX` makes every page fail closed after three attempts; a cut-off lookup keeps one daemon thread until the resolver returns.
- **The reader's habits,** a page with no length and no proper TLS close, and `crawl_delay_limit_seconds` with no upper bound: as in R1.
