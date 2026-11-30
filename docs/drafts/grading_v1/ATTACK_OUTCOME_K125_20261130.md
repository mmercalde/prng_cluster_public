# ATTACK · Outcome-known log K1 + K2 + K5 (s22b, 2026-11-30)

**BREAK count: 0.** (Owner stopping rule: a BREAK reopens a disabled path, touches live data, or changes
behaviour. Nothing here does that on a default path. Two notes, N1 and N2, come close and are listed first.)

Team Alpha attack agent s22b. I did not write this code. Worktree `/mnt/scratch/tfm_worktrees/sub/20261130-111910-s22b_outcomeKattack`
= main `d1dfa3f`. Nothing was committed, pushed or launched. No relay, GPU, rig or ssh. `CUDA_VISIBLE_DEVICES=""`
on every python run. Draws are synthetic only (dates in year 2000, the s22a test's seeded rng). No real draw value
was read or printed. Nothing was written to the main tree or another worktree; all clones and outputs are under
`/home/michael/agent_lanes_20261130/s22b_outcomeKattack/`.

Yardstick: none of this measures hit rate. TFM's hit rate against `k/1000` on unseen draws: **UNAVAILABLE** here.
This is about whether a sealed grade can be counted when it should not be (an extra counted grade inflates the
measured hit rate), or not counted when it should be (a lost grade shrinks the sample).

## Prior record

**Searches run** (this worktree, `d1dfa3f`; scope `S` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_*
docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md
docs/LEADS.md docs/exchange/`):

| Command | Hits (read) |
|---|---|
| `/bin/grep -rlE "append_outcome_known" $S` | none |
| `/bin/grep -rlE "outcome.known\|outcome_known" $S` | `docs/TODO_CONSOLIDATED.md:41,52`; `docs/exchange/to_beta/X-GRADING-LINK_R2_ALPHA_REVIEW_REQUEST_code.md`; `docs/exchange/from_beta/X-GRADING-LINK_R2_BETA_REVIEW.md`; `docs/exchange/sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md` (same set s22a found) |
| `/bin/grep -rlE "intake order\|write-ahead" $S` | none |
| `/bin/grep -rlE "clock skew\|clock-skew" $S` | none |
| `/bin/grep -rlE "first.*wins\|earliest.*known" $S` | 4 files (TB_RULING_S178, S179, CHAPTER_1, CHAPTER_2): read the hit lines; a different subject (keyword match only) |

Also read: the plan **POK** (`~/tfm_worktrees/sub/20261129-105544-s15c_plan_outcomelog/docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md`
§2-§4) and the build report **READY** (`~/tfm_worktrees/sub/20261130-105235-s22a_outcomeK/docs/drafts/grading_v1/READY_OUTCOME_K125_20261130.md`).

**Records that decide the subject:** owner ruling `OUTCOME_log_before_item6_20261130` (as cited by READY; not
re-read, main tree is out of scope); POK §2-§4; `docs/TODO_CONSOLIDATED.md:41` (until the writer exists every live
sealed grade is `ERROR_SEAL_UNPROVEN`); Beta R2 review `:60`.

**Labels**

| Item | Label |
|---|---|
| N1 partial K2 flags write a practice grade into the cwd tree | ALREADY RECORDED in kind: the same independent flags exist on the diagnostics CLI at `d1dfa3f` (`chapter_13_diagnostics.py:1249-1259,1281-1283`); K2 makes them reachable from the orchestrator. The measurement is NEW |
| N2 a wrong `--outcome-known-log` makes a final `ERROR_NOT_FROZEN` grade count | same as N1 |
| N3 the writer keeps the first call's time, not the earliest | ALREADY RECORDED as design: POK §2 "one known line per key not yet in the log". The clock-skew consequence is NEW |
| N4 `known_utc` in the future accepted | NEW (small) |
| N5 `source` / `run_id` free text | ALREADY RECORDED (READY §5 "source grammar is not checked") |
| N6 argparse abbreviations `--sealed`, `--pool` now ambiguous | ALREADY RECORDED (READY §2 note) |
| N7 non-ASCII digits pass `valid_target` | NEW (pre-existing code, `pool_contract.py:219-220`) |
| N8 an unreadable record between seal and known time refuses a good order | ALREADY RECORDED (READY §3, same rule as `_frozen_by_publications`) |
| CHANGES A RULING | none |

**Not searched:** the host outside the paths named; ser8 archives; the private repository; project files outside
the repo; the main tree's `logs/` (owner ruling file not re-read).

## Setup

- Clone of this worktree at `d1dfa3f` + the 3 landing files from `/home/michael/tfm_worktrees/_land_outcomeK_v1`.
  **The landing `FILES.txt` holds paths only, no sha256.** I checked against READY §6 instead: all three match
  (`pool_contract.py c1224f6b…cbe6`, `chapter_13_orchestrator.py f67bb074…f5`, `tests/test_outcome_known_k125.py 958930a4…0e`).
  `git diff` vs `d1dfa3f`: +86 in `pool_contract.py`, +22 −1 in the orchestrator; nothing else.
- Probes (kept as `.py.txt`): `docs/drafts/grading_v1/s22b/probe_k1.py.txt`, `probe_k5k2.py.txt`. Outputs:
  `s22b/out_k1.txt`, `s22b/out_k5k2.txt`. Suites: `s22b/k125gates.txt`, `s22b/glgates.txt`.
- Memory: `free -g` showed ≥ 17 GB available before each run; at most 2 runs at once.

## 1. K1 writer `append_outcome_known` (`pool_contract.py:507-563`)

**Code read.** Checks `source`, `run_id` (`:525-528`), `known_utc` by `parse_utc` (`:529`), keys by
`valid_target` (`:537`), all before any write. Under `file_lock(lp)` (`:543`): `close_open_tail` (`:544`), reads
the log with the grader's own reader `OutcomeKnown` (`:545`), writes only keys with no valid line (`:548`), one
write, `fsync`, dir `fsync` on a new file (`:557-562`). The reader keeps the **earliest** valid time per key
(`:488-491`). No caller: `/bin/grep -rn append_outcome_known --include=*.py --include=*.sh .` finds only the
definition and the s22a test. So it is **not called by default**.

**Probes and results** (`out_k1.txt`):

| Probe | Result |
|---|---|
| A9 SIGKILL fuzz: a child appends 3000 keys in 150-key calls; killed at a random time, 60 runs; retry writes all keys with a later time | 60/60 killed mid-run; **0 duplicate keys, 0 missing keys after retry, 0 lines with a time not from the call that wrote it**; child lines kept per run 150..1650. No torn tail was caught in 60 kills (the kill never landed inside a write; the byte-cut cases are covered by s22a KA5 and by B5 below) |
| B5 cut the log at every byte of the target's line (146 cuts), grade, retry with a later time, grade again | whole line: `GRADED_HIT` with its own time (1 case); every cut: `ERROR_SEAL_UNPROVEN` before **and** after the retry (145 cases). **No extra counted grade.** The late retry is refused by K5 (`v2` published before the retry's time), so the grade stays unproven, which is correct under the write-ahead rule: a torn line means the fsync never returned, so no request was sent |
| A10 two processes, same path, 2000 overlapping keys in 97-key calls, 5 rounds | 2000 valid lines, 0 bad, 0 duplicate keys, each round |
| A11 the same through a **symlink alias** of the log file | 0 duplicates in 5 rounds. But the lock files differ (`alias.jsonl.lock` vs `ok.jsonl.lock`, A7), so the two writers are not serialised; duplicates were not seen in 5 rounds, which does not show they cannot happen. A duplicate would be harmless for grading (earliest wins). A directory symlink gives the same lock file (A7) |
| A5 hand-written log: the target at 22:00, 20:00, 21:00 and one malformed line; writer called at 19:00 | writer writes nothing; reader gives 20:00 (earliest valid). A key whose only line is malformed is written again (consistent with the reader) |
| A6 key shapes | `Midday`, `2000-02-30`, trailing space, 3-tuple, `"ab"`, `2000-1-01` refused before any write; a list `[date, session]` accepted; **full-width digits `２０００-01-01` accepted** (N7) |
| A4 time stamps | naive, date-only, empty, None, 0, 7-digit fraction refused; `+05:00` offset accepted and written raw, reader converts to UTC correctly; space separator accepted (parses the same) |
| A8 empty key list on a torn log | returns `[]` but still appends `#TORN-TAIL-CLOSED` (harmless, by design of `close_open_tail`) |
| A3 draw value in a line | the line holds only `OUTCOME_KNOWN_FIELDS`; no value field can be added. `source="fetcher draw=123"` and `run_id="value 456\nx"` are written as given (N5); the newline is JSON-escaped, so the line stays one line |
| A1 `known_utc="2099-01-01T00:00:00Z"` | accepted and written (N4) |
| A2 / B3 two calls for one key, the later call with the EARLIER time | the second call writes nothing; the log keeps the later time (N3) |

## 2. K5 order check `_published_before_known` (`pool_contract.py:780-797`, called `:996-1001`)

**Code read.** Runs after the known check (`seal_t >= known_t` → `ERROR_NOT_FROZEN`, `:991-995`). Scans every
publication record with a stamp **before** `known_t` (`:787`); unreadable → unproven, holds the target →
unproven, both `ERROR_SEAL_UNPROVEN` (not final, `pool_contract.py:117-118`). Records with no stamp are skipped
here (`:787`), but `_frozen_by_publications` already refused them (`:762-764`), so no gap.

**Probes and results** (`out_k5k2.txt`, timeline: v1 08:00, seal 09:00:01, v2 holds the target 21:00):

| Probe | Grade |
|---|---|
| B1 known 10:00 only | HIT (known 10:00) |
| B1 + a back-dated line 08:30 (before the seal), after or before the 10:00 line | `ERROR_NOT_FROZEN` both orders (earliest wins; reorder makes no difference) |
| B1 the same line three times | HIT, same as once |
| B1 an earlier line with a naive time (`08:30:00`, no Z) | ignored; HIT on 10:00. A malformed line cannot make a grade stricter or looser than its absence |
| B1 a line for the same date, other session only | `ERROR_SEAL_UNPROVEN` (no record) |
| B1 an earlier line with schema `…outcome_known.v2` | ignored; HIT |
| B2 known 22:00 (after v2) | `ERROR_SEAL_UNPROVEN` "intake order not shown" |
| B2 known = v2 exactly (`21:00:00Z`, no fraction, vs stamp `…210000000000`) | HIT (equal is in order) |
| B2 known = v2 + 1 µs | unproven (K5) |
| B2 known = seal | `ERROR_NOT_FROZEN`; known = seal + 1 µs → HIT |
| B2 offsets: `23:30+05:00` (18:30Z) | HIT; `16:30-05:00` (21:30Z) → unproven; `09:30+05:00` (04:30Z) → NOT_FROZEN. Compared as times, not strings |
| B4 between seal and known: an unrelated unreadable record | unproven (N8); a readable record without the target → HIT; another lineage's record holding the target → unproven (correct) |

K5 passed no bad order and refused no good order in these cases, apart from N8 (fail closed, by stated rule).

**What K5 bounds, and what it cannot.** With K5, a counted seal needs `seal < known_t <= first publication of the
target`. So a late or forward-dated known line can never loosen the check beyond the publication check that
existed before (B2 22:00, B3 skewed past v2: both unproven). The window it cannot see is
`true first knowledge < logged known_t <= first publication`. Inside it, a seal made after the outcome was known
counts (B3, N3).

## 3. K2 orchestrator path flags (`chapter_13_orchestrator.py:138-156, 1148-1156, 1181-1183`)

**Code read.** Each path is added to `_diag_kwargs` only under `sealed` and only when not None (`:150-156`).

| Probe | Result |
|---|---|
| C1 kwargs to `generate_diagnostics`, new vs `d1dfa3f` (from git, in memory), argv: none, legacy, sealed, sealed + pointer + arm | **equal** in all 4. Legacy + all K2 flags → `{}` (silently ignored). `--help`: same exit code; only the usage block and 24 added lines differ |
| C1 abbreviations | `--sealed a` and `--pool sealed`: accepted at `d1dfa3f`, exit 2 now (N6). `--outcome x` now resolves to `--outcome-known-log` |
| C4 relative vs absolute paths (cwd = the stream root) | same grade lines (time fields aside), `GRADED_HIT` both |
| C2 a practice cycle in a "real tree" cwd naming only `--dataset-pointer` and `--sealed-ledger` of the practice stream | **the practice grade (`GRADED_HIT`) is appended to the cwd tree's `predictions/pool_grades.jsonl` (+ `.lock`)**; the practice root gets no grade file; the known log read is the cwd tree's (N1) |
| C3 real tree: known 08:30 (before the 09:00:01 seal); another stream's log has the target at 20:00 | default paths: `ERROR_NOT_FROZEN` (final, "no_counted_grade"); with `--outcome-known-log <other>`: **`GRADED_HIT`, final, cycle goes to approval** (N2) |
| Step 6 vs Chapter 13 on different ledgers | by reading: Chapter 13 grades whatever ledger it is given; receipts come from that ledger's own path (`receipts_path`, `:365-368`), so ledger and receipts cannot be split. A Step 6 ledger that Chapter 13 is not pointed at is simply not graded (no extra count). Not probed |
| Symlinked paths | the grader's grade lock is `str(path)+".lock"` too (`:1291`); a file-symlink alias gives a second lock (same as A7). Not probed for the grader |

## Notes (none is a BREAK under the stopping rule)

- **N1 (touches the cwd tree on a partial flag set).** The four sealed paths (pointer, ledger, grades, known log)
  are independent, each defaulting to the cwd tree. A practice run that names some and not others mixes streams:
  C2 put a practice `GRADED_HIT` into the cwd tree's `pool_grades.jsonl`. Today the main tree has no
  `predictions/pool_grades.jsonl`, `sealed_pools.jsonl` or `outcome_known.jsonl` (`ls`, read only), so such a run
  would create one. This needs a non-default flag set, and the diagnostics CLI already allowed it at `d1dfa3f`,
  so it is not a BREAK. **Hit-rate effect:** a practice grade in the real grade file is counted by any summary
  over that file as a real draw. **Measurement that settles it:** a K6 practice cycle with each subset of the
  four flags, checking that the real `predictions/` and pointer are byte-identical. **Option (flag-selectable,
  baseline unchanged):** a `--stream-root` that sets all four, or a refusal when only some are given.
- **N2 (wrong known log makes a final grade count).** C3: a seal made 30 min after the real known time counted
  when `--outcome-known-log` named another stream's log. K5 did not catch it because the other log's time (20:00)
  was before the real v2 (21:00). Same class as N1. The known log has no stream or lineage field, so the grader
  cannot tell whose log it is. **Measurement:** the same as N1, plus a gate that a known log with lines for a
  stream other than the pointer's lineage is refused (needs a field the plan does not have).
- **N3 (first call wins, not earliest).** B3: host B (clock ahead) writes 20:00, host A truly asked at 08:59; A's
  line is dropped (writer returns `[]`), the log says 20:00, and a seal at 09:00:01 counts (`GRADED_HIT`). In the
  true order (08:59 first) the same seal is `ERROR_NOT_FROZEN`. On one box with one clock this cannot happen: a
  second writer's request always follows its own append, which returns after the first line exists. It needs two
  writers on clocks that disagree, inside the window K5 cannot see. **Option:** append a line when the new time is
  earlier than the logged one (the reader already takes the earliest, `:490`). **Measurement:** a two-host
  clock-offset test once 6-P2 has more than one fetcher.
- **N4.** `known_utc` far in the future is accepted (A1). K5 caps its effect at the first publication (B2 22:00).
  An option: refuse `known_utc` later than `utc_now_z()` plus a small slack.
- **N5.** `source` and `run_id` are any non-empty strings and are written as given (A3), so a careless caller
  could put a draw value there. No caller exists. An option: a grammar check (`^[A-Za-z0-9_.:-]{1,64}$`).
- **N6.** `--sealed`, `--pool` abbreviations now exit 2 (recorded by s22a). My grep of `*.py`/`*.sh` for
  `--sealed\b|--pool ` found only `launch_s174.py:447` (`--pool 8`, a different script's own flag).
- **N7.** `valid_target` (`:219-223`, pre-existing) accepts Unicode digits (`\d` and `strptime`). The writer then
  writes a key that never equals an ASCII draw key, so the real key has no line → unproven (fails closed, no extra
  count). Low.
- **N8.** An unreadable record published between the seal and the known time makes every such grade unproven
  (B4). Fail closed, stated in READY §3.

## Test gaps

- No gate covers N1/N2 (partial or crossed K2 flags); KB3 sets all four together.
- No gate for the "later call, earlier time" case (N3); KA2 checks that a repeat is not rewritten, which is the
  behaviour N3 is about.
- No gate for a future `known_utc` (N4) or for `source`/`run_id` content (N5).
- Writer lock through a file-symlink alias (A7/A11) is not gated; 5 rounds showed no duplicate, which does not
  prove none.
- The SIGKILL fuzz never landed inside a write (0 torn tails in 60 kills); the byte-level cuts rely on KA5 and B5.

## Suites run

| Suite | Result | Log |
|---|---|---|
| `tests/test_outcome_known_k125.py` (11 gates) | 11 passed, 0 failed | `s22b/k125gates.txt` |
| `tests/test_grading_link.py` (gates once, no mutants) | 62 passed, 0 failed (same as s22a READY §4) | `s22b/glgates.txt` |

Evidence sums: `docs/drafts/grading_v1/s22b/SHA256SUMS.txt`.
