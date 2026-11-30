# X-OUTCOME-K125 R1 - pre-commit code review: outcome-known log K1, K2, K5

Sent by the Alpha lead 2026-11-30 12:23 PST. Drafted by agent s22c. Owner yes for the review and landing path: 2026-11-30 11:21 PST (logs/e2e_session/OWNER_RULING_land_auth_4c_outcomeK_20261130.txt). The lead fresh-copy proof (run k125) is running now; its result will be sent as an addendum, and landing waits for it.

Review class: verifier path of a counted grade (CLAUDE.md "Beta reviews"; the same class as X-GRADING-LINK).
Base: main `d1dfa3f` (the grading link is on it). Code under review: 3 files in
`/home/michael/tfm_worktrees/_land_outcomeK_v1` (hashes at the end; re-hashed by s22c, equal to the build report
and the attack report). Owner order: 4c → K1+K2+K5 → item 6 (+K3) → item 7
(`logs/e2e_session/OWNER_RULING_outcome_log_before_item6_20261130.txt:2`). Not binding.

Short names:
- **POK** = the plan, `/home/michael/tfm_worktrees/sub/20261129-105544-s15c_plan_outcomelog/docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md`.
- **READY** = the build report (agent s22a), `/home/michael/tfm_worktrees/sub/20261130-105235-s22a_outcomeK/docs/drafts/grading_v1/READY_OUTCOME_K125_20261130.md`.
- **ATK** = the attack report (agent s22b, did not write the code), `/home/michael/tfm_worktrees/sub/20261130-111910-s22b_outcomeKattack/docs/drafts/grading_v1/ATTACK_OUTCOME_K125_20261130.md`.
- **LAND** = `/home/michael/tfm_worktrees/_land_outcomeK_v1`. File:line refs without a prefix are in LAND.

This is plumbing for counted grades. It is not a hit-rate result. TFM's hit rate against `k/1000` on unseen draws
is not measured here. No real draw value was read or written by the build, the attack or this request.

## Prior record

### Searches run (main tree `/home/michael/distributed_prng_analysis` at `d1dfa3f`, read only, 2026-11-30)

Scope `S` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, each as
`/bin/grep -rlE -- "<pattern>" $S`.

| # | Pattern | Hits (read) |
|---|---|---|
| S1 | `append_outcome_known` | to_beta `X-ITEM6-PLAN_R1_ALPHA_REVIEW_REQUEST_plan.md` (names K1 as in progress, `:16-18`) |
| S2 | `outcome.known\|outcome_known` | `TODO_CONSOLIDATED.md:41,52`; from_beta X-GRADING-LINK_R2 (`:60`), X-ITEM6-PLAN_R1, X-ITEM4C_R1 (`:43`, another subject: history cutoff); to_beta X-GRADING-LINK_R2, X-ITEM6-PLAN_R1; `sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md` |
| S3 | `X-OUTCOME` | `sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md:447` ("X-OUTCOME-LOG R1 ... lead's queue; not in a repo record") |
| S4 | `intake order\|write-ahead` | none |
| S5 | `--outcome-known-log\|--sealed-ledger\|--pool-grades` | to_beta X-GRADING-LINK_R2 (`:129`, the diagnostics flag, not the orchestrator) |
| S6 | `\bK[1-6]\b` | from_beta X-ITEM6-PLAN_R1; to_beta X-ITEM6-PLAN_R1, R2 |
| S7 | `ls logs/e2e_session/ \| grep -i outcome` | `OWNER_RULING_outcome_log_before_item6_20261130.txt`, `OWNER_RULING_land_auth_4c_outcomeK_20261130.txt` |
| S8 | `/bin/grep -rn append_outcome_known --include=*.py --include=*.sh .` (main tree code) | none (the function is not on main) |

Hits read in context. S2's X-ITEM4C hit is on Step 3 history cutoffs, not this. Also read: POK §2-§4; READY in
full; ATK in full; Beta's X-GRADING-LINK R2 review in full; Beta's X-ITEM6-PLAN R1 review `:25-28,53,57,77`;
`docs/TODO_CONSOLIDATED.md` §0.

### Documents that decide, authorise, schedule or record the subject

| Record | What it holds |
|---|---|
| `logs/e2e_session/OWNER_RULING_outcome_log_before_item6_20261130.txt:1-4` (git-ignored) | 2026-11-30 10:52, "A yes": build K1, K2, K5 before item 6; order 4c → K1+K2+K5 → item 6 (+K3) → item 7; "Order change only, no new scope"; needs a tracked TODO line at the next landing |
| `logs/e2e_session/OWNER_RULING_land_auth_4c_outcomeK_20261130.txt:1-2` (git-ignored) | 2026-11-30 11:21, advance authority for the lead to land and push K1+K2+K5 only when all hold: attack finds no BREAK; lead fresh-copy proof passes (A no failure beyond B's known ones, walk-forward 108/108, binding suites green); **Beta's review has no LIVE objection** |
| `docs/exchange/from_beta/X-GRADING-LINK_R2_BETA_REVIEW.md:60` (Q4) | "The outcome-known writer and grade-before-release integration are needed before live counted use" |
| same, `:44` (Q1) | G49 needs a new grading version to retry a missing outcome-known entry (recorded retry limit) |
| `docs/exchange/to_beta/X-GRADING-LINK_R2_ALPHA_REVIEW_REQUEST_code.md`, R1 point 6 | reader built; writer not built; every live sealed grade is `ERROR_SEAL_UNPROVEN` |
| `docs/TODO_CONSOLIDATED.md:41` | grading link landed; counted live use needs the writer and grade-before-release |
| `docs/TODO_CONSOLIDATED.md:52` | "outcome-known log (plan written, unsent)", not numbered |
| POK §2 (write-ahead rule, format, K5 "(d)"), §3 (units K1-K6), §4 (gates G-K1..G-K9), §8 (four owner questions) | the design built here |
| `docs/exchange/from_beta/X-ITEM6-PLAN_R1_BETA_REVIEW.md:53` | "Redirecting the three K2 paths leaves the other outputs relative to the process working directory" |
| same, `:57` | "K2 can direct Chapter 13 to the intended ledger once it lands"; arm name mismatch risk is item 6's |

### Labels

| Item raised here | Label |
|---|---|
| K1 writer `append_outcome_known` | ALREADY RECORDED as needed (Beta R2 `:60`; TODO `:41`) and designed (POK §3). The code is NEW |
| K2 orchestrator path flags | ALREADY RECORDED (owner ruling `:2`; POK §3; Beta item-6 R1 `:57`). The code is NEW |
| K5 order check | ALREADY RECORDED as a plan item (POK §2 "(d)", §3). The code is NEW |
| N1, N2 partial or crossed K2 flags reach another stream's files | ALREADY RECORDED in kind (the diagnostics CLI has the same four independent paths at `d1dfa3f`, `chapter_13_diagnostics.py:1249-1259`; Beta item-6 R1 `:53` on cwd-relative outputs). The measurement (ATK C2, C3) is NEW |
| N3 first call wins, not the earliest time | ALREADY RECORDED as design (POK §2 "one line per key not yet in the log"). The clock-skew consequence is NEW |
| N4 future `known_utc` accepted | NEW (small) |
| N5 `source`, `run_id` free text | ALREADY RECORDED (READY §5) |
| N6 `--sealed`, `--pool` abbreviations now ambiguous | ALREADY RECORDED (READY §2 note) |
| N7 Unicode digits pass `valid_target` | NEW; pre-existing code (`pool_contract.py:219`), not this change |
| N8 unreadable record before the known time fails closed | ALREADY RECORDED (READY §3; same rule as `_frozen_by_publications`, `pool_contract.py:769-772`) |
| CHANGES A RULING | None |

### Not searched

The Proxmox host, ser8 archives, the private repository, project files that are not in the repository (e.g.
`claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`), the rigs, live run state. The item 4c landing set
(`~/tfm_worktrees/_land_item4c_v2`) was not read; READY §6 states no file overlaps.

## What is NOT built (stated plainly)

- **Nothing calls the writer by default.** `append_outcome_known` has no caller in the code; only the new test
  calls it (ATK §1, grep). So no live outcome-known line is ever written by this set. Every live sealed grade
  stays `ERROR_SEAL_UNPROVEN` after this lands, exactly as today.
- **K3** candidate pointer and stage-and-release tool (`scripts/stage_release.py`, POK §3): not built. May be
  built beside item 6 (owner ruling `:2`).
- **K4** backfill floor (`scripts/outcome_known_backfill.py`, POK §3): not built. Owner question POK §8 #1 open.
- **K6** practice stream layout (POK §3): not built. Owner question POK §8 #4 open.
- **The real fetcher** (6-P2 U4) that would call K1 with `t_req`: not built. Separate track
  (`docs/TODO_CONSOLIDATED.md:52`).
- **Any real publication or release**: none. Grade-before-release (Beta R2 `:60`) is not built.
- `.gitignore` lines for `predictions/outcome_known.jsonl` and its `.lock`: not added (owner by hand; READY §5).
- G-K2 (write-ahead order of value writes), G-K3 (time before read), G-K5 (one-draw loop), G-K6 (backfill) of
  POK §4: not built here; they belong to K3, K4 and the fetcher.

## What changed (vs `d1dfa3f`)

`pool_contract.py` +86; `chapter_13_orchestrator.py` +22 −1; `tests/test_outcome_known_k125.py` new (856 lines).
Diff read by s22c with `diff -u` against `git show d1dfa3f:<file>`.

### K1: writer `append_outcome_known` (`pool_contract.py:505-563`)

- `OUTCOME_KNOWN_FIELDS` (`:507`) = schema, date, session, known_utc, source, run_id. No value field.
- `append_outcome_known(log_path, keys, known_utc, *, source, run_id)` (`:510`). `known_utc` has no default; the
  caller takes `t_req` (POK §2 write-ahead).
- All arguments are checked before any byte is written: `source`, `run_id` non-empty strings; `known_utc` must
  parse; each key a `valid_target`; repeats kept once.
- Under `file_lock` (`:543`): `close_open_tail`; read existing keys with the grader's own reader `OutcomeKnown`
  (`:545`; unreadable → `OSError`); append only keys with no valid line, in one write; `flush`; `fsync`;
  `_fsync_dir` on a new file (`:557-562`). Returns the keys written.
- The reader ignores `source` and `run_id` (`pool_contract.py:479-480`). The grader is unchanged.

### K2: orchestrator path flags (`chapter_13_orchestrator.py:138-140, 150-156, 1148-1156, 1181-1183`)

- Constructor keywords `outcome_known_log`, `sealed_ledger`, `pool_grades`, each default `None`.
- `_diag_kwargs`: under `sealed` only, each path is added only when not `None`. Legacy still passes `{}`.
- CLI `--outcome-known-log`, `--sealed-ledger`, `--pool-grades`, default `None`, passed to the constructor. Names
  match `generate_diagnostics` keywords (READY §2, `chapter_13_diagnostics.py:926-931`).

### K5: known-time order check (`pool_contract.py:780-797`, called `:996-1001`)

- `_published_before_known(tkey, known_t, publications)` scans publication records published **before**
  `known_t`. One that holds the target, or one that cannot be read, gives a reason "intake order not shown".
- Called in `_grade_one` right after the known check (`seal_t >= known_t` → `ERROR_NOT_FROZEN`, `:991-995`).
  Result: `ERROR_SEAL_UNPROVEN`, which is not final (`FINAL_STATES`, `pool_contract.py:117-118`). Sealed path only.
  No grade-line field added.
- Published **at** the known time is in order (POK §2 "at or after").
- So a counted seal now needs `seal < known_t <= first publication of the target` (ATK §2).

## Evidence

### Build gates (READY §1-§4; `tests/test_outcome_known_k125.py`)

| Gate | Shows | Red on `d1dfa3f` | Now | Mutant killed |
|---|---|---|---|---|
| KA1 `:336` | signature; exact line bytes and field set; `OutcomeKnown` reads it back | MISSING | PASS | MK05 |
| KA2 `:370` | a key already logged is not rewritten; repeat in one call written once; nothing new → no byte; 6 bad calls → no byte | MISSING | PASS | MK04, MK07 |
| KA3 `:404` | log fd fsynced at final size; new log's directory fsynced | MISSING | PASS | MK01, MK06 |
| KA4 `:430` | two threads, overlapping keys, read slowed 0.4 s: one line per key | BEHAVIOUR | PASS | MK02 |
| KA5 `:470` | 351 crash cases: append cut at each byte; torn tails plus the closer cut at each byte; retry exact | MISSING | PASS | MK03 |
| KB1 `:556` | `--help` lists the flags; under `sealed` all three reach `generate_diagnostics`; one given → only that one | BEHAVIOUR | PASS | MK08 |
| KB2 `:574` | no new flags → kwargs equal the `d1dfa3f` orchestrator (loaded from git) for default, legacy, sealed, sealed+pointer+arm; legacy + new flags → `{}` | INTERFACE | PASS | MK09 |
| KB3 `:624` | POK G-K8: real `run_cycle` in a "real tree" cwd, K2 paths and pointer name a practice root; practice target `GRADED_HIT`; real-tree files byte-identical (apart from the diagnostics outputs every cycle writes to cwd) | MISSING | PASS | MK10, MK11 |
| KC1 `:662` | grading version published after known → HIT; at known → HIT; before → UNPROVEN "intake order" | BEHAVIOUR | PASS | MK12, MK13 |
| KC2 `:683` | an earlier version (between seal and known) holds the target → UNPROVEN; unreadable record before known → UNPROVEN, after known → HIT | BEHAVIOUR | PASS | MK14, MK15 |
| KC3 `:714` | end to end through `generate_diagnostics(pool_source="sealed")` with the real sealer and K1: out of order → UNPROVEN, 0 counted; in order → HIT, 1 counted | MISSING | PASS | (MK12/MK14) |

Agent runs (READY §4, each suite in its own `git clone --shared` of `d1dfa3f` + the files):

- k125 gates 11/11, mutants 15/15 KILLED; pristine `d1dfa3f` + the new test: 0/11 (the required red).
- `tests/test_grading_link.py` 62/62; its mutants 85/85 KILLED (4 batches). This includes G01-G56, whose
  fixtures write known = first publication (POK §4 G-K9), and G49 (known 1 h before a2): K5 leaves them green.
- `tests/test_grading_code_gates.py` all pass, all mutants killed; ll5 3/3 + 3/3; ll6 27/0; ll7 26/0; task 8.4
  23/0; soak 11/11.
- Red, plainly: the first k125 mutant run killed 14/15; MK15 was written wrong (failed on `KeyError`, not its tag)
  and was rewritten as a real weakening; the code under test did not change (READY §4).
- Not run by the agent: WATCHER suites (`agents/watcher_agent.py` imports the orchestrator) and other indirect
  importers: UNVERIFIED by the agent; the lead proof covers the binding list. Walk-forward: lead proof.

### Attack (ATK, agent s22b, did not write the code): **0 BREAK**

ATK verified the three hashes against READY before probing.

- K1: SIGKILL fuzz, 60 kills mid-run, 3000 keys: 0 duplicate, 0 missing after retry, 0 lines with a foreign time
  (ATK §1 A9). Byte cuts of the target's line, 146 cases: whole line HIT; every cut UNPROVEN before and after a
  later retry, **no extra counted grade** (B5). Two processes, 2000 keys, 5 rounds: 0 duplicates (A10).
- K5: 14 timeline probes (ATK §2 B1-B4): no bad order passed, no good order refused except N8 (fail closed by
  rule). Equality, +1 µs, offsets `+05:00`/`-05:00` compared as times, not strings.
- K2: kwargs equal `d1dfa3f` for 4 argv shapes (C1); relative vs absolute paths give the same grade (C4).

**Notes carried from ATK (none a BREAK under the owner stopping rule):**

- **N1** partial K2 flags: a practice cycle naming only `--dataset-pointer` and `--sealed-ledger` appended its
  `GRADED_HIT` to the cwd tree's `predictions/pool_grades.jsonl` (ATK C2). Hit-rate effect: a summary over that file
  would count a practice grade as a real draw. Needs a non-default flag set; the diagnostics CLI already allowed it
  at `d1dfa3f`. Options (flag-selectable, baseline unchanged): `--stream-root` setting all four, or refuse when only
  some are given.
- **N2** crossed known log: real tree, known 08:30, seal 09:00:01; default paths → `ERROR_NOT_FROZEN` (final);
  with `--outcome-known-log` naming another stream's log (target at 20:00) → `GRADED_HIT`, final, cycle goes to
  approval (ATK C3). K5 did not catch it (20:00 < v2 21:00). The log has no stream or lineage field.
- **N3** first call wins, not earliest: with two writers on clocks that disagree, a later-stamped first line is
  kept and an earlier second call writes nothing (ATK B3: a seal counts that the true order makes
  `ERROR_NOT_FROZEN`). One box, one clock: cannot happen. Option: append when the new time is earlier (the reader
  already takes the earliest, `pool_contract.py:490`).
- **N4** `known_utc="2099-…"` accepted (A1). K5 caps its effect at the first publication (B2).
- **N5** `source`/`run_id` any non-empty string; a careless caller could put a value there. No caller exists.
- **N6** `--sealed`, `--pool` abbreviations now exit 2; grep found no caller using them (`launch_s174.py:447`
  `--pool 8` is another script's own flag).
- **N7** `valid_target` accepts full-width digits (pre-existing, `pool_contract.py:219`); such a key never equals
  an ASCII key, so the real key stays UNPROVEN (fails closed).
- **N8** an unreadable record published between seal and known time makes the grade UNPROVEN (fail closed).

**Test gaps (ATK "Test gaps"):** no gate for N1/N2 (KB3 sets all four paths together); none for N3 (KA2 gates the
behaviour N3 is about); none for N4, N5; the writer lock through a file-symlink alias is not gated (A7/A11: two lock
files; 5 rounds no duplicate, which does not prove none; a duplicate is harmless to grading, earliest wins); the
SIGKILL fuzz never landed inside a write (byte cuts rely on KA5 and B5).

## Lead fresh-copy proof

**PENDING.** Run name `k125`. Logs: `~/tfm_worktrees/_proof/k125_A_logs` (A = `d1dfa3f` + the 3 files) and
`~/tfm_worktrees/_proof/k125_B_logs` (B = `d1dfa3f`). The lead fills in: suites and lanes, A vs B failures,
walk-forward count (owner condition: 108/108), result file sha256s. If item 4c lands first, the proof reruns on
that base (owner ruling `OWNER_RULING_land_auth_4c_outcomeK_20261130.txt:2`).

## Landing list (re-hashed by s22c, 2026-11-30, from LAND)

| File | vs `d1dfa3f` | sha256 at `d1dfa3f` | sha256 now |
|---|---|---|---|
| `pool_contract.py` | modified (+86) | `7631e17d973dc49682c96922aebd3022cd63440ada0c3cb50bf9e8d573d657e1` | `c1224f6b74ad0eefbb69fa8074005a68adc1b6e0fecbe9c0c9b5ec4b9b37cbe6` |
| `chapter_13_orchestrator.py` | modified (+22 −1) | `896045e5a53be67b66c2ed125828a3645da85a3f44fcc07f38d2045b713d7989` | `f67bb074e46d3b8a741d402aa962300bebaf09a34dc625e132c30d1af33387f5` |
| `tests/test_outcome_known_k125.py` | new | — | `958930a4336ee08474ed3b1c06381872b1f98098c2a70290773b939d8013a80e` |

`LAND/FILES.txt` holds paths only, no sha256 (ATK "Setup"). READY, ATK and their logs are evidence in the agent
worktrees; whether they are carried into `docs/drafts/grading_v1/` at landing is the lead's call.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with severity `LIVE` or `THEORETICAL`) · `SUGGESTION` ·
`NEEDS EVIDENCE`.

Q1. **K1 writer.** Can `append_outcome_known` write a line that makes a seal count when it should not, or drop a
line so a seal that should count does not, under torn tails, crashes and concurrent writers on one box (KA2-KA5;
ATK A9, A10, B5)? Is "first call wins" (N3) acceptable for v1, given one fetcher on one clock, or should the
writer also append when a later call carries an earlier time?

Q2. **K5 order check.** Is `seal < known_t <= first publication of the target` the right bound, with equality in
order, and is failing closed on an unreadable record published before the known time (N8) acceptable (KC1-KC3;
ATK B1-B4)?

Q3. **K2 flags.** The orchestrator now reaches the same four independent paths the diagnostics CLI already has. A
partial or crossed set can put a practice grade in the real grade file (N1) or count a seal against another
stream's known log (N2). Is that acceptable at commit, with the guard (a `--stream-root`, or refusal of a partial
set) required before item 6 runs a practice or counted cycle? Or must the guard land with K2?

Q4. **Defaults.** Is parity shown: no caller of the writer; orchestrator kwargs equal `d1dfa3f` with no new flag
(KB2, ATK C1); grading-link gates 62/62 and mutants 85/85 with K5 in place? The one visible change at defaults is
N6 (`--sealed`, `--pool` abbreviations now ambiguous).

Q5. **Small notes.** Should any of N4 (future `known_utc`), N5 (`source`/`run_id` grammar) or N7 (non-ASCII
digits in `valid_target`, pre-existing) close before commit, or go to the backlog?

Q6. **Commit.** Does anything block commit of this inactive set, given: nothing calls the writer; K3, K4, K6, the
fetcher and release are not built; every live sealed grade stays `ERROR_SEAL_UNPROVEN`; and the lead fresh-copy
proof is shown above? Which items, if any, must close before commit rather than before the first counted run?
