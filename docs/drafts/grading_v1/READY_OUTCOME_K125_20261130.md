# READY · Outcome-known log K1 + K2 + K5 (s22a, 2026-11-30)

Team Alpha task agent s22a. Worktree `/mnt/scratch/tfm_worktrees/sub/20261130-105235-s22a_outcomeK` = main `d1dfa3f`.
Nothing was committed, pushed or launched. No relay, GPU, rig or ssh was used. `CUDA_VISIBLE_DEVICES=""` was set
on every python run. Draws are synthetic only (seeded rng). No real draw value was read or printed. No real
outcome-known line was written; every line was written into a fixture.

Owner ruling: main tree `logs/e2e_session/OWNER_RULING_outcome_log_before_item6_20261130.txt` (2026-11-30 10:52,
"A yes": K1 + K2 + K5 before item 6). Plan: **POK** =
`~/tfm_worktrees/sub/20261129-105544-s15c_plan_outcomelog/docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md`.
Stale list: **PREP** = `~/tfm_worktrees/sub/20261130-100421-s21a_item6prep/docs/drafts/item6_v1/ITEM6_PREP_20261130.md` §2.1 C1-C8, §3.

Yardstick: none of this measures hit rate. TFM's hit rate against `k/1000` on unseen draws: **UNAVAILABLE**. This is
plumbing. It lets a sealed grade count once an intake writes known lines.

## Prior record

**Searches run.** All in this worktree (`d1dfa3f`), with scope `S` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_*
docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md
docs/LEADS.md docs/exchange/`:

| Command | Hits (read) |
|---|---|
| `/bin/grep -rlE "append_outcome_known" $S` | none |
| `/bin/grep -rlE "outcome.known\|outcome_known" $S` | `docs/TODO_CONSOLIDATED.md:41,52`; `docs/exchange/from_beta/X-GRADING-LINK_R2_BETA_REVIEW.md:5,44,60`; `docs/exchange/to_beta/X-GRADING-LINK_R2_ALPHA_REVIEW_REQUEST_code.md:129`; `docs/exchange/sync/2_ALPHA_ANSWER_SEQUENCE_20261129.md:443` |
| `/bin/grep -rlE -- "--outcome-known-log\|--sealed-ledger\|--pool-grades" $S` | `X-GRADING-LINK_R2_ALPHA_REVIEW_REQUEST_code.md:129` (the diagnostics flag, not the orchestrator) |
| `/bin/grep -rlE "K1\|K2\|K5" $S` | 8 files. Re-grepped with `\b`: no whole-word hit. They are substrings of other ids, a different subject |
| `/bin/grep -rlE "intake order\|published before.*known\|write-ahead" $S` | none |
| `grep -rlE "pool_contract\|chapter_13_orchestrator"` over `tests/ scripts/ *.py agents/` | importers, for the suite list (§4) |

Also read: POK in full; PREP §1-§3; the owner ruling file; `docs/TODO_CONSOLIDATED.md:36-56`.

**Documents that decide, authorise, schedule or record the subject**

| Record | What it holds |
|---|---|
| Owner ruling `OWNER_RULING_outcome_log_before_item6_20261130.txt` (main tree, git-ignored) | Build K1, K2 and K5 before item 6. Order: 4c → K1+K2+K5 → item 6 (+K3) → item 7. Needs a tracked TODO line at the next landing (CLAUDE.md rule 8) |
| POK §2, §3 (K1, K2, K5 rows), §4 (G-K1, G-K4, G-K7, G-K8, G-K9) | the design built here |
| PREP §2.1 C1-C8, §3 N-a, N-b, N-d | the stale anchors (F4/ is now main) and why item 6 needs these pieces |
| `docs/TODO_CONSOLIDATED.md:41` | grading link landed; counted live use needs the outcome-known writer and grade-before-release |
| `docs/TODO_CONSOLIDATED.md:52` | outcome-known log: "plan written, unsent" |
| `docs/exchange/from_beta/X-GRADING-LINK_R2_BETA_REVIEW.md:60` | Beta: "The outcome-known writer and grade-before-release integration are needed before live counted use" |

**Labels**

| Item | Label |
|---|---|
| K1 writer `append_outcome_known` | ALREADY RECORDED as needed (TODO :41, Beta R2 :60); design POK §3. The code is NEW |
| K2 orchestrator path flags | ALREADY RECORDED (POK fact 7, PREP A5/C4). The code is NEW |
| K5 order check | ALREADY RECORDED as a plan item (POK §2 "(d)", §3). The code is NEW |
| `.jsonl` logs and `.lock` files not git-ignored | ALREADY RECORDED (PREP C6; POK §7) |
| The new flags make argparse abbreviations ambiguous (§2 K2 note) | NEW (a fact, small) |
| CHANGES A RULING | none |

**Not searched:** the host outside the paths named; ser8 archives; the private repository; project files outside the
repo. The item 4c worktree was not read. It is being changed in parallel in other files, and no file here overlaps
with it (§6).

## 1. K1: writer `append_outcome_known`

**Change.** `pool_contract.py:505-563` (new; it follows `outcome_known_line` at `:497-502`):
- `OUTCOME_KNOWN_FIELDS` `:507`; `append_outcome_known(log_path, keys, known_utc, *, source, run_id)` `:510`.
- Every argument is checked before any byte is written (`:526-541`): `source` and `run_id` must be non-empty
  strings; `known_utc` must parse (`parse_utc`) and has **no default**, so the caller takes t_req (POK §2 write-ahead);
  every key must be `valid_target`; a repeated key is kept once.
- Under `file_lock(lp)` (`:543`): `close_open_tail` (`:544`); read the keys already in the log **as the grader reads
  them** (`OutcomeKnown`, `:545`; an unreadable log raises `OSError`); append only the new keys in one write, flush,
  `os.fsync` (`:557-560`); `_fsync_dir` on a new file (`:561-562`). It returns the keys written, in input order.
- Line: `outcome_known_line(...)` plus `source` and `run_id`, sorted keys, compact, ASCII, `\n`-ended. No value field.
  The reader ignores the two extra fields (`pool_contract.py:479-480`), so the grader needs no change.
- No caller anywhere in the code. So default outputs are byte-identical (shown in §4: grading link 62/62, code gates).

**Gates** (`tests/test_outcome_known_k125.py`):

| Gate | Shows | Red on `d1dfa3f` | Green now | Mutant killed |
|---|---|---|---|---|
| KA1 `:336` | signature (known_utc required; source and run_id required, keyword-only); exact line bytes and field set; `OutcomeKnown` reads them back; return value | MISSING | PASS | MK05 (a `draw` field added) |
| KA2 `:370` | a key already in the log is not written again (earliest time kept); a repeat inside one call is written once; nothing new → no byte; 6 bad calls refused with no byte written | MISSING | PASS | MK04 (old keys rewritten), MK07 (known_utc not checked) |
| KA3 `:404` | the log fd is fsynced at its final size before return; a new log's directory is fsynced | MISSING | PASS | MK01 (no fsync), MK06 (no dir fsync) |
| KA4 `:430` | two threads write overlapping keys while the read is slowed by 0.4 s: one line per key; lock file present | BEHAVIOUR (writer missing) | PASS | MK02 (lock dropped: a key gets 2 lines) |
| KA5 `:470` | crash safety, 351 cases. (i) The append is cut after each byte 0..293; the reader sees only complete lines; a retry gives exactly one valid line per key with the right times. (ii) A torn tail (1 byte, half a line, a whole object with no newline) plus the closer cut at each byte 0..18; the retry is still exact | MISSING | PASS | MK03 (torn tail not closed) |

## 2. K2: orchestrator path flags

**Change.** `chapter_13_orchestrator.py`:
- Constructor keywords `outcome_known_log`, `sealed_ledger`, `pool_grades`, each default `None` (`:138-140`).
- `_diag_kwargs`: under `sealed`, each path is added **only when it is not None** (`:150-156`). Legacy still passes
  `{}`. This follows the precedent of `sealed_arm` in the same expression (`:147` at `d1dfa3f`).
- CLI `--outcome-known-log`, `--sealed-ledger`, `--pool-grades`, default `None` (`:1148-1156`), passed to the
  constructor (`:1181-1183`). The keywords match `generate_diagnostics` (`chapter_13_diagnostics.py:926-931`).
- **Note (fact):** argparse allows abbreviations. Before this change `--sealed` resolved to `--sealed-arm` and
  `--pool` to `--pool-source`. Both are now ambiguous (exit 2). A grep of `*.py` and `*.sh` outside tests found no
  caller that uses either abbreviation.

**Gates:**

| Gate | Shows | Red on `d1dfa3f` | Green now | Mutant killed |
|---|---|---|---|---|
| KB1 `:556` | `--help` lists the three flags; under `sealed`, all three reach `generate_diagnostics`; one given → only that one | BEHAVIOUR (`--help` lists none) | PASS | MK08 (`--pool-grades` not passed CLI → ctor) |
| KB2 `:574` | with no new flags, the kwargs equal the **baseline `d1dfa3f` orchestrator** (loaded from git, in memory) for default, legacy, sealed, and sealed + pointer + arm; legacy plus the new flags → `{}`; the constructor defaults are None | INTERFACE (flags refused) | PASS | MK09 (unset paths passed as None) |
| KB3 `:624` | POK G-K8. A real `Chapter13Orchestrator` (real `__init__`, LLM off, approval stubbed) runs `run_cycle` in a "real tree" directory that has its own ledger, grades, known log and pointer. The K2 paths and `dataset_pointer` name a practice root. The practice target grades `GRADED_HIT` with the practice known time. Every real-tree file is byte-identical, apart from the diagnostics outputs the cycle always writes into the cwd | MISSING (fixture uses K1) | PASS | MK10 (known path dropped → `ERROR_SEAL_UNPROVEN`), MK11 (ledger and grades paths dropped → real tree used) |

## 3. K5: known-time order check

**Change.** `pool_contract.py`:
- New `_published_before_known(tkey, known_t, publications)` `:780-797`. It scans the publication records published
  **before** `known_t`. If one holds the target, or one cannot be read, it returns a reason ("intake order not
  shown: …"). The grading version holds the target and is in the records at its `published_utc`
  (`_frozen_by_publications` already requires this), so the same scan covers it. Published **at** the known time is
  in order (POK §2: "at or after").
- Called in `_grade_one` right after the known check (`:996-1001`). It fails as `ERROR_SEAL_UNPROVEN`, which is not
  final (as POK says). It runs on the live sealed path only. No field is added to the grade lines.
- An unreadable record published before the known time fails closed. That is the same rule the existing check uses
  for an unreadable record published before the seal (`_frozen_by_publications`, `pool_contract.py:769-772`). I
  read this as the plan's "must be shown", not as a new choice.

**Gates:**

| Gate | Shows | Red on `d1dfa3f` | Green now | Mutant killed |
|---|---|---|---|---|
| KC1 `:662` | seal < known. Grading version published after known → HIT; at known → HIT; before known → `ERROR_SEAL_UNPROVEN` "intake order", not final | BEHAVIOUR (`GRADED_HIT` before known) | PASS | MK12 (check removed), MK13 (equality refused) |
| KC2 `:683` | v3 is the grading version, published after known, but v2 (between the seal and known) holds the target → UNPROVEN. An unreadable version file before known → UNPROVEN; the same file after known → HIT | BEHAVIOUR | PASS | MK14 (records not scanned), MK15 (unreadable skipped) |
| KC3 `:714` | through `chapter_13_diagnostics.generate_diagnostics(pool_source="sealed")`, with the real sealer and K1 fixtures: known after v2 → grade line UNPROVEN "intake order", 0 counted; in order → `GRADED_HIT`, 1 counted | MISSING (fixture uses K1) | PASS | (MK12/MK14 cover the same lines; KC3 is the end-to-end proof) |

Parity with landed fixtures: `tests/test_grading_link.py` writes known = first publication (POK §4 G-K9) and G49
writes known 1 h before a2. Measured: all 62 gates pass and all 85 mutants are killed with K5 in place (§4).

## 4. Runs

Each lane is a `git clone --shared` of this worktree at `d1dfa3f`, plus the changed files
(`docs/drafts/grading_v1/k125/logs/mklane.sh.txt`, `job.sh.txt`, `runall.sh.txt`, `jobs.txt`). Each lane had its own
TMPDIR and output dirs under `/home/michael/agent_lanes_20261130/s22a/`. At most 3 ran at once, and each started
only with ≥ 4 GB available (`sched.txt`). A `cmp` after the runs showed that every lane's `pool_contract.py` and
`chapter_13_orchestrator.py` equal the final files. The `k125base` lane's `pool_contract.py` equals `d1dfa3f`.

| Lane | Command | Result | rc | s | Log |
|---|---|---|---|---|---|
| k125new | `tests/test_outcome_known_k125.py` then `--mutants` | **11/11 PASS; 15/15 KILLED** | 0 | 11 | `k125/logs/k125new.txt` |
| k125base (pristine `d1dfa3f` + new test file) | `tests/test_outcome_known_k125.py` | **0/11 PASS** (all red, as required) | 1 | 1 | `k125/logs/k125base.txt` |
| glgates | `tests/test_grading_link.py` | 62 passed, 0 failed | 0 | 316 | `k125/logs/glgates.txt` |
| glmutA-D | `tests/test_grading_link.py --mutants` (4 batches: M77-79; 27; 27; 28) | **85/85 KILLED** | 0 ×4 | 390/393/148/464 | `k125/logs/glmut{A,B,C,D}.txt` |
| codegates | `tests/test_grading_code_gates.py --out data/codegates` | ALL PASS, ALL MUTANTS KILLED | 0 | 31 | `k125/logs/codegates.txt` |
| ll5 | `tests/test_e2e_vote_ll5.py --out-root data/ll5` | gates 3/3, mutants 3/3 | 0 | 32 | `k125/logs/ll5.txt` |
| ll6 | `tests/test_ll6_inference_bundle.py --out data/ll6` | 27 PASS, 0 FAIL | 0 | 267 | `k125/logs/ll6.txt` |
| ll7 | `tests/test_ll7_signed_attribution.py --out data/ll7` | 26 PASS, 0 FAIL | 0 | 278 | `k125/logs/ll7.txt` |
| task84 | `PYTHONPATH=. test_task_8_4.py` | 23 ✅, 0 ❌ (full attribution part skipped: no trained model on disk, as before) | 0 | 0 | `k125/logs/task84.txt` |
| soak | `test_phase_8_soak.py --mode synthetic` | 11/11 passed | 0 | 0 | `k125/logs/soak.txt` |

**Suites green: 11 of 11 lanes** (13 lane runs counting the 4 mutant batches; k125base is the required red run).
Walk-forward was not run; the lead runs it.

**Red, plainly:**
- The first `k125new` run (`k125/logs/k125new_run1.txt`) killed 14/15 mutants. MK15's text (`if False:`) made the
  gate fail with a `KeyError`, not on its own tag, so the mutant was written wrong. It was rewritten as a real
  weakening ("skip an unreadable record"). The rerun killed it on tag `[KC2]`. The code under test did not change
  between the two runs. The first base run is kept as `k125base_run1.txt` (same 0/11).
- The ERROR lines in the logs ("Cycle error:" in KB1/KB2, ll6 "no database", ll7 "positional input refused") are
  the tests' own stubs and refusals, and their gates pass.

Suites not run: indirect importers. Item 4c's suites, Step 6 suites beyond those in the grading link, and WATCHER
suites import `pool_contract` or the orchestrator only through other modules. Only direct importers were run.
`agents/watcher_agent.py` imports the orchestrator, but no WATCHER suite was run: UNVERIFIED for them.

## 5. Open owner questions from POK §8 that still stand

None is answered by this build, and none blocks it.
1. **Backlog floor** (K4, not built). POK recommends yes.
2. **Seal before the scheduled draw time.** POK recommends a switch, off by default, after the first practice runs.
3. **Candidate pointer** (K3, not built; may run beside item 6 per the ruling). POK recommends yes.
4. **Practice delay = 0** (K6). POK recommends 0, in the stream's committed config.

Also standing (not owner questions): `.gitignore` lines for `predictions/outcome_known.jsonl` and its `.lock` (owner
by hand, PREP C6); the tracked TODO line for the ruling at the next landing (CLAUDE.md rule 8). These are small
facts for the lead and are not settled here: `source` grammar is not checked (any non-empty string); the writer
takes no lock on the reader side (`OutcomeKnown` reads without the lock; a torn tail is skipped by the reader).

## 6. Landing list

No file here is touched by item 4c (its files: Step 3 shell, worker, Step 5, `utils/step2_config.py`).
`chapter_13_orchestrator.py` and `pool_contract.py` are before-commit review class (the grading link). A Beta round
is the lead's call. No attack agent has run on this build yet (CLAUDE.md "Every build gets an attack agent").

| File | Status | sha256 at `d1dfa3f` | sha256 now |
|---|---|---|---|
| `pool_contract.py` | M (+86) | `7631e17d973dc49682c96922aebd3022cd63440ada0c3cb50bf9e8d573d657e1` | `c1224f6b74ad0eefbb69fa8074005a68adc1b6e0fecbe9c0c9b5ec4b9b37cbe6` |
| `chapter_13_orchestrator.py` | M (+22 −1) | `896045e5a53be67b66c2ed125828a3645da85a3f44fcc07f38d2045b713d7989` | `f67bb074e46d3b8a741d402aa962300bebaf09a34dc625e132c30d1af33387f5` |
| `tests/test_outcome_known_k125.py` | A | — | `958930a4336ee08474ed3b1c06381872b1f98098c2a70290773b939d8013a80e` |
| `docs/drafts/grading_v1/READY_OUTCOME_K125_20261130.md` | A | — | (this file) |
| `docs/drafts/grading_v1/k125/logs/*.txt`, `k125/SHA256SUMS.txt` | A | — | sums in `k125/SHA256SUMS.txt` |

FILES.txt-style list:

```
pool_contract.py
chapter_13_orchestrator.py
tests/test_outcome_known_k125.py
docs/drafts/grading_v1/READY_OUTCOME_K125_20261130.md
docs/drafts/grading_v1/k125/SHA256SUMS.txt
docs/drafts/grading_v1/k125/logs/
```

No `data/` directory exists in this worktree. All outputs went to `/home/michael/agent_lanes_20261130/s22a/`.
