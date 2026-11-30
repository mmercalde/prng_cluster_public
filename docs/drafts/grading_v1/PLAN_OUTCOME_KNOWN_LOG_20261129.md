# PLAN · the outcome-known log (s15c, 2026-11-29) · PLANNING ONLY

Team Alpha task agent. Worktree `/mnt/scratch/tfm_worktrees/sub/20261129-105544-s15c_plan_outcomelog`
(main `4135951`). No code written, nothing committed, pushed or launched, no relay run, no GPU, no
rigs, no ssh. No draw value is printed here. No file whose name holds `CONTAINS_UNSEEN` was opened
(only its timestamp was read with `ls`).

Short names used below:
- **F4/** = `~/tfm_worktrees/sub/20261129-041025-s11i_gradefix4/` (grading fix 4, not landed).
- **REV6** = `~/tfm_worktrees/_staging/scraper_check/rev6/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV6_DRAFT.md`
  (draft, not owner-approved, not in the repo).
- **main/** = `/home/michael/distributed_prng_analysis/` (read only).

## Prior record

**Searches run** (main tree, read only). Scope for each pattern: `docs/PROJECT_FILE_CATALOG.md
docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`:

    /bin/grep -rliE "<pattern>" <scope>
    "outcome.known|outcome_known|known before|known-but|first known|first became known"
        -> X-GRADING-LINK_R1_BETA_REVIEW.md; X-FINDINGS-PLAN_R1 request (:47, other subject)
    "intake"                      -> 25 exchange files; read X-GRADING-LINK R1; rest are review-intake wording
    "seal.before|sealed before|seal ledger|seal record"
                                  -> X-GRADING-LINK R1 (Beta), X-GRADING-LINK R1 request (Alpha)
    "release record|check_released|release frontier|RELEASE_DELAYED"   -> no hit (lives only in REV6)
    "test lotter|practice stream|practice data"                         -> docs/TODO_CONSOLIDATED.md:122
    "known_utc|first.read"        -> 16 exchange files, generic "first read" wording; X-6P2-SCRAPER R1 read

Also read: `/bin/grep -rli "test lotter|practice stream"` over `docs logs` (hits:
`docs/TFM_RESEARCH_PHILOSOPHY_AND_MINDSET.md:153`, `logs/e2e_session/OWNER_RULINGS_pending_list_20261124.txt:8`,
`OWNER_RULING_next_work_20261126.txt`); `find / -name "NOTE_TEST_LOTTERIES*"` (no hit); the scraper
staging dir `~/tfm_worktrees/_staging/scraper_check/` (listing, `deep_history/README.md`, REV5 request,
REV6 §5, §9.1); `git check-ignore -v --no-index` on four log paths (below).

**Documents that decide, authorise, schedule or record the subject**

| Record | What it holds |
|---|---|
| `F4/docs/drafts/grading_v1/READY_GRADING_FIX4_20261129.md:70-98, 267-268` | F1 built: seal counts only if its durable receipt predates the outcome-known time; nothing writes the log; every live sealed grade is `ERROR_SEAL_UNPROVEN` |
| `F4/pool_contract.py:84, 450-502` | log schema `tfm.e2e.outcome_known.v1`; reader `OutcomeKnown` (earliest line per key wins, open tail and bad lines skipped); writer helper `outcome_known_line` builds one line, writes nothing |
| `F4/pool_contract.py:878-917` | live checks in order: receipt → before `published_utc` → publication records → before known time |
| `F4/chapter_13_diagnostics.py:74, 190, 214-227, 1256-1258` | `--outcome-known-log`, default `predictions/outcome_known.jsonl`; grading version = `resolve_pointer(--dataset-pointer)`; publication records = version files in the pointer target's directory |
| `docs/exchange/from_beta/X-GRADING-LINK_R1_BETA_REVIEW.md:55` | Beta Q1: "Establish a durable seal before the accepted source's outcome cutoff and before release"; the publication bound "cannot tell when the outcome first became available to the process or operator" |
| `logs/e2e_session/OWNER_RULING_next_work_20261126.txt:12` | option C: each new draw graded against sealed pools first, then released after a fixed delay; backlog since 2026-02-26 midday is development data; counted test starts later; first publication needs the owner's yes |
| same, `:23` | order of work: … 8 practice streams; scraper (6-P2) is a separate track |
| `logs/e2e_session/OWNER_RULINGS_pending_list_20261124.txt:8` | practice streams Q1 "may today's loop run on practice data" → YES; Q2-Q5 not asked |
| `docs/TFM_RESEARCH_PHILOSOPHY_AND_MINDSET.md:153` | practice stream ("test lottery"): its own folder path and its own hashes; findings still pass walk-forward on real back draws |
| `logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt:3` | smallest version of each link that makes the loop run; runs drive changes |
| `docs/DATASET_PUBLICATION_SCHEMA_v1.md` §1-§4 | frozen layout (version files + `daily3_current.json` pointer + alias), manifest fields incl. `published_utc`, lineage rules; P2 does the appending |
| `docs/TODO_CONSOLIDATED.md:129-130` | ingestion daemon waits on the scraper; `daily3_scraper.py --recent` overwrites the dataset; unit stays off until 6-P2 is certified |
| REV6 §5.2 (:300-331), §5.4 (:351-362), §9.1 (:420-430), §11 (:577), §12 (:600) | release boundary `check_released`; option-C pieces (seal, grade, delay, release record, draw schedule); units U0-U6, C1 seal, C2 grade; pointer-swap fix before first publication; staging formats |
| `docs/exchange/from_beta/X-6P2-SCRAPER_R1_BETA_REVIEW.md:58-60, 106` | Q6: "specify its authorized truth input independently of general consumer visibility"; Finding 2 pointer snapshot mixing |
| `~/tfm_worktrees/_land_grading_v1/docs/drafts/grading_v1/READY_GRADING_CODE_20261128.md:188-197` | publication-delay limit; sealed Chapter 13 still prints the due draw |

**Labels for what this plan raises**

| Item | Label |
|---|---|
| Something must write one known line per draw at first read | ALREADY RECORDED (READY fix 4 :93-98, :267-268) |
| The writer itself (K1), write-ahead order, time taken before the request | NEW |
| Candidate pointer as the grader's truth input before release (K3) | NEW; answers ALREADY RECORDED Beta X-6P2 Q6 (:60) and REV6 §5.4 "grade" row |
| Release step = move pointer only after a grade, plus release record | ALREADY RECORDED (ruling :12; REV6 §5.4); smallest form here is NEW |
| Backlog backfill with a date floor (K4) | NEW |
| Intake consistency check in the grader (K5) | NEW |
| Orchestrator path flags for a separate stream (K2) | NEW (gap: `F4/chapter_13_orchestrator.py:135-147, 1128-1161` pass no log, ledger or grades path) |
| Practice stream with staged release (K6) | ALREADY RECORDED as item 8 and pending Q1 YES; the design here is NEW |
| `.jsonl` logs not git-ignored | ALREADY RECORDED (READY fix 4 :269-273); re-measured here |
| Seal before the scheduled draw time | ALREADY RECORDED as a REV6 draft line (§5.4 "Seal" row); not built in fix 4 → owner question 2 |
| Sealed Chapter 13 prints the due draw | ALREADY RECORDED (READY_GRADING_CODE :196-197); blocks real use before release |
| CHANGES A RULING | none |

**Not searched:** the host outside the paths named, ser8 archives, the private repository, project
files outside the repo — including `NOTE_TEST_LOTTERIES_AND_SEPARATION_20261127` (not found anywhere on
this box), `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`, and Beta's loop overview
(`TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md`). The practice-stream part below is therefore
checked against the philosophy doc :153 only; whether it matches the note is **UNVERIFIED**.

## 1. What is true today (facts, no verdict)

1. The grader reads the log; nothing writes it. `OutcomeKnown` reads lines `{schema, date, session,
   known_utc}` and keeps the earliest per key (`F4/pool_contract.py:450-495`). Extra fields are
   ignored (only those three are read, `:479-480`). `outcome_known_line` builds a line and writes
   nothing (`:497-502`). No caller in main writes the file (search above; F4 READY :93).
2. The grader grades against the **pointer's** version (`F4/chapter_13_diagnostics.py:214`). Under
   option C the grade must come **before** release, and moving the pointer is the release (REV6 §5.1,
   :293-298). So today the sealed grader can only grade after release. `--dataset-pointer` is a free
   path (`:1246`), and `resolve_pointer` takes any path and does not check the name
   (`main/miner/dataset_authority.py:381-395`; the fixed name is used only at `:512, :549`, by reading).
3. Publication records are read only from the pointer target's directory
   (`F4/chapter_13_diagnostics.py:222`). An unreleased candidate in another directory would leave the
   older versions out of the records.
4. The draws after 2026-02-26 midday are already on this box: `deep_history/master_history_CONTAINS_UNSEEN.csv`
   has mtime 2026-11-26 13:06 (PST, `ls --full-time`), the `raw/` dir 2026-11-26 11:50. So for every
   backlog draw, the earliest moment TFM's box held it is **at or before** 2026-11-26, by file evidence.
   Earlier copies may exist (UNVERIFIED).
5. The old scraper writes `daily3.json` whole (`main/daily3_scraper.py:14, 97-99`), and prints row text
   when it skips a row (`:56, :68, :71`). Its unit is off (`docs/TODO_CONSOLIDATED.md:130`).
6. `synthetic_draw_injector.py` appends synthetic draws to `lottery_history.json` (legacy path,
   `main/synthetic_draw_injector.py:36, 311-346`). It has no pointer, no version files, no known log.
7. The orchestrator passes only `pool_source`, `dataset_pointer`, `sealed_arm` to diagnostics
   (`F4/chapter_13_orchestrator.py:135-147`). The log, ledger and grade paths fall back to the
   relative defaults (`F4/chapter_13_diagnostics.py:69-74`). A practice stream run through the
   orchestrator would read the real-tree log.
8. `git check-ignore -v --no-index`: `data/practice/s1/daily3_current.json` is ignored (`.gitignore:41`);
   `predictions/outcome_known.jsonl`, `data/practice/s1/predictions/outcome_known.jsonl`, `data/x.jsonl`
   are **not** ignored (no output, measured here).
9. Both times come from one clock: the seal receipt `durable_utc` (`F4/pool_contract.py:402`) and the
   known time are both `utc_now_z()` on the host that runs them. They compare only if both run on the
   same host (VM 101). UNVERIFIED for any other host.

## 2. The smallest first version

One rule, one writer, one release step, one backfill. The grader is not reworked.

**The rule (write-ahead).** The intake takes `t_req = utc_now_z()` **before** it sends a request (or,
for a practice stream, before it opens the vault). After it parses the keys (date, session) — keys
only — it appends one known line per key not yet in the log, with `known_utc = t_req`, and fsyncs
it. **Only then** may any byte that holds a value reach disk (raw page, staged file, version file,
candidate pointer). A page whose keys cannot be parsed is not stored; the run fails closed with a
keys-and-counts message (REV6 §7 fail-closed already applies). Why `t_req`: the value cannot be on the
box before the request is sent, so `t_req` is never later than the first knowledge.

**Who writes it, where, what.**

| | |
|---|---|
| Who | the intake only: the 6-P2 scraper at its fetch boundary (REV6 U4 "injected fetcher", §9.1 :425), and the practice-stream releaser through the same function. The grader only reads. |
| Where | `<root>/predictions/outcome_known.jsonl`, `<root>` = the tree for the real stream, `data/practice/<stream_id>` for a practice stream. Same default as the grader (`F4/chapter_13_diagnostics.py:74`). |
| Format | one ASCII JSON line, sorted keys, `\n` ended: `{"schema":"tfm.e2e.outcome_known.v1","date":"YYYY-MM-DD","session":"midday|evening","known_utc":"…Z","source":"<fetcher id>|backfill_floor|practice:<stream_id>","run_id":"…"}`. **No value field, ever.** `source` and `run_id` are new and are ignored by the reader (`F4/pool_contract.py:479-480`), so the grader needs no change to read them. |
| How durable | under `file_lock(log)`, `close_open_tail(log)`, one write, `fsync`, and `_fsync_dir` on a new file — the same steps as `append_sealed` (`F4/pool_contract.py:313-414`). |

**How the grader proves seal-before-known.** Already built (`F4/pool_contract.py:878-917`): the seal
counts only if `max(receipt durable_utc, generated_at_utc)` is before (a) the grading version's
`published_utc`, (b) every publication of the target in any lineage, and (c) the earliest known line
for the target. No line → `ERROR_SEAL_UNPROVEN`; known at or before the seal → `ERROR_NOT_FROZEN`.
Added here (K5, small): (d) the first version that holds the target must have `published_utc` at or
after its known time. If not, the intake broke the write-ahead rule and the grade is
`ERROR_SEAL_UNPROVEN` ("intake order not shown"). This turns the self-reported log into one that is
cross-checked against the version files.

**Release, smallest form.** Two pointers in one directory, same schema:
`daily3_candidate.json` (new, names the newest **published but unreleased** version) and
`daily3_current.json` (unchanged meaning: the release). The intake writes the version file beside the
released ones (so fact 3 holds) and points the candidate at it. Chapter 13 grades with
`--dataset-pointer daily3_candidate.json`. The release step moves `daily3_current.json` to the
candidate's version only when every new key has a grade line in `pool_grades.jsonl` (any state — the
ruling says grade first, not "hit first") and the configured delay has passed, then appends one line
to a release record (REV6 §5.4 "release record"). The grader reads unreleased data; every other reader
is refused by REV6 U0 `check_released` rule 2 (`REV6:307-308`) once U0 exists.

## 3. Units, files and functions

| Unit | File : place (live code read) | What changes | Switch (default = today) |
|---|---|---|---|
| **K1 writer** | `F4/pool_contract.py` after `outcome_known_line` (`:497-502`) | new `append_outcome_known(log_path, keys, known_utc, *, source, run_id)`: lock, close tail, read log keys, append only new keys, fsync, dir fsync; returns the keys written. Reuses `file_lock` `:319`, `close_open_tail` `:348`, `_fsync_dir` `:335`, `_jsonl_closed_lines` `:416`. | new function, no caller in default paths → outputs byte-identical |
| **K2 orchestrator paths** | `F4/chapter_13_orchestrator.py:135-147` (init), `:1128-1161` (CLI) | add `--outcome-known-log`, `--sealed-ledger`, `--pool-grades` and pass them into `_diag_kwargs` only when given | default None → `_diag_kwargs` unchanged (legacy passes nothing, `:143-147`) |
| **K3 stage-and-release tool** | new `scripts/stage_release.py`; uses `pool_contract` K1 and the frozen schema grammar (`docs/DATASET_PUBLICATION_SCHEMA_v1.md` §2-§3) | modes `--dry-run` (default) / `--stage` / `--release`; `--root` required; `--source vault:<path>` (practice only in v1); `--delay-config <committed file>`; stage = t_req, K1, write version file (temp + no-clobber link), candidate pointer (temp + `os.replace`); release = grade check + delay check + pointer replace + release record line | new script; nothing runs it by default |
| **K4 backfill** | new `scripts/outcome_known_backfill.py` | for every calendar key after the released frontier (read from `daily3_current.json` `last_draw`, schema §3) up to `--to-date`, one line with `known_utc = <date>T00:00:00Z`, `source: backfill_floor`. Keys from the calendar, so **no value file is opened**. Dry run default; `--write` run by Michael. | new script; dry run default |
| **K5 order check** | `F4/pool_contract.py:907-917` (after the known check) | `published_utc` of the first version holding the target (from `Publications`, `:631-682`) must be ≥ known time, else `ERROR_SEAL_UNPROVEN` | sealed path only. Legacy is untouched; sealed is not landed. The proof shows G01-G56 outputs unchanged (their fixtures write known = first publication, F4 READY :259-261) |
| **K6 practice stream** | `data/practice/<stream_id>/` (root) and `data/practice_vault/<stream_id>_CONTAINS_UNSEEN.json` (future draws, outside the root) | a practice stream is K3 with `--source vault:`. One draw per `--stage`. Own pointer, own lineage id (`practice-<stream_id>-L001`), own ledger, grades, receipts, known log | data layout only; no code default touched |
| 6-P2 hook (later) | REV6 U4 fetcher boundary | the real fetcher calls K1 with `t_req` before storing anything; REV6 §12 raw staging writes come after | lands with U4 |

Step 6 needs no change: its ledger path is already a flag (`F4/prediction_generator.py:1319-1322`),
off by default.

Not built in v1 (named so it is seen): multi-source agreement and quarantine (REV6 U2), the real
fetcher (U4), U0 wired into the resolver (a `miner/` edit, REV6 §14 item 6), the pointer-swap fix
(REV6 §11), the redaction of the due-draw print in sealed Chapter 13
(READY_GRADING_CODE :196-197). All but U2 are **needed before real draws** go through K3 (§5).

## 4. Gates and mutants

All on CPU with synthetic draws; practice roots under the test's own scratch dir.

| Gate | What it shows | Mutant that must fail it |
|---|---|---|
| **G-K1 durable** | two threads write overlapping keys: one line per key, both see the lock; a torn tail is closed first; fsync is called on the log fd before return (fsync patched to count) | MK1 drop the fsync; MK2 drop the lock (duplicate lines) |
| **G-K2 write-ahead** | with a recording file shim, every value-bearing write (version file, candidate pointer, staged raw) starts after the known line's fsync returned | MK3 write the version file first, then the line |
| **G-K3 time before read** | injected clock: `known_utc` ≤ the time the fetcher was entered | MK4 stamp after the response |
| **G-K4 no values** | each log line's keys ⊆ {schema,date,session,known_utc,source,run_id}; stdout/stderr of K3 and K4 hold no vault value (redacting assert) | MK5 add the value to the line |
| **G-K5 loop, one draw** | practice stream: Step 6 seals for T → `--stage` T → Chapter 13 on the candidate pointer → `GRADED_*` with `outcome_known_utc` set → `--release` moves `daily3_current.json`; seal made after stage → `ERROR_NOT_FROZEN`; no line → `ERROR_SEAL_UNPROVEN` | MK6 release without a grade line; MK7 grade against `daily3_current.json` (grade after release) |
| **G-K6 backfill floor** | keys from the frontier on get `<date>T00:00:00Z`; a seal made now for the first backlog key → `ERROR_NOT_FROZEN` (final); the script opens no file outside the pointer and the log (open patched) | MK8 stamp with the run time (the seal would count) |
| **G-K7 order check** | a version published before the key's known line → `ERROR_SEAL_UNPROVEN`; a version published after → counted | MK9 remove the check |
| **G-K8 separation** | a practice cycle through the real `Chapter13Orchestrator.run_cycle` with K2 paths leaves the real-tree `predictions/` and pointer sha256 unchanged | MK10 orchestrator drops the K2 path (falls back to the default log) |
| **G-K9 defaults** | legacy Chapter 13, Step 6 default and orchestrator legacy: same output, exit code, files as before (reuse G17-G19, `F4` READY :62-64) | (covered by G17-G19 mutants) |

Suites the build agents touch run in full; `tests/test_grading_link.py` runs once more in the
lead's fresh-copy proof (CLAUDE.md "API-credit agents"). Run S172 suites one at a time (memory note).

## 5. Order and what of 6-P2 is needed first

1. **Grading fix 4 lands first** (K1, K5 edit its `pool_contract.py`; it is not landed, has had no
   attack agent, F4 READY :276). Item 4 lands before it (F4 READY :357).
2. **K1 + K2 + K5** (grading files) → **K3 + K6** (practice) → **K4** (any time after K1).
3. A practice loop can then run end to end with no 6-P2 code at all.
4. **Before any real draw goes through K3**, from 6-P2: U0 `check_released` (REV6 :300-313; at least
   the four direct readers), the pointer-swap fix (REV6 §11, Beta X-6P2 R1 Finding 2), U3's durable
   writer rules (REV6 §2; K3 is a small form of it — **one writer, not two**: K3 grows into U3), U4's
   fetcher calling K1, and the due-draw print redaction in sealed Chapter 13. U2 (two sources, quarantine)
   is REV6's acceptance rule for real draws; whether v1 may run with one source is the owner's (not asked
   here; REV6 §14 holds it).
5. The first real publication still needs Michael's yes (ruling :12).

## 6. What can run in parallel

- Agent A: K1 + K5 + K2 on a copy of the fix-4 grading set (one worktree).
- Agent B: K3 + K6, coding against K1's signature as written in §3 (one worktree); joins after A.
- Agent C: K4 (one small worktree), independent once K1's line format is fixed.
- Agent D: attack agent on A+B+C, did not write the code, before any Beta round.
- In parallel, separate track: REV6 → REV7 can cite this plan for its U3/U4 hook and the candidate
  pointer (Beta X-6P2 Q6). None of these agents commit, push, launch, or run a relay.

## 7. Limits (facts)

- The log records when TFM's intake read a draw. It cannot record when a person saw it (Beta
  :55 "process or operator"). Owner question 2 covers that side.
- `known_utc` is self-reported. K5 cross-checks it against version times; it does not prove the
  intake ran honestly on a clock that was right. Both times use one host clock (fact 9).
- The practice vault is readable on the box. In practice, seal-before-known shows only that the
  pipeline was not fed by the release path. Practice grades are development data.
- `.jsonl` logs dirty the tree until `.gitignore` gets a line (owner by hand; READY fix 4 :269-273).

None of this is a hit-rate result. TFM's hit rate on untouched draws against `k/1000`:
**UNAVAILABLE**. This plan makes live counted grades possible; it measures nothing.

## 8. Open owner questions (each with a recommendation)

1. **Backlog floor.** Write one known line per calendar key after 2026-02-26 midday with the start of
   that date (UTC), so their grades become final `ERROR_NOT_FROZEN` and not `UNPROVEN` forever?
   **Recommend yes.** It matches your ruling (backlog = development data) and opens no value file.
2. **Seal before the scheduled draw time.** An extra, stricter check (the seal must also predate the
   draw's scheduled time; REV6 §5.4 already writes it that way) closes the "operator saw it" side.
   It needs the draw times in a committed config, taken from the procedures PDF. **Recommend:** add it
   after the first practice runs, as a switch, off by default; decide on it before the counted test.
3. **Candidate pointer.** Grade before release against a second pointer `daily3_candidate.json` in the
   same directory (same schema, new file). **Recommend yes**: no grader change, publication records
   stay whole; the other choice is a new truth argument in the grader.
4. **Practice delay.** Release delay for practice streams = 0 (the real delay stays your REV6 §14
   item 1 decision). **Recommend 0**, set in the stream's committed config, not a code default.
