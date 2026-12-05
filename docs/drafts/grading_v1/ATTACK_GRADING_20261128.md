# ATTACK · Grading link + W2 (s11d) · 2026-11-28

Team Alpha attack agent s11d. I wrote none of this code. Worktree
`/mnt/scratch/tfm_worktrees/sub/20261128-183614-s11d_gradeattack`, main `fcd2aeb`. **Nothing was
committed or pushed. Nothing was launched.** No GPU (`CUDA_VISIBLE_DEVICES=""` on every python run).
No rigs, no ssh, no WATCHER, no relay. The main tree was only read. Synthetic draws only; no real
draw value was read or printed. No tracked file was edited after setup. No `data/` dir exists here.
All outputs and `TMPDIR` are in `/mnt/scratch/tfm_worktrees/sub/s11d_out/`, outside the worktree.

## Prior record

### Searches run

1. This worktree (= main `fcd2aeb` + the s11c files):
   `/bin/grep -rlniE 'frozen_check|sealed after|seal.*after.*publish|next draw after|history_last|consecutive_misses.*twice|torn|partial line' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`
   → 6 files: `TB_RULING_S178_KPI_GOVERNANCE.md`, two `PROPOSAL_WATCHER_KPI_GOVERNANCE_STATES_*`,
   two `X-STEP1-CREDIT-WAL_*`, `exchange/LEDGER.md`. Hits read: they are the Step 1 WAL "torn final
   line" rule and KPI governance wording. Keyword collisions; none is about this link.
2. `/bin/grep -nE 'frozen|NOT_FROZEN|bound|next draw|history_last|consecutive|torn|partial'` over
   `READY_GRADING_CODE_20261128.md` and `READY_GRADING_TESTS_20261128.md`.
3. Read in full: the plan (`…/20261128-163255-s10b_grading/docs/drafts/grading_v1/PLAN_GRADING_LINK_W2_20261128.md`,
   whose own prior record covers the catalog, rulings, proposals, chapters, audits, TODO, BACKLOG,
   LEADS, `docs/exchange/`), `READY_GRADING_SYNC_20261128.md`, owner record
   `logs/e2e_session/OWNER_RULING_grading_link_20261128.txt` (main tree), Beta
   `docs/exchange/from_beta/X-LOOP-OVERVIEW_R1_BETA_REVIEW.md` Q3 (main tree, `:58-64`).

### What already records the subject

- `READY_GRADING_CODE_20261128.md:68-72` (deviation 4): the frozen check is `generated_at_utc >=
  published_utc` of the grading version; "exact" when the grading version is the producer's direct
  successor, a "bound" otherwise; no `published_utc` → `ERROR_NOT_FROZEN`.
- `READY_GRADING_CODE_20261128.md:190-193`: a seal made after the draw but before its publication
  counts (the rule as ruled).
- `READY_GRADING_CODE_20261128.md:187-188`, `READY_GRADING_SYNC_20261128.md` open point 1:
  `ERROR_MISSING` only for the latest draw.
- `READY_GRADING_TESTS_20261128.md:116`: the legacy `consecutive_misses` rule.

### Labels

| Item | Label |
|---|---|
| B1 late seal graded under "bound" | NEW as a consequence (the "bound" rule itself is ALREADY RECORDED, `READY_GRADING_CODE:68-72`; that it lets a pool sealed after its draw was published be graded is not recorded) |
| B2 target not checked against the producer history | NEW |
| B3 `consecutive_misses` counts one draw twice | NEW for `sealed` (the legacy rule it falls back to is ALREADY RECORDED, `READY_GRADING_TESTS:116`) |
| N1 torn ledger line | NEW |
| N2 no `published_utc` is final | NEW as a consequence (fail-closed rule ALREADY RECORDED, `READY_GRADING_CODE:71-72`) |
| N3 seal between draw and publication | ALREADY RECORDED (`READY_GRADING_CODE:190-193`) — status |
| N4 `ERROR_MISSING` latest only | ALREADY RECORDED (`READY_GRADING_SYNC` open point 1) — status |
| N5-N8 | NEW (test gaps, not breaks) |

### Not searched

The host outside the named trees, ser8 archives, the private repository, project files not in the
repository, rigs.

## Deviations from the brief, said first

1. I copied the repro scripts and their logs into `docs/drafts/grading_v1/attack_s11d/` (not `data/`,
   not `/tmp`), so the record keeps its evidence. They are new untracked files, not edits.
2. `attack_step6.log` line `[S2]` is a probe I wrote wrong (I put `survivor_source` at the top of
   the config; Step 6 reads `config["prediction"]`, `prediction_generator.py` `from_json`). The
   right probe is `[s2a]`/`[s2b]` in the same log. The `[S2]` line proves nothing either way.

## Setup

Copied byte for byte from `/home/michael/tfm_worktrees/sub/20261128-174726-s11c_gradesync`
(`git status --porcelain`, no `data/` there): `pool_contract.py`, `prediction_generator.py`,
`chapter_13_diagnostics.py`, `chapter_13_orchestrator.py`, `tests/test_grading_link.py`,
`tests/test_grading_code_gates.py`, `docs/drafts/grading_v1/*`. Every sha256 equals the landing list
in `READY_GRADING_SYNC_20261128.md` (`a8f17b49…`, `ba016106…`, `612bbb72…`, `369af583…`, `403b3e16…`,
`5324d01f…`, and the six logs/READY files). The READY_SYNC file itself is "this file" in the list
(`a839e380…` here). Rechecked after the attack: unchanged.

## BREAKS

### B1 · class 1 · a pool sealed after its draw was published is graded `GRADED_*`

**Fact.** The frozen check compares `generated_at_utc` with the `published_utc` of the *grading*
version only (`pool_contract.py:484-496`). When the grading version is not the producer's direct
successor, it is marked `"bound"` and the grade counts. A pool sealed after the version that first
held the target was published, on the older history, passes as long as Chapter 13 grades it on a
still later version. Step 6 does not check that its history is the newest version; it refuses only
when the target key is already in the history it was given (`prediction_generator.py:1364-1370`).

**Repro** (`attack_s11d/attack_grading.py` `a1`, log `attack_grading.log` `[A1]`):
v1 published 04-01; v2 (= v1 + target T) published 04-02 00:00; Chapter 13 `sealed` on v2 →
`ERROR_MISSING` for T (no record yet). Then a pool for T is sealed at 04-02 01:00 with history v1
(what a late Step 6 retry with the old file writes; `build_pool_record` is what `_seal_records`
calls). v3 published 04-03. Chapter 13 `sealed` on v3 → **`GRADED_HIT`, `frozen_check: "bound"`**.
The same happens with no v2 run at all.

**Hit rate effect.** A pool made when its outcome was already in a published version enters the hit
count. It is the one leak the frozen check exists to stop.

**Measurement that settles a fix.** Rerun `[A1]`: the grade must not be `GRADED_*`. One way, behind
no new switch since `sealed` is itself off by default: when `frozen_check` would be `"bound"`, find
the first version that holds the target (walk `predecessor_sha256` in the publication dir) and
compare against its `published_utc`; if the chain cannot be walked, give a non-final error, not a
grade.

### B2 · class 1 · the declared target is not checked against the producer history (wrong target draw)

**Fact.** Step 6 votes `seq[len(history)]` (`prediction_generator.py:946,953-956`), the draw right
after its history. The record's target is whatever the caller declares. Step 6 refuses only a target
already in the history (`prediction_generator.py:1364-1370`); `pool_contract` refuses only a target
in the producer rows (`pool_contract.py:471-474`). Neither checks that the target is the next draw
after `history_last`. `target.combined_index` and `history_last` are written but not used in live
grading (lookup is by `(date, session)`, `pool_contract.py:479`).

**Repro.**
- `[A2c]` (`attack_a2c.py`, `attack_grading_a2c.log`): history ends day 29 evening (60 rows). Pool
  voted at index 60. Declared target day 31 midday; both day 30 draws lie between. Graded on v2 →
  **`GRADED_HIT`, `grading_row_index 62`, `frozen_check "exact"`**. Under no reading of the index
  rule (WP-1 open) is index 60 day 31.
- `[A2b]`: target in a gap 19 days *before* `history_last` (v1 lacks that row; v2 back-fills it)
  → **`GRADED_HIT`**. The pool was built on later draws than its target.
- `[S5]` (`attack_step6.log`): the real Step 6 CLI seals targets `2020-05-31 midday` and
  `1990-01-01 midday` on a history ending `2020-05-29 evening`, exit 0, one record each.
- The suite's own fixture does it too: record B (`tests/test_grading_link.py:859`) targets day 200
  midday on V1, which ends day 199 midday; day 199 evening lies between. G14 expects it graded.
- `[A2a]` (same date, next session) is NOT claimed: canonical order makes index 60 the evening once
  both rows exist, which is the open WP-1 question, not this item.

**Hit rate effect.** A pool voted for one draw is counted against a different draw.

**Measurement.** In `live` mode, grade `ERROR_STALE` (or a new non-final state) unless the target is
the first draw after `history_last` in real time (`time_order_key`, `pool_contract.py:147`) within
the grading version; Step 6 refuses the same at seal time. Rerun `[A2b]`, `[A2c]`, `[S5]`; fixture
record B then needs history V1 + (199 evening).

### B3 · class 1 · `consecutive_misses` counts one draw's miss twice

**Fact.** In `sealed` mode the due draw is the latest draw of the grading version and its grade is
read from the *current* grade set, old or new (`chapter_13_diagnostics.py:206-215`). Every run then
moves `consecutive_misses` by that grade (`chapter_13_diagnostics.py:630-638`). The grade file stays
idempotent; the counter does not.

**Repro** (`[A3a]`, `[A3b]`): (a) Chapter 13 `sealed` run twice on one version: grade lines 1 → 1,
`consecutive_misses` 0 → 1 for the same `GRADED_MISS`. (b) a new version that only back-fills an old
row: due draw unchanged, `new_grades 0`, `consecutive_misses` 0 → 1.

**Limit, said plainly.** Legacy does the same on a rerun (`exact_hits == 0` → +1,
`chapter_13_diagnostics.py:640-641`). So this is not a change to today's outputs. It is a
class 1 break of the new path: `sealed` claims each draw is graded once, and the miss counter (which
drives the regime-change triggers) counts it twice. Lead's call whether it is fixed here or recorded.

**Measurement.** Move the counter only when the due grade is in `out["new"]`; rerun `[A3a]`,
`[A3b]`: counter unchanged on the second run.

## What held (with what was run)

| Probe | Result | Where |
|---|---|---|
| `tests/test_grading_link.py` (all 34 gates, this tree, `GRADING_SELFTEST_DIR` outside) | 34 passed, 0 failed, rc 0 | `attack_s11d/suite_gates_summary.log`; full log `s11d_out/suite_gates.log` `d2bdc2ca…` |
| class 2: Step 6 default byte-identity, Chapter 13 legacy, orchestrator legacy | held (G17, G18, G19 pass; by reading: every new key is added only when the switch is on, `prediction_generator.py` `to_dict`/metadata `**({…} if …)`, orchestrator passes `{}` on legacy) | gates above |
| class 3: `scored` with `--survivors-forward` of another file also given | held: scored file used (`survivors_sha256` = scored file), `method scored_rows` | `[S1]` |
| class 3: config `prediction.survivor_source: scored`, no `--survivors-scored` | held: exit 2, parser error | `[s2a]` |
| class 3: config scored + `--survivors-scored` | held: sealed `survivor_source scored`, `scored_rows` | `[s2b]` |
| class 3: scored file `{"rows": […]}` | held: refused, exit 1, no ledger | `[S4]` |
| class 3: features missing, `--schema-check fail` | held: refused, exit 1 | `[S3b]` |
| `True` in pool | `ERROR_VALUE` | `[HOLD?]` |
| producer value differs from grading version | `ERROR_STALE` | `[HOLD?]` |
| `generated_at_utc == published_utc` | `ERROR_NOT_FROZEN` | `[HOLD?]` |
| `+05:00` offsets, before / after publication in UTC | `GRADED_HIT` / `ERROR_NOT_FROZEN` (offset read right) | `[HOLD?]` |
| 20 × the same value | `k_distinct 1`, `baseline_p 0.001` | `[HOLD?]` |
| target in producer history | `ERROR_STALE` | `[HOLD?]` |
| duplicate key in grading version | `ERROR_STALE` (non-final) | `[HOLD?]` |
| the same record line twice | `GRADED_HIT`, `SUPERSEDED` | `[HOLD?]` |

Commands (from `/mnt/scratch/tfm_worktrees/sub/s11d_out`, `W` = this worktree):
`TMPDIR=$PWD/tmp CUDA_VISIBLE_DEVICES="" PYTHONPATH=$W python3 attack/attack_grading.py $PWD/work2`;
`… python3 attack/attack_a2c.py $PWD/work3`;
`GRADING_SELFTEST_DIR=$PWD/work_s6c TMPDIR=$PWD/tmp CUDA_VISIBLE_DEVICES="" python3 attack/attack_step6.py $W`;
`GRADING_SELFTEST_DIR=$PWD/work_s6d … python3 attack/attack_s2.py $W`;
`GRADING_SELFTEST_DIR=$PWD/work_suite … python3 -u $W/tests/test_grading_link.py`.

## NOTES (do not count)

- N1 · torn last ledger line: if a write stops mid-line (crash, disk full), the next
  `append_records` (`pool_contract.py:241-251`) glues the next good record onto it; both become one
  `ERROR_MALFORMED` line (final), so a good sealed pool is lost (`[A4]`). Needs an outside event.
  Cheap fix: if the file does not end in `\n`, write `\n` first.
- N2 · a grading version with no `published_utc` (`miner/dataset_authority.py:86-93`, not a required
  field) gives `ERROR_NOT_FROZEN`, which is final (`pool_contract.py:72-73,486-488`). The record is
  never graded on a later, good version (`[A5]`). The outcome-value fault next to it is non-final
  (`pool_contract.py:497-501`); this one could be too.
- N3 · status: a seal between the draw and its publication counts (`READY_GRADING_CODE:190-193`).
- N4 · status: `ERROR_MISSING` latest draw only. Also, after a release of several draws only the
  latest moves `consecutive_misses`.
- N5 · `scored` with `--schema-check off` (default) zero-fills missing features and votes with skip 0
  (`[S3]`: all features missing, exit 0, sealed). Plan §3.4 recommends `fail`; not enforced.
- N6 · live grading does not check `data_cutoff_index == len(producer rows)`; a hand-made record with
  a short cutoff hides a target held later in the producer file. Step 6 cannot write that.
- N7 · `--survivor-source intersection` with `--survivors-scored` given ignores the scored file
  without a word.
- N8 · no gate covers B1, B2 or B3; G14's fixture record B is itself a B2 case.

## Files written (untracked, new)

`docs/drafts/grading_v1/ATTACK_GRADING_20261128.md` (this file) and
`docs/drafts/grading_v1/attack_s11d/`: `attack_grading.py` `c2a72568…`, `attack_a2c.py` `91c697c4…`,
`attack_step6.py` `458c94e2…`, `attack_s2.py` `dd04af33…`, `attack_grading.log` `a97b3b38…`,
`attack_grading_a2c.log` `261ab4ad…`, `attack_step6.log` `bd10256e…`, `suite_gates_summary.log`
`603eb2ba…`.
