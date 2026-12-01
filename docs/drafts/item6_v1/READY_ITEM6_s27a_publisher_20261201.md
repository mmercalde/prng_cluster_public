# READY · item 6 fix s27a · replay publisher (Beta X-ITEM6 R1 Finding 2, LIVE) · 2026-12-01

## Prior record
- **Searches run** (`/bin/grep -rlnE "release order|last_draw|make_loop_workspace.py publish|replay publisher"` over
  `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
  docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/ docs/drafts/item6_v1/*.md`; then `grep -nE
  "publisher|L15|K1"` on TODO and `"§3.4|last_draw|L15"` on plan v4). Read in full: `docs/exchange/from_beta/X-ITEM6_R1_BETA_REVIEW.md`.
- **Found:** Beta X-ITEM6 R1 Finding 1 (file order vs release order) and Finding 2 (this fix); plan v4 §3.4 successor
  rule and L15 (`PLAN_ITEM6_v4_20261130.md:117,255,703`); consumer contract §9 MUST 7 (`DAILY3_CONSUMER_CONTRACT_v1.md:441-444`);
  schema bounds (`DATASET_PUBLICATION_SCHEMA_v1.md:77-78`); TODO `:43` (K1 inactive), `:49`, `:51` (Beta K125 R1 Q5:
  derive known_utc at the controlled boundary, controlled source/run_id); `READY_ITEM6_LANE_D_20261130.md` (publisher origin).
- **Labels:** release-order prefix, canonical file, chronological bounds: ALREADY RECORDED (Beta R1 Finding 2, contract,
  schema). Publisher writes K1: ALREADY RECORDED (Beta R1 Finding 2; L15). Use of the K3 intake boundary for it: ALREADY
  RECORDED as advice (TODO `:51`). Successor refusal NOT_A_SUCCESSOR, `--no-outcome-known` negative control: NEW (small).
  CHANGES A RULING: none.
- **Not searched:** host, ser8 archives, private repository, project files outside the repo, `logs/e2e_session/`.

## Base
main `883f39d` + all 152 files of `_land_item6_v4/FILES.txt` (`sha256sum -c SHA256SUMS`: all OK, no mismatch). Manifest
fragments applied in the clone only (each test workspace is made with `create --manifest-fragments`, harness `make_ws`).

## Files changed (4) and line ranges (new file)
| File | Lines | What |
|---|---|---|
| `scripts/make_loop_workspace.py` | 33-47 (doc), 380-534 (`publish`), 570-577 (argv) | prefix by release order (`:457`); file written in canonical order; `first_draw`/`last_draw` from chronological keys (`:521`, `pool_contract.latest_draw_key`); K1 via `pool_contract.outcome_known_intake` (→ `append_outcome_known`) before any version byte (`:489-499`), source `practice:loop_replay`; `--published-utc` now optional (default: now, after K1; if given must be later than now and after the current version); successor check NOT_A_SUCCESSOR (`:476-482`: every current draw kept unchanged, every new draw after the current latest); rows checked (key, session, draw int 0-999, unique); `--no-outcome-known` = negative control only, warns |
| `tests/fixtures/loop_replay/loop_harness.py` | 352-362, 410-451 | `publish()` no longer writes K1 itself (Beta: "E25 helper calls K1 before the publisher"); takes `history=`+`upto=` (one source file); with `known_log` it checks the publisher wrote a K1 line for each new draw, not later than `published_utc`; SRC mutants M_PUB_* |
| `tests/test_loop_wiring.py` | 27, 236-297, 581, 595-597 | gate **W06** + 3 mutants |
| `tests/test_loop_entry_replay.py` | 15-16, 314-376, 643, 657-659 | gate **E45P** + 3 mutants |

Not changed: `agents/watcher_loop.py` (pin / version_gap), `pool_contract.py`, `chapter_13_orchestrator.py` (grader).

## Gates
- **W06** (publisher only): ONE canonical source (evening before midday); `--upto` N0 (evening), +1 (next midday), +2
  (same-day evening), +3 (next midday): last_draw = draw released next, first_draw chronological, file canonical, version =
  release-order prefix, one K1 line per draw (source checked), non-successors (changed old draw, backfill, same length) refused
  with nothing written (pointer, known log, pub dir hashes equal).
- **E45P** (normal entry, real WATCHER `--loop`, real Step 6, real Chapter 13 sealed grader): same source, genesis at an
  evening, then midday → evening → midday through the real publisher (no K1 from the test). Each step: the prior seal has a
  receipt; no STOPPED cycle (coverage); cycle COMPLETE; `due_grade` = {GRADED_HIT|GRADED_MISS by membership, step6_k20,
  the prior seal's ledger line and record_sha256, newly_written}; 4 seals, last on the new version.

## Mutants (applied / executed / detected)
| Mutant | Gate | Hits | Verdict, how |
|---|---|---|---|
| M_PUB_ORDER (prefix in file order) | E45P | 4 | KILLED: step 1 (midday) STOPPED version_gap, published last_draw = next evening |
| M_PUB_LASTROW (last_draw = last stored row) | E45P | 5 | KILLED: step 2 (same-day evening) STOPPED version_gap, last_draw = midday (Beta's case) |
| M_PUB_NOK1 (no K1) | E45P | 4 | KILLED: step 1 STOPPED grade_not_counted; c13 due_grade ERROR_SEAL_UNPROVEN "no outcome-known record" |
| M_PUB_ORDER_W / _LASTROW_W / _NOK1_W | W06 | 2 each | KILLED (first_draw; last_draw at upto 40; no K1 line) |

## Suites (CPU, `CUDA_VISIBLE_DEVICES=""`, venv torch, LOOP_TEST_DIR/TMPDIR under `~/agent_lanes_20261201/s27a_publisher/`; 2 lanes at a time)
| Suite | Result | Log (in package) |
|---|---|---|
| `test_loop_wiring.py` | 10/10 PASS | `docs/drafts/item6_v1/fix_s27a/Dwiring.txt` |
| `test_loop_wiring.py --mutants` | 13/13 KILLED | `.../Dwiringmut.txt` |
| `test_loop_entry_replay.py` | 10/12 PASS; E09, E28 NOT_BUILT (expected, item 7) | `.../Dentry.txt` |
| `test_loop_entry_replay.py --mutants` | 11/12 KILLED; M_E43G_JOURNAL SURVIVED (pre-existing, same as `fix_r1_na_nc/Dentrymut.txt`; Beta R1 Q1 notes the /proc backstop) | `.../Dentrymut.txt` |
| E45P alone + its 3 mutants (rerun after the last E45P edit) | 1/1, 3/3 | `.../Dentry_E45P_final.txt`, `Dentrymut_E45P_final.txt` |
Entry suite and mutants were rerun in full on the final bytes; wiring/harness unchanged since their run.

## Open points
1. Behaviour change: `publish --published-utc` with a time at or before now is now REFUSED (K5 needs publication ≥ known
   time). Any outside caller passing a back-dated time breaks; inside the repo only the harness calls it (grep).
2. A K1 intake that succeeds and is followed by a refusal (version file exists; a race on published_utc) leaves known
   lines for draws not yet published. Harmless to grading by reading (`append_outcome_known` keeps the earliest line; the
   seal is already before it); UNVERIFIED by test. A refusal before the intake writes nothing (W06).
3. The publisher reads the history once to validate before `t_req` (the intake re-checks the file's sha256 inside
   `read_keys`). In replay the operator already holds the file; noted, not a K5 issue by reading `pool_contract.py:1092-1115`.
4. Not changed and not tested here: Beta Finding 3 (K3 release recovery, `scripts/stage_release.py`) — other lane.
5. Hit-rate effect: none measured. This fix restores grading coverage on the standard replay path; held-out hit rate
   remains UNAVAILABLE.
6. No commit, push, pipeline, relay, GPU, rig or ssh. Nothing written to the main tree or other worktrees.
