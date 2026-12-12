# TFM session handoff, 2026-12-03, addendum 9 (landing work built, attacked, fixed, proved; waiting on the owner's yes)

Written 21:25 PST, last updated 23:59 PST, by Claude (Team Alpha lead), new chat. Read addendum 8 first.

## State

- Main = origin = public = `f66b534`, tree clean (checked on VM101 23:57, hostname `zeus-ubuntu-vm`). Rigs off. No GPU job. Nothing committed tonight. No agent running.
- **Landing folder: VM101 `~/tfm_worktrees/land-s90`** = clone at `f66b534` + four builds, uncommitted. 6 files modified (+367/-25), 11 untracked entries plus the proof file.
- Proof: `land-s90/docs/drafts/item6_v1/PROOF_S90_COMBINED_20261204.md` (sha256 `eedc8d0a...9692df`). Logs `/mnt/scratch/s90p/logs/` with `SHA256SUMS`. Each suite ran once, in its own tree, A (with the builds) beside B (`f66b534`).

| Suite | A | B |
|---|---|---|
| `tests/test_practice_streams.py` (new) | 32/33 gates in the proof, [A-PRISTINE] red; after fix pass 2: 33/33 gates, 62/62 mutants (`/mnt/scratch/s90g/logs/`) | n/a |
| `tests/test_selfplay_trend_record.py` (new) | 5/5, 19/19 | n/a |
| `tests/test_c13_lineage_ll13.py` (new) | 5/5, 33/33 | n/a |
| `tests/test_step1_random_screen.py` (new) | 15/15, 26/26 | n/a |
| `test_selfplay_nn.py` | 46/46, 59/59 | same |
| `test_hash_fields_b7_b9_b10_b11.py` | 7/7, 41/41 | same |
| `test_step1_screen.py` | 16/16, 15/15 | same |
| `test_window_anchor_brief2.py` | 18/18, 12/12 | same |
| `test_s172_d6_2_checkpoint_reconciliation.py` | 31/31 | same |
| `test_step0_switches_item6c.py` | 16/16 | same |
| `test_miner_skip_switch.py` | 32/32, 48/48 | same |
| `test_step1_bayes_storage_path.py` | pass | pass |

- The one proof failure was a test gate, not product code: the practice test's default-path gate required every other tracked file to equal `f66b534`, so it went red beside the other builds. Lead decision: the gate now checks that the practice landing only adds files (none exists at `f66b534`) and that the list is exact. New `tests/test_practice_streams.py` sha256 `84fc7109d4d5f02479dc27878e5933e85e3e4624d55fcbe2901271bd6f2ab8b7`. That one suite was re-run after the change; the full proof was not repeated (test file only).
- The full walk-forward self-test was not run on this tree; only the suites above.

## The four pieces

| Piece | Files | Review class |
|---|---|---|
| Practice-stream library (opt-in tool; truth outside the workspace; links and real-draw paths refused) | new `scripts/practice/practice_streams.py`, `tests/test_practice_streams.py`, `docs/drafts/masking_v1/DESIGN_PRACTICE_STREAMS_20261123.md`, `READY_s90a-practice-lib_20261204.md` | after commit |
| CD-17 trend record (`record_event`, observe-only, write failure printed and counted) | `modules/learning_telemetry.py`, `selfplay_orchestrator.py`, new `tests/test_selfplay_trend_record.py`, `READY_S90B_CD17_TREND_20261204.md` | after commit |
| LL-13 lineage (optional fields; `promote_lineage` drop by default, keep opt-in) | `chapter_13_acceptance.py`, new `tests/test_c13_lineage_ll13.py`, `READY_s90c-ll13-lineage_20261204.md` | after commit while inert |
| Random sampler through the screen (`--optuna-sampler`, `--optuna-sampler-seed`; default bayesian) | `window_optimizer.py`, `window_optimizer_bayesian.py`, `window_optimizer_integration_final.py`, new `utils/step1_sampler.py`, `tests/test_step1_random_screen.py`, `READY_S90D_RANDOM_SCREEN_20261204.md` | **before commit** (Step 1 launch path): needs a Beta round, not sent |

- Source worktrees (builds and fix pass 1): `~/.local/state/api-agents/worktrees/20261203-2117*-s90{a,b,c,d}-*`. Attack reports: worktrees `20261203-2150*-s90?x-attack`, `docs/drafts/item6_v1/ATTACK_s90?x-attack_20261204.md` (not copied into land-s90; copy them at the landing). BREAKs found and fixed: practice 2, CD-17 1, lineage 2, random 1.
- Briefs: VM101 `~/tfm_worktrees/_briefs/s90*.txt`.

## Lead decisions tonight

- LL-13: under drop, lineage fields are ignored exactly as `f66b534` ignores them.
- CD-17 fix touches the shared writer: `_append_to_log` starts a new line before any append if the log does not end in one (`modules/learning_telemetry.py:689-698`), every record type. Healthy logs: identical bytes (gate T05).
- Random sampler option names as above (the first name made `--step1-s` ambiguous).
- Practice gate [A-PRISTINE] rewritten as above.

## Open points carried (in the reports)

- Arm comparison: `step1_trial_history` has no sampler label and drops the second arm's rows at the same `seed_start` (attack s90dx #12). Compare arms from the study files and results JSON until fixed. Needs a to-do row.
- CD-17 has no off switch: one health-log line whenever the trend check returns DEGRADING. Owner's call.
- Practice library: writes not all-or-nothing; check-then-write race (not reproduced); `fsync` untested.
- LL-13: gate L4 searches two strings only; a candidate's `to_dict()` still includes lineage fields that are present.
- The s90d build agent ran the CLI twice without the test stub; by code reading both stopped at the dataset pointer before any ssh; not measured. Rigs were off.
- `s90d_logs/` evidence was not put in land-s90.

## Verified this session

- Beta's slice numbers match the item 7 record: A `[4402, 9428)`, B `[9428, 14453)` sealed (`docs/drafts/item7_v1/PLAN_ITEM7_v2_20261201.md:160-166`, `:366`); inspected seed `[3808, 4402)`, `[14453, 14454)`, `[14454, 18068)` (`:183-184`).
- Longest contiguous prefix touching neither slice: `[0, 4402)` (2000-01-01 to 2007-06-12); `[3808, 4402)` is development data.
- `--promote` at `f66b534` drops transforms, parent, fingerprint (`chapter_13_acceptance.py:240-255`, `:830-845`).

## Read (addendum 8 item 5)

All five; of `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md` only headings, 2.1, 2.4, 2.10.

## Costs

Subscription route, would-have-cost at API rates: builds $15.38, attacks $7.02, fix pass 1 $9.07, proof $1.80, gate fix $1.01 = **$34.28**, 14 agents. API credits unchanged, $4.00 available.

## Waiting on the owner (asked, not answered)

1. Yes to land the three inert pieces (practice library, CD-17, LL-13) from land-s90, as one commit without the random-sampler files.
2. Yes to send the random-sampler change to Beta (new relay thread, one round) before it lands.
3. Discovery boundary: lead's position `[0, 4402)` only.
4. Run 1: first thing 2026-12-04, on his go, after he powers the GPU supplies.

## Next

1. On yes 1: split land-s90 (three pieces without the six... note: the random sampler's three `window_optimizer*` files, `utils/step1_sampler.py`, its test and report stay out); to-do rows (CD-17 LANDED, sampler-label row, item 6 and item 8 rows); post the commit and dual-push commands; Beta after-commit notice.
2. On yes 2: relay request for the random sampler.
3. Main integration plan for LL-12 and LL-14.
4. After landing: delete the s90 worktrees and `/mnt/scratch/s90p`, `/mnt/scratch/s90g` trees, keep logs and reports.
