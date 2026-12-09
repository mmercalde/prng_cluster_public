# Observation Console O2 - coordinated implementation plan (v1, 2026-12-08)

Owner of this plan: Team Alpha (Claude, lead/orchestrator). Owner decisions: Michael. Reviews: Team Beta.
Status: owner go 2026-12-08 17:26 ("get that in the master todo ... start composing").

## Prior record

Searches run (main `1b33964`): `grep -n` of `docs/TODO_CONSOLIDATED.md` for B110-B118, B126; `docs/research/console/*`;
`observation_console/serve.py` (outline, `PANELS` :49-83), `observation_console/fixtures/SYNTHETIC_q2_model_diagnostics.json`;
`training_diagnostics.py` (`get_report` :499-535, `save_bound` :687); `/home/michael/tfm_inbox/s154a_MISSING_MEASUREMENTS.md`
(eleven-experiment inventory, s154c, not on main).

| Item | Label | Source |
|---|---|---|
| O2 historical observation and replay | ALREADY RECORDED | B111 (`TODO_CONSOLIDATED.md:295`) |
| Expanded vision (architecture view, three modes, eleven experiments) | ALREADY RECORDED | B126; Beta notes in `docs/research/console/` |
| Illustrated O2 design and acceptance O2-A..O2-I | ALREADY RECORDED | `docs/research/console/o2_design_20261208/` (`1b33964`) |
| O1 courtesy review (no objection; integrity and historical-vs-stale notes) | ALREADY RECORDED | project doc `BETA_REVIEW_CONSOLE_O1_391b6c8_20261208.md` |
| Live observation O3, overhead O4 | ALREADY RECORDED | B112, B113 (later; not built here) |
| Pool probability and calibration | ALREADY RECORDED | B118 (not shortcut by the UI) |
| SER8 holds a small observation cache, not a backup copy | NEW (reconciliation, section 2) | owner 16:44-16:45 Drive ruling vs addendum 3.1 step 2 |
| Builder/reviewer split (Gemini builds, Codex reviews as Beta) | NEW (reconciliation, section 3) | owner 2026-12-07 14:14 and 19:21 (Gemini builds); `docs/exchange/RELAY_PROTOCOL.md:11` (Beta = Codex) |

Not searched: SER8 archives, the private repository, project files outside the repo.

## 1. Master design and references (authoritative, on main)

- `docs/research/console/TFM_SCIENTIFIC_OBSERVATION_CONSOLE_PROPOSAL_v1_0.md` - original proposal (O0-O4).
- `docs/research/console/BETA_NOTE_CONSOLE_VISION_AND_STEP5_FOLLOWUP_20261208.md` - expanded vision.
- `docs/research/console/BETA_NOTE_STEP5_REPLICATE_FINDINGS_20261208.md` - the eleven experiments.
- `docs/research/console/o2_design_20261208/` - O2 addendum v1.0 and `01_effective_architecture.png`,
  `02_historical_replay.png`, `03_telemetry_boundary.png`.
- O1 as built: `observation_console/` (`391b6c8`), 57 tests.
- This plan and `O2_OBSERVATION_CONTRACT_v1.md` (same folder) bind all agents.

The whole vision is kept. What is not built in O2 is listed in section 6 with its phase, not dropped.

## 2. Architecture (telemetry first)

```
VM101 (originals of the eleven, read-only)
  -> EXTRACTOR (offline, trusted; the only code that opens checkpoints; torch.load(weights_only=True))
  -> observation records (JSON, contract v1) + cache manifest (sha256 per record)
  -> copy to SER8 ~/tfm_observation_cache/ (rsync, then sha256 check on SER8)
SER8: serve.py (stdlib, 127.0.0.1) reads ONLY the SER8 cache -> browser (read-only)
```

Reconciliation with the owner's 16:44 ruling ("Google Drive is the backup place"): SER8 gets the
extracted observation records (small JSON, kilobytes to a few MB), not a copy of the 25 GB experiments.
The cache is a working input for the console, not a backup, and it is rebuilt from VM101 by one command.
Beta's addendum 3.1 step 2 ("copy permitted, closed artifacts to SER8") is met by copying the records.

Boundaries (addendum 3.2, figure 3): no reverse control channel, no browser polling of GPUs, no reads of
active production databases, no checkpoint loading per browser request, no new training instrumentation,
no GPU job, no training. A powered-off fleet and an unreachable VM101 do not stop the SER8 view (O2-G).

## 3. Agents, lanes and file ownership

| Who | Role |
|---|---|
| Claude (lead) | Plan, contract, launches, checks every agent result, fresh-copy proof, land staging, progress record |
| Gemini, lane T (telemetry) | Builds the extractor, SER8 copy/verify, serve.py historical source |
| Gemini, lane V (visualization) | Builds the browser views from contract sample records |
| Claude attack agent (per build) | Did not write the code; only job is to break it |
| Codex = Team Beta | Independent review through `scripts/beta_relay.py`. Codex does not build here, so the reviewer never reviews its own code |
| Michael | Yes to this plan; `land` for each landing |

Why not Codex for the backend: Beta is Codex (`RELAY_PROTOCOL.md:11`). A Codex-built backend reviewed by
Codex is not an independent review. If the owner prefers Codex to build lane T anyway, the review of lane T
moves to Gemini (relay) plus the Claude attack agent; say so and the plan swaps.

File ownership (no file has two owners; a lane that needs a change outside its files asks the lead):

| Lane | Owns (may create/edit) | Reads only |
|---|---|---|
| T | `observation_console/ingest/**` (new), `observation_console/serve.py`, `tests/test_console_o2_ingest*.py`, `tests/test_console_o2_serve*.py` | contract, the eleven (read-only), manifests |
| V | `observation_console/static/**`, `observation_console/fixtures/o2_samples/**` (SAMPLE records written to the contract), `tests/test_console_o2_view*.py` | contract |
| Lead | `docs/research/console/O2_*`, `docs/TODO_CONSOLIDATED.md` (through a docs agent) | everything |

Each agent runs in its own throwaway clone of main (api-agent worktree). No branches. Lanes T and V run
at the same time; neither waits for the other because both build against the contract and its samples.

## 4. Work items, dependencies and order

| ID | Item | Lane | Depends on | Phase |
|---|---|---|---|---|
| C1 | Observation contract v1 (lead) + SAMPLE records written to it by lane V first (one NN, one CatBoost, one PRE mismatch, one missing/invalid) | Lead, V | this plan | now |
| T1 | Extractor for the eleven: identity, provenance, selected/configured/effective/retained settings per family, NN topology from checkpoint tensor shapes, available Chapter 14 measurements with scope, missing/inapplicable reasons | T | C1 | O2 first |
| T2 | SER8 cache: copy + sha256 verify script; cache manifest | T | T1 | O2 first |
| T3 | serve.py historical source: reads the SER8 cache only; hash mismatch excludes the record (O2-D); "historical" not "stale" (finding 3); inapplicable vs not recorded vs invalid (finding 4); synthetic panels unchanged | T | C1 | O2 first |
| V1 | Q2 real-data view: identity, provenance line, settings table (selected / configured / effective / retained), measurement states in words | V | C1 | O2 first |
| V2 | Effective Neural Architecture snapshot: true widths as numbers, compact schematic, layer inspector (width, linear params incl. bias, activation/norm from config, availability rows of figure 1) | V | C1 | O2 |
| V3 | Comparison: two experiments side by side, separate identities and units (O2-F) | V | V2 | O2 |
| V4 | Recorded replay: play/pause/seek over recorded samples only; gaps shown as gaps (O2-E) | V | V3 | O2 |
| L1 | Live observation | - | B112 | O3, not built |

TELEMETRY FIRST: T1-T3 and V1 make milestone M1 (genuine data on SER8). V2-V4 never hold M1 back; if
they are not ready, M1 lands without them.

Milestones and landings:
- M0: this plan + contract + samples (docs land).
- M1: T1+T2+T3+V1 - one real experiment, then all eleven, visible on SER8 (O2-A, O2-C, O2-D, O2-G).
- M2: V2 (O2-B). M3: V3+V4 (O2-E, O2-F). Each milestone is one land.

## 5. Acceptance (Beta's O2-A..O2-I, assigned)

| ID | Evidence | Lane | Milestone |
|---|---|---|---|
| O2-A | One genuine completed experiment on SER8 with verified provenance and authentic Q2 data | T+V | M1 |
| O2-B | Identity and topology match the checkpoint; PRE CatBoost shows selected vs built (200/8) mismatch | T+V | M1 data, M2 view |
| O2-C | Missing, inapplicable, invalid, synthetic, historical, live never conflated | T+V | M1 |
| O2-D | Hash or identity mismatch excludes data from trusted views; no silent substitution | T | M1 |
| O2-E | Replay shows recorded measurements only | V | M3 |
| O2-F | Comparison keeps identities, definitions, units separate | V | M3 |
| O2-G | Works with VM101 and fleet unreachable; no live DB or device reads | T | M1 |
| O2-H | No calibrated probability without B118 evidence; no production candidate detail served | T+V | every land |
| O2-I | Bounded storage and browser use; malformed input fails locally | T+V | every land |

Known limit, stated up front (s154c inventory): the eleven recorded only the last 10 rounds/epochs of
training history (`training_diagnostics.py:517`), no Optuna learning curves, no gradient or activation
history except where the full diagnostics level ran, and a Chapter 14 health-check file only for
run06r2c. Replay (V4) will be short and will show those gaps as gaps. Capturing more is a separate owner
decision (Beta: no new instrumentation is authorized by the addendum).

## 6. Kept for later phases (whole vision preserved)

Weight histograms per layer (safe offline extraction; O2 stretch), weight evolution (needs snapshots
that do not exist), gradient/activation inspection (needs recorded telemetry), residual paths, multiple
heads and JEPA components (when those models exist), live updates (O3, B112), transport and overhead
(O4, B113), calibrated pool probability (B118).

## 7. Review and landing procedure (each milestone)

1. Gemini build in its own worktree; report with file:line before/after and its suite summary.
2. Lead reads the report and checks the diff and tests.
3. Claude attack agent (fresh, did not build) tries to break it; fixes go back to the builder.
4. Lead fresh-copy proof: full console suite list once, two clones side by side.
5. Team Beta review through `scripts/beta_relay.py` (console = after-commit class, as O1; the lead may ask before).
6. Lead stages; owner types `land`. No land while a Beta relay runs.

Every launch carries `--max-turns` and `--cap`; any agent over about 60 minutes is reported to the owner.

## 8. Progress and review record

`docs/research/console/O2_PROGRESS.md`: one row per item (ID, agent run id, status, report path, attack
result, Beta result, land commit). Updated by the lead at each step; lands with each milestone.
