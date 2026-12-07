# Item 7 Lane 1: amendments to the build brief (s99f3, 2026-12-04)

The amended document is `docs/drafts/item7_v1/BUILD_BRIEF_ITEM7_LANE1_20261201.md` (sha256 3897b100…, the same
bytes as s97a's port, section 7). **The brief itself is not edited.** This file records where the code that lands
differs from the brief, and why. Where this file and the brief disagree, this file governs for Lane 1 v1. The
owner can overrule any line.

Source of each departure: s97a's port report `READY_ITEM7_PORT_20261204.md` §5 (D1-D14) and §4.3 (F1-F6). Fix
report: `docs/drafts/item7_v1/READY_ITEM7_FIX_20261204.md`.

## Prior record

- Searches run, and their scope, are in the Prior record section of `READY_ITEM7_FIX_20261204.md`. That section
  covers this file too.
- Documents that decide the subject:
  - the brief;
  - `PLAN_ITEM7_v3_20261201.md`;
  - s97a's port report §5;
  - `docs/TODO_CONSOLIDATED.md:76`, the item 7 row. It records the release rule as NOT RULED.
- Labels:
  - A1 to A11: ALREADY RECORDED as recommendations in port §5. This file carries them out.
  - A12 and A13: CHANGES A RULING? No. They implement the brief's shape as the default and leave the owner's open
    question open.
  - A14 to A20: NEW. They are lead decisions of s99f2, recorded in `.proof/briefs/COMMON.md`, which is not landed,
    so this file is their tracked record.
- Not searched: the host, ser8 archives, the private repository, and project files outside the repository.

## Accepted departures of U2 (port §5)

| # | Brief | Amended to | Why |
|---|---|---|---|
| A1 (D1) | Grader output in `tries/<s>/<i>/grade/<arm>/origin_<j>/`, `grader.log` beside it (`:252`) | Output goes in `…/origin_<j>/out/`, with the log and inputs one level up | The grader refuses an existing out-dir. Port §5 cites `e2e_grader.py:1029`, UNVERIFIED by this pass |
| A2 (D3) | No calibration path in GatePaths (`:104-118`) | `<state_root>/calibration/`: write-once records in `records/<sha>.json` (mode 0444) and every run appended to `calibration/runs.jsonl` (s99f F-7). CLI `--calibrate` | Calibration must be traceable and must not be overwritten |
| A3 (D4) | `.gitignore`: two lines (`:300`) | Three lines plus a comment, with `!configs/walk_forward_gate.json` added | `*.json` is ignored at `.gitignore:41`. Without the extra line the gate config would be untracked |
| A4 (D5) | wf flag names defined by U1 (§2.2) | The flag names and the result file name are config values in `wf{}`: `--arms-file`, `--gate-declaration`, `ARMS_RESULT.json`. The arms-file body is `tfm.gate.arms_file.v1`; the driver maps it to `tfm.wf_arms.v1` | No hardcoding (CLAUDE.md rule 4). The real driver now runs a gate-written body end to end (fix report, DRIVER) |
| A5 (D6) | `REQUEST_SEEN.class` from a fixed enum (`:145`) | Adds the class `REPLAY` for uncounted cycles, and the fields `kind`, `path`, `created_at` | The new class and fields only add to the record |
| A6 (D8) | `test_supermartingale` as a pass_test (`:315-316`) | The supermartingale replaces the paired leg only. The chance leg stays exact binomial (plan v3 Q1.D). Under `block_signflip` the chance leg is the sign flip AND the exact binomial (`p_chance` = the larger of the two), so its size is at most node alpha at every geometry (s99f ST-1) | Keeps the chance leg's error rate at or below node alpha |
| A7 (D9) | Six public functions (§2.4, `:216-221`) | More public functions. The six frozen signatures are unchanged | The extra functions do not change the frozen interface |
| A8 (D10) | Config keys (§4) | Adds `incumbent_defaults`, `block_signflip_max_blocks`, `calibration_seed`, `calibration_real_arm_pools`, `intake_counted_labels`, `consumer{}`, `inspected_seed`, `wf{}`, `grader{}`, `lock_timeout_s`, `forbidden_child_tokens`, and from s99f: `journal_verdict_shape`, `child_env_strip_prefixes`, `reservation.verified_prefixes`, `reservation.gate_try_purposes`, `slices.<s>.dates` | Every value the code reads is config. `intake_counted_labels: []` means no cycle counts until Lane 3 |
| A9 (D11) | No challenger shape | `tfm.gate.challenger.v1 {case, slice, changes}` | A shape that later lanes and tests can write to |
| A10 | `wf.base_args` (§4) | The committed value names the geometry only: `["--block-length", "600"]`. This is PLAN_ITEM7_v3 :126, "Block length default 600 … slice A has 8 origins". No dataset is named, so a try refuses WF_ARGS_INCOMPLETE until the owner names the run settings. The gate pins `--range-start/--range-end` (the try's span), `--gate-primary-k`, `--arms-distinct-k-rule exact` (plan v3 :275) and `--block-cut date` after base_args. A base_args value that differs from a pinned one refuses | The geometry is declared before a try. A real try needs a declared geometry, or it refuses GEOMETRY_REFUSED |
| A11 | The declaration body | It carries U3's input contract: `incumbent.settings_sha256`, `challenger.settings`, `allowlist`, `consumer.workspace`, `consumer.loop_identity`, `consumer.survivor_npz_sha256`, `pass_test`, `geometry` (cuts and block lengths). `step2_config` = `{config_sha256, pin_sha256}` | U2's output must match U3's input, or a real PASS never reaches INTENT |

## Release rule: brief shape by default, U2's shape as a config value (D2, D7; owner question P1)

| # | Brief | Amended to |
|---|---|---|
| A12 (D2) | `TRY_ENDED.verdict` is PASS, FAIL, INSUFFICIENT or ERROR, with a separate `published` field, PASS or CONTINUE (`:143`) | The default is the brief's shape: `journal_verdict_shape: "brief"`, which is committed. U2's build stays reachable as `"continue_only_masked"`: the journal verdict is masked to CONTINUE. Under "brief" the CLI exits 3 on any ERROR |
| A13 (D7) | ENTITLEMENT fields (`:147`) | Under "brief", the ENTITLEMENT follows `:147`. Under "continue_only_masked", any case-R non-PASS sets `state: off`, which is U2's rule |

The release rule is NOT RULED (`docs/TODO_CONSOLIDATED.md:76`). The owner's question is in the fix report.

## Lead decisions of s99f2 (recorded here as amendments)

| # | Brief | Amended to |
|---|---|---|
| A14 (D-STATE; attack R-4, R-5) | `state_root: null` falls back to `<repo>/gate_state` | Null, empty or relative refuses STATE_ROOT_UNSET for every writer: serve, --test, --calibrate, --stop, apply, rollback, restore-active and cancel-intent. Readers resolve through `agents.walk_forward_gate_io.gate_paths` / `gate_paths_if_set`; None means no gate_try can be verified. The owner sets one absolute state root on the box |
| A15 (D-GATETRY; attack R-1, R-2, R-3) | `gate_try` names a declaration file (§2.3) | A gate_try opens the active slice only if all four hold: the journal, read with the verified-chain reader, holds a TRY_DECLARED with that slice, try index and declaration sha256; no TRY_ENDED for that try follows it; the range lies inside the declared span; and the purpose is listed in `reservation.gate_try_purposes`. If the key is missing, no purpose is admitted. Committed list: `gate_try`, `wf_arms`, `step3_label_block`. The last is needed because brief §3.4 lists the Step 3 label block as an entry point, and every try's per-origin label block lies in A |
| A16 (D-ALIAS, D13; F2) | `:73`: U1's names govern, U4 adds the alias | `agents/walk_forward_gate.py` provides `check_reservation(dataset_path, dataset_sha256, ranges, purpose)` and `search_input_horizon(npz_path, generation_digest, dataset_sha256)` (U1 READY §C). These are thin aliases over `utils.gate_reservation.check_range` and `utils.search_horizon`. The alias also refuses a cross-check disagreement (R-9). The gate passes its try to its own wf child only through the environment variable `WF_GATE_HOOK_CONTEXT`, which is stripped from every other child |
| A17 (D-STOP, D14; F3, F-1, F-2) | `:257` gives only the stop set-line fields | There is one STOP reader, U3's `stop_intervals` / `stopped_at`. A STOP file with no history line is a stop that starts at its time. A SET line with no file and no CLEAR is a present stop (fail closed) |
| A18 (D-LOCK; F4) | — | A second take of `instance_lock` in the same process raises `LOCK_REENTRY` (U3). U2's test expects that |
| A19 (D12) | — | `--calibrate` with no `--blocks` takes the geometry that a try on the active slice would declare (from `wf.base_args`), or it refuses. No literal block list |
| A20 (F5) | `check_range(..., dataset_path=None)` (`:174`); journal common fields include `schema` (`:138`) | With no dataset named, the range is checked only against the slices' index spans, and the record says `checked_against: reserved_geometry_only`. `journal_append` accepts a caller `schema` only when it equals `tfm.gate.journal.v1`, and still refuses `seq`, `time_utc` and `prev_sha256` |
| A21 (F1, L-8) | The reservation admits the reserved dataset, a copy, or an append | It also admits a strict prefix, but only if both hold: its n-row (date, session) key map equals the first n reserved keys, verified through `reservation.verified_prefixes` (bound by `of_dataset_sha256`) or the sha-verified reserved file; and its offsets stay valid, so every block is still range-checked. A dataset whose dates are all outside the slices is admitted only under the config value `reservation_foreign_dataset: admit_disjoint_dates`, which is committed. The code default is to refuse. Dates are parsed strictly as ISO dates (F-5) |
| A22 (P-3a, P-3b) | active.json is "the one generation reference" (§4.2) | active.json must hash to the last COMMITTED or ROLLBACK_COMMITTED `active_sha256`. Otherwise it refuses ACTIVE_MISMATCH, ACTIVE_MISSING or ACTIVE_UNBOUND, and U2's `incumbent_settings` reads it only through that check. Repair is the owner command `--restore-active --reason`, which is journaled |
| A23 (P-6) | — | Owner command `--cancel-intent <decision_id> --reason` cancels a queued INTENT. A rollback cancels a queued non-rollback INTENT, with a journal line |
| A24 (G24, `:155`) | ROLLBACK lines carry `rolls_back` | Every line of a rollback chain carries `rolls_back`: STAGING_CLAIM, STAGED, COMMITTED, CONFIRMED, ROLLBACK_STAGED and ROLLBACK_COMMITTED |
| A25 (G18) | INSUFFICIENT when graded draws < n_min (`:143`) | A span that cannot reach n_min, or a geometry under which no outcome can PASS, is refused NO_POSSIBLE_PASS before a try is charged (attack ST-2). INSUFFICIENT stays reachable when abstentions leave fewer than n_min graded draws. The declared-geometry check applies to PASS and FAIL only |
