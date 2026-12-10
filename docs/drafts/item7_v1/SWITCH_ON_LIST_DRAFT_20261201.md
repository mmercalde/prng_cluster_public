# DRAFT: switch-on list for the learning loop at HEAD `62b3ad7` (2026-12-01)

Team Alpha agent, read-only. No GPU, no ssh, no network, no draw value read or printed. Every line
reference is at `62b3ad7` in this worktree unless it names another path. Draft for the owner. It
changes nothing.

## Prior record

**Searches run** (worktree at `62b3ad7`; `/bin/grep`, so `.json` files are included):

- `/bin/grep -rliE "switch-on|switch on list|activation order|turn(ing)? on .*(switch|flag)|default-off"`
  over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
  docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/ docs/drafts/item6_v1`.
  Hits: TODO, the item 6 plan v4, five exchange files (CH14-DIAG R1, ITEM6-PLAN R3, ITEM4C R1, W2-HOOK R2,
  ITEM4-STEP2 R2, BENCHING-SWITCH R1) and three mutant logs. None of them is a switch-on list.
- `/bin/grep -nE "add_argument"` over `agents/watcher_agent.py`, `agents/watcher_loop.py`,
  `agents/watcher_regime_step0.py`, `chapter_13_orchestrator.py`, `chapter_13_triggers.py`,
  `prediction_generator.py`, `meta_prediction_optimizer_anti_overfit.py`, `generate_step3_scoring_jobs.py`,
  `selfplay_orchestrator.py`, `scripts/stage_release.py`, `scripts/make_loop_workspace.py`.
- Switch-like keys in all seven `agent_manifests/*.json`, plus `watcher_policies.json`,
  `configs/selfplay_config.json` and `prediction_generator_config.json`. Readers of each policy key in
  tracked `.py` files outside `tests/`.
- `docs/TODO_CONSOLIDATED.md` §0 (lines 16-61) and §3(b) rows 182-183. Item 6 plan v4 §7 and §9.
  `docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md` §5. The READY files of item 6 lanes C, D and N.
- I read these owner rulings in the main tree's git-ignored `logs/e2e_session/`:
  `OWNER_RULING_no_manual_approval_20261130.txt`, `OWNER_RULING_next_work_20261126.txt:8-13` and
  `OWNER_RULING_item6_no_beta_r2_20261201.txt`.

**Documents that already decide or schedule this subject:**

- `docs/TODO_CONSOLIDATED.md:23`: "No item below has had a live counted run on the fleet."
- TODO rows `:39` (item 4), `:42` (grading link), `:43` (K1/K2/K5), `:44-52` (items due before activation),
  `:53-54` (item 6 and its follow-ups) and `:55` (item 7, NOT BUILT).
- `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md` §7 (`:757-773`): P1-P7, the preconditions of a counted route.
  §9 (`:799`): Q9 = pinned histories.
- `docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md` §5 (`:191-203`): what 6-P2 must supply before
  any real draw goes through K3.
- `OWNER_RULING_no_manual_approval_20261130.txt` items 1-3: the gate approves; requests are record-only;
  BOOTSTRAP ends at 30 counted grades, built with item 7. [SUPERSEDED 2026-12-10 (owner): no BOOTSTRAP stage was built, and the owner removed the 30-grade exit on 2026-12-01; `docs/drafts/governance_stages_20261210/RESEARCH_s185a.md`.]

**Labels:**

- The switch inventory as one list: NEW. Each switch is ALREADY RECORDED in the row cited next to it.
- The ordering proposal: NEW.
- Finding F-1 (`--regime-step0` is not on WATCHER's command line): ALREADY RECORDED as NOT_BUILT
  (`tests/test_loop_entry_replay.py:648-649`; lane C READY `:40`). It is a status, not a finding.
- Finding F-2 (the CLI default of `--loop-histories` is `step1`, but owner Q9 says pinned): NEW as an
  operator note. The owner's answer itself is ALREADY RECORDED (plan v4 `:799`).
- Finding F-3 (the loop runs on replay workspaces only): ALREADY RECORDED (plan v4 §7 `:759`;
  K3 READY `:228`).
- Nothing here CHANGES A RULING.

**Not searched:** see the last section.

## 1. The short answer

Every learning-loop switch that can be turned on today runs the loop on a **replay workspace**. None of
them runs it on live draws.

- The loop refuses any workspace whose marker is not `mode: "replay"`
  (`agents/watcher_loop.py:281-282`, "v1 runs replay only"). That check is in the code. No switch lifts it.
- K3 stage/release refuses a real stream (`scripts/stage_release.py:34-36`, `:95-123`, `:227`, "the real
  fetcher is 6-P2").

So "predict, seal, grade on live draws" needs **builds** before any switch matters (§4, stage 2). What can be
switched on now is the same cycle run on back draws in a replay workspace, labelled `DEVELOPMENT_DATA`
(`agents/watcher_loop.py:112`, `:1450`).

## 2. The switch list

Key: **Def** = default at HEAD. **Real draws?** = has it ever run on real draws, with the record that says so.

### 2.1 Item 6 loop (WATCHER `--loop*`)

| Switch | Where | Def | What on does | Needs first | Real draws? |
|---|---|---|---|---|---|
| `--loop` | `agents/watcher_loop.py:1864` | off | Runs one cycle per newly published draw: Step 6 predicts and seals, then Chapter 13 grades. v1 allows only steps 3, 5 and 6 (`:60`). | A workspace made by `scripts/make_loop_workspace.py create` (`:274-282`) with a non-empty `execution_set_nodes` (`:291-306`). A training checkpoint imported (`:828`, `NO_TRAINING_CHECKPOINT`). `--loop-primary-k` (`:1902-1903`). The workspace's Step 5 manifest declares `diagnostics_level` (`:313-322`), and its Step 1 manifest declares `execution_set_nodes` (`:328-342`). Chapter 13 must have `--result-json` and `--loop-cycle-id` (`:1663`). | No. Lane D used synthetic draws only (`READY_ITEM6_LANE_D_20261130.md:6`); TODO `:23`. |
| `--loop-primary-k` | `:1872` | none (required) | The declared primary pool size that is counted. | Owner's declaration (plan v4 P7, `:773`). | No |
| `--loop-seal-k` | `:1873` | none | Seals one record per k. Each k must be in [1, pool_size] and must include the primary k (`:698-708`). | P7 target list | No |
| `--loop-histories` | `:1875` | `step1` | `pinned`: the histories come from the pinned version's rows (`:1074-1081`). | **F-2:** the owner answered Q9 with "pinned histories" (plan v4 `:799`). The CLI default is `step1`, so the operator must pass `pinned`. | No |
| `--loop-max-cycles` | `:1866` | 1 | More than one cycle per launch. | One clean cycle first | No |
| `--loop-poll-seconds` | `:1867` | 0 (exit when there is no new draw) | Above 0, the loop waits for the next draw. This is the continuous mode. | Stage 2 (§4); a replay has no live publisher | No |
| `--loop-replay-approval-fixture`, `--approve-loop`, `--reject-loop` | `:1876-1879` | off | Test hook and emergency override only (owner, `OWNER_RULING_no_manual_approval_20261130.txt:2`). | **Leave off.** | n/a |
| `DEVELOPMENT_DATA` label to counted | the label is at `:112`, `:1450` | always `DEVELOPMENT_DATA` | Would let grades count. | **NOT BUILT** ("an owner switch (not built)", plan v4 `:775`). | n/a |

### 2.2 Step 0 (TRSE) switches

| Switch | Where | Def | What on does | Needs first | Real draws? |
|---|---|---|---|---|---|
| (a) `--regime-step0 off\|on` | `agents/watcher_regime_step0.py:35`, `:46-53` | off | On a regime (FULL_PIPELINE) route, puts Step 0 in front and forces it to recompute. | **F-1: not on WATCHER's command line.** `add_regime_step0_argument` and `plan_regime_steps` are called only from tests (grep: no caller under `agents/`). The entry test reports NOT_BUILT "until the regime route (item 7)" (`tests/test_loop_entry_replay.py:517-522`, `:648-649`). It needs the regime route (item 7) and the manifest key `force` (present, `agent_manifests/trse.json:19`). | No |
| `trse.json` `force` | `agent_manifests/trse.json:19` | false | Passes `--force` to `trse_step0.py`. | Used by (a) only | No |
| (b) `rule_a_cap` / `--rule-a-cap off` | `agent_manifests/window_optimizer.json:368-371`; default params `:291`; `window_optimizer.py:820`; `window_optimizer_bayesian.py:693-700` | null (= on, Rule A may cap the window at 32) | `off`: Rule A is not applied in either Step 1 path. The run records it. | It changes the S122 Rule A policy, so it is the owner's call (manifest text `:371`; TODO `:183`). It acts only on a Step 1 run, which loop v1 never starts. | No |

### 2.3 Step 2 settings reaching Steps 3 and 5 (item 4)

| Switch | Where | Def | What on does | Needs first | Real draws? |
|---|---|---|---|---|---|
| `--step2-apply on` (Step 3) | `run_step3_full_scoring.sh:139`, `:186-211`; `generate_step3_scoring_jobs.py:339`; manifest `agent_manifests/full_scoring.json:128` (null) | off | Step 3 scores with the tuned Step 2 settings and binds jobs and histories by hash (4b, 4c). | A Step 2 pin (`<config>.pin.json`). Steps 3 and 5 must be run together with the same setting. | No counted run (TODO `:23`). Non-counted runs on real survivors: UNVERIFIED. |
| `--step2-apply on` (Step 5) | `meta_prediction_optimizer_anti_overfit.py:3467`; `--step2-config` `:3478`; `--step3-binding` `:3481`; manifest `agent_manifests/reinforcement.json:199-201` (null) | off | Refuses rows not scored under the pinned Step 2 config and records the config identity. A failed compare-models child fails Step 5 (TODO `:40`). | The Step 3 run above. | Same as above |

Item 7's first acceptance case is Step 2 off versus on (TODO `:55`). The yardstick rule keeps the current
algorithm as the baseline. So the first loop run uses **off**, and on is the challenger.

### 2.4 Step 5 and Chapter 14

| Switch | Where | Def | What on does | Needs first | Real draws? |
|---|---|---|---|---|---|
| `diagnostics_level full` | CLI `meta_prediction_optimizer_anti_overfit.py:3393` (legacy); manifest `agent_manifests/reinforcement.json:123-130`, `:202` (`full`); loop `agents/watcher_loop.py:69`, `:1497` | CLI legacy; WATCHER/manifest full | Fuller Chapter 14 report. Training is the same at every level. | `enable_diagnostics` true (manifest default params `:188`, true). No action needed: the loop and the manifest already set full. | No |
| `--record-training-input` | `meta_prediction_optimizer_anti_overfit.py:3474` | **on** already | Records the training file's sha256 so W2 can bind it | none | n/a |
| `benching` | `watcher_policies.json:168`; read at `meta_prediction_optimizer_anti_overfit.py:174` | off | Would skip a model type after repeated critical results. | **Leave off.** Owner ruling 2026-11-24: no model family is dropped (CLAUDE.md "learning loop" item 3). | n/a |
| `why_report_auto` | `watcher_policies.json:171`; `why_report_auto.py:10-12`; hook `agents/watcher_agent.py:3515-3517` | off | After a normal end of `run_pipeline`, WATCHER starts the why-report on its own. | `why_report_wf_roots` must list at least one walk-forward root (`why_report_auto.py:11-12`; `watcher_policies.json:172` is `[]`). Whether loop cycles reach this hook: UNVERIFIED (the hook sits at the end of `run_pipeline`). | No ("Queue half waits for real why-reports", TODO `:35`) |

### 2.5 Step 6 seal and W2 (grading link)

| Switch | Where | Def | What on does | Needs first | Real draws? |
|---|---|---|---|---|---|
| `--seal-pool-ledger`, `--target-date`, `--target-session`, `--seal-k` | `prediction_generator.py:1379-1390`; manifest `agent_manifests/prediction.json:185-188` (null) | off (nothing written) | Seals the pool to an append-only ledger before the draw is known. | The loop passes all four itself (`agents/watcher_loop.py:1489-1494`) | No. Every live sealed grade stays `ERROR_SEAL_UNPROVEN` until K1 is called by an intake (TODO `:43`). |
| `--survivor-source scored`, `--survivors-scored` | `prediction_generator.py:1371-1378`; manifest `:189-190` | `intersection` | Step 6 uses Step 3's scored rows, bound by W2 to the training file. | The loop passes it (`agents/watcher_loop.py:1495`). Before counted W2 use: the same frozen bytes for Steps 5, 6 and the seal (TODO `:45`, plan v4 P3). | No |

### 2.6 Chapter 13 (grading, approval, audit-only)

| Switch | Where | Def | What on does | Needs first | Real draws? |
|---|---|---|---|---|---|
| `--pool-source sealed` (+ `--dataset-pointer`, `--sealed-arm`) | `chapter_13_orchestrator.py:1247-1257` | legacy | Grades the sealed ledger against the pointer | The loop passes it (`agents/watcher_loop.py:891-894`) | No (TODO `:23`) |
| K2 `--outcome-known-log`, `--sealed-ledger`, `--pool-grades` | `chapter_13_orchestrator.py:1258-1266` | grader defaults under `predictions/` | Binds the three paths to the stream | The loop passes all three (`agents/watcher_loop.py:894-896`). The crossed-path guard is in the loop entry (`:469-493`). | No |
| `--approval-requests audit_only` + `--audit-request-path` | `chapter_13_orchestrator.py:1269-1277`; checks `:1289-1298` | actionable | A retrain or regime request is written once as a record and can never be approved | The loop passes it when Chapter 13 has the flags (`agents/watcher_loop.py:899-901`). Owner Q12 = yes (`OWNER_RULING_no_manual_approval_20261130.txt:2`). | No |
| `--result-json`, `--loop-cycle-id` | `chapter_13_orchestrator.py:1278-1284` | off | Machine-readable result for the loop | The loop passes them (`:897-898`) | No |
| `--c13-model-loader canonical` | `chapter_13_orchestrator.py:1242-1246` | legacy | Root-cause analysis uses the Step 6 loader with the NN scaler | Optional. The loop does not pass it (`:889-902`). | UNVERIFIED |
| `watcher_policies.json` `approval_route` | `:198`; read at `chapter_13_orchestrator.py:495-505` | `orchestrator` | `watcher` routes accepted proposals to the WATCHER daemon for approval | Not needed by the loop | UNVERIFIED |
| `test_mode` + `auto_approve_in_test_mode` | `watcher_policies.json:7`, `:102`; read at `chapter_13_orchestrator.py:227`, `:492-499` | false, false | Auto-executes in test mode. With `synthetic_injection.enabled` (`:10`, true), it injects a synthetic seed. | **Leave off.** These are synthetic-test switches ("Production must be false", `:8`). The gate approves under item 7, not these. | n/a |
| `skip_escalation_in_test_mode` | `watcher_policies.json:103`; `chapter_13_acceptance.py:481-485` | false | Suppresses escalation in test mode | **Leave off** | n/a |
| `v1_approval_required.*` | `watcher_policies.json:57-64`; `chapter_13_orchestrator.py:508-512`; `chapter_13_diagnostics.py:886` | true | `retrain_execution: false` gives `auto_execute_disabled`, **not** auto-execution (`:513-514`). | No reason to change it for the loop | n/a |
| Audit-only triggers still reach the approval call outside the loop | TODO `:44` | n/a | n/a | Must close before the counted route uses the orchestrator (plan v4 P2) | n/a |

### 2.7 N1 WATCHER-applied record

| Switch | Where | Def | What on does | Needs first | Real draws? |
|---|---|---|---|---|---|
| `--applied-record on` | `agents/watcher_agent.py:4166`; dir `:4167` (`logs/watcher_applied`); lock timeout `:4168`; activation `:4213` | off | One line per setting WATCHER applies, to `watcher_applied_params.jsonl`. No draw value. The loop links the refs into `cycle.json` (`agents/watcher_loop.py:1364-1369`). | Nothing. Item 7 safeguard (c) also needs a durable rollback reference and launch-intent reconciliation (TODO `:54`). | No (lane N used synthetic values, `READY_ITEM6_LANE_N_20261130.md:5`) |

### 2.8 Outcome-known log and release (K1, K2, K3, K5)

| Piece | Where | Def | What on does | Needs first | Real draws? |
|---|---|---|---|---|---|
| K1 writer `append_outcome_known` | `pool_contract.py:510`; intake `:642-668`; allowed sources `:593` (`practice:` or `fetch:`) | not called by any live intake (TODO `:43`) | A known line, so the grader can prove the pool was sealed before the draw was known | For a real stream: a 6-P2 fetcher that calls it (`PLAN_OUTCOME_KNOWN_LOG:197-200`). The K1 fixes due before activation (TODO `:49`). | No |
| K5 known-time order check | in the grader (TODO `:43`) | active wherever sealed grading runs | A grade without proof of order is `ERROR_SEAL_UNPROVEN` | Key-shape fix before the known-log route is used (TODO `:50`) | No |
| K3 `scripts/stage_release.py --stage / --release` | `:465-473`; `--dry-run` is the default (`:20`) | dry-run | Stages a draw as the candidate. Releases it only after a known line, a grade against the candidate, and the delay. | **Practice only** (`:34-36`, `:95-123`, `:227`). Real draws need 6-P2: U0 `check_released`, the pointer-swap fix, the U3 writer, the U4 fetcher, and due-draw redaction (`PLAN_OUTCOME_KNOWN_LOG:197-202`). | No (synthetic, `READY_K3_20261130.md:5`) |
| K4 backfill floor, K6 practice stream | n/a | NOT BUILT (TODO `:43`, `:60`) | n/a | n/a | n/a |
| `.gitignore` for `predictions/outcome_known.jsonl` and its `.lock` | TODO `:52` | not added | n/a | Owner by hand | n/a |

### 2.9 Selfplay

| Switch | Where | Def | What on does | Needs first | Real draws? |
|---|---|---|---|---|---|
| `--dispatch-selfplay` (`--episodes`, default 5) | `agents/watcher_agent.py:4125-4128` | off | WATCHER starts the selfplay orchestrator | It reports and never changes the main code (CLAUDE.md "learning loop" item 7) | UNVERIFIED |
| `--policy-conditioned` | `selfplay_orchestrator.py:1790-1795` (CLI false); `configs/selfplay_config.json:9` (true) | config on | Policy-conditioned learning | n/a | UNVERIFIED |
| `--episode-record`, `--input-profile step5` | `selfplay_orchestrator.py:1817`, `:1822-1826` | not written; `selfplay` | Full episode record; Step 5's columns | n/a | UNVERIFIED |
| `watcher_policies.json` `selfplay.auto_promote` / `require_human_approval` | `:99-100` | false / true | **No tracked `.py` outside `tests/` reads either key** (grep). Changing them does nothing today. | Promotion belongs to the walk-forward gate (item 7, TODO `:55`) | n/a |
| `--dispatch-learning-loop [scope]` | `agents/watcher_agent.py:4129-4131` | off (scope `steps_3_5_6`) | The older learning-loop dispatch. It is separate from `--loop`. | Not needed for the item 6 loop | UNVERIFIED |

### 2.10 Not switches but needed: unbuilt pieces that block a live run

- Live workspace mode: the loop is replay only (`agents/watcher_loop.py:281`).
- The regime route (Steps 1-6 or 0-6) and BOOTSTRAP exit at 30 counted grades: item 7, NOT BUILT
  (TODO `:55`; `OWNER_RULING_no_manual_approval_20261130.txt:4`). [SUPERSEDED 2026-12-10 (owner): no BOOTSTRAP stage was built, and the owner removed the 30-grade exit on 2026-12-01; `docs/drafts/governance_stages_20261210/RESEARCH_s185a.md`.]
- The 6-P2 real fetcher and publication (`PLAN_OUTCOME_KNOWN_LOG:197-203`).
- The counted-label switch (plan v4 `:775`).
- Item 6 lane 3 (LL-12..14, CD-17) is not in plan v4. "Item 6 is not closed until lane 3 lands"
  (plan v4 `:789-792`). Whether it has landed since: UNVERIFIED. The TODO row `:53` says only "lane 3".

## 3. Pre-run decisions that belong to the owner

1. P6: yes to the first counted publication, and its start date (plan v4 `:772`; `OWNER_RULING_next_work_20261126.txt:12`).
2. P7: the target list, the primary pool size (`--loop-primary-k`), the seal list and the abstention rule (plan v4 `:773`).
3. Rule A cap: keep it on (the default) for the first run, unless the owner rules otherwise (TODO `:183`).
4. Whether v1 may run on one source for real draws (REV6 §14, `PLAN_OUTCOME_KNOWN_LOG:200-201`).

## 4. Proposed order (first real run: predict, seal, grade)

**Stage 1: switchable today, back draws, replay workspace, development data.** Each step turns on one
thing and checks it before the next.

1. Make the workspace with `scripts/make_loop_workspace.py create --manifest-fragments ... --execution-set-nodes localhost`.
   Import a checkpoint from one Step 3 and Step 5 run with `--step2-apply off` (the baseline). Do not
   touch `test_mode`, `auto_approve_in_test_mode`, `benching` or `rule_a_cap`.
2. Add `--applied-record on` (N1). It only records, and it gives the rollback reference item 7 needs.
3. Run `--loop --loop-primary-k <P7> --loop-seal-k <P7> --loop-histories pinned --loop-max-cycles 1`.
   The loop then passes the seal, `survivor-source scored`, `diagnostics_level full`, the K2 paths and
   Chapter 13 audit-only itself (§2.5, §2.6), so these need no separate switch. Check `cycle.json`:
   state `COMPLETE`, a seal reference, a grade line, label `DEVELOPMENT_DATA`.
4. Publish the next back draw (`make_loop_workspace.py publish --upto N+1`, which writes the K1 line), and
   raise `--loop-max-cycles`. Whether `publish --history` accepts the real history file as it stands:
   UNVERIFIED. It needs a list of `{date, session, draw}` (`scripts/make_loop_workspace.py` `_read_history`).
5. Optional: `why_report_auto on` with `why_report_wf_roots` set. Then `--dispatch-selfplay` as a separate
   reporting job.
6. Measure: hit rate of the primary k against `k/1000` over the replayed draws. This is one frozen pass
   (one checkpoint, no regime route). It is not a measurement of the loop.

**Stage 2: live draws. Builds needed before any switch helps, in dependency order:**

1. Close the pre-activation records: K1 writer fixes (TODO `:49`), K5 key shape (`:50`), audit-only
   triggers outside the loop (`:44`, P2), the same frozen bytes for Steps 5, 6 and the seal (`:45`, P3),
   and the atomic `.previous_diagnostics.json` (`:43`, P4).
2. 6-P2: the fetcher calls K1 (`source fetch:...`, `pool_contract.py:593`), plus U0, the pointer-swap fix,
   the U3 writer and redaction. K3 then grows to accept the real stream (`PLAN_OUTCOME_KNOWN_LOG:197-202`).
3. A live workspace mode for the loop (lifting `agents/watcher_loop.py:281` behind a default-off setting),
   and the counted-label switch (plan v4 `:775`).
4. The owner's P6 and P7 decisions. Then the order is the Stage 1 list, with `--loop-poll-seconds` above 0,
   and K3 `--stage` then `--release` around each grade.
5. Item 7 (the gate, BOOTSTRAP at 30) [SUPERSEDED 2026-12-10 (owner): no BOOTSTRAP stage was built, and the owner removed the 30-grade exit on 2026-12-01; `docs/drafts/governance_stages_20261210/RESEARCH_s185a.md`.]: then `--regime-step0` (once it is wired), `--step2-apply on` as the
   first challenger, and `rule_a_cap off` only by owner ruling.

## Not searched

- The host's live `watcher_policies.json`, any untracked config, and the live `predictions/` and
  `logs/watcher_applied/`. Whether a real sealed ledger or grade file exists on the box is UNVERIFIED.
- Owner ruling files other than the three named in the prior record. The ser8 archives, the private
  repository, and project documents that are not in the repository.
- `docs/drafts/` outside `item4_v1`, `item6_v1` and `grading_v1`.
- The selfplay run records (whether selfplay has trained on real survivors).
- Lane 3 status after `62b3ad7`.
- No code was run. Every "the loop passes X" claim comes from reading `agents/watcher_loop.py`, not from
  running it.
