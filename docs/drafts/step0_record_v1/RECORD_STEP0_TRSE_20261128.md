# Record: Step 0 (TRSE, regime segmentation) — prior record, Beta items, owner intent, code today

Team Alpha task agent, 2026-11-28. Read-only. Nothing was edited, committed, pushed or launched.
Worktree HEAD `33f21ea`. Main tree `~/distributed_prng_analysis` was read (also at `33f21ea`, plus
untracked Beta files) but not written. No GPU, rigs or ssh.

## Prior record

### Searches run
All from the worktree unless marked (main) = `/home/michael/distributed_prng_analysis`. `/bin/grep -I -i`
used throughout (the shell grep skips .json; memory note).

1. `grep -rIn -E "trse|step ?0\b|step_0|trse_context"` over `docs/exchange/from_beta`, `docs/exchange/LEDGER.md`,
   `docs/exchange/DEFERRED.md`, `docs/TB_RULING_*`, `docs/LEADS.md`, `docs/BACKLOG.md`,
   `docs/TODO_CONSOLIDATED.md`, `docs/*_AUDIT.md`.
2. `grep -rIl -E "trse|step 0|step-0|step0|regime"` over `docs/exchange/` in (main), which includes the
   untracked 2026-11-27/28 Beta reviews (X-SELFPLAY-NN R1–R3, X-STEP5-VMAP-GUARD R1–R2, X-NN-CARD-PACK R1).
3. `git diff docs/exchange` in (main) (LEDGER.md and DEFERRED.md are modified there) grepped for regime/trse/step 0.
4. `grep -E "segment|context\.json|stale context|window search|regime"` over those untracked Beta reviews.
5. `ls docs | grep -i -E "trse|step0|regime"`; `grep -l` over `docs/TB_*`, `docs/*BETA*`.
6. `grep -rlI "TRSE" docs` (60+ files; the ones that decide or record are read below).
7. `grep -n -i -E "regime|step 0|step0|trse|window search"` over (main) `logs/e2e_session/OWNER_*`.
8. `grep` over `docs/drafts/**` for trse / step 0.
9. `git log -- trse_step0.py agent_manifests/trse.json docs/TEAM_ALPHA_TRSE_FIX_PROPOSAL.md docs/TRSE_STEP0_AUDIT_v1.md`;
   `git log -i --grep=trse`; `git log -i --grep="step 0"`.
10. Code: `trse_step0.py`, `agent_manifests/trse.json`, `window_optimizer.py`, `window_optimizer_bayesian.py`,
    `window_optimizer_integration_final.py`, `agents/watcher_agent.py`, `chapter_13_triggers.py`,
    `chapter_13_orchestrator.py`, `watcher_policies.json`.

### Documents that decide, authorise, schedule or record Step 0

| Doc | Where | What it holds |
|---|---|---|
| `docs/TRSE_v1_15_SPEC.md` | `:59-61`, `:216-240`, `:314-328` | the design; Rules B/C text there is superseded (catalog `docs/PROJECT_FILE_CATALOG.md:355`) |
| `docs/TRSE_INTEGRATION_PLAN_S121.md` | §2C `:75-77`; §3 `:115` | passive design: "Step 1 reads `trse_context.json` on its own if present"; Steps 2–6 unchanged |
| `docs/SESSION_CHANGELOG_20260307_S122.md` | `:54-58` | Rule A active; **Rules B and C logged only "per TB + S121 shuffle test"**; `skip_on_fail` committed |
| `docs/TRSE_STEP0_AUDIT_v1.md` (2026-07-31, base `9933ba2`) | §0 `:12-29`; §8 F1–F6 `:285-421` | the audit; six findings |
| `docs/TEAM_ALPHA_TRSE_FIX_PROPOSAL.md` | `:1-5`; §3 `:75-156`; §5 `:158-167` | Alpha → Beta proposal, six rulings asked; "nothing has been implemented" |
| `docs/PROJECT_FILE_CATALOG.md` | `:259` | proposal status **AWAITING RULING**; `:910`, `:1045` Step 0 has no chapter |
| `docs/PIPELINE_BEHAVIOUR_MODEL.md` | §2 `:153-201` | Step 0 model; F1 "AWAITING RULING" at `:199-201` |
| `docs/CHAPTER_10_AUDIT.md` | `:110-111`, `:216-221`, `:335-336`, `:359` | F1/F3 "still open at a15b524"; skip policy kept |
| `docs/TODO_CONSOLIDATED.md` | `:56`, `:70`, `:141`, `:209`, `:216-217`, `:300` | no chapter; `logger` undefined; Rules B/C activation decision; `confirmed_windows` analysis (OWNER) |
| `docs/BACKLOG.md` | `:220-226` | reminder: `trse.json` untracked until `93918f5`; F6 spec "cited, unopened" |
| `docs/CLAUDE_CODE_REPORT_WATCHER_SAFETY_REPAIRS.md` | `:118`, `:198`, `:209` | R-1 keeps `skip_on_fail`; open item: stale context after failed Step 0 |
| `docs/CLAUDE_CODE_REPORT_WATCHER_FOLLOWUP_REPAIRS.md` | `:239` | same stale-context item carried |
| `docs/drafts/loop_v1/AUTONOMY_SWITCH_MAP_20261123.md` | `:97`, `:163`, `:262` (G16) | 3 TRSE manifest keys the script refuses, listed as owner item |
| `docs/drafts/loop_v1/SWITCH_CHECK_20261123.md` | `:884-888` | `window_size`, `stride`, `trse_context` flagged `MANIFEST_KEY_NOT_ACCEPTED` |
| `docs/drafts/anchor_v1/STATUS_AND_PLAN_ANCHOR.md` | `:250` | Rule A caps window max at 32 |
| `docs/drafts/miner_skip_switch_v1/PLAN_MULTITRIAL_SWITCHED_SEARCH.md` | `:82` | Rule A active in today's logs; sampled window `[6, 32]` |
| `docs/drafts/anchor_v1/RUNBOOK_RUN_I_20261123.md` | `:580`, `:583` | run I copied a 2026-07-31 `trse_context.json`; Step 1 wrote a confirmed window into it |
| (main) `logs/e2e_session/OWNER_GO_macro_one_card_timing_20261124.txt` | `:7`, `:9` | owner: regime change expected from the start (Step 0 TRSE) |
| (main) `logs/e2e_session/OWNER_DIRECTION_any_window_20261123.txt` | `:1` | owner: "The sieve and /or ml / watcher needs to be able to choose any window." |
| `CLAUDE.md` "The learning loop" | item 1, item 5 | owner intent (below) |

### Labels for what this record raises

| Item | Label |
|---|---|
| F1–F6 and the fix proposal | ALREADY RECORDED (`docs/TRSE_STEP0_AUDIT_v1.md` §8; `docs/TEAM_ALPHA_TRSE_FIX_PROPOSAL.md` §5) |
| Rules B/C disabled | ALREADY RECORDED, ruled (`docs/SESSION_CHANGELOG_20260307_S122.md:56`) |
| Stale context after failed Step 0 | ALREADY RECORDED (`docs/CLAUDE_CODE_REPORT_WATCHER_SAFETY_REPAIRS.md:209`) |
| No Step 0 chapter | ALREADY RECORDED (`docs/TODO_CONSOLIDATED.md:56`) |
| `logger` undefined in the write-back handler | ALREADY RECORDED (`docs/TODO_CONSOLIDATED.md:70`, `:209`); line has moved to `window_optimizer.py:1237` |
| Chapter 13 regime shift reruns Steps 1–6, not Step 0 (§C.5) | **NEW** as a written link, as far as these searches reach |
| Rule A's 32 cap vs the owner's "any window" direction (§C.6) | **NEW** as a written link; the cap itself is ALREADY RECORDED (`STATUS_AND_PLAN_ANCHOR.md:250`) |
| Any change to Rules B/C or `skip_on_fail` | would **CHANGE A RULING** (S122 `:56`; Plan §2C) — owner |

### Not searched
The host outside the two trees; ser8 archives; the private repository; project files not in the repository,
including `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md` (named in `CLAUDE.md`, not found under either
tree by `find -maxdepth 3`); chat with the owner; any Beta output not yet written to `docs/exchange/from_beta/`.
`watcher_decisions.jsonl` and run logs were not re-read (the audit's counts are quoted with its anchor).

---

## Headline (null first)

**I found no Beta finding about Step 0 dated after 2026-07-31.** Denominator: every file in
`docs/exchange/from_beta/` in both trees, incl. the six untracked 2026-11-27/28 reviews, plus LEDGER,
DEFERRED and `docs/TB_RULING_*`. The four from_beta hits on "regime"/"step 0" are side mentions (§A).
If Beta has raised something new about Step 0, it is not in the repo yet. **Ask the owner for the text or
the file.** [UNVERIFIED: what Beta raised.]

What the record does hold, all still open:

1. The **Alpha fix proposal for TRSE F1–F6 has been awaiting Beta's / the owner's ruling since 2026-08**
   (`docs/PROJECT_FILE_CATALOG.md:259`; `docs/PIPELINE_BEHAVIOUR_MODEL.md:199-201`). No Beta answer to it
   exists in `from_beta/`.
2. All three launch/lifecycle defects are **still in the code today** (§C).
3. Two links not written down anywhere I searched: Chapter 13's regime-shift rerun **skips Step 0**, and
   Rule A **caps the window at 32** from a context computed 2026-03-13, against the owner's "any window" ask.

---

## A. Beta items that touch Step 0 / TRSE

| # | Item | Anchor | Status | Status anchor |
|---|---|---|---|---|
| B1 | **Rules B and C must stay logged only** ("disabled per TB + S121 shuffle test"; skip range can't be read from draw values) | `docs/SESSION_CHANGELOG_20260307_S122.md:56`; code `window_optimizer_bayesian.py:649-652`; `trse_step0.py:487-489` | **closed — ruled, in force** | `docs/TRSE_STEP0_AUDIT_v1.md:200-217` |
| B2 | Rule A guardrail: confidence ≥ 0.70 ("TB guardrail", "TB approved, S121") | `window_optimizer_bayesian.py:647-648`, `:665` | **closed — ruled, in force** | same lines |
| B3 | `window_coherence_ceiling` / `window_confidence` reserved as "TB's forward hooks" (emitted null) | `TRSE_v1_15_SPEC.md:194` (cited at `docs/TRSE_STEP0_AUDIT_v1.md:144`, `:243`) | **deferred** (not built, by design) | `docs/TRSE_STEP0_AUDIT_v1.md:243` |
| B4 | Calibration probe output "Submit … to TB for review" | `trse_calibration_probe.py:540` (via audit `:114`, `:153`) | **open — no Beta reply found** | none in `from_beta/` |
| B5 | Fix proposal, six questions to Beta: F1 manifest vs script; F2 separate artifact vs internal timestamp; staleness guard warn vs fail-closed and what age; F4 as a blocker on skip-bound work; F6 wire or retire; F5 track manifest | `docs/TEAM_ALPHA_TRSE_FIX_PROPOSAL.md:158-167` | **open — AWAITING RULING**. F5 alone done: manifest tracked at `93918f5` | `docs/PROJECT_FILE_CATALOG.md:259`; `docs/PIPELINE_BEHAVIOUR_MODEL.md:201`; `git log` `93918f5` |
| B6 | X-RUN4-RANGE R1: "tension between a regime rerun and a globally advancing frontier was already recorded … not NEW" | `docs/exchange/from_beta/X-RUN4-RANGE_R1_BETA_REVIEW.md:22` | **superseded** by the Step-1 search record and rerun design (Beta: rerun supplied "without erasing history") | `docs/exchange/from_beta/X-STEP1-SEARCH_R1_BETA_REVIEW.md:53` |
| B7 | X-LL7-LL8 R1: regime-shift tiers share the by-name vector and scaler | `docs/exchange/from_beta/X-LL7-LL8_R1_BETA_REVIEW.md:44` | Chapter 13 regime-shift tiers, **not** Step 0. Closed with LL-7/8 | same file |
| B8 | X-LL6-BUNDLE R1 `:50`, X-MINER-SKIP-SWITCH-2 R3 `:72` | as named | keyword hits only; not about Step 0 | read at the line |
| B9 | TB S176–S179 KPI rulings name "regime shift" triggers | `docs/TB_RULING_S177_KPI_GOVERNANCE.md:215-217`; `docs/TB_RULING_S179_IMPLEMENTATION_AUTH.md:529` ("all performance/cadence/regime triggers audit_only") | **closed — ruled**; about Chapter 13 triggers, not TRSE | same lines |

Not Beta, but on the same subject and open: Alpha's WATCHER safety-repair open item "a failed Step 0 leaves a
stale `trse_context.json` that Step 1 reads … nothing deletes or quarantines it"
(`docs/CLAUDE_CODE_REPORT_WATCHER_SAFETY_REPAIRS.md:209`). `docs/TODO_CONSOLIDATED.md:216` (Rules B/C
activation, REVIEW) and `:217` (`confirmed_windows` analysis, OWNER) are open.

## B. Owner's recorded intent for Step 0 and regime change

1. `CLAUDE.md` "The learning loop" item 1: "**Sieve** (Step 1, with Step 0 regime context) keeps the survivors of a window."
2. Same, item 5: "When what was working stops working, that is the **regime change**, and the answer is a new
   window search (Steps 1-3), not more training on the old window." And: "Regime change is expected from the draw
   procedures" (`docs/reference/CA_DAILY_SLP_DRAW_PROCEDURES_20210609.pdf`; attack plan §A.4).
3. (main) `logs/e2e_session/OWNER_GO_macro_one_card_timing_20261124.txt:7` (verbatim): "we determined early on that
   due to dual prng's and two algorithms there would be a regime change in the data ( it's in the repo)". Lead's
   note `:9`: "in the repo, Step 0 TRSE … comparisons must run across regimes and periods as well as across splits."
4. (main) `logs/e2e_session/OWNER_DIRECTION_any_window_20261123.txt:1` (verbatim): "The sieve and /or ml / watcher
   needs to be able to choose any window. This needs addressed."
5. Design-time intent (not owner verbatim): Step 0 is optional and passive; absent context → Step 1 default bounds
   (`agent_manifests/trse.json:12-13`, `:25`; `docs/TRSE_INTEGRATION_PLAN_S121.md:77`).
6. No `OWNER_*` file mentions TRSE or Step 0 by name other than item 3 (search 7). The project doc
   `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md` holding link status is not in the repo (not searched).

## C. What the code does today (HEAD `33f21ea`)

**C.1 Inputs / outputs.** `trse_step0.py` flags: `--lottery-data` (default `daily3.json`), `--output`
(`trse_context.json`), `--k-clusters` (5), `--recommended-window-size` (8), `--force`, `--quiet`
(`trse_step0.py:811-816`). Writes `trse_context.json` via `save_context` `:795-800`, plain overwrite, no merge.
Version `1.15.1` (`:107`). Manifest: `required_inputs ["daily3.json"]`, `primary_output trse_context.json`,
`skip_on_fail: true` (`agent_manifests/trse.json:6-13`).

**C.2 Who reads `trse_context.json`.**
- `window_optimizer_bayesian.py:36-58` `_load_trse_context`: version guard (≥1.15) only, **no age guard**.
- `window_optimizer_bayesian.py:653-693`: if present → **Rule A**: when `regime_type == short_persistence`,
  confidence ≥ 0.70 and `regime_stable`, `bounds.max_window_size = max(min+1, min(32, max))` (`:666-675`).
  Rules B/C print only (`:681-691`). `recommended_window_size` read into `_rec_ws` (`:658`) and never used.
  If absent → "running Step 1 with default bounds" (`:693`).
- Same Rule A copied into the partition path `window_optimizer_integration_final.py:3002-3046`.
- Step 1 flag `--trse-context` default `trse_context.json`, "Pass empty string to disable" (`window_optimizer.py:1660-1663`);
  Step 1 manifest passes it (`agent_manifests/window_optimizer.json:262`).
- **Step 1 writes back** a `confirmed_windows` entry into the same file (`window_optimizer.py:1208-1237`). Nothing reads
  `confirmed_windows`. Its `except` calls `logger` (`:1237`), and `window_optimizer.py` defines no `logger`
  (grep `-w logger`: one hit, that line), so a failed write-back would raise NameError inside the except
  [UNVERIFIED by execution].

**Present vs absent, in one line:** present and Rule-A-true → Step 1's window ceiling is cut to 32; absent → the
ceiling is the configured max (50; `docs/drafts/anchor_v1/STATUS_AND_PLAN_ANCHOR.md:244`). Nothing else in
Steps 1–6 changes.

**C.3 Live context (main tree, read only).** Internal `timestamp 2026-03-13T12:10:27Z`, `trse_version 1.15.1`,
`regime_type short_persistence`, confidence `0.8275`, `regime_stable True`, `n_draws 18068`, 20 `confirmed_windows`
(last `2026-05-01T16:05:11`). File mtime 2026-07-31 18:56. So **Rule A is active** on every Step 1 run that sees this
file (also `PLAN_MULTITRIAL_SWITCHED_SEARCH.md:82`). `daily3.json` sha256 prefix `513648160d356617` equals the
current dataset version (`daily3_current.json`: 18,068 records, last draw 2026-02-26), so the context was built on
the same draws Step 1 uses now; it is old by calendar, not yet by data.

**C.4 WATCHER.** Step 0 is registered: `agents/watcher_agent.py:413`, `:424`, `:435`; timeout override `:3976`.
`run_pipeline(start_step=1, …)` (`:3036`) and `--start-step` default 1 (`:3846`) → a default run **never enters Step 0**.
Freshness = file mtime of output vs inputs (`:969-997`), so Step 1's write-back keeps Step 0 "fresh" (audit F2).
WATCHER passes every `default_params` key as a flag (`:2034-2040`); the manifest's `window_size`, `stride`,
`trse_context` are not flags of `trse_step0.py`. **Reproduced today** from `data/step0_record_scratch/`:
`trse_step0.py: error: unrecognized arguments: --window-size 400 --stride 50 --trse-context out.json`, EXIT=2,
no file written (audit F1, still true). A Step-0 failure takes the skip path even when a stale file validates
(`agents/watcher_agent.py:1115-1180`, R-1), so Step 1 then reads the old context.

**C.5 Chapter 13.** A regime shift (window decay ≥ 0.5 or survivor churn ≥ 0.4, or `REGIME_SHIFT_POSSIBLE`;
`chapter_13_triggers.py:290-318`; `watcher_policies.json:30-36`) maps to `FULL_PIPELINE = [1, 2, 3, 4, 5, 6]`
(`chapter_13_triggers.py:455`), run via `run_pipeline(min, max)` (`:612-616`). **Step 0 is not in the list.**
So the regime answer the owner names (new window search) runs on the old regime context. Per `TB_RULING_S179`
`:529` those triggers are audit-only today.

**C.6 Rule A vs "any window".** The 32 is a hard literal (`window_optimizer_bayesian.py:671`), not computed from the
regime (F6; the plan's `rec_ws * 4`). With today's context every search window is `[6, 32]`.

## D. Concerns turned into hit-rate questions (yardstick; no verdicts)

1. **Fact:** windows 33–50 have not been sampled in any Step 1 run that read this context. **Prediction:** if any
   window > 32 gives pools that beat `k/1000` on unseen draws, Rule A hides it. **Measurement:** walk-forward on back
   draws with `--trse-context ""` (baseline unchanged) vs default, same seeds/trials, compare pool hits per block.
2. **Fact:** after a regime shift Step 0 does not rerun. **Prediction:** a per-block TRSE context (computed only on
   draws before each block) would change Rule A's decision in some blocks; if those blocks' hit rates differ, Step 0
   context matters for the loop. **Measurement:** run `trse_step0.py --lottery-data <prefix file> --output data/...`
   per walk-forward block (CPU, ~5 s each per `agents/watcher_agent.py:3976`) and tabulate `regime_type` and conf per block.
3. Any fix (F1 manifest, F2 separate artifact, staleness guard, Step 0 in the regime rerun list, Rule A cap as a
   switch) should be a flag with the current behaviour as baseline, and needs the owner (B5 rulings are his/Beta's).

## E. Scratch

`data/step0_record_scratch/` — empty; used only as the CWD for the F1 argparse check (nothing was written).
