# TFM session handoff — 2026-11-23 (Monday), written 20:10 PST

Prepared by Claude (Team Alpha, lead) for Michael. The session is still open; this is the state at 20:10.
Read this first, then `claude/TFM_SESSION_HANDOFF_20261122_ADDENDUM_5.md` for what came before.

## Prior record

- **Searched:** repo clone at `41ad509` (`docs/`, `agents/`, `grammars/`, `agent_manifests/`); project docs
  (handoff 20261122 and its five addenda, `TFM_SELFPLAY_NN_STATUS_20261119.md`, `OUTLINE_AGENT_GROUNDWORK_20261114.md`,
  `NOTE_ALPHAGO_LOOP_FOR_SELFPLAY_20261121.md`); past chats for "piece-matching"; every agent note named below,
  read through VM101.
- **Not read in full by the lead (owed):** `docs/CHAPTER_10_AUTONOMOUS_AGENT_FRAMEWORK_v3.md`,
  `docs/CHAPTER_12_WATCHER_AGENT.md`, `docs/PROPOSAL_EPISTEMIC_AUTONOMY_UNIFIED_v1_3.md`,
  `docs/TB_RULING_S176_WATCHER_KPI.md` Phase C, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md`,
  `docs/TODO_SELFPLAY_AND_LLM_AUTONOMY.md` beyond line 140, the Step 2 repair drafts, and these agent notes:
  `READY_LOOP_LEARN_W2`, `DESIGN_PRACTICE_STREAMS`, the miss note's new section 0, the selfplay note's update,
  and the switch/autonomy map.
- **Labels:** everything under "Built today" is NEW work, uncommitted. Items marked ALREADY RECORDED cite where.

## The one-paragraph state

The first end-to-end pass on real RANGE-MINER survivors (run H) was completed and graded this morning: a null on
904 counted draws (22 hits against 17.91 expected, one-sided p 0.1925). In the afternoon and evening Michael
directed the work onto the learning loop. A team of Opus agents built, on CPU fixtures, a walk-forward loop over
20 years of draws, a hit-and-rank grader with a development mode, selfplay that proposes and promotes, per-seed
sieve features, repaired training diagnostics, and a "why did it miss" report. **Nothing is committed, pushed or
landed. Nothing has run on real data since the morning except read-only reports.** The walk-forward and run I both
wait for VM101's card, which waits for Michael to be off VM100.

## Hard facts to carry

- **Main tree:** clean at `41ad509` on VM101. Every change today lives in worktrees under `~/tfm_worktrees/`
  (44 worktrees) and is uncommitted. **VM101's disk is the only copy.**
- **Zeus rebooted about 19:25** while Michael was gaming on VM100 and VM101 was at load 9–11 on 8 cores with its
  card idle. Second occurrence (first: 2026-11-22 12:26, a run overlapping gaming). VM101's journal shows no
  OOM, panic or card fault. Lead rule since: about 5 busy cores at most on VM101 while VM100 may be in use; no
  VM101 GPU job and no rig run while VM100 is gaming. Record: `logs/e2e_session/NOTE_zeus_reboot_20261123.txt`.
- **Rigs:** off all day. Michael says they are ready to be booted into Proxmox.
- **Owner records:** every ruling and direction is saved verbatim in
  `~/distributed_prng_analysis/logs/e2e_session/` on VM101 (git-ignored): 59+ files, names `OWNER_*`.

## Results measured today (run H; generation `gen-20261122T223747461976Z-step1_java_lcg_2147483648`)

| What | Result |
|---|---|
| Step 3 full | 12,156 rows in and out, 98 s, card peak 5.8 GB |
| Step 5 (20-fold CV R²) | CatBoost +0.00187 (winner, frozen), NN +0.00036, XGBoost −0.00467, LightGBM −0.00563 |
| **Counted grade** (learned pool, midday, k = 20) | **22 hits of 904; expected 17.91; null sd 4.19; one-sided p 0.1925. Null.** Controls pass |
| Follow-ups, not counted (14 runs) | none above its bar. Learned midday: pool 100 87 vs 86.09; pool 300 241 vs 234.43 |
| Miss report (read-only, development) | drawn number voted by some survivor on 5,421 of 5,421 cell-draws; median first rank 651–696 of 12,156; at this sample size no per-seed Step 3 feature separates top-N survivors that voted the drawn number from those that did not (1–4 of 51 flagged per cell, reference 2.55) |
| Selfplay episode | trees all negative R²; NN failed its verify on a train/inference scale-guard mismatch, passed after the fix |

**Lead L-9** (run H pools vs k/1000) stays **OPEN** (draft entry in `e2e-grader/docs/LEADS.md`). Open follow-ups:
run I (second generation), draws after 2026-02-26, the walk-forward, the `residual_*` ranking variant (F-a).
No background figure closes it.

## Built today (all uncommitted; worktree → what)

| Worktree | Built | Tests |
|---|---|---|
| `e2e-map` | run-copy builder, Step 3 harness, Step 5 shim with `--target-field`; **walk-forward driver** `scripts/diagnostics/e2e_walk_forward.py` (24 blocks of ~594 draws, 2006-08-20 to 2026-02-26, moving train end, model choice from the previous graded block, leak checks L1–L7, ranker arms: XGBoost rank:ndcg/pairwise, LightGBM lambdarank, CatBoost YetiRank) | 63 of 64 gates; the one failure was another agent's stray `__pycache__` |
| `e2e-grader` | grader (frozen counted copy `a4d96fe7…`; development copy `c7fe48bf…` with development mode, per-draw detail, rank summary, per-session report); `compare_settings.py`; switch/autonomy map (in progress) | 36 gates, 58 mutants |
| `e2e-vote` | vote harness; miss report; ranked-predictions file (LL-5); full 1–1,000 ordering per draw; tie-rounding switch | 14 + 3 + 7 gates |
| `selfplay-nn` | NN in selfplay; proposer (`local_search`); promotion keeps transforms; candidate judged by hits or rank through the grader; trend incident recorded | 7 gates, 23 mutants; NN suite 13 gates |
| `ch14-learn` | feature manifest; per-seed sieve match rates as features (switch); Step 5 feature groups as a setting; Step 6 schema check; wave 2 (LL-6/7/8) note unread | 35 gates, 10 mutants |
| `ch14-diag` | health-check key fixes; compare-models winner grading; offline re-grade; NN feature gradients; reports for all four families; column classes | 36 tests, 22 mutants; wave 2 running |
| `anchor-brief2` | any-window switch and holdout guard; `RUNBOOK_RUN_I_20261123.md` | 18 gates, 12 mutants |
| `pm-record` | `PM_RECORD_INDEX_20261123.md` (PIECE-MATCHER record, read-only) | — |
| `practice-streams` | `DESIGN_PRACTICE_STREAMS_20261123.md` (unread by lead) | — |

Every new behaviour is a switch whose default is today's behaviour.

## Owner rulings and directions today (verbatim files on VM101)

- 08:08 holdout cut in two by date; midday counted. 08:19 ML on GPU first, multi-core otherwise.
- 10:32, 10:35 the sieve, ML and WATCHER must be able to choose any window; selfplay and ML adjust these.
- 10:40 **Beta's holds are no longer valid; owner and lead authorisation only.**
- 17:16 build the learning loop with a team of agents.
- 17:42 use the full history, not 5 years; score by rank; evening draws were never ruled out.
- 18:03 agents on PIECE-MATCHER and practice streams, without crashing into the others.
- 18:28 **run I authorised**; 18:29 order: all agents finish first. Cap one-off NOT answered.
- 18:38–18:46 PIECE-MATCHER's purpose is uncovering masking; agreed plan: ML as scout, PIECE-MATCHER's exact
  search as judge, a found mask becomes a sieve switch and tells the window chooser where to look.
- 18:50 **autonomy is the goal; the code must know and control the switches; use the existing Pydantic
  registry and agent manifests.**
- 18:57 the selfplay/Chapter 13 contract is a Beta rule, not binding unless the lead says.
- 19:23 yes to four defaults (fixed health-check rules; best round counted from 1; full diagnostics by default;
  selfplay keeps a promoted winner's changes), each flipping only when landed.

## Autonomy: what the lead has and has not read

Read (headers and two documents): `agents/registry/parameter_registry.py` (Pydantic `ParameterSpec`: type,
bounds, choices, default, "for LLM introspection"); `agents/manifest/agent_manifest.py` (Pydantic manifest,
`args_map`); seven `agent_manifests/*.json`; eight `grammars/*.gbnf`;
`docs/TEAM_ALPHA_AUTONOMY_CONTROL_SURFACE_SUBMISSION.md` (chain A, Advisor → selfplay for two parameters, works
end to end and is the template; the other chains break at "apply");
`docs/TODO_SELFPLAY_AND_LLM_AUTONOMY.md:1-140` (the three-value audit: recommended, approved-applied, effective).
**Not yet read in full:** listed under Prior record. The switch agent is mapping the existing system and
checking today's switches against it; its note is unread. **The lead's autonomy read-through is not finished.**

## Corrections the lead owes the record

- **5-year default.** The lead carried the 80/20 code default (`window_optimizer.py:1170`) into the first run.
  Michael caught it at 17:42. The walk-forward now starts in 2006.
- **Draw mapping.** The lead raised "one output mod 1000 against three outputs, one digit each" from the
  PIECE-MATCHER index as a concern. It is ALREADY RECORDED and was voided on 2026-08-08
  (`docs/CLAUDE_CODE_REPORT_ATTACK_PLAN_BLACKBOX_REEVAL.md` Item 2); the scorer has scored each digit since S119
  (`survivor_scorer.py:426-436`). Correction file: `LEAD_CORRECTION_mapping_prior_record_20261123.txt`.
- **Switch register.** The lead proposed a new register before reading the existing registry and manifests.
  Michael caught it at 18:50. The task was redirected.

## Next actions, in order

1. Michael says when he is off VM100. Until then VM101 stays light.
2. Ask him: the cap one-off for run I; whether his 10:40 ruling covers `TB_RULING_S179` line 546 (historical
   walk-forward launch); the go to use VM101's card.
3. Run I (about 10 minutes, rigs in Proxmox, runbook blocks b01–b18; deciding proof = ledger anchor 6695 and
   residue sha `ffb9ffa0…`).
4. Walk-forward on run H: one early block as a measured smoke, then every fourth block (8–12 h), then the rest
   (30–38 h in all, about 19 h on the card).
5. One Step 5 run at full diagnostics on run H.
6. Lead reading owed (above), then landing proposals. Nothing lands without Michael's yes; governed and
   hand-landed files are his.
7. Back up: commit or copy the worktrees off VM101. PIECE-MATCHER (`~/piece_matcher_project`, 6.1 GB of data)
   still has no version control and no backup.

## Unverified

- Walk-forward and ranker costs on run H are estimates from other measured runs.
- "A ranker trained on labels of the same survivors it votes with may mostly replay those labels" is a fixture
  observation from the selfplay agent; not measured on run H.
- The cause of the Zeus reboot on the host was not read (no access to Zeus logs from VM101).
- Java's generator state size (2^48) was stated from general knowledge; the kernel was not re-opened today.
