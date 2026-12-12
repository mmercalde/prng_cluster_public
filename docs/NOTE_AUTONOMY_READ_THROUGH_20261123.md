# Autonomy read-through: what the repo already has, and what today's switches must plug into

TFM | 2026-11-23, 20:40 PST | Prepared by Claude (Team Alpha, lead) for Michael.
A reading note. Nothing was built, changed or run for it. Repo clone at `41ad509`.

**Owner direction this answers (2026-11-23 18:50, verbatim):** "Don't forget that autonomy is the goal and at
some point the code will need to know and control those switches. Read up on the repo for our autonomy goal.
We also have everything coded for pedantic vocabulary, agent manifest etc"

## Prior record

- **Read in full or at the cited sections:** `docs/PROPOSAL_EPISTEMIC_AUTONOMY_UNIFIED_v1_3.md` §1, §2.4, §2.5,
  §3.3, §3.4; `docs/CHAPTER_10_AUTONOMOUS_AGENT_FRAMEWORK_v3.md` "Policy Configuration", "Parameter Bounds
  Authority", §13–§15; `docs/CHAPTER_12_WATCHER_AGENT.md` §14–§15;
  `docs/TEAM_ALPHA_AUTONOMY_CONTROL_SURFACE_SUBMISSION.md` §1–§3; `docs/TODO_SELFPLAY_AND_LLM_AUTONOMY.md:1-140`;
  `docs/TB_RULING_S176_WATCHER_KPI.md:692-727` (Phase C); `docs/TB_RULING_S179_IMPLEMENTATION_AUTH.md:540-548`;
  code headers of `agents/manifest/agent_manifest.py:1-90` and `agents/registry/parameter_registry.py:1-80`;
  directory listings of `agents/`, `agent_manifests/`, `grammars/`, `config_manifests/`.
- **Read after the owner's instruction at 20:09 ("Read the body of Chapters 10 and 12"):** Chapter 10 in full
  (lines 1–1065); Chapter 12 §0, §1, §3 (all of 3.1–3.4.5), §4–§9.1, §3.6, §11, the S114–S131 additions and
  §13–§15 (lines 66–175, 236–1113 with blank lines dropped, 1024–1254, 1340–1531). What they add is section 5.
- **Finished after the owner's instruction at 20:11 ("Finish reading"):** the rest of Chapter 12 (header, §2,
  §9.2–§12 changelog, both PWC §12 sections, §16–§17). **Chapters 10 and 12 are now read in full** (blank
  lines dropped and lines cut at about 280–330 characters when printed, so a few long table cells and notes
  were read truncated).
- **Autonomy proposal read in full at 20:20** (`PROPOSAL_EPISTEMIC_AUTONOMY_UNIFIED_v1_3.md`, 913 lines, same
  printing limits). It is the February 2026 text and has **not** had a correction pass: it scores itself
  "100/100" complete and "Implementation-Complete", cites 64 features and an example R² of 0.8474, lists
  six manifests and seven bundle types, and assumes two RTX 3080 Ti for the LLM lifecycle. The corrected
  Chapters 10, 12, 13 and 14 supersede it wherever they differ. What it adds: the intended daemon loop
  (wait → new draw → Chapter 13 belief check → continue, retrain Steps 3→5→6, reset Steps 1→6, or escalate),
  the LLM stop/start pattern around GPU work, the three dispatch functions, and its own pending list
  (Phase A daemonisation, Phase B Chapter 14 health-check integration, Phase C end-to-end tests including a
  72-hour autonomous run, none ticked).
- **Not read:** `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md` itself (its six invariants are read as the
  proposal quotes them, §2.5); `docs/WATCHER_POLICIES_REFERENCE.md`; `docs/THRESHOLD_GOVERNANCE.md`;
  `docs/D6_THRESHOLD_AUTONOMY_SIGNPOSTS.md`; `docs/TODO_SELFPLAY_AND_LLM_AUTONOMY.md` after line 140;
  `agents/watcher_agent.py`; the grammar files' contents; the switch agent's map on VM101.
- **Labels:** every fact below is ALREADY RECORDED at its anchor. The last section ("What this means for today's
  work") is the lead's reading and is NEW.

## 1. The design, as the record states it

| Principle | Source |
|---|---|
| WATCHER is the sole decision-making authority; every other part advises | autonomy proposal §1.1 |
| Learning is triggered by new information (a new draw), not by a schedule | §1.2 |
| "Advice ≠ Action": learning systems recommend, WATCHER decides | §1.3 |
| The command line is a first-class control surface; every action passes through WATCHER and is auditable | §1.4 |
| Diagnostics are best-effort and never block training | §1.5 |
| Files on disk are the truth, not in-memory state | §1.6 |

Five learning planes (§2): A prediction learning (Steps 3, 5, 6); B belief correction (Chapter 13); C
model-internal diagnostics (Chapter 14); D meta-policy inside WATCHER, which may only rank actions; E selfplay.

The learning loop is Steps 3 → 5 → 6 on new draws; a regime reset is Steps 1 → 6 (§3.3).

## 2. The machinery that already exists

| Piece | Where | What it is for |
|---|---|---|
| Parameter registry (Pydantic) | `agents/registry/parameter_registry.py`; 29 `ParameterSpec`s (Chapter 10 §13.1) | "LLM introspection of legal parameter bounds": type, min, max, choices, default per parameter |
| Agent manifests (Pydantic model + 7 JSON files) | `agents/manifest/agent_manifest.py`; `agent_manifests/*.json` | per step: `args_map` (CLI flag → variable), `default_params`, bounds as documentation |
| Parameter context | `agents/parameters/parameter_context.py:177-195` | walks a manifest's `args_map`, looks each flag up in the registry, puts the result in the LLM prompt |
| Grammars | `grammars/*.gbnf` (8 files) | force the LLM's reply into a fixed shape (agent decision, WATCHER decision, parameter adjustment, Chapter 13, strategy advisor, diagnostics, sieve analysis) |
| Policy file | `watcher_policies.json` | approval route, test mode, auto-approve in test mode |
| Kill switch | `agents/safety/kill_switch.py` | halt |
| Runtime search bounds | `distributed_config.json` `search_bounds` | the bounds Optuna actually uses in Step 1 |

## 3. Where the record says it stands

- **One chain works end to end today.** The Strategy Advisor controls two selfplay parameters (`max_episodes`,
  `min_fitness_threshold`): emit, validate, apply, execute. The record calls it the template
  (`TEAM_ALPHA_AUTONOMY_CONTROL_SURFACE_SUBMISSION.md` §2, Chain A).
- **The other chains stop at "apply"** (same section): Chain C, Step 5 retry parameters, are accepted and logged
  as applied but filtered out because the six parameters are missing from `agent_manifests/reinforcement.json`
  `default_params`; Chain D, Chapter 13 proposals, end at a human approval request by design.
- **With the live policy values every accepted Chapter 13 proposal raises a human approval request**
  (Chapter 10, "Policy Configuration", verified 2026-11-11).
- **The registry is partly stale.** 20 of its 29 flags do not exist in the scripts they name (Chapter 10 §13.1,
  B1, dormant). Its Step 1 `offset` entry still carries a fixed maximum of 500 (S1, left for Brief II).
- **Three sources of bounds exist:** `distributed_config.json` (what Optuna uses), the manifests (documentation
  on the WATCHER path), and the registry (what the LLM is shown) (Chapter 10, "Parameter Bounds Authority",
  corrected note).
- **WATCHER open items** (Chapter 12 §14): RETRY adjustments logged but not applied outside the Step 5 health
  retry (B5); registry hooks never called (B2); Steps 2–6 through WATCHER on RANGE-MINER output held (S2).
- **The applying rule already written down:** record three values, recommended, approved-applied and effective,
  and never call a change applied unless the effective value matches
  (`TODO_SELFPLAY_AND_LLM_AUTONOMY.md:112-131`).
- **Walk-forward:** the causal rule is S176 Phase C (`:692-727`): nothing from draw t or later may enter
  training, feature extraction, window selection, survivor scoring, threshold selection or prediction for
  draw t. S179 item 10 (`:546`) says not to launch the historical walk-forward until S172 Phase 7 scheduling
  permits it. That is a Beta ruling; under the owner's 2026-11-11 and 2026-11-23 10:40 rulings it is a review
  position, and the owner is asked to confirm before the run.

## 4. What this means for today's work (lead's reading)

1. **Today's switches belong in the existing registry and manifests, not in a new list.** A switch that is not a
   `ParameterSpec` cannot be shown to the LLM as a legal knob; a switch that is not in a manifest's `args_map`
   and `default_params` cannot be passed by WATCHER. The switch agent's task was changed to check every new
   switch against that system and draft the entries.
2. **The registry needs repair before it is trusted.** Entering new switches into a registry where 20 of 29
   existing flags are wrong would hide the new ones among stale ones. Repairing B1 is on the same path.
3. **One source of bounds per parameter.** Each new switch should name which of the three sources holds its
   bounds, so the LLM is never shown a range the code does not enforce.
4. **Apply-and-prove is the missing link, and it is the same link everywhere.** Chain A shows the working
   shape. The learning-loop plan's applier (LL-16) and the diagnostics plan's retry item (CD-15) are both
   instances of it and should be built once, with the three-value record.
5. **Selfplay judged by hits stays consistent with the design.** The record has selfplay explore on proxy
   rewards and Chapter 13 judge on real outcomes. Today's hit and rank validator was built on Chapter 13's side
   (`chapter_13_hit_validation.py`), so selfplay still proposes and Chapter 13 still decides. The owner ruled at
   18:57 that the contract itself is a Beta rule and not binding unless the lead says; the lead keeps one rule
   from it on its merits: a candidate is never judged on the draws it is later tested on.
6. **Who approves.** Today every change waits for a human. Whether the learner may apply a change by itself
   inside declared bounds is the owner's decision and has not been asked for yet.

## 5. From the body of Chapters 10 and 12 (both corrected at `a15b524`, 2026-11-11)

All of this is ALREADY RECORDED in the chapters at the anchors given. It changes how today's switches must be
wired, so it is set out here.

**How a setting actually reaches a step through WATCHER**

1. **Precedence:** CLI `--params` over manifest `default_params` over the script's own default
   (Chapter 12 §3.6).
2. **The merge is step-scoped.** A `--params` key reaches a step only if that step's manifest declares it in
   `default_params`; any other key is dropped with a debug log (`agents/watcher_agent.py:1811-1820` at
   `a15b524`; Chapter 12 §3.6 note). Example on record: `trials` is silently dropped, the declared key is
   `window_trials` (Chapter 10, D24).
3. **The flag name comes from `args_map`.** Booleans are flag-only: `True` emits the flag, `False` omits it
   (Chapter 12 §3.4.4 item 8).
4. **Standing invariant (S131):** "all new CLI params MUST appear in manifest default_params"
   (Chapter 12, "Manifest v1.5.0").
5. **A manifest default overrides the script default once declared.** The 2026-01-25 lesson: a value fixed on
   the command line and in the script still ran with the manifest's old value under WATCHER (Chapter 12 §3.6).
6. `run_step` reads the manifest JSON directly, not through the Pydantic model (Chapter 12 §6.3 note), and the
   script name comes from the hardcoded `STEP_SCRIPTS`, not from the manifest (§3.4.5).

**What decides a step today**

- All seven manifests declare `evaluation_type: file_exists`. WATCHER returns that verdict before the LLM,
  the doctrine or the heuristic is consulted. Of 714 recorded decisions on the host, 692 were `file_exists`,
  17 `skip_on_fail`, 1 LLM, 0 heuristic (Chapter 12 §1.2 note; Chapter 10 §1 note).
- So the registry-to-prompt path (registry → `ParameterContext` → LLM prompt) is not reached for any step
  today (Chapter 10 §13.1: "only on the LLM path, which `file_exists` manifests bypass").
- An explicit step failure now escalates before the file check (B1, repaired at `b6cb789`).
- RETRY "with adjustments" only logs the adjustments; only the Step 5 training-health retry builds new
  parameters (Chapter 12 B5).
- The doctrine reaches the LLM as prompt text only; its validator is imported and never called
  (Chapter 10 §6 note).

**The privileged pin channel (matters for the learner choosing windows)**

- The seven Step 1 warm-start keys are not in `default_params`. They enter only through an operator-only
  channel; any other caller (the Chapter 13 trigger, `--approve`, dispatch) that carries them is refused
  before Step 1 (Chapter 12 §13.4).
- Standing constraint recorded there (Beta R2): no new production caller may populate that channel without
  governance review. The learning-loop plan's applier (LL-16) proposes exactly such a caller, with a
  learner-provenance mark. Under the owner's rulings this is a review position; **it is the owner's decision
  whether the learner may use that channel.**

**Selfplay requests**

- Flow on record: Chapter 13 writes `watcher_requests/*.json`; the WATCHER daemon scans, may reject through an
  LLM check, then dispatches selfplay or the learning loop. Selfplay never dispatches itself
  (Chapter 12 §11).
- The documented validation (request age, priority, cooldown, cluster busy) is not implemented; only the
  episode count and the survivors file are checked (B4).

**Other items for the owner, recorded and unrepaired**

- A live Step 1 prompt text (`agents/prompts/global_mission.py:6`) says the system "reverse-engineers PRNG
  behavior by testing candidate seeds", which is the seed-recovery phrasing the yardstick rejects; the bundle
  factory's mission text says functional mimicry (Chapter 10 §10 note, §15 item 5).
- The LLM start script and config assume two RTX 3080 Ti; VM101 has one. The server was not running when
  checked on 2026-11-11 (Chapter 10 §3.3 note).
- Two grammar directories, `grammars/` (the one the router loads) and `agent_grammars/`, with differing
  `chapter_13.gbnf` copies (Chapter 10 §7 note).
- Fingerprint registry and its hooks exist and are never called by WATCHER (Chapter 12 B2).
- WATCHER computes no hit rate (Chapter 12 §13.6 note).
- WATCHER writes no log file of its own; logging goes to stderr and launches redirect it. Its decision trail is
  `watcher_decisions.jsonl` (714 records, last 2026-08-23) (Chapter 12 §10 note).
- `distributed_config.json` holds the rigs' bare-metal addresses. When the rigs are booted into Proxmox those
  addresses are down, so Step 3's ramdisk copy to the rigs fails for each node, logged and non-fatal
  (Chapter 12 §10.5 note). This matters for any Step 3 run through WATCHER with the rigs in Proxmox.
- `agent_manifests/window_optimizer.json` contradicts itself on `use_persistent_workers`: `default_params` says
  true, its `parameter_bounds` block says default false; `default_params` is what WATCHER merges
  (Chapter 12 §12 note).
- Chapter 12's audit count: 65 claims, 24 accurate, 6 BROKEN, 3 switched off by ruling, 27 description-only,
  5 unverified (§17). Chapter 10's: 66 claims, 28 accurate, 1 BROKEN, 1 switched off, 24 description-only,
  3 unverified, 9 absorbed (§17).
- These chapters describe `a15b524`. Later landings (for example PWC Stage 3 on 2026-11-21, which the session
  record says made RANGE-MINER the default engine) are not reflected in them and were not re-checked here.

**What this adds to section 4**

7. **A switch is not autonomous-ready until three things are true:** it is in the step's manifest
   `default_params` and `args_map` (or WATCHER drops it); it is a correct `ParameterSpec` (or the LLM is never
   shown it); and some step is evaluated by something other than `file_exists` (or no LLM decision is ever
   made about it). Today the third is false for every step.
8. **The owner's 19:23 defaults ruling must be applied in the manifests as well as the scripts**, because a
   manifest default overrides a script default.

## Unverified

- Whether the 29-spec count and the 20 stale flags are unchanged at `41ad509` (the chapter verified them at
  `a15b524`; `git diff` between the two was not run for `agents/registry/`).
- Which grammar directory is canonical (`grammars/` or `agent_grammars/`; Chapter 10 §15 item 6 records it as
  undecided).
- Everything in the "Not read" list above.
