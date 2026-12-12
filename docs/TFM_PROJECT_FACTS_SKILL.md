---
name: tfm-project-facts
description: Foundational model, verified as-built facts, superseded-artifact list, and mandatory verification procedure for Michael's TFM (Triangulated Functional Mimicry) distributed PRNG analysis project. Use this skill whenever the conversation touches TFM, the PRNG cluster, RANGE-MINER/S172, selfplay, Chapter 13/14, the bidirectional sieve, survivor pools, the NPZ contract, prediction pools, WATCHER, Zeus/VM101/rrig6600, or any file in the prng_cluster repos — even if the user does not name the project explicitly. Use before making ANY claim that something is missing, broken, unwired, unused, or current, and ALWAYS before proposing to remove, demote or simplify any component.
---

# TFM — Foundations, Verified Facts & Verification Procedure

**Currency:** v28.0, 2026-12-11 — **cut from 3,301 lines to about 1,150: the foundations, the rules
(including every still-binding rule the Gate-12 campaign produced, §2.G) and the facts checked true at
`6ccc4f3`.** Nothing was deleted: the Gate-12 campaign (§2.24–§2.49), the closed
repairs (§2.12, §2.12b, §2.19, §2.52) and every other passage cut or rewritten here moved word for
word to `docs/TFM_FACTS_ARCHIVE_GATE12_AND_CLOSED_REPAIRS.md`, which keeps the old section numbers so
a citation such as "fact file §2.49" still resolves. v28.0 also applies the owner's later rulings:
**Beta reviews and is not binding** (`CLAUDE.md:10-13`); **PWC is a working backup** that must behave
like RANGE-MINER (`docs/PWC_BACKUP_OWNER_RULINGS_20261119.md`); **selfplay follows the 2026-12-09
operating design** (`CLAUDE.md:58-62`; `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md`);
**end-of-session handoffs replaced session changelogs** (`CLAUDE.md:157`).
*(Dated, not commit-pinned: a HEAD pin goes stale the moment anything else lands. Commit hashes
belong where they anchor a certified artifact.)*

**This file holds what does not change week to week. It does not hold current state.**

| for | read |
|---|---|
| how an agent operates today — authority, hard rules, topology, run rules, agents, reviews | **`CLAUDE.md`** (read in full; it governs where this file disagrees) |
| what is open, done, next, and the owner's build order | **`docs/TODO_CONSOLIDATED.md`** §0 "Build order (owner)" and §3 |
| what happened in the last session | the latest `TFM_SESSION_HANDOFF_YYYYMMDD.md` |
| how the pipeline works and why — every claim with a WHY and a WHAT anchor | `docs/PIPELINE_BEHAVIOUR_MODEL.md` |
| what documents exist and what question each answers | `docs/PROJECT_FILE_CATALOG.md` (regenerated 2026-08-20; §6 = superseded register, §6.5 = once true and now false) |
| Review rules for Beta (the reviewer) | `AGENTS.md`; `docs/exchange/RELAY_PROTOCOL.md` |
| the Gate-12 history and the closed repairs | `docs/TFM_FACTS_ARCHIVE_GATE12_AND_CLOSED_REPAIRS.md` (history, not current state) |

**This skill is judgement, rules and pointers.** Where it still states a fact in full, that is
because the target was checked and found weaker, vaguer, or silent on it. A fact below that carries
a date is a measurement of that date; §1.2 applies to it.

**§0 exists because of a specific failure.** In one session Team Alpha, Team Beta and Claude
Code *independently* recommended removing `skip_min`/`skip_max` from variable-skip search — a
cornerstone of the design — because no document any of them had read explained **why skip
exists**. All three inferred intent from current kernel signatures, which were the defect.
Michael stopped it. **This system has been in development over a year with the reasoning
documented and committed. If a component looks pointless, the explanation exists and has not
been read.**

---

## 0. FOUNDATIONS — read before proposing any change

### 0.0 ⚑ THE YARDSTICK — read before evaluating any part of TFM (added v27.2)

**TFM is judged by one thing: whether its prediction pools hit more often than `k/1000` on
draws the sieve never saw.** It is a black box. It does not care what produced the draws.

**Never judge TFM, a sieve or a survivor set by whether "the true seed" or "the generating
candidate" is found, survives a filter or ranks highly.** That is a state-recovery standard.
The project rejected it in November 2025 and state recovery is not sought. Seeds are vehicles
for heuristic extraction; a survivor is a mimic, not the machine.

This mistake has been made twice (2026-08-08 and 2026-11-13) and cost a working day each time.
If you are about to write "the true seed" as a pass/fail test, "this filter excludes the real
stream", "cannot succeed" or "does not work", stop and do this instead:

1. State the measured fact, with its limits, and no verdict.
2. Turn the concern into a prediction about hit rate.
3. Name the measurement that would settle it.
4. Propose any alternative as a flag-selectable configuration. The current algorithm stays as
   the baseline.
5. Search the repo before saying anything is untested, missing or wrong.

**This file, the whitepaper formulas and the chapters are AI-written formalisations of
Michael's design. Where one conflicts with his stated intent, his intent governs. Ask him.** The
"only the true seed survives" sentence in §0.2 and the `{s*}` quotation in §0.3 are whitepaper
language: they describe the noise arithmetic, and are **not** acceptance criteria.

This rule does not excuse softening findings. Measured problems are reported with full force, as
facts tied to hit rate (`docs/PITFALL_STATE_RECOVERY_YARDSTICK.md` §5).

*Sources:* `CLAUDE.md` "The yardstick"; `AGENTS.md` "The yardstick for every review";
`docs/PITFALL_STATE_RECOVERY_YARDSTICK.md` §1–§6 (doctrine trail: `Functional_Mimicry_via_Reinforcement_v1.1.pdf`,
2025-11-27; `docs/PROPOSAL_Documentation_Paradigm_Correction_v1_2.md`, 2026-01-19;
`docs/PIPELINE_BEHAVIOUR_MODEL.md` §15.1); `docs/TEAM_ALPHA_NOTE_TO_BETA_YARDSTICK_REALIGNMENT_20261113.md` §2.
**Facts recorded 2026-11-13, status not verdict:** pitfall §7 — the reverse pass is the forward
kernel run against the window newest first (`miner/range_miner_worker.py:1201`); a candidate that
generated a window passes forward and fails reverse at CPU level (not run on GPU or VM101);
Chapter 2 F-7 stays "confirmed, unresolved".

### 0.1 The hypothesis
**Corrected v27.2 (`docs/DOC_FIX_LIST_20261113.md` A6; yardstick §0.0).** California Daily 3 draws
are treated as the output of a PRNG-driven process, **as a black box**. TFM mimics the output; it
does not recover the generator's state. The sieves brute-force every seed against every draw,
oldest to newest and then newest to oldest, and keep the seeds that pass both. A survivor is
either the seed or something that shares a property with it — which, and what property, is for
the heuristic extraction and the ML to work out. The survivors are ranked with ML into prediction
pools, and **the system is judged by whether those pools hit more often than `k/1000` on draws the
sieve never saw.**
*Sources:* `docs/PITFALL_STATE_RECOVERY_YARDSTICK.md` §1–§2; `docs/TEAM_ALPHA_NOTE_TO_BETA_YARDSTICK_REALIGNMENT_20261113.md` §1–§2.
Basis: `docs/BIDIRECTIONAL_SIEVE_MATHEMATICAL_WHITEPAPER.md` — an AI-written formalisation; where it
conflicts with Michael's stated intent, his intent governs (§0.0).

### 0.2 Why bidirectional
Forward: seed `s` survives if match rate ≥ τ_f. For a random seed p = 1/1000 per position, so
survival decays exponentially in window length n. Reverse applies the same test on reversed
indices. For **incorrect** seeds the two are approximately independent:

```
P(survive both) ≈ P(survive forward)²      e^(−cn) → e^(−2cn)
```

**Bidirectional squares the exponent — a catastrophic collapse of noise.** At exact match with
n=50, false survival ≈ 10⁻³⁰⁰: only the true seed survives. That is why the sieve is
bidirectional.

**Reverse kernels iterate the PRNG FORWARD.** Direction comes from reversing residues on the
host (`residues[::-1]`); there is no inverse LCG — most PRNGs aren't invertible without full
state. **Do not flag this as a defect.**

### 0.3 Why thresholds are LOOSE — and must stay tunable
Whitepaper §7, counter-intuitive and misread every time:

> Exact sieves eliminate *all* variance. Survivors = {s*}. No ranking, no gradients, **no
> learning signal.**

Loose thresholds deliberately admit a *manifold* of near-consistent seeds sharing structured
deviations ML can learn to rank. **Loose thresholds are not sloppiness — they are a
mathematical necessity to expose learnable structure.** ML then works in a
survival-conditioned high-signal posterior, not raw PRNG space. This is why thresholds are
Optuna-tuned per direction, and why a threshold silently pinned to a constant is serious.

### 0.4 Why SKIP exists — the physical model
**The part nobody had written down.**

The published draw sequence is **not** an uninterrupted PRNG output stream. Per the
*California State Lottery Daily & SuperLotto Plus Draw Procedures* (eff. 2021-06-09):

- **One automatic pre-test session runs before an automatic Daily draw** on the selected
  equipment (§V: Pre-Test via `[Start Draw Session]`). **Additional pre-test draws run only
  when an anomaly requires them.** Pre-test outputs are generated, verified, certified — and
  **never published.** *(The "two test draws" language applies to manual SuperLotto Plus
  equipment, not Daily 3.)*
- **Draw equipment is selected per session** by an RNG program, auditor-verified (§II).
  Midday and evening are separate sessions with separate equipment selection.
- Evening draws **D3, D4, Fantasy 5 and Daily Derby together** — other games' outputs sit
  between the Daily 3 values you can see.

**Therefore the observable sequence has real, structural gaps of unknown and varying size.**
Skip models those gaps. It is a physical property of the data source, not a tuning convenience.

| mode | assumption | kernels |
|---|---|---|
| **constant skip** | fixed stride k between observed outputs | 22 kernels, all declare `int skip_min, int skip_max` |
| **variable skip (hybrid)** | stride varies, e.g. `[5,5,3,7,5,5,8,4,5,5]` | 22 kernels, declare `skip_sequences` + `strategy_tolerances` |

**Variable skip is a detector, not a fitting procedure.** It looks for windows where coherent
skip structure appears — the fingerprint glimpse — and produces survivors with *varied* skip
structure so tree/NN models have something to learn from. **The goal was never to reverse
state; it is to extract a fingerprint.**

**`skip_min`/`skip_max` ARE documented — in two readings, at two pipeline stages.** These are
**not contradictory**; they are the same names doing different jobs:

| stage | reading | source |
|---|---|---|
| **input** (*into* the sieve's search) | *"Minimum/Maximum skip value **in pattern**"* — an **element-wise bound** on the discovered sequence. Documented hybrid default `[0,16]` | `docs/instructions.txt:1182-1183`; verbatim in `Cluster_operating_manual.txt:948-949`; present in an older revision, so it predates the current file |
| **output** (sieve → Step-3 scoring) | *"Minimum/Maximum gap that **worked**"* — an ML feature describing what the sieve found. *"Tight skip range = stronger hypothesis"* | `PROPOSAL_ML_Architecture_Remediation_v2_0.md:150-158`; `config_manifests/feature_registry.json:336,345` |

**Two registries currently disagree** — `feature_registry.json` says *"found during"* (output),
`parameter_registry.json:160,166` says *"for sieve search"* (input). One is wrong; correct it in
whatever change settles this.

**Mechanics that correct a common misreading:** `skip_sequences` is an **output, not an input**
(`prng_registry.py:1071`). **No pattern is generated.** `expected_skip = 5` seeds a *greedy
per-draw adaptive search that re-centres on each hit* (`:1047`), and the ancestor file still
carries `// Initial guess` (`prng_registry_pre_registry.py:696`) — a **guess, not a constant**.
`strategy_tolerances` is the half-width of the per-draw **matching** window
(`hybrid_strategy.py:20`), not generation. **No coherence scoring exists** — only `match_rate`.

*Source: `docs/reference/CA_DAILY_SLP_DRAW_PROCEDURES_20210609.pdf` (in the repo). It also records
two RNGs, A and B, and a primary and an alternate draw machine
(`docs/CLAUDE_CODE_REPORT_ATTACK_PLAN_FROM_PROCEDURES.md` §A.4); the owner's design expects regime
change from this (`CLAUDE.md` "The learning loop").*

> **Standing rule.** Before recommending removal, demotion or simplification of ANY component,
> find and cite the document explaining why it exists. **Absence of a working implementation
> is not evidence of absent intent.** In a codebase this old, "the code doesn't do X" usually
> means X broke — not that X was never wanted.

### 0.5 Autonomy adjusts parameters, never structure
Whitepaper §9. The loop tightens thresholds over time; WATCHER/LLM governance proposes
*parameter* changes within governed bounds. It does not redesign the sieve.

**Corollary:** every tuned parameter must physically reach the kernel and its effective value
must be observable. A parameter the optimizer tunes but the kernel ignores is a **dead
dimension** — the sampler steers a knob connected to nothing and an autonomous agent would
"learn" into a void. Seven instances are recorded (§2.7).

### 0.6 The pipeline — TWO NUMBERING SCHEMES, and which one this skill uses

> **⚠ Bare "Step N" anywhere in this skill means the EXECUTABLE scheme** — the one WATCHER runs.
> Confusing the two schemes is *"the single most common error a new session makes"*
> (`docs/PIPELINE_BEHAVIOUR_MODEL.md` §1.1). **They agree at 1, 3, 5 and 6 and differ only at 2** —
> which is exactly what makes the mistake so easy, and why v12's unlabelled diagram was a hazard.

| **EXECUTABLE** — `STEP_SCRIPTS`/`STEP_MANIFESTS`, all 7 `agent_manifests/*.json`, `preflight_check.py`, `README.md` | **CONCEPTUAL** — whitepaper, system map §1, chapter titles |
|---|---|
| **0** Regime Segmentation (TRSE) · `trse_step0.py` → `trse_context.json` *(passively read by Step 1)* | — *(no conceptual number)* |
| **1** Window Optimizer (Optuna TPE) · `window_optimizer.py` → `optimal_window_config.json` **+ the certified 22-array NPZ generation**. **The bidirectional sieve runs INSIDE this step** — per trial, `run_bidirectional_test()` → backend cascade → forward ∩ reverse. **[RANGE-MINER (S172) is that engine]** | **1** Window Optimizer (Ch 1)<br>**2** Bidirectional Sieve (Ch 2) |
| **2** Scorer Meta-Optimizer · `run_scorer_meta_optimizer.sh` → `optimal_scorer_config.json` | **2.5** Scorer Meta-Optimizer (Ch 3) |
| **3** Full Scoring (**25 GPUs** — see §2.17) · `run_step3_full_scoring.sh` → `survivors_with_scores.json`, **91-feature vector** per seed | **3** Full Scoring (Ch 4) |
| **4** ML Meta-Optimizer · `adaptive_meta_optimizer.py` → `reinforcement_engine_config.json` (capacity only) | **4** Adaptive Meta-Optimizer (Ch 5) |
| **5** Anti-Overfit Training (**4 model families**) · `meta_prediction_optimizer_anti_overfit.py` → `best_model.*` + `best_model.meta.json` (**89 trained features**) + diagnostics | **5** Anti-Overfit Training (Ch 6) |
| **6** Prediction Generation · `prediction_generator.py` → `next_draw_prediction.json` + **pools 20/100/300** | **6** Prediction Generator (Ch 7) |
| **fb** Live Feedback · `chapter_13_orchestrator.py` — **not a WATCHER step** → ingest draw → grade → (attribute) → decide → relearn (3→5→6) | Chapter 13 |

**There is no executable step whose script is the sieve** (`agents/watcher_agent.py:515-523`, `STEP_MANIFESTS`).
**The mapping between the two schemes is written down nowhere** — `CHAPTER_3_ALIGNMENT_AUDIT.md` §2
searched for it and reports it as *folklore* (behaviour model §16, **DIVERGENT D1**).

Carriers: the **22-array NPZ survivor contract** (Step 1 → 2 → 3) and the **prediction pool +
coverage/lift score** (Step 6 → Ch 13).

**Full map — manifests, versions, primary outputs and the data-flow diagram:**
`docs/PIPELINE_BEHAVIOUR_MODEL.md` **§1.1** (the two schemes) and **§1.3**, parsed live from
`agents/watcher_agent.py` and the step manifests. **Do not retype it from memory.**
Conceptual detail: `docs/TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE_v1_2.md` (binding).

### 0.7 Why RANGE-MINER exists — and why PWC is kept as a working backup
PWC suffered silent hard resets / `GCVM_L2_PROTECTION_FAULT` on the RX 6600 **XT** rigs at full-fleet
saturation, traced to launch-storm behaviour. After weeks of failed debugging the project
pivoted to RANGE-MINER: **persistent per-GPU daemons**, standalone, producing **all** data the
remaining steps require — *the remaining steps must not be able to tell which engine produced
it.* That is an **interface** contract (the 22 arrays), not "match PWC's values."

**RANGE-MINER is the default Step-1 engine** (`agent_manifests/window_optimizer.json:217-220`).
**PWC is a working backup, not a retired path (owner rulings 2026-11-14 and 2026-11-19,
`docs/PWC_BACKUP_OWNER_RULINGS_20261119.md`).** *"its a backup so should perform jsut like range
miner"*. The default for any PWC question not yet ruled: **PWC does what RANGE-MINER does**; anything
that would make PWC differ goes back to Michael. A PWC run may earn search credit, uses the trial
thresholds the same way RANGE-MINER does, and follows RANGE-MINER's four phases. **"DO NOT break range
miner"** stands over all PWC work: a change in a file RANGE-MINER also uses must be shown to leave
RANGE-MINER unchanged. *(Before 2026-11-14 this file said Beta had retired PWC from certifying
authority to a non-certifying diagnostic path, 2026-07-31. That text is in the archive. How far the
PWC backup work has got is current state: `docs/TODO_CONSOLIDATED.md`.)*

---

## 1. THE RULE

**Never assert anything is missing, broken, unwired, unused, current or superseded without a
`file:line` anchor obtained in THIS session.** Unverifiable → label **[UNVERIFIED]**.

- **Trace the whole path**: producer → artifact → consumer. Real code with no producer is not
  "wired."
- **Check supersession.** 180+ sessions; existence ≠ current.
- **The repository is NOT the system (VIR-6).** systemd units, cron, host config, deployed
  uncommitted files are invisible to every repo gate. *(Alpha reported "no scraper invoker
  exists" from a clone; an enabled boot-triggered unit was on the host.)*
- **Read the consumer before specifying a change** — every producer, consumer, owner,
  lifecycle transition, path-type requirement, downstream schema dependency. For paths also:
  regular-file vs symlink ownership, compatibility aliases, atomic-replace boundaries,
  cleanup, concurrent-run namespace, restart consumers. *Three briefs in a row were defective
  for skipping this.*
- **§0.4's standing rule** — cite the design document before proposing removal.
- **Cited is not read.** A document named in an audit, brief or changelog has **not** been read
  because its name appears. Open it. *(F6's specification sat in
  `TRSE_INTEGRATION_PLAN_S121.md` — tracked at `643cc30`, cited repeatedly, unopened.)*
- **Gitignored files are invisible to every repo-scoped search.** `.gitignore:41` is `*.json`;
  `agent_manifests/trse.json` — the file **causing** TRSE F1 — had no git history at all. Check
  `git check-ignore` and the filesystem before concluding a config or manifest is absent.
- **The keyword you chose is not the code's vocabulary.** Search the *behaviour* as well as the
  name you expect. The LLM parameter-application seam existed under different naming and was
  reported absent.
- **Before ANY absence claim, enumerate the surfaces:** tracked repo · gitignored files · git
  history including deleted · host state (systemd, cron) · **pre-repository archives on ser8**.
  Name which were searched and which were not. **The project predates its repository** — the
  initial commit is 2025-11-29 and `prng_registry.py` is already in it.
- **A keyword hit is not a finding until the surrounding text is read.** *Four* absence claims
  were falsified in one session. The last — "nobody documented skip semantics" — was made after
  a full-tree grep **that reached the exact line and did not read it**
  (`HYBRID_SKIP_BOUND_AUDIT.md:318` vs `instructions.txt:1182`). Widening the search surface
  does not fix this; only reading the hits does.

### 1.1 SEARCH ORDER — governance trail, then chapter, then code

**Inverted from what comes naturally, and that is the point.** Code-first finds what the code
does and never finds what was decided. **Every proposal, brief, report and review request opens with
a `## Prior record` section** — the searches run, every document found, a NEW / ALREADY RECORDED /
CHANGES A RULING label per item, and what was not searched (owner rule 2026-11-13, `CLAUDE.md`
"Prior record first"). A document without it is not accepted.

```
1. GOVERNANCE TRAIL  owner rulings (TODO_CONSOLIDATED §0, the record files it names) ·
                     docs/TB_RULING_* · TB_RULING_REQUEST_* · PROPOSAL_* · TEAM_ALPHA_* · docs/exchange/
2. CHAPTERS          docs/CHAPTER_*  — the knowledge layer, by design
3. CODE              the implementation
```

| pattern | answers |
|---|---|
| `TB_RULING_*` · `TB_RULING_REQUEST_*` · `docs/exchange/from_beta/` | **what was reviewed, and what Beta's position was** (not binding since 2026-11-11, §7) |
| `PROPOSAL_*` | what was designed and why |
| `CHAPTER_*` | how a stage works and why it exists |
| `TEAM_ALPHA_*` · `docs/exchange/to_beta/` | what was submitted, and what it was answered with |
| `CLAUDE_CODE_INSTRUCTIONS_*` · `docs/drafts/` | what was asked for, and its constraints |
| `TFM_SESSION_HANDOFF_*` (since 2026-11-26) · `SESSION_CHANGELOG_*` (before) | what happened when |
| `logs/e2e_session/OWNER_RULING_*.txt` | **the owner's rulings word for word — host state, git-ignored; tracked documents name them** |
| `PROJECT_FILE_CATALOG.md` | **THE INDEX — READ IT FIRST.** The intent index (what question each document answers), to 2026-08-20; ★ marks documents previously misreported |
| `PIPELINE_BEHAVIOUR_MODEL.md` | **how the pipeline works and why — the second mandatory first read.** Markers: **`INCOMPLETE`** (only a code anchor was found — a statement about that search, never about the repository) · **`DIVERGENT`** (doc and code disagree; both recorded, neither adjudicated; §16 is the register) · **`GOVERNED`** (already diagnosed or ruled — **re-reporting one as new is a governance error**) |
| `apply_s*.py` / `verify_s*.py` (repo root) | **the one-shot patch corpus — governance lives in code here.** Their docstrings quote TB rulings verbatim (catalog §4.8). **Forensic only — never re-execute them** |
| `docs/TODO_CONSOLIDATED.md` · `docs/BACKLOG.md` · `docs/LEADS.md` | the master list · the non-blocking register · open leads |

**⚠ The patch corpus is the lesson, not the row.** The behaviour model's own list of surfaces most
likely to hold a missing WHY did not name the patch corpus — and I-6's answer was in it.
**An enumeration of surfaces is itself a claim that can be incomplete.**

**A defect that is known, escalated and mid-remediation is NOT a finding — it is a status.**
Reporting it as new tells the reviewer about its own review. *(Alpha nearly submitted the Step-2
objective's dead-signal problem to Beta as a discovery; `TB_RULING_REQUEST_STEP2_v4_2_SIGNAL.md` had
already diagnosed it.)*

**Corollary — EVERY LINE OF THIS CODEBASE HAS BEEN DOCUMENTED.** Michael's statement, and it has
survived every test put to it. **A component with no obvious explanation means the explanation has
not been found yet.** §0.4's standing rule is a description of how this repository actually is.

### 1.2 A REPORT IS A SNAPSHOT, AND ITS FINDINGS EXPIRE

**Relaying a finding from a dated artifact is MAKING THAT CLAIM YOURSELF**, and it needs a fresh
anchor like any other claim.

**The documents most likely to mislead are the ones that were RIGHT.** A submission arguing for a
fix is accurate about the moment before the fix — and is therefore **the least reliable source on
whether the fix happened.**

*(Alpha read `TEAM_ALPHA_CHAPTER_2_RECOVERY_SUBMISSION.md` — correct when written — and reported
its pre-restore finding as current state, having told Michael hours earlier in the same session
that Chapter 2 was restored and closed. The contradiction was internal and went unnoticed.)*

**An audit performed without the governance trail produces false findings at a high rate.** Before
relaying ANY audit's findings, **re-derive each against the trail.** The audit's anchors prove the
code says what it says; they do **not** prove nobody knew.

---

### 1.3 ⚑ STANDING RULES

**SR-1 has no home outside the ruling that created it and catalog §1.0; a session that misses it will
red a certified gate without knowing why.** SR-2 was replaced by an owner ruling that now lives in
`CLAUDE.md`; what replaced it is stated below.

#### SR-1 — historical live-vs-anchor `DECLARED_CHANGED` maintenance
*(`TB_RULING_FIELD6_IMPLEMENTATION.md` §2, 2026-08-20 — adopted, no per-commit ruling needed)*

> **Any authorized commit that changes a definition in `miner/range_miner_coordinator.py` covered
> by a historical exact live-vs-anchor scope gate MUST update every affected historical
> `DECLARED_CHANGED` set before that commit is accepted.**

**Four constraints — Beta's standing rule, kept as standing practice** (`TB_RULING_FIELD6_IMPLEMENTATION.md`
§2, `:83-100`; no owner adoption is on record; Beta's reviews are not binding, §7):
1. **Do not move the historical anchor forward.**
2. **Do not relax `changed == DECLARED_CHANGED`** to subset/superset logic.
3. Add **only** definitions actually changed by the newly authorized work.
4. Every added entry carries **provenance** naming the later change that owns it — so an R-1 or
   MP-1 suite never falsely claims authorship of a subsequent change.

**Reverse protection is deliberate and retained:** if a production definition is later reverted,
the declaration must red the old suite with **declared-but-unchanged** rather than silently stay
green. *Why this exists:* once a live-vs-anchor gate's anchor is frozen, every later authorized
coordinator change legitimately enlarges the observed changed-definition set. Field 6 is simply the
first commit where the coincidence stopped hiding that. Beta's preferred eventual housekeeping —
an immutable **original owned set** plus a provenance-tagged **authorized post-anchor delta set**,
the assertion staying exact over their union — is **recorded, NOT authorised**, and was explicitly
not to be built in Field 6.


#### SR-2 — session records: handoffs replaced changelogs (SR-2's changelog naming is retired)
*(owner ruling 2026-11-26, `CLAUDE.md:157`, §1 rule 8; it supersedes `TB_RULING_CHANGELOG_NUMBERING.md`,
2026-08-18)*

**Every session writes an end-of-session handoff, `TFM_SESSION_HANDOFF_YYYYMMDD.md`, and keeps the
owner's rulings verbatim in `logs/e2e_session/OWNER_RULING_*.txt`. No new `SESSION_CHANGELOG_*`
is written.** `logs/` is git-ignored, so a ruling there is invisible to anyone
reading the repository: **an owner ruling that changes architecture, scope, build order or
acceptance criteria also gets a line in a tracked document** (the "Build order (owner)" section of
`docs/TODO_CONSOLIDATED.md`, or the item's own record) that names the ruling file.

**What survives of the old SR-2:** existing changelogs keep their names — **no retro-numbering.**
The S-sequence reconciliation SR-2 deferred to the ser8
backlog import is moot for new records and stays open only as history (`docs/TODO_CONSOLIDATED.md`
for its status). *SR-2's full text is in the archive.*

---

## 2. SETTLED FACTS — the ones still true

> **Where the rest of the old §2 went.** §2.24–§2.49 (the Gate-12 campaign, attempts 1–9), §2.12 and
> §2.12b (admission liveness and binding), §2.19 (S172-BP back-pressure) and §2.52 (field-6
> observability) are in `docs/TFM_FACTS_ARCHIVE_GATE12_AND_CLOSED_REPAIRS.md` under their old
> numbers, word for word. So is the full text of every section condensed below. **Gate 12 passed at
> attempt 9** (launch `e9ca800`, tag `gate12-passed-attempt9`, Beta-accepted 2026-08-17); MP-1 drain
> starvation is closed — **do not reopen R-1** (archive §2.48–§2.49). The rules that campaign produced
> and that still bind are in §2.G below.

### 2.1 Objective lineage
`score` → `holdout_hits` → **`holdout_quality`**. R² abandoned (0.000155 — zero signal);
**R² is not the objective.** Pool grading (Chapter 13): `0.50·hit@20 + 0.30·hit@100 +
0.15·hit@300 + 0.05·pool_coverage` (`chapter_13_orchestrator.py:384-385`). `evaluate_pools.py`
already computes coverage **and lift vs random** — do not propose building it. **The training target
is `holdout_quality`** — a 50/30/20 composite of CRT match quality, distributional coherence and
temporal stability (`holdout_quality.py:119-121`). **NOT `holdout_hits`.** Selfplay's inner fitness
is still R² (`inner_episode_trainer.py:329-341`).

### 2.2 Feature contract
**91 extracted / 89 trained** (excl. `score`, `confidence`). "~62" is stale by 31. Three
namespaces: **72 survivor-local** (legitimate search space); **14 `global_*`** run-context
(identical for every survivor — filtering can only retain/remove the whole run; random row
folds leak run identity); **5 dead placeholders** with no producer (`skip_mean`, `skip_std`,
`skip_entropy`, `survivor_velocity`, `velocity_acceleration`). **Six of the 89 trained features
are constant** — those five plus `best_offset` (#26), which is hardcoded `0.0`, **not** the Optuna
offset. Three of the five dead ones are skip-shape statistics whose producer EXISTS on the GPU:
`extract_survivor_records` keeps only `{seed, match_rate}` and discards `skip_sequences`. **Reviving
them needs no kernel change.** Cite the symbol, not a line.

### 2.3 The 22-array NPZ contract (frozen)
Only **4 columns carry per-seed information**: `seeds`, `forward_matches`, `reverse_matches`,
`score`. **RANGE-MINER emits exactly 22 arrays, nothing more.** `forward_matches`/`reverse_matches`
are the only independent per-seed sieve signal. **By default they are absent from the Step-3 merge
list** (`survivor_scorer.py:61-68`); since LL-2 an opt-in setting merges them
(`per_seed_sieve_features`, `survivor_scorer.py:79-82`, default `off`; a second feature manifest at
93 extracted / 91 trained). The miner emits both regardless. `window_size` and `offset` are in the NPZ but **do not reach the
supervised model**; `skip_min`/`skip_max`/`skip_range` do.

### 2.4 Attribution
`per_survivor_attribution.py` is real and invoked with seed identity — **implemented, invoked,
unreachable, unconsumed.** Never say "wired" or "not implemented"; both wrong.

### 2.5 Selfplay — read its design, not this line
**Selfplay is TFM's separate research and discovery system** (owner 2026-12-09): its own databases
and state; it runs when TFM is idle, waiting for new draws or for WATCHER, and may then use any or
all resources; it replays history to find windows of opportunity and better settings; **it reports
and does not change the main code**. What it finds is judged by **walk-forward on back draws it did
not score itself on**, and WATCHER applies what passes (`CLAUDE.md:58-67`). **The first place to
read about selfplay is `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md`.** *(v27.1 called
selfplay "a policy-conditioned evaluation harness, not a learning system"; that was a code-state
description of 2026-08, and it is in the archive. What is wired today is current state —
`docs/TODO_CONSOLIDATED.md`.)*

### 2.6 Looks-like-a-bug, isn't
Reverse = host-side residue reversal (§0.2). Loose thresholds required (§0.3).
`intersection_count` duplicating `bidirectional_count` is deliberate.
**Step 0's silent failure is ARCHITECTED** — `trse.json` sets `skip_on_fail: true` with a
stated reason, and `TRSE_INTEGRATION_PLAN_S121.md` §2C specifies a **PASSIVE** integration
(Step 1 reads `trse_context.json` on its own if present; `agent_manifests/trse.json:12-13`).
**`serve_timeout=None` is deliberate** (`miner/range_miner_coordinator.py:408`) —
a billion-seed scan exceeds any wall clock; the bounded clock is on *admission* only.
**`distributed_config.json`'s bare-metal addresses are deliberate** — the rig profile selects the
endpoints (§4; `CLAUDE.md` §3). **`run_optimization`'s `sampler` and `sampler_metadata` are REQUIRED
and keyword-only with no default** (`window_optimizer_bayesian.py:643-651`) — so a caller cannot get TPE by omission and report the run as
something else; an unlabelled run is not a control. **Chain D's `pending_approval`** is a valid
authority boundary and the **Step-5 `allowed_params` filter** is a deliberate executable-interface
boundary (§2.13). **The PWC `min_workers` ready gate falling back to 1** is not restored, by owner
ruling 2026-08-04: it was a utilisation check of the SSH/TCP era, not a correctness gate — do not
re-propose restoring it and do not cite `24` as an effective threshold (archive §2.11).
**`quick_test_all_22.sh`** is differential/liveness evidence only, never known-answer
correctness evidence (TB). **`random`/`grid`/`evolutionary` strategies** are gated at the CLI, not
deleted; `GridSampler` is unconstructible here (7.649 × 10¹⁰ points).

### 2.7 Recurring defect: tuned parameters don't reach kernels — SEVEN instances

| # | instance | status at v27.1 (2026-08) |
|---|---|---|
| 1 | miner filtered at hardcoded `0.25` | **FIXED** `2be51d5` |
| 2 | Optuna thresholds dropped above `run_bidirectional_test` | **FIXED** `8a55a68` — a regression reintroduced by `2389b61` (§2.7b); `0.0` is a legitimate threshold (`is None`, not truthiness) |
| 3 | PWC hybrid filtered at `0.50` | was QUARANTINED; under the PWC-backup rulings PWC must use the trial thresholds as RANGE-MINER does (§0.7) — status in `docs/TODO_CONSOLIDATED.md` |
| 4 | hybrid kernels ignore sampled `skip_min`/`skip_max`; `expected_skip = 5` hardcoded | **OPEN** — the values die at `_hybrid_prefix` (`miner/range_miner_worker.py:276-292`; `expected_skip = 5` at `prng_registry.py:805`, `:885`, `:1027`, `:1159`). Semantics ARE documented (§0.4); the output-statistic reading needs no kernel change |
| 5 | forward hybrids ignore `offset` | **SPLIT by Brief I** — `offset` now maps to `window_anchor` (`window_optimizer_integration_final.py:2263`); `generator_phase` is the kernel tail and stays 0 (`miner/range_miner_worker.py:295-305`; §2.53) |
| 5b | `recommended_window_size` read into `_rec_ws` and never used; Rule A hardcodes `32` (`window_optimizer_bayesian.py:870`, `:883`) | the value is correct (`8 × 4`); the wiring is missing |
| 6 | `skip_learning_rate` configured 0.2–0.7; kernel hard-adapts at 1.0 | **OPEN** |
| 7 | four staging-capacity controls swallowed by `run_trial_miner`'s `**kwargs` | **FIXED** (S172-BP, gate G10) |

Fix pattern: **one canonical path** — resolve once in the parent, never reinterpret
downstream, record requested/payload/effective. *Statuses are as of v27.1; check
`docs/TODO_CONSOLIDATED.md` before calling any row open or fixed today.*

### 2.7b `2389b61` — dates cannot bound the damage
`2389b61` (2026-07-07, "Phase 0 — shared PRNG_TYPE_ENCODING") overwrote
`window_optimizer_integration_final.py` from an **out-of-tree working file** that had absorbed some
later fixes and not others, so its reverts are **non-contiguous**. Three are known (thresholds,
`min_workers`, the warm-start params); **nothing establishes that three is the total. Date-based
reasoning about this commit does not work** — the only surface ever fully checked was checked by
reading every deleted line. *Full hunk table: archive §2.7b.*

### 2.8 RANGE-MINER Phase 5/6 as-built — the durable facts
- **D3.5** run finalizer owns the root compatibility **symlinks** and fails closed if a regular file
  appears there. **D4** `serial_reference` behind a frozen two-backend interface that fails closed.
  **D5** `process_sharded` parallelizes only spool-local validation; **available, unpromoted**
  (promotion criteria: `PROPOSAL_S172_RANGE_MINER_v1_4_5.md` §17).
- **Phase 6.0:** RX 6600 XT (ROCm) and RTX 3080 Ti (CUDA) produce a **byte-identical certified
  artifact**. Authoritative pre-dataset-provenance generation:
  `gen-20260730T002104136270Z-step1_java_lcg_0`, `b08c2c5`, `artifact_sha256 0e0092fe…c4b0`.
- **Bounded Phase 6 CERTIFIED `d98298c` — for the miner/finalizer path only** (§2.18). Wall A/B used
  **constant-skip** generations; hybrid worker semantics are covered by the known-answer transfer
  gate, not by a full Wall-A consumer run. Publication still uses `--release-grade`.
- **D6.2 CERTIFIED `18a2419` — `n_parallel == 1` ONLY.** Checkpoint recovery and the S166 in-memory
  clear are certified for the single-Optuna-trial path; **no claim for `n_parallel > 1`.**
  `resume_checkpoint` + `n_parallel > 1` is refused at the top of `optimize_window`
  (`window_optimizer_integration_final.py:2850-2857`). `n_parallel > 1` is its own later job.
- *Detail, the D6.2 defects Beta caught, and the per-module role table: archive §2.8–§2.9 and
  `PIPELINE_BEHAVIOUR_MODEL.md` §3.7.*

### 2.9 Durable cautions from the known-disabled list
- **The scraper.** `daily3_scraper.py` does a **full overwrite** of the dataset and never reads it
  (`--json --recent` replaces 18,068 records with the current year, exit success). **Pointing a
  boot unit at it would destroy the canonical dataset.** Activation is a one-shot service plus
  timer, after 6-P2 certifies, never `Restart=always`. `pa_pick3_scraper.py`'s dedup claim does
  not describe the CA original.
- **`agent_manifests/definitions.json` is untracked and gitignored** — a fresh clone does not have
  the file that declares the pipeline's step structure. `agent_manifests/` tracks 7 files (6 step
  manifests + `trse.json`), all force-added past `.gitignore:41` (`*.json`).
- **Sampler provenance is unverified** — `run_optimization()` trusts caller-supplied
  `sampler_class` / `sampler_module` / `optuna_version`; a fail-before-study guard is required before
  direct use of the neutral core or registration of another sampler.
- **The Step-1 host process legitimately holds a GPU library** (`sieve_filter.py` imports cupy at
  module scope). Assembly workers are safe because they are **spawned**, not forked; making the host
  GPU-free solves nothing, and switching assembly to `fork` breaks the invariant silently.
- **`_RusageChildrenSampler`** (`tests/test_s172_phase5_d5_process_sharded.py`) reads a
  process-lifetime high-water mark, not its `with` block — any D5 arm that reaps a large child reds
  G-RSS. Contained by ordering; fix flagged in BACKLOG.
- `.s172_checkpoint/<run_id>/` and `dataset_provenance/*.json` are never pruned (D6.3 class; ~10.7 KB
  per run measured 2026-08-02).

### 2.10 Dataset authority (live since P0.5)
- **The pointer manifest is authoritative.** `daily3_current.json` → immutable
  `daily3-<UTC>Z-<sha256[:12]>.json`. **`daily3.json` is a legacy compatibility alias.**
- **Resolved ONCE at run start and frozen** — manifest identity, absolute path, sha256, size,
  record count; `dataset_sha256` is run-scoped. A pointer moving mid-run **cannot alter a run in
  progress**. **Dispatch is the absolute immutable path**, never the bare alias. **Fail before first
  worker dispatch.**
- **The `.json` extension is load-bearing** (`.gitignore:41` keeps published artifacts out of the
  clean-tree check). **No sidecars** — the digest lives inside the manifest. Do not name it
  `*_config.json` / `schema_*.json`.
- **A miner-backed run HARD-FAILS** on a missing, unreadable, invalid or empty provisioning
  manifest, before any coordinator construction or dispatch (`8600e75`).
- **Status vocabulary, load-bearing:** **`UNAVAILABLE`** = a required verification was attempted
  and could not complete → fatal for a miner topology. **`NOT_APPLICABLE`** = this path never
  needed the check. *"We needed it and could not get it" is not "we did not need it."* An unknown
  `remote_execution` keeps the `UNAVAILABLE` reading.
- **`remote_execution=False` is a topology statement, NOT a bypass** — a local run that still drives
  the full-fleet coordinator performs remote execution and must not declare otherwise.
- **Lifecycle (TB rulings 2026-07-30/31):** midday and evening use independently selected
  equipment — **combined-session sequential sieving is non-certifying and prohibited by default;
  production re-optimization is per-session.** Combined-container order carries no PRNG-advance
  meaning; do not re-sort the dataset chronologically (migration cancelled). The ruled scraper design (6-P2, **not yet built** — `CORRECTION_REQUIRED` is in no `.py` at `6ccc4f3`):
  **append-only immutable versioned files + an atomic pointer manifest** (not a bare symlink). Two walls: publication prefix (a
  **record-sequence** check, never a byte-prefix test) and accumulator input (exact input-manifest
  digest match). **Append-only does NOT make prior scores valid on the next version.** Corrections
  make a **new lineage**; the scraper stops with `CORRECTION_REQUIRED` and may not create it
  autonomously.

### 2.11 Fleet authority
**The sole fleet authority is the frozen, run-scoped Resolved Execution Set** (`63e627f`; admission
bound `eff6616`; `execution_set.py:537` `resolve_execution_set`, freeze `:736`), created after backend and rig-profile selection and before dataset verification,
GPU verification, coordinator construction or dispatch. **WATCHER and the CLI invoke the same
resolver.** **A partial set must be explicit and frozen before the run — never inferred from which
workers happened to answer**, and unknown miner workers must not become eligible merely because
they connected. Both topologies are retained as profiles; the selected profile decides the
endpoints. A local single-GPU run refuses while any rig is down; the approved refinement must come
through the shared resolver, never by weakening `require_fleet`. *The six older mechanisms:
`docs/FLEET_STATE_REQUIREMENTS_v1.md` §0, §5; archive §2.11.*

### 2.13 Control chains, end to end
*Which knobs reach execution. Every row is governed — none is a new finding. Rows are as of v27.1;
re-check before citing one as current.*

| chain | emit → validate → apply → execute | state |
|---|---|---|
| per-direction thresholds → kernel | ✅ ✅ ✅ ✅ | **WORKS** (D6 + `8a55a68`) |
| dataset identity → all nodes | ✅ ✅ ✅ ✅ | **WORKS** (P0.5 + Q2 closure) |
| fleet definition → the run | ✅ ✅ ✅ ✅ | **WORKS** — Resolved Execution Set (`63e627f`, `eff6616`) |
| worker loss → failure matrix | ✅ ✅ ✅ ✅ | **WORKS** (`ee0db06`) |
| miner kernels → independent reference | ✅ ✅ ✅ ✅ | **WORKS** — transfer gate (`d98298c`) |
| Optuna `skip_min`/`skip_max` → hybrid kernel | ✅ ✅ ✅ ✗ | dies at `_hybrid_prefix`; the skip-OUTPUT work does NOT fix this (§8) |
| Optuna `offset` → forward hybrid | ✅ ✅ ✅ — | now drives `window_anchor`; `generator_phase` = 0 by design (§2.53) |
| `skip_learning_rate` → kernel | ✅ — — ✗ | kernel hard-adapts at 1.0 |
| Advisor → `search_strategy` | ✅ partial ✗ — | dies in the override dict. **Autonomous application NOT approved** (v27.1; see the note below the table) |
| Advisor → `strategy_recommendation.json` → WATCHER | ✅ ✅ ✗ — | no code reads the file; the working path is in-memory |
| diagnostics → Step-5 retry params | ✅ ✅ ✅ ✗ | filtered at the step boundary — **deliberate** |
| GPU `skip_sequences` → ML features | ✅ — ✗ — | discarded in `extract_survivor_records` (`window_optimizer_integration_final.py:125`); kills 3 features |
| `forward_matches`/`reverse_matches` → ML features | ✅ ✅ opt-in — | merged only with `per_seed_sieve_features=on` (`survivor_scorer.py:79-82`) |

**Reserved authority (human only):** feature engineering · survivor thresholds · sieve
strategy/mathematics · window-optimizer logic · PRNG-family authority · scoring logic ·
meta-optimizer search space · model families · policy authority. *(Since 2026-11-30 the walk-forward
gate, not a person, approves each change WATCHER applies within registered switches and limits —
`CLAUDE.md:63-67`, rule 3. Whether that changes any area above is the owner's call; until he rules,
read the list as written.)*

**No look-ahead (S176 §7 Phase C) is NOT superseded** — the driver, the grader and the walk-forward
gate still use it (owner 2026-12-10, `docs/drafts/governance_stages_20261210/RESEARCH_s185a.md`). The
S176–S179 stage rules (BOOTSTRAP, CALIBRATING, GOVERNED) were planning, never built; the S179
implementation did not land (`docs/CHAPTER_13_AUDIT.md:506`).

### 2.14 The dataset, measured — invisible to every repo-scoped search
`daily3.json` is gitignored, so **no clone-based audit can see it.** Measured on VM101 2026-08-02:
18,068 records, `2000-01-01 evening` → `2026-02-26 midday`; session values exactly
`{evening, midday}`; canonical order **(date ascending, evening BEFORE midday)**; **1,038 of the
single-session dates are 2000–2002** (the evening-only era). Hence: **"both sessions required" is
wrong**, and a terminal-date rule must be a post-dedup **session-set** test — `{midday}` defers ·
`{evening, midday}` and `{evening}` publish · anything else fails validation. *(Counts are of that
date; the dataset has grown since.)*

### 2.15 Three-hop parameter route — a new Step-1 parameter dies silently at hop 1
1. `agent_manifests/window_optimizer.json` → `default_params` — **WATCHER's step-scoped filter DROPS
   any key not declared** (`agents/watcher_agent.py:2629-2650`, `allowed_params` `:2646`);
2. the explicit kwarg at the call site (`window_optimizer.py:1108`);
3. the method signature (`window_optimizer_integration_final.py:2782`).
Adding only hop 3 gives a parameter that never receives a value from production. **Gate the route,
not the parameter.**

### 2.16 The record's `trial_number` is NOT `optuna_trial.number`
`trial_number` is a **process-local 1-based ordinal**, seeded on resume from
`resume_record_ordinal_floor` (`window_optimizer_integration_final.py:3719`, `+= 1` at `:3742`); `optuna_trial.number` is study-scoped
and 0-based. **`trial_number` is part of the replay key `(seed, trial_number, skip_mode)`** — a guard
on `trial.number` does not close a replay-key collision.

### 2.17 Fleet lessons that outlive any one launch
- **The fleet is 25 GPUs: VM101's one RTX 3080 Ti plus 8 RX 6600 XT on each of the three rigs**
  (`distributed_config.json:6`, `:15`, `:26`, `:37`: `gpu_count` 1 + 8 + 8 + 8). **25 is
  owner-mandated** — the second 3080 Ti was waived, not added (archive §2.17; `CLAUDE.md:191` notes it
  is free to pass through to VM101).
- **The rigs are deployment targets, not working copies.** **Digest comparison, never
  `git rev-parse`, is the parity evidence** — verify by importing on the target and reading
  `sys.modules`, and have each probe print its own `socket.gethostname()` so three machines cannot
  be one machine answering thrice. *(In August 2026 the rigs ran mixed-vintage stale code and
  several facts were withdrawn — archive §2.41.)*
- **An unobserved criterion reports `UNAVAILABLE`, never `PASS`** — e.g. "no
  `GCVM_L2_PROTECTION_FAULT`" when the host kernel log was not read (VIR-1). GPU kernel messages are
  on the Proxmox hosts, not in the CTs (`CLAUDE.md` §3).
- **Naming N+1 eligible identities and letting whoever answers fill N is not an explicit N-worker
  set** (Beta's correction to Alpha) — "no execution consequence" sidesteps the contract.
- **"Phase 7" is overloaded:** the Phase 7 marked COMPLETE in Chapters 10/12/13 is WATCHER dispatch
  integration (Feb 2026); **S172 Phase 7** is the 25-GPU saturation + WATCHER soak.
  `SOAK_TEST_PLAN_PHASE7_v1_0.md` belongs to the first.
- **Chapter numbers are not step numbers** (§0.6). Chapter 2 is closed at `ef4b1c6` + content gate
  `09bbfbf` and **its §6 carries the three-lane CRT proof**: `(output % 1000) && (output % 8) &&
  (output % 125)` is **exactly equivalent** to `% 1000` (1000 = 8 × 125, gcd 1) — not extra
  filtering power; it runs in 43 of 44 kernels (the exception is `prng_registry.py:773-774`).
  Chapters 1–14 all have audits now (`docs/CHAPTER_*_AUDIT.md`).
- **The v1 catalog's Runtime Data table was wrong in every row: runtime-artifact sizes are not
  catalogue facts.**

### 2.18 D3.0-B — the legacy converter, and the narrowed Phase-6 scope
`convert_survivors_to_binary.py:291-292` fabricates `'java_lcg'` for a record with neither `prng_type` nor
`prng_base` instead of failing closed. **Beta ruled it OPEN and REQUIRES COMPLETION** (not waived,
not superseded). **Phase 6 is certified for the demonstrated miner/finalizer path; legacy
conversion and dormant legacy-writer surfaces are UNCERTIFIED. DO NOT INVOKE THE LEGACY CONVERTER
UNTIL D3.0-B CLOSES.** Bounded scope when done: canonical fail-closed resolver · keep valid
`prng_type` precedence and `prng_base` fallback · reject records with neither · remove or
hard-retire divergent encoding tables **including rerunnable patch scripts** · gates and mutants.
*(Step 2 no longer calls the converter, `run_scorer_meta_optimizer.sh:6-11`. D3.0-B is tracked at
`docs/TODO_CONSOLIDATED.md:636`: not placed, not scoped, waits on REVIEW.)*

### 2.20 What the system is — and the two learners
**The authoritative statement** (`docs/BIDIRECTIONAL_SIEVE_MATHEMATICAL_WHITEPAPER.md:158-167`):
*"Loose thresholds are not a weakness — they are a mathematical necessity to expose a learnable
structure. ML does not guess."* **TFM = functional mimicry of PRNG surface output. NOT seed
recovery, NOT state reconstruction.** A GPU sieve scores every candidate seed twice; what survives
loose thresholds is a **manifold**, not a shortlist; each survivor is characterised into features; a
model ranks them against a label computed on data the sieve never saw; **the top-ranked survivors
each vote their own generator's next value**, regenerated with that seed's own skip, into a pool.
The claim is that survivorship plus ranking beats `k/1000` (`evaluate_pools.py`).

**THERE ARE TWO LEARNERS. DO NOT COLLAPSE THEM** (owner correction 2026-08-08):

| learner | stage | learns over | uses window_size / offset? |
|---|---|---|---|
| **Optuna TPE** | Step 1 | window_size, offset, skip range, sessions, thresholds | **YES — its search dimensions** |
| **Trees and the NN** | Steps 4–5 | the 89 survivor-derived features | **NO** (§2.3) |

- **A survivor is a scored candidate, not a verdict** (`CHAPTER_2`). "Most likely seeds" describes
  Step 5's output, not Step 1's.
- **The window optimizer is NOT a sieve itself — it finds the best window parameters**
  (`instructions.txt:4368-4371`); the sweep is **global per `prng_type`, never per-draw**.
- **The kernel models every real-world gap as "advance N more steps"** — one unbroken trajectory,
  no machine identity, no A/B RNG, no reseed. **That is not automatically a defect**: the sieve is a
  candidate filter, not a state-recovery attack. Per the draw procedures the machine is selected
  **per draw session**, there are exactly two automatic machines, each with two RNGs.
- **No search bound's VALUE has a derivation anywhere** (`skip_max`, `offset.max = 100`, window size).
  The manifest's `offset` `max: 2000` has no `args_map` entry and no CLI route — inert.

### 2.21 The 150-draw confound — read before citing any historical empirical result
**Every empirical result before the window-anchor separation came from `data[0:150]`, and the
default still does:** `offset ≤ 100` (`distributed_config.json:80`) plus `window_size ≤ 50` cap the
reachable filtered index at **149**. The cap is lifted only opt-in — `--derived-anchor-domain` and
`--anchor-holdout-guard` (`window_optimizer.py:1945-1953`); the discovery boundary is a build-order
item in `docs/TODO_CONSOLIDATED.md`. Selectivity spread, feature importance, survivor counts, S112's W8 result and S107's
flat-signal finding were all measured on 2000–2003 draws. **No conclusion drawn from that
historical trial data can distinguish "property of the system" from "property of that window."**
By default the CA-procedures-governed era (from 2021-06-09, ~19% of records) is unreachable. **Raising
`offset` is NOT a config change** (Chapter 2 F-4: one scalar drove both the history slice and the
generator pre-advance) — the repair is the window-anchor / generator-phase separation (§2.53).
Related law, firewalled: `offset = train_history_len` (`DAILY3_CONSUMER_CONTRACT_v1.md:185`, "THIS
IS THE LAW") — the array index IS the generator advance count, so any insert/delete/dedup/re-sort
silently invalidates `holdout_hits` → `holdout_quality`.

### 2.22 Trial-level vs per-seed — a recurring category error
**`bidirectional_selectivity` is TRIAL-LEVEL**: computed once per (trial × skip-mode) and stamped
identically onto every survivor record of that trial (`window_optimizer_integration_final.py`,
"Trial-level context (same for all seeds in this trial)"; miner path `utils/canonical_records.py`).
Already governed (`STEP2_BIDIRECTIONAL_SIEVE_DESCRIPTIVE_TRACE.md` marks it TRIAL-AGG). The S103 →
S104 → S107 → v4.1 → v4.2 lineage repeated this error; both v4.1 and v4.2 were RULED.
**Standing rule: before using ANY survivor-record field to rank or discriminate SEEDS, verify it is
per-seed.** Trial-level scalars are well-formed for ranking **trials** (confounded by §2.21 on
historical data). *`feature_registry.json` files it under `/per_seed_features/` — recorded 2026-08-08.*

### 2.23 Owner corrections that govern how the sieve is argued about (2026-08-08, binding)
1. **The target is the pool hit rate, not 100% and not a unique seed.** No survivor must explain the
   whole series. *(The 2026-08-08 record said ~65–85%; the current owner statement is "an edge over
   `k/1000`. It is not 100%" — `CLAUDE.md:47`. Cite that.)*
2. **The generator family is a substrate, not a hypothesis about the machine.** `java_lcg` is one of
   **44 `KERNEL_REGISTRY` entries** = 11 base families × {base, `_reverse`, `_hybrid`,
   `_hybrid_reverse`} (`prng_registry.py`). If it stops fitting, another family is tried; if **no**
   family beats `k/1000`, that is a fitting failure, never an identification one.
3. **A two-source mixture does not break a pool** — some survivors mimic one source, some the other.
- **A skip-pinned trial (e.g. derived `skip = 9`) is a DIAGNOSTIC ARM, never a production config** —
  narrowing skip is a manifold contraction. A chronologically combined stream is not constant-skip,
  which strengthens the prohibition on combined-session sieving.
- **VOID, do not re-inherit:** "if each digit is its own selection the sieve can never succeed"
  (digit features already sit in the feature vector, `survivor_scorer.py`, S119); "the two-machine
  mixture is fatal"; "`java_lcg` has no support"; "manifold composition already measured" (no such
  measurement exists). *Full reasoning: archive §2.23.*

### 2.50 Operate like crypto miners — a forward constraint
**Persistent daemons that pull work. Never launch-per-unit.** PWC's `GCVM_L2_PROTECTION_FAULT`
tracked the launch storm (~17K kernel launches/trial) across every transport, a code revert and a
package rollback. RANGE-MINER's **~52 launches/trial is the design target, not an incidental
property.** **Any change that raises per-trial launch count is a change to this constraint and must
be treated as one** — the fault was avoided, not eliminated. *"Let's batch smaller for better GPU
utilization"* is the sentence that walks straight into it. The same constraint binds PWC as a
backup. **When the owner names an architectural constraint repeatedly, treat the repetition itself
as evidence that the current plan is wrong** (four months passed between his instruction and
RANGE-MINER).

### 2.53 Window-anchor / generator-phase separation — the binding semantic contract
Design: `docs/PROPOSAL_WINDOW_ANCHOR_GENERATOR_PHASE_SEPARATION_v1_1.md` (design gate closed at v1.1;
Brief I and II implemented — acceptance status is current state, `docs/TODO_CONSOLIDATED.md`).
**As built it differs from v1.1 in two places:** `search_bounds.offset` is **still in**
`distributed_config.json:80` (the design said removed outright), and the derived anchor domain is
**opt-in** (`--derived-anchor-domain`, `window_optimizer.py:1945`). The worker reads the anchor via
`require_window_anchor` (`miner/range_miner_worker.py:857-859`); the legacy reverse engine has a
historical-only guard (`reverse_sieve_filter.py:104`).

| name | means ONLY | lives |
|---|---|---|
| **`window_anchor`** | which observed records form the residue window: `filtered_data[anchor : anchor+window_size]` | **host**, residue construction |
| **`generator_phase`** | how many generator-state advances occur before the first comparison | **device**, the existing kernel `offset` argument *where one exists* |

**Never reconstructed from one another. Never emulated** — on a variant with no phase input,
`generator_phase` is **0 / UNSUPPORTED**, and may **not** be faked by changing the anchor, the skip,
the seed or the residue slice.

**THE TERMINOLOGY LAW.** An **anchor** is a window *start index*; a **record envelope** is the union
of records a set of anchors+windows can reach. **100 is the historical ANCHOR ceiling; 149 is the
historical RECORD-ENVELOPE ceiling** (= 100 + 50 − 1). They are never interchanged. Anchor 149 with
window 50 reaches record 198; the control domain is `[0, min(100, N_filtered − window_size)]`, and
AC3 asserts anchor 149 with window 50 is NOT in `control_era`.
- **Kernel ABI FROZEN for v1**; independent phase for the four no-phase forward hybrids would be
  **DEP-ABI-V2**, a separate certification behind its own ruling. **Independence is proven actively**
  — a synthetic nonzero phase on a supported ABI; zero observed on both paths is not evidence (AC1).
- **`generator_phase = 0` for v1 and D.1 — not an Optuna dimension, not WATCHER-tunable.**
- **The derived anchor domain (when enabled) is derived from the data; widening is impossible by
  construction.** An out-of-domain anchor raises.
- **The 22-array wall stays closed** — anchor fields are metadata only. **`anchor_era` is provenance,
  not authority**: a string saying "governed" is never proof.
- **The Step-3 consumer law `offset = train_history_len` is firewalled** (called
  `continuation_phase`); changing it needs its own ruling.
- **Post-separation phase-zero populations are NOT legitimate regression comparators to historical
  populations.** D.1: midday OR evening, never combined; everything but the anchor held constant.
- `skip_min`/`skip_max` hybrid-search semantics are out of scope here (§8).

### 2.G Rules the Gate-12 campaign produced that still bind
*(Each rule below came out of the Gate-12 campaign or a closed repair. The full text, and why, is
in the archive under the § given. Read it before arguing with a rule.)*

**Gate discipline**
- **A principle with no enforcing gate is not a control** — for every principle ask "what would
  fail if this were violated?" A gate that passes on a fact it does not check is worse than none.
  **Read the assertion, never the tally** (§2.44).
- **Three independent falsifiers**: reviewer, adversarial fixtures, real execution. Fixture
  dimensions come from **outside the implementer** (§2.30).
- **Never route a change to keep a count gate green** — supersede it with a property gate. An exact
  count is **never** sound proof of authorization; key presence is not evidence — parse the
  **emitted line**, not the dict. Do not revert FAIR-4/0 to `50/50` (§2.48, §2.52).
- **Do not renormalize missed gate fields into passes.** "Made observable" is not "observed"; **no
  decision logic consumes the field-6 instrumentation.** The debt rule: a known docstring or comment
  fix rides the **first commit that legitimately touches that definition** (§2.49, §2.51, §2.52).
- **Fix defects FIRST, then supersede byte-identity guards** — re-pinning to defective source
  certifies the defect. Structured fields carry machine truth; never scrape prose for a fact (§2.27).
- **Measurement before remedy.** Refute an alternative by positive control, not assumption; do not
  overclaim causation across observation gaps; state bounds precisely (§2.36, §2.38, §2.47).
- **Unobservable is `UNOBSERVED`/`UNAVAILABLE`, never `0`** — rows are born UNOBSERVED; a probe
  that cannot tell `UNAVAILABLE` from `0` must say so. A terminal decision that leaves no execution
  record is not observable. Rig logs not read are **unexamined, not silent** (§2.26, §2.28, §2.31, §2.32).
- **A clean run is not evidence the recovery path works; non-reproduction is not closure** (§2.34).
- **A verifier must check that the real production call shape ran** — `G-PROD-SHAPE`
  (`tests/gate_s172_prod_shape.py`) rejects a substitute `self.staging_dir`, a CLI-only
  `--miner-output-dir` standing in for the manifest, and a staging value not originating from the
  manifest. Every earlier certified miner run failed those three checks. It ran 2026-08-22 and failed
  15 pass / 6 fail (archive §2.54; acceptance status in `docs/TODO_CONSOLIDATED.md`).
- Gate 22: **never widen the allowlist** — it self-clears on a clean tree (§2.33, §2.52). Order gates as
  **fans, not chains**, each arm stating what it owns (§2.42).

**Runs and completion**
- **Only canonical publication counts as completion; GPU completion is not.** All completion
  conditions in the **same run** — **nothing composes across attempts**; dry runs earn no credit (§2.29, §2.33, §2.43).
- **No mid-run intervention.** A sizing refusal is a legitimate result — **do not shrink the seed
  count.** A GPU-gate refusal is not permission to launch with fewer devices: **no automatic
  downsizing** (§2.29, §2.33).
- **A fresh nonce every launch**; burned nonces stay burned (§2.43). A valid sentinel is not
  liveness (§2.43).
- **Saturation = ≥25 distinct workers simultaneously compute-active AND queued stripes still
  available** — "25 used eventually" is not saturation; occupancy is `state='claimed'` only. **The
  concurrency sampler arms before the first `StripeAssign`; a sampler gap breaks the window and is
  annotated, never bridged.** Simultaneity and turnover verdicts are
  never collapsed; a verdict over an unknown number of missing samples is not evidence (§2.25, §2.28).
- **Never sum or average per-stripe `elapsed_s` into fleet throughput, and never divide the cluster
  figure by 25 to get a per-card rate** (§2.24, §2.31).
- **Parameter traps (permanent):** `max_seeds`, not `seed_count` (WATCHER drops it) · `trials`, not
  `window_trials`, for the CLI · booleans are flag-only (false omits the flag) · set
  `worker_pool_size` explicitly — but **never raise it to mask a defect** (§2.25, §2.26, §2.29).
- **The live miner ledger is `/home/michael/miner_staging/miner_ledger.db`**; the copy in the project
  root is stale (§2.31). **Forensics start from the first terminal event in time, worked forward** (§2.25).
- **Survivor counts after a withdrawn fact are "not invalidated by this finding", never "proven
  unaffected"**; do not restate the withdrawn forms (§2.41).

**Seed domain and coverage**
- **The discovery domain is `[0, 2³²)`; no run begins at, crosses or publishes outside it**, and the
  domain max is **imported, never restated**. The pre-dispatch domain wall covers all three
  execution paths (§2.24).
- **Coverage Ledger v1 is append-only — `PRAGMA recursive_triggers = ON` is load-bearing**
  (without it `INSERT OR REPLACE` can delete a row; `utils/seed_coverage_ledger.py:711-715`);
  **`record_publication` is the only certification door;
  publication is the evidence wall.** Coverage identity is `prng_base` + `skip_modes_executed` with set
  containment (`_reverse` is a direction, not a mode). The cursor is the **first uncovered seed**;
  WATCHER does not force it — **supply the first-gap `seed_start` explicitly.** The legacy
  `exhaustive_progress` tracker is deauthorized (§2.24).
- **The retention bound is derived (a MAX over workers), never hardcoded — never transcribe the
  numbers.** Staged shards are retained through the TrialCommit attempt; delivery and cleanup are
  independent durable phases; resume gates on cleanup status. One active trial per coordinator; a
  coordinator that dies mid-trial is failed, not resumable. **An operator value below the derived
  retention bound fails closed before the first `StripeAssign` — a warning is not enough.** A
  preflight plan that cannot be persisted fails closed before dispatch. Incremental Phase-5 assembly
  and mid-trial ack are **not authorized** (§2.24, §2.26).

**Coordinator, staging, leases, admission**
- **Staging capacity is infrastructure state, never a worker or stripe fault** — never fix it with
  seed caps or stripe geometry, and **no worker is ever shed** for a coordinator capacity problem.
  Sizing derivation fails **closed**. Credits match by `credit_id`, never by socket. **The terminal
  summary must never raise.** A resume credit ends at **disposition**, never at `inbound.put`; the
  one-result barrier sits **before** `recv_msg`; the pause exemption never stops genuine silence from
  expiring a lease. For F1, read the **last** of the three rulings. If code lands ahead of review,
  disclose it up front (§2.19, §2.40).
- **Leases:** `schedule_pending_stripes` is the **only** creation site; undispatched backlog has no
  lease; the one-active invariant **raises**; renewal is forbidden for the wrong worker, stripe or
  attempt; the lease origin is read fresh before each claim — **do not move the serve-loop `now`**;
  the frozen cohort governs every `pending → claimed`; **nothing infers intent from string shape**.
  Abort cleanup leaves **no** runnable stripe, pending backlog included. Keep `loop_now_age_max`
  live. `lease_expires_at − 300` is the last accepted **progress**, not the claim time;
  `assignment_active_at_loss=false` proves nothing on the explicit-shutdown path. In constant phases,
  ending the trial at once with no retry is **correct**, not a retry defect (§2.25, §2.27, §2.36, §2.45).
- **Connections:** `connection_id` is run-scoped, **never `fileno()`/`id()`**; eligibility is consumed
  once per connection; reconnect is **transport** recovery, never assignment replay; one live socket
  per identity, never force-replace; identity compares through the `IDENTITY_FIELDS` allowlist. The
  reconnect budget is cumulative and **read** from the admission timeout, never redefined. Close
  intent, reader exit and worker disconnect are separate records — **never fused**. Rejected remedies:
  switching to PWC, admitting disconnected frozen identities, relaunching per stage, widening the
  admission timeout. The fleet launcher completes when every dispatch is dispositioned, not when the
  workers exit (§2.32, §2.40, §2.42).
- **Admission:** `serve_timeout` stays `None`; `expected_workers` is not reduced dynamically; a clamp
  records **both** counts in `set_id`. The admission window re-arms only when `stage_idx` changes;
  maintenance runs regardless of the eligible count. The execution-set read counter is unconditional
  — an empty read is the case that matters (§2.12, §2.12b). The liveness memo **never caches
  negatives**; the invariants R-1..R-4 left unchanged stay unchanged (§2.48).
- **Hands off:** do not patch or weaken the `MinerIngressError` provenance wall (a symptom); D6 is
  exonerated — do not modify it; Optuna raw→canonical quantization — "do not change this yet"; no
  further drain remedy is authorized; **do not reopen R-1** (§2.25, §2.36, §2.49).
- **Re-evaluate R3-4 whenever the scheduler, requeue or claim authority changes** (§2.48).

**Clean tree and parity**
- **One clean-tree predicate from admission to D3.5, imported by identity, never reimplemented**; a
  producer exception is `UNAVAILABLE`, never clean. **Do not weaken D3.5** — no runtime-residue
  allowlist, no `.gitignore` exception, no filename bypass. **Never clean the tree and finalize
  after the fact** (§2.34, §2.35).
- **Parity is content, never git identity** (full 64-hex SHA-256); a missing file, malformed output
  or unavailable SSH is **REFUSE, never advisory**; the ten-file set is not narrowed (§2.42).
- **WATCHER: an explicit subprocess/finalization failure must dominate file-existence heuristics**
  (§2.34; repaired `b6cb789`, `cf9edaa` — `docs/TODO_CONSOLIDATED.md:847`; keep it that way).
- **NPZ payloads stay out of git; git is not the accumulator backup** (§2.49, §8).

## 3. SUPERSEDED — in repo, NOT current

**The full register is `docs/PROJECT_FILE_CATALOG.md` §6** — §6.1 superseded facts and targets with a
*cite-instead* column; §6.2 the v1 Runtime Data table (wrong in every row); §6.3 superseded document
**versions** (*read the last one only*); §6.4 whole-document staleness warnings; **§6.5 — statements
true on 2026-08-03 and false now.** The catalog itself dates from 2026-08-20: for anything later,
`docs/TODO_CONSOLIDATED.md` §5 (SUPERSEDED items). **Not in the catalog:** the
`window_optimizer.py:450` docstring · "the writer is unconditionally frozen" (D6 added one approved
`backend=None` seam) · `feature_importance.py`'s 60-name list, stale by 31 against 91/89.

**`docs/CHAPTER_2_BIDIRECTIONAL_SIEVE.md` is NOT a superseded fragment** — the 34-line fragment at
`248e48c` was destroyed and restored; the live chapter is audited and closed at `ef4b1c6` (content
gate `09bbfbf`), and its §6 carries the three-lane CRT proof. **The catalog's §2 gives its closure as
`81ef3f1`, which is wrong** (`81ef3f1` adds only the closure brief). *The index is authoritative on
what exists, not on every commit it cites — §1.2 applies to it too.*

## 4. FROZEN — reuse, never reimplement
- **`canonical_map_hash()`** (`utils/run_finalizer.py:486`, **exported**) — SHA-256 over canonical
  JSON of `ENCODING_VERSION` + `PRNG_TYPE_ENCODING` + `SKIP_MODE_ENCODING`. **`ENCODING_VERSION`
  alone is insufficient:** `tests/test_prng_encoding.py` pins `len(PRNG_TYPE_ENCODING) == 44`, so
  **renaming a registry key preserves both the count and the version string while renumbering every
  id after it alphabetically.**
- **The three pre-L2 protections**, live order at `utils/run_finalizer.py:1606-1611`:
  `_validate_raw_candidates` (`:665`) · `_validate_candidate_coverage` (`:558`) ·
  `_validate_candidate_identity` (`:634`). **All private, none in `__all__` — import anyway or
  extract; never fork.**
- **`utils/prng_encoding`** — the string↔uint8 codec. Exists because **three divergent hardcoded
  dicts once collapsed unknown/hybrid `prng_type` to `0`**, destroying provenance.
- **`_l2_sort_key` / `_select_l2_winners`** (`utils/run_finalizer.py:690`, `:714`, Ruling D):
  highest **float32** score → lowest `trial_number` → constant-before-variable *within a trial
  only*; same-trial/same-mode collision raises `AccumulatorConsistencyError`. Comparing
  pre-rounding float64 **is the defect this converts away.** Import; never fork.
- **D3.5 finalizer-owned root symlinks** — a regular file there makes `finalize_run` raise
  `PublicationError`.
- **D5 §6.7.A compressed-artifact ban** — scoped to worker *transport* artifacts. The D6.1
  **checkpoint may be compressed**; deliberately separate. Do not harmonize.
- **The 22-array NPZ contract**; the D3.25 four-map ingress contract.
- **`distributed_config.json` bare-metal addresses** (`.120/.154/.162`) — deliberate; the rig
  profile selects the CT100 endpoints (`CLAUDE.md:188`). **Not a bug, must not be corrected.**

## 5. VERIFICATION INTEGRITY (VIR-1…6) — binding
`docs/VERIFICATION_INTEGRITY_STANDARD.md`. Adopted after three incidents of *a check that was
not checking, presenting as a pass*.
**VIR-1** verification must prove its own execution; silence/truncation/reporter death/an
inaccessible surface is never a pass. **VIR-2** vacuous-capable detectors need execution proof
· **clean control** · **fault-injection (positive) control** · detector independence (*not
interchangeable terms*). **VIR-3** terminate in `PASS | FAIL | UNAVAILABLE | INCOMPLETE`; only
`PASS` accepts. **VIR-4** cleanup must not kill its reporter. **VIR-5** unobservable is not
clean. **VIR-6** audit scope must match the claim; declare searched **and** unavailable
surfaces.

> **⚠ VIR-6 ADDENDUM — `docs/` IS A MANDATORY SEARCHED SURFACE.**
> For **any** claim about intent, design rationale, absence, "why does this exist", or whether
> something is known — **`docs/` and the governance trail must appear in the declared searched
> surfaces.** A declaration listing only code surfaces is **INCOMPLETE ON ITS FACE**, and a
> reviewer must reject it on sight.
>
> *This exists because of a specific failure.* Chapter 3's audit declared six searched surfaces —
> gitignored files, `git log`/`git show`/`git log -S`, `git check-ignore`, the live VM101
> filesystem, live Python imports, live execution of `run_trial`. **`docs/` was not among them.**
> The declaration read as rigorous and Alpha approved it. In the same session Alpha claimed the
> three-lane CRT test was undocumented **while `docs/CHAPTER_2_BIDIRECTIONAL_SIEVE.md` §6 sat
> committed**, and nearly submitted to Beta a "finding" **Beta had already ruled on** in
> `docs/TB_RULING_REQUEST_STEP2_v4_2_SIGNAL.md`.
>
> **The convention treated code as the world and documentation as commentary. It is the reverse
> that is true: the code says what it does; the documents say what was decided.**

Gates should extract and execute the **live source** of the call site (AST), not match text —
`2389b61` reverted a fix by whole-block replacement; a text anchor would have gone green.

Every brief carries:
```
Verification-integrity controls (VIR-1…6):
- execution proof:      - clean control:      - fault-injection control:
- completion sentinel:  - unavailable-observer behavior:
- audit claim scope:    - searched surfaces:  - unavailable surfaces:
- governance trail searched (TB_RULING*, PROPOSAL*, TEAM_ALPHA*):  - chapters searched:
```

## 6. TOPOLOGY — `CLAUDE.md` §3 is the authority
**Rigs and Zeus run Proxmox only; there is no `boot-proxmox` step** (row B127; `CLAUDE.md` §3, owner
2026-11-28 and 2026-12-07). Workload endpoints: VM101 `192.168.3.177`; CT100 workers `.122` / `.156` /
`.164` on hosts `.121` / `.155` / `.163` (`host = rig+1`, `CT100 = host+1`). `distributed_config.json`
keeps the old bare-metal `.120`/`.154`/`.162` on purpose; **the rig profile is the selector — do not
"correct" the file** (`CLAUDE.md:188`). Facts `CLAUDE.md` §3 does not carry:
- **Venvs differ** — VM101 `~/venvs/torch`, rigs `~/rocm_env`. All three CTs: 8 × RX 6600 XT, cupy
  13.5.1, gfx1032, native ROCm, **no HSA/GFX overrides** (the override was the legacy bare-metal stack).
- CT100 is an **unprivileged LXC**: the GPU kernel log is read on the Proxmox host.
- **`daily3.json` and `dataset_provisioning.json` are gitignored** — a fresh clone has no dataset and
  no fleet definition and cannot stand up a rig.
- **No agent reboots or powers a rig host without telling Michael first** (`CLAUDE.md:189`).
- A rebooted rig comes back as a Proxmox host with CT100 started. If a CT or its GPUs are missing after a reboot, that is a fault to diagnose, not a boot target.

## 7. WORKING AGREEMENTS
**`CLAUDE.md` is the operating contract and governs where this list disagrees** — authority (its
opening paragraph), the hard rules (§1: no agent commit or push; Michael dual-pushes; an agent
session never starts a pipeline run without Michael's yes for that run, while WATCHER may; no
hardcoding; fix forward; read live code; file hashes; no work branches), environment, reviews,
API-credit agents and context discipline. What follows is what `CLAUDE.md` does not say.

- **EVERY command must name its host.** ser8 = download target and `scp` source. VM101 = repo,
  all `git`, all rig SSH. *The single most repeated operational failure.*
- **`source ~/venvs/torch/bin/activate` before any test command.** A bare shell yields
  `CuPy not available` / `Optuna not available` — false reds. Watch for `(torch)`.
- **Authority (owner rulings 2026-11-11).** Michael is the final authority. **Claude = Team Alpha**,
  lead designer and coder. **Team Beta reviews; it does not approve, and its reviews are not
  binding.** Read an older "binding TB ruling" anywhere in the record as **Beta's recorded review
  position**, unless Michael adopted it. Beta/Alpha disagreements go to Michael with both positions.
  Never impersonate Beta. **Alpha contests a review with evidence** — that is its job, and it has
  produced Beta corrections twice (Ruling 20; the window-anchor sequencing error).
- **Review classes** (`CLAUDE.md` "Beta reviews"; `AGENTS.md` §2): Beta reviews **before commit**
  coordinator, worker and kernel code and the verifier and launch path of runs that count; **after
  commit** everything else. Every build gets an attack agent that did not write it, before any Beta
  round.
- **AN INHERITED ABSENCE CLAIM IS STILL AN ABSENCE CLAIM — SEARCH BEFORE AMPLIFYING IT** (owner
  correction 2026-08-08, binding). Alpha applies the search-first rule to claims it originates but
  not to claims it inherits from a Claude Code report, a Beta review, or a document. Evaluating a
  finding is not verifying it. **Before carrying any report's gap into a submission, a design
  decision or a statement to the owner, run the search yourself.** A finding scoped to ONE source is
  not a finding about the repo. *Four instances in one session, each caught by the owner, not by
  Alpha. If the owner is performing the verification, the rule is not being followed.*
- **OWNER RULE (2026-08-06): when several acceptable mechanisms exist, Alpha takes the structurally
  STRONGER one** — the one whose properties hold by construction rather than by inference. **Diff
  size is NEVER a tiebreaker against correctness-by-construction.** A review round costs days; a
  bigger diff costs hours.
- **⚑ SR-1 IS AN OPERATIONAL STEP (§1.3).** Before any change to a definition in
  `miner/range_miner_coordinator.py`, update every affected `DECLARED_CHANGED` set **in the same
  change**, each entry with provenance. Do not move the anchor; do not relax the exact comparison.
- **A comment asserting a concurrency property is a claim, not a proof.** Trace the interleaving, or
  demand a gate that drives N waiters through ONE release. **Concurrency changes need TRANSITION
  gates** (the pause→resume boundary), not only state gates.
- **Differential-worktree regression proof:** attribute suite reds under an uncommitted diff by
  running the suite in the SAME environment on the patched tree and on a clean clone of the base,
  then diffing the pass/fail lists. Only the differential is chargeable to the change.
- **Everything pushed is effectively public** — both remotes are dual-pushed and one is the public mirror.
- **Committed suites carry a host assumption:** gates inheriting the 16 GiB
  `staging_high_water_bytes` default red on hosts with a smaller free `$TMPDIR`. Not regressions; new
  gates set an explicit high-water.
- **Phase-4 Gate 22 builds `changed_py` from `git status --porcelain`, which includes UNTRACKED
  files** — a new test file reds it until committed. **Not a regression, and not a reason to widen
  Gate 22.**
- **Freshness probe is a content grep, not `head -1`** — probe a marker unique to the current
  revision (`grep -c "<current-hash>" <file>`).
- **`grep` eats leading-dash patterns as options** (`grep "--params" f` → rc 1, silent). Use
  `grep -e '--params'`. Same false-negative class as the pgrep self-match.
- **Final-state evidence discipline (standing):** the canonical-host run happens AFTER the last
  change, and the report is written AFTER that run — evidence describes the final artifact, nothing
  earlier.
- **Long suites: send output to a log file (`python3 -u <suite> > /tmp/<name>.log 2>&1`, or `nohup`)
  and read the summary. NEVER pipe a live run to `tail`** — it buffers and prints nothing until
  completion, so a live run is indistinguishable from a hang. Check for a **descendant** process
  before concluding a hang; a blocked parent burns no CPU.
- **Build a staging list from the report's "Files changed" section, never from recall**; **stage
  explicitly, never `git add -a`** (for Michael's landing).
- **A whole-file JSON rewrite is the `2389b61` mechanism.** Escaped-unicode churn in untouched lines
  means the file was re-serialized, not edited. Diff the **decoded structures**, not the text.
- **Never reuse a filename when uploading to chat** — same-named uploads arrive as **empty stubs**.
  **The repository is the fallback channel.**
- **`apply_s*.py` / `verify_s*.py` at the repo root are forensic only — never re-execute them** (§1.1).
- Prefer a session on VM101 for as-built questions — live source **and** live host. A clone is
  repo-only (VIR-6); chat-side reasoning is provisional.
- Briefs: one falsifiable question, a defined deliverable, a named report path. Separate
  *investigate* from *fix*. **Target: ≤3 review rounds — read first, then draft** (§9 item 22).
- **⚠ A SKILL REVISION LIVES IN THREE PLACES. Committing it updates ONE.**

  | copy | who loads it | how it updates |
  |---|---|---|
  | `docs/TFM_PROJECT_FACTS_SKILL.md` | nobody at runtime — the tracked source | Michael's landing |
  | `~/.claude/skills/tfm-project-facts/SKILL.md` on VM101 | **Claude Code**, on invocation | **manual `cp`** (back up as `SKILL.md.bak-vN` first) |
  | the Settings upload | **new chat sessions**, at session start | **manual re-upload** |

  **Nothing warns you when they diverge, and they have diverged silently twice** (2026-08-03: tracked
  v13, installed v6, Settings v11; 2026-08-20: tracked v26, installed v23). **A revision is done when
  all three are current and a FRESH session prints the Currency line verbatim.** A running chat
  session cannot be updated — start a fresh one. *(The installed copy has no backup outside VM101:
  row C19.)*

## 8. SEQUENCE — current state is in `docs/TODO_CONSOLIDATED.md`, not here
**The owner's build order is `docs/TODO_CONSOLIDATED.md` §0 "Build order (owner)"**; open items are
§3; what can start today is §2. **Definition of finished for RANGE-MINER (owner ruling 2026-11-11):
it can brute-force the complete seed space `[0, 2³²)` for `java_lcg`, measured as F1–F4**
(`docs/PROPOSAL_S172_COMPLETION_PLAN_v1_1.md` §2). The v27.1 "approved sequence" (D6.1 through the
window-anchor design gate, and the Phase-7 soak launch conditions) is in the archive as history.

**Cautions that outlive the sequence:**
- **Sampler-comparison sequencing (a correction TB issued against Alpha).** The certifying
  TPE-vs-random comparison **cannot** be scheduled merely after the skip-output work. Skip-output
  restores `skip_mean`/`skip_std`/`skip_entropy`; **it does NOT connect `skip_min`/`skip_max` to the
  hybrid kernels.** The comparison waits until hybrid search-input bounds have defined effective
  semantics, **or** it uses an explicitly phase-aware search space that does not pretend dead hybrid
  dimensions are active. **TPE is the production default by status quo**, not by certified
  superiority, and that is not authority for autonomous sampler selection.
- **Wall C caution:** `java_lcg_cpu` (`prng_registry.py`) applies skip **once before generating**;
  the kernel applies it **between every draw**. They agree only at `skip=0`. **Building a known-answer
  reference on it would validate the wrong semantics.** It is a separate bounded audit (done
  read-only `29a6cb9`); no fix is authorized.
- **Optuna:** constant-skip may run; hybrid exploration is **non-certifying only**; hybrid
  certification is **blocked** until skip bounds are live; authoritative studies need provenance
  binding.
- **A WATCHER launch with `--end-step` unset runs to Step 6** (`agents/watcher_agent.py:5116-5121`,
  `default=6`). A run meant to stop after Step 1 says `--start-step 1 --end-step 1`. **Chapter-13
  retrains are not bounded by `--end-step`** — `chapter_13_triggers.py:745` carries its own
  `STEP_SCRIPTS`; approve no retrain during such a run. Launch with `> log 2>&1` (confirmations go to
  stderr). On a Step-1-bounded run "Triggering Step 2" was benign and the abort signal was
  `STEP 2: Scorer Meta-Optimizer (run #N)` [UNVERIFIED at `6ccc4f3`: that string is not in the `.py`/`.sh`
  sources; check the live log format before relying on it].
- **`.s172_accumulator/generations/` is durable data.** Its backup is the owner's 2-hourly state
  backup (row C18, `docs/TODO_CONSOLIDATED.md:654`; status there). **Git is explicitly not that backup, and the NPZ payloads must not go back
  into git to fake one.**
- **Chapter claims were mostly wrong when first audited** — 9/41 accurate in Chapter 1, 17/55 in
  Chapter 3. Every chapter 1–14 now has an audit (`docs/CHAPTER_*_AUDIT.md`): read the audit beside
  the chapter before citing it.

## 9. SELF-CHECK BEFORE SENDING
1. Claimed something missing/broken/unwired/current? → anchor or **[UNVERIFIED]**.
2. **Proposing to remove, demote or simplify anything? → did I cite the doc explaining why it
   exists (§0.4)?**
3. **Did I READ the grep hits, or only count them?** (§1, fifth corollary)
4. Cited a metric or target? → check §3 **and catalog §6**.
5. Proposing something that already exists? (coverage metric, downstream_score, attribution
   engine).
6. Classified a capability from one module without tracing producer → artifact → consumer?
7. Changing a shared buffer, path or format? → enumerated every consumer?
8. System-scoped claim on repo-scoped evidence? (VIR-6)
9. **Named the host for every command? Included the venv activation?**
10. **Did I write "Step N" without saying which scheme — or read someone else's "Step N" as
    mine?** (§0.6) *The two schemes agree at 1, 3, 5, 6 and differ only at 2.*
11. **Did I search `docs/` and the governance trail — or only the code?** (§1.1, VIR-6 addendum)
12. **Am I relaying a dated document's finding as current state?** (§1.2)
13. **Does this contradict something I said earlier in THIS session?** *(Alpha stated Chapter 2 was
    closed and restored, then hours later reported its content as lost.)*
14. **Writing a rule? Enumerate every case in its input space and state the behaviour for each
    BEFORE submitting.** A rule validated only against the case that motivated it is untested.
    *(6-P2 REV3's terminal-day predicate was written for `{midday}` and never tried against
    `{evening, midday}`, where it defers forever.)*
15. **A ruling that says "decide X" is decided in THAT revision, not the next one.** *(Twice in
    D6.2.)*
16. Long thread? Verification discipline degrades — suggest a fresh session.
17. **Did I touch a coordinator definition without updating its `DECLARED_CHANGED` set?** (SR-1,
    §1.3) *And did every added entry carry provenance naming the change that owns it?*
18. **Wrote the handoff and kept the owner's rulings verbatim in `OWNER_RULING_*.txt`? If a ruling
    changed architecture, scope, build order or acceptance, did a tracked document get a line naming
    it?** (SR-2, §1.3; `CLAUDE.md:157`)
19. **Did I write `[0,149]` — or any record-envelope figure — as if it were an ANCHOR range?**
    (§2.53) *100 is the anchor ceiling; 149 is the record-envelope ceiling. Alpha committed exactly
    this category error inside the design written to eliminate it, and Beta caught it.*
20. **Am I citing a run as evidence for something it is non-certifying for?** *A pre-separation run
    cannot certify window-anchor semantics, F-4 repair, or governed-era reachability (§2.53;
    archive §2.54).*
21. **Am I restating a governed result in my own words where a ruling mandated the phrasing?** Quote
    it. *(The R-3 phrasing of archive §2.49 applied until both `_bp` falsifiers were observed in
    production; they have been — `docs/TODO_CONSOLIDATED.md:81`.)*
22. **Target: any brief closes in ≤3 review rounds.** D6.2 took five, 6-P2 took four, and **every
    round was an Alpha defect, not reviewer padding.** The import gate closed in one — because the
    existing gate was read in full before the brief was written. **Read first, then draft.**
23. **Did I judge a sieve, a filter, a survivor set or TFM by whether "the true seed" or "the
    generating candidate" is found, survives or ranks highly — or write "cannot succeed" / "does
    not work" about one?** (§0.0) *That is the state-recovery standard the project rejected. State
    the measured fact without a verdict, turn it into a hit-rate prediction against `k/1000` on
    unseen draws, name the measurement, and offer any alternative as a flag-selectable
    configuration beside the current baseline.* (Added v27.2; `docs/PITFALL_STATE_RECOVERY_YARDSTICK.md` §3–§4.)
