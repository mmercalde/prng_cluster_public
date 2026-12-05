# Reconcile: system map v1.2 against Beta's learning-loop overview (Part A, the old map)

Team Alpha task agent, 2026-11-28, worktree at main `5c0e8d2`. Documentation review only. No tracked
file edited, nothing committed, nothing launched. Every claim carries `file:line` or UNVERIFIED.

Short names used below:
- **MAP** = `docs/TFM_SYSTEM_MAP_AND_LEARNING_ARCHITECTURE_v1_2.md` (292 lines, dated 2026-07-28).
- **OVW** = Beta's draft `/home/michael/tfm_inbox/beta_docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md`
  (142 lines; its dashes and section signs were lost in transfer, so "4373" there means "43-73").
- **PBM** = `docs/PIPELINE_BEHAVIOUR_MODEL.md`.
- **C13** = `chapter_13_orchestrator.py`. **PSA** = `per_survivor_attribution.py`.
- **OR/** = `/home/michael/distributed_prng_analysis/logs/e2e_session/` (untracked owner records, main tree).

---

## Prior record

### 1. Searches run

All from the worktree root at `5c0e8d2` unless a path says otherwise.

| Command | Scope | What it found |
|---|---|---|
| `/bin/grep -n -i "SYSTEM_MAP\|LEARNING_LOOP_OVERVIEW\|PIPELINE_BEHAVIOUR_MODEL" docs/PROJECT_FILE_CATALOG.md` | catalog | map entry `:325`, PBM entry `:327`; no overview entry |
| `/bin/grep -rln "TFM_SYSTEM_MAP_AND_LEARNING" --include=*.md .` | whole tree incl. `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/exchange/` | 31 files cite the map (list in §1.2 below) |
| per-file `/bin/grep -n "SYSTEM_MAP\|system map"` | the 13 most relevant hits | the line anchors each cites (§1.2) |
| `/bin/grep -n "LL-[0-9]\|P0-A\|P0-B\|P0-C\|ranked_predictions\|F-PARITY\|A-NORM\|forward_matches\|transforms\|9B.3"` | `docs/TODO_CONSOLIDATED.md` | rows `:48`, `:61-62`, `:114-115`, `:120-121`, `:141`, `:161-163`, `:409` |
| `git log --oneline \| /bin/grep -i "LL-\|bundle\|attribution\|ranked"` | history to `5c0e8d2` | LL-1/2/3 `7cac105`, `3216bc4`; LL-6 `c16f990`, `2384024`; LL-7 `43caf0b`; LL-8 `a85adb1` |
| `ls OR/ \| grep -i OWNER`, then `cat` of six records | owner records | §1.2 |
| `/bin/grep -n "2026-11-24\|Amendment"` | `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md` | amendment `:10-26`, history `:294` |
| `/bin/grep -n "SYSTEM_MAP\|BEHAVIOUR_MODEL\|OVERVIEW" AGENTS.md CLAUDE.md` | both | **no hit**: neither file points at the map or PBM today |
| `/bin/grep -n` on `docs/BACKLOG.md`, `docs/LEADS.md` for the map | — | not reached by the 31-file list; not read further (see §4) |
| code reads (`grep -n`, `sed -n`) | the files named in §4 of this report | the status checks |
| `find /home/michael/distributed_prng_analysis -name attribution_cycle.json` | main tree | **none found** |

### 2. Documents that already decide, schedule or record the subject

- **Owner intent:** `CLAUDE.md:17-41` (yardstick), `:43-73` (learning loop; `:70` "It does not say every
  link is wired"); `AGENTS.md:19`, `:38`, `:69` (same, plus who decides).
- **Authority of Beta:** `CLAUDE.md:10-15` and `AGENTS.md:69` (owner rulings 2026-11-11: Beta does not
  approve, its reviews are not binding). `OR/OWNER_RULING_selfplay_contract_not_binding_20261123.txt`
  ("#3 is a beta rule - not binding unless you say"). Contract notice
  `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10-26` (owner amendment, 2026-11-24).
- **Gates NN-Q / NN-A dropped:** `OR/OWNER_RULING_item3_scope_20261127.txt` point 2 (cites MAP `:237`).
- **Order of work 2026-11-26:** `OR/OWNER_RULING_next_work_20261126.txt` (16:07: 1 LL-7/LL-8, 2 unit W,
  3 selfplay NN, 4 Step 2 repair, 5 trees per card, 6 loop wiring, 7 walk-forward, 8 practice streams).
- **LL-8 / WATCHER stage 2 / LL-9:** `OR/OWNER_RULING_ll78_plan_20261126.txt` (07:17, 07:22, 07:46).
- **Step 6 survivor source W2:** `OR/OWNER_RULING_W2_step6_survivor_source_20261127.txt`;
  `docs/CHAPTER_7_AUDIT.md:175-192` (B1).
- **Step 0:** `OR/OWNER_RULING_step0_build_20261128.txt`; `docs/TODO_CONSOLIDATED.md:132-133`.
- **Status records that already re-checked parts of MAP:** `docs/CHAPTER_13_AUDIT.md:43`, `:128`,
  `:149-158` (Blocker 0, hit-regression gate never opens); `docs/CHAPTER_14_AUDIT.md:64`, `:72`, `:122`,
  `:145`, `:213`, `:235`; `docs/CHAPTER_4_AUDIT.md:61`, `:120`, `:126`, `:145`, `:180`;
  `docs/CHAPTER_6_AUDIT.md:289`; `docs/CHAPTER_CORRECTIONS_REPORT_20261111.md:137`, `:141`, `:326`,
  `:514-548`; `docs/TFM_SELFPLAY_NN_STATUS_20261119.md:62`.
- **The map's place in the index:** `docs/PROJECT_FILE_CATALOG.md:325` ("The canonical system map");
  PBM `:327` ("The authority on how the pipeline behaves").
- **PBM currency note:** `docs/PIPELINE_BEHAVIOUR_MODEL.md:11-25` (added 2026-11-17, D2). The map has
  **no** such note (`MAP:1-8`).
- **TODO rows built on the map:** `docs/TODO_CONSOLIDATED.md:14` (abbreviation SM), `:120`, `:141`,
  `:161-163`, `:409`.

**Documents that cite MAP by line number** (these anchors break if MAP lines move):
`CHAPTER_13_AUDIT.md` (`:50`, `:62`, `:89-101`, `:216`, `:222-228`, `:255-256`, `:277-278`, `:285`),
`CHAPTER_14_AUDIT.md` (`:91`, `:105-107`, `:162-164`, `:165-171`, `:191-197`, `:208`, `:272`),
`CHAPTER_4_AUDIT.md` (`:144-148`, `:162-163`, `:165-171`, `:250-253`, `:270`, `:276`),
`CHAPTER_6_AUDIT.md` (`:167-171`), `CHAPTER_CORRECTIONS_REPORT_20261111.md` (`:89-101`, `:99`,
`:165-171`, `:199-200`, `:222-228`, `:268`, `:272`, `:275-278`), `TFM_SELFPLAY_NN_STATUS_20261119.md`
(`:237`), `X-LL6-BUNDLE_R1_ALPHA_REVIEW_REQUEST_inference_bundle.md` (`:95-111`, `:256`),
`OR/OWNER_RULING_item3_scope_20261127.txt` (`:237`). Code comments cite MAP by section only
(`survivor_scorer.py:57`, `:75`, `:80`; `PSA:323`; `C13:677`).

### 3. Labels for what this report raises

| Item | Label |
|---|---|
| MAP status rows for attribution, blockers 1-4, signed output, positional check, tiers (§4 below) are out of date after LL-1..LL-8 | ALREADY RECORDED in the commits (`7cac105`, `2384024`, `43caf0b`, `a85adb1`); **NEW** as a statement that MAP itself is stale |
| Hit-regression detection is not WIRED (gate never opens) | ALREADY RECORDED (`CHAPTER_13_AUDIT.md:151`) |
| `TODO_CONSOLIDATED.md:120` still says "no writer exists" for ranked predictions | NEW (a writer exists, opt-in, in a diagnostic harness) |
| MAP calls Beta "binding" (`MAP:7`, `:16`, `:247`, `:263`) | CHANGES A RULING if left unflagged; ALREADY RECORDED as overruled (`CLAUDE.md:10-15`) |
| NN-Q / NN-A gates (`MAP:237`) | ALREADY RECORDED as not used (`OR/OWNER_RULING_item3_scope_20261127.txt`) |
| MAP's internal section cross-references are wrong (§9/§10/§11 vs §5/§8/§13) | NEW |
| MAP uses the conceptual step numbers; OVW and PBM use the executable ones | ALREADY RECORDED (`PBM:57-73`, D1) |
| Step 6 ranks placeholder survivors today; neither MAP nor OVW says so | ALREADY RECORDED (`CHAPTER_7_AUDIT.md:175-192`; W2 ruling) |
| Recommendation: keep MAP frozen, put any notice at the end, OVW as companion | NEW (proposal for owner) |
| OVW calls the walk-forward gate "existing" for candidates | NEW (status wording; owner order puts the link in items 6-7) |
| OVW says the contract "governs" | CHANGES A RULING if read as Beta authority; question for owner |

### 4. Not searched

The host (Proxmox), ser8 archives, the private repository beyond this worktree's history, project files
not in the repository (including `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`, which
`CLAUDE.md:70-71` names and which is absent from the repo and the main tree), session handoffs after
`docs/TFM_SESSION_HANDOFF_20261121_ADDENDUM.md` (later ones are project files), the branch
`origin/selfplay-nn` (lane 3 code not read), `docs/S172_ATTRIBUTION_AND_FEATURE_TRACE_REPORT.md`
(MAP's primary source, not re-read), `docs/BACKLOG.md` and `docs/LEADS.md` beyond the grep, run
artifacts on the rigs. No code was run; every code status below is from reading.

---

## 1. Answer in brief

1. **Do not revise MAP in place.** At least eight records and one owner ruling cite MAP by line number
   (Prior record §2). Any insert above line 292 moves those anchors. MAP's §4.2-§5, §7-§10 and §12 are
   still the best record of the technical findings and the corrections.
2. **Keep OVW as the short companion** for owner intent. It already says it is not a replacement
   (`OVW:6`, `:140-142`). It should carry no status table of its own (`OVW:140` agrees).
3. **Mark MAP as a 2026-07-28 snapshot**, in three places that do not move its lines: the catalog
   entry (`docs/PROJECT_FILE_CATALOG.md:325`), a short notice **appended after `MAP:292`**, and OVW §6.
   The notice should say: Beta's "binding" is read as Beta's recorded position (as `PBM:13-16` already
   does); NN-Q/NN-A are not used; the status tables §2, §3, §14 are history; current status lives in
   the TODO, the chapter audits and the LL commits. This is the owner's call.
4. **Where current status should live:** one place. Today it is split over MAP §2, PBM §9, the TODO
   and the chapter audits, and all four disagree in places (§5 of this report). OVW `:140` proposes the
   TODO plus evidence records; this report agrees, and adds that `TODO_CONSOLIDATED.md:120` needs a
   refresh first.

---

## 2. MAP section by section

Status is at `5c0e8d2`. "Line drift" means the claim holds but the line anchor has moved.

| MAP § (lines) | What it says | Status | Anchor |
|---|---|---|---|
| Header `:1-8` | v1.2 is canonical; Beta review "binding"; trace report wins | **OUTDATED** on "binding". **SUPERSEDED BY** `CLAUDE.md:10-15`, `AGENTS.md:69`. No currency note, unlike `PBM:11-25` | `MAP:7` |
| What changed v1.1 / v1.2 `:10-22` | change log | STILL TRUE as history. **Its cross-references are wrong**: "New §9 namespaces" is §8 (`MAP:175`); "New §10 signed" is §5 (`MAP:121`); "landing order (§11)" is §13 (`MAP:247`) | `MAP:19-22` |
| §1 pipeline `:26-38` | Step 1 optimizer, Step 2 sieve, Step 3, Step 5, Step 6, Ch13 | **OUTDATED** numbering (conceptual scheme; no Step 0, no Step 4, no executable Step 2 scorer meta). Recorded as D1 (`PBM:57-73`). Carriers (22-array NPZ, pool + lift) STILL TRUE (`PBM:92-104`) | `MAP:28-36` |
| §2 loop as built `:42-62` | 14-row status table | **OUTDATED** in 5 rows, line drift in 3; see §3 of this report | `MAP:46-62` |
| §3 vision to code `:66-76` | built / gap per vision element | **OUTDATED** for attribution ("built but unreachable" is now partly reachable by LL-8). "Search for NEW heuristics: gap" STILL TRUE on main (`policy_conditioned_episode.py:373-382`) | `MAP:71`, `:75` |
| §4.1 two modules `:82-87` | batch importance in `training_diagnostics.py`; real per-survivor engine in PSA | STILL TRUE; line drift (`training_diagnostics.py:987`, not `:474`) | `PSA:49`, `:134`, `:184`, `:231`, `:289` |
| §4.2 four blockers `:89-101` | no ranked writer; wrong key; loader bypass; no scaler; Gate A-NORM | **PARTLY OUTDATED.** All four still hold on the **default** path; each has an opt-in fix (§3 rows 4-5 below). Blocker 0 (gate never opens) is missing from MAP (`CHAPTER_13_AUDIT.md:151`) | `C13:560-585`, `:609`, `:623-625`, `:931` |
| §4.3 classification `:103-107` | "implemented, invoked, unreachable, unconsumed" | **OUTDATED** in part: LL-8 can run it outside Ch13 and unit W can attach its report (`scripts/diagnostics/why_report_runner.py:33-35`). Ch13 path still unreachable by default | as left |
| §4.4 withdrawn cheap unblocks `:109-111` | one-line patch not sufficient | STILL TRUE as history; the work it asked for was done as LL-6/7/8 | `2384024`, `43caf0b`, `a85adb1` |
| §4.5 positional prohibition `:113-117` | ranked record contract; no silent zip | **PARTLY DONE**: LL-7 name check `PSA:353`, by-name row `PSA:472-484`; legacy `enumerate` paths unchanged `PSA:117`, `:173`, `:220`, `:269` | as left |
| §5 signed contributions `:121-125` | keep signed + absolute | **DONE as option**: `PSA:320-470` (signed, baseline, residual, abs_share `:455-464`); legacy abs path unchanged `PSA:108-110` | as left |
| §6 defense vs offense `:129-134` | all triggers defensive; no opportunity trigger | STILL TRUE in code (`chapter_13_triggers.py:60-69`). Framing now set by owner intent (regime change, selfplay continuous) — see §7 Q4 | `CLAUDE.md:54-62` |
| §7.1 RANGE-MINER closed `:140-153` | 22 arrays enough; 91 = 13+59+19; Phase-6 acceptance list | STILL TRUE on features (`models/feature_manifest.py:14-23`). Phase-6 part **SUPERSEDED BY** certified Phase 6 `d98298c` and Gate 12 (`CLAUDE.md:246-248`). "Finish D6" (`MAP:288`) is history | as left |
| §7.2 count correction `:155-157` | 91 live / 89 trained; stale lists; worker says 50 | STILL TRUE: `feature_importance.py:95`, `:113`; `feature_drift_tracker.py:197`, `:215` (line drift from `:206-207`); `full_scoring_worker.py:5`, `:12`, `:529` still say 50 | as left |
| §7.3 three defects `:159-171` | weak guard; fallback zero-fill; forward/reverse unused | Guard STILL TRUE (`generate_step3_scoring_jobs.py:95-100`). Fallback: fix built as option `fallback_metadata_merge='shared'`, default `legacy6` keeps the defect (`survivor_scorer.py:69-72`, `:83`; `full_scoring_worker.py:324`, `:467-468`); F-PARITY gate exists in tests (`tests/test_ll_feature_settings.py:164`, `:665`). Forward/reverse: Option A built as switch `per_seed_sieve_features`, default off (`survivor_scorer.py:80-82`); the A-vs-B decision is still open (`TODO_CONSOLIDATED.md:161`) | as left |
| §8 namespaces `:175-200` | 72 local / 14 global / 5 dead | STILL TRUE; manifest carries the groups (`models/feature_manifest.py:14-22`); LL-8 splits by namespace (`attribution_cycle.py:11`) | as left |
| §9 registries `:204-208` | one canonical schema producer; no duplicated lists | **PARTLY DONE**: manifest exists (`models/feature_manifest.py:1-12`); duplicated lists remain (row §7.2) | as left |
| §10 `holdout_hits` `:212-218` | label only; conditions | STILL TRUE as a rule; Step 5 exclusion `selfplay_orchestrator.py:432`; selfplay target `selfplay_orchestrator.py:1495` | as left |
| §11 root cause observe-only `:222-228` | observe-only; disjoint bands | STILL TRUE as rule; disjoint bands built in LL-8 (`attribution_cycle.py:9`, `:243-250`); Ch13 still uses nested tiers through `compare_pool_tiers` (`PSA:576`) | as left |
| §12 honesty log `:232-243` | eight corrected errors + meta-lesson | STILL TRUE as history, except item 4: NN-Q/NN-A **SUPERSEDED BY** `OR/OWNER_RULING_item3_scope_20261127.txt` pt 2; item 1 anchor drift (`:933` → `:1495`) | `MAP:237` |
| §13 landing order `:247-259` | "Team Beta, binding" P0-A/B/C, P1 | "binding" **SUPERSEDED BY** `CLAUDE.md:10-15`. Content partly done (LL-1..LL-8). Owner's current order is `OR/OWNER_RULING_next_work_20261126.txt` 16:07 | as left |
| §14 authorization table `:263-278` | Beta's authorizations | **OUTDATED** as authority (Beta does not authorize, `AGENTS.md:69`). Kept as Beta's recorded position | as left |
| §15 document set `:282-288` | three documents that "must exist" | **OUTDATED**: none exists (`TODO_CONSOLIDATED.md:141`); the LL plan replaced them in practice (UNVERIFIED that the owner retired them) | as left |

---

## 3. Every implementation-status claim in MAP, checked against code

| # | MAP claim (line) | Code at `5c0e8d2` | Verdict |
|---|---|---|---|
| 1 | Draw ingestion `new_draw.flag` → `run_cycle`, WIRED (`:48`) | `C13:73`, `:238-262`, `:274`, loop `:534-543`. Live use waits on the scraper (`TODO_CONSOLIDATED.md:128-129`) | STILL TRUE (code); live ingestion not running is a separate TODO |
| 2 | Coverage and lift at `evaluate_pools.py:28`, pools 20/100/300 (`:49`) | `evaluate_pools.py:28-51`, baseline `k/1000` `:37-38`; pool sizes come from the input file (`:32`), not fixed in code | STILL TRUE; "20/100/300" is the input, not the code |
| 3 | Ch13 downstream score ~`:305` (`:49`) | S140b write-back now `C13:315-342` | line drift |
| 4 | Hit-regression detection WIRED, `:536-561`, called `:325` (`:50`) | `C13:560-585`, called `:348`. Reads `summary_flags` with "hit_rate"+"drop", or `hit_at_20`/`previous_hit_at_20`; `grep` of `chapter_13_diagnostics.py` finds neither key | **OUTDATED**: implemented, never fires on real diagnostics (`CHAPTER_13_AUDIT.md:151`) |
| 5 | Attribution engine, 4 families, `:49,134,184,231`, dispatcher `:289-316` (`:51`) | same lines hold; plus signed path `PSA:320-570` (LL-7) | STILL TRUE, extended |
| 6 | Attribution in production BLOCKED by four blockers (`:52`) | B1: reader `C13:930-931` reads `predictions/ranked_predictions.json`; no writer in `prediction_generator.py` (grep "ranked" empty); an opt-in writer exists in `scripts/diagnostics/e2e_vote_harness.py:1272-1341` (`ranked_predictions.jsonl`, default off). B2: legacy loader reads top-level `feature_names` `C13:609`; canonical loader takes them from the bundle `C13:689`. B3: legacy `torch.load` + `.eval()` `C13:623-625`; canonical bundle `C13:589-590`, `:674-690`, flag default `legacy` `C13:133`, `:1082`. B4: legacy NN path feeds raw vector `PSA:97`; signed path takes the scaled model input `PSA:409-416`; Step 6 refuses an NN without its scaler (`prediction_generator.py:377-392`, item 1b) | **PARTLY OUTDATED**: blocked on the default path; each blocker has an opt-in fix. Owner: canonical loader stays off real artifacts until LL-9 (`OR/OWNER_RULING_ll78_plan_20261126.txt` 07:17) |
| 7 | Gate A-NORM required (`:99`) | `scripts/diagnostics/attribution_cycle.py:67` (attribution forward vs `bundle.predict`; Step 6 match separate, `:51-66`) | DONE in LL-8 |
| 8 | No consumer of attribution output, GAP (`:53`) | LL-8 report attached by the why-report runner (`scripts/diagnostics/why_report_runner.py:33-35`, `:92`), started by `why_report_auto.py` (switch off by default, header `:9-14`) from WATCHER `agents/watcher_agent.py:3300-3302`. Advisory only ("changes no setting", `why_report_auto.py:31`) | **OUTDATED**: an advisory consumer exists, off by default; no policy consumer |
| 9 | `compare_pool_tiers` averages identity away; file never produced; WATCHER readers get None (`:101`) | `PSA:576`; written only inside Ch13 root cause `C13:881-888`; `save_tier_comparison` has no caller outside tests (grep); WATCHER reads it if present `agents/watcher_agent.py:2724-2750` (was `:1762-1778`) | STILL TRUE in effect; line drift |
| 10 | Pool concentration + Signal Quality Gate exit 3, WIRED (`:54`) | `prediction_generator.py:328-356`, `return 3` at `:1196` | STILL TRUE. **Missing from MAP**: Step 6 ranks placeholder survivor files today (`CHAPTER_7_AUDIT.md:175-192`; W2 ruling, build in item 6) |
| 11 | Reinforce: `SurvivorQualityNet`, `GlobalStateTracker` (`:55`) | `reinforcement_engine.py:312`, `:68` | STILL TRUE (presence only; "WIRED" as behaviour UNVERIFIED) |
| 12 | Retrain triggers all defensive (`:56`, `:132`) | `chapter_13_triggers.py:60-69`: N_DRAWS, CONFIDENCE_DRIFT, CONSECUTIVE_MISSES, HIT_RATE_COLLAPSE, REGIME_SHIFT, LLM_PROPOSED, MANUAL, SELFPLAY_RETRAIN; no opportunity type | STILL TRUE. MAP `:56` points to "§5"; the text is §6 |
| 13 | LLM advisor + acceptance + human gate (`:57`) | files present; behaviour not re-read | UNVERIFIED beyond presence |
| 14 | WATCHER autonomy ~85% (`:58`) | no code measure | UNVERIFIED |
| 15 | Accumulate signal PARTIAL (`:59`) | S140b write-back `C13:315-342` | STILL TRUE (rest UNVERIFIED) |
| 16 | Discover new heuristics GAP; 9B.3 never built (`:60`) | `policy_conditioned_episode.py:373-382` still returns transforms unchanged; proposer exists only on `origin/selfplay-nn` lane 3, moved to item 6 (`OR/OWNER_RULING_item3_scope_20261127.txt` pt 1). Item 3 landed selfplay NN training `5c0e8d2` | STILL TRUE on main |
| 17 | Confirm by generation GAP (`:61`) | no synthetic forward generator found (not searched in depth) | UNVERIFIED |
| 18 | Promotion drops policy: `SelfplayCandidate` lacks `transforms` `:224`; `promote_candidate` `:818` (`:62`) | `chapter_13_acceptance.py:224-237` (no `transforms` field), `:818` | STILL TRUE; fix scheduled item 6 |
| 19 | Batch importance `training_diagnostics.py:474`, `top_10` no reader (`:84`) | now `training_diagnostics.py:987` | line drift; reader claim not re-checked (UNVERIFIED) |
| 20 | 13 NPZ features merged `survivor_scorer.py:770-781` (`:145`) | list now `METADATA_MERGE_FIELDS` `survivor_scorer.py:61-68` (18 names incl. 5 dead), used at `:646`, `:864` | STILL TRUE; line drift |
| 21 | 59 computed, 14 global, 5 dead (`:146-147`) | `models/feature_manifest.py:14-22` (34 seed_history + 23 battery + 2 excluded = 59; 14 global; 5 dead) | STILL TRUE |
| 22 | Static lists stale (`:157`, `:206`) | `feature_importance.py:95`, `:113`; `feature_drift_tracker.py:197`, `:215` | STILL TRUE; line drift |
| 23 | Worker docstring says 50 (`:157`) | `full_scoring_worker.py:5`, `:12`, `:327`, `:529` | STILL TRUE |
| 24 | Guard `len < 3` (`:161`) | `generate_step3_scoring_jobs.py:95-100` | STILL TRUE |
| 25 | Fallback merges 6 of 18 (`:162`) | default `legacy6` `survivor_scorer.py:69-72`; option `shared` `:83`, `:99-101`; worker `full_scoring_worker.py:323-355`, `:467-468` | STILL TRUE by default; fix is opt-in |
| 26 | forward/reverse never features (`:165`) | `PER_SEED_SIEVE_FIELDS` merged only when `on` `survivor_scorer.py:80-82`, `:106-107`; not declared in a WATCHER manifest (commit `3216bc4` message: "LL-2 not declared (no Step 3 route)") | STILL TRUE by default; option built; decision open |
| 27 | Selfplay target prefers `holdout_hits`, `selfplay_orchestrator.py:933` (`:234`) | `selfplay_orchestrator.py:1495` | STILL TRUE; line drift |
| 28 | Every archived attribution artifact synthetic (`:101`) | no `attribution_cycle.json` in the main tree (find); a real-data LL-8 run is not on record here | UNVERIFIED (no real run found) |

---

## 4. What must be kept from MAP

These hold technical evidence or a correction that no other single document holds as compactly. Keep
them word for word (MAP frozen), and cite them from OVW:

1. **§4.1-§4.3** (`MAP:80-107`): the two-module finding (batch importance vs per-survivor engine), the
   four blockers with their reasons, the classification and the A-NORM gate text. Cited by
   `CHAPTER_13_AUDIT.md:149-158`, `CHAPTER_14_AUDIT.md:64-72`, the LL-6 request.
2. **§4.4** (`MAP:109-111`): the withdrawn "two cheap unblocks" — a correction on record.
3. **§4.5** (`MAP:113-117`): the ranked-record contract and the ban on silent positional zipping.
4. **§5** (`MAP:121-125`): why signed contributions are needed.
5. **§7.1-§7.3** (`MAP:140-171`): the 91 = 13 + 59 + 19 breakdown, the "~62" correction, the three
   Step-3 defects, Gate F-PARITY, the forward/reverse Option A / B framing.
6. **§8** (`MAP:175-200`): the three feature namespaces and the fold rule for run-global fields.
7. **§9** (`MAP:204-208`): one feature-schema authority, no duplicated lists.
8. **§10** (`MAP:212-218`): `holdout_hits` is a label only, and its conditions.
9. **§11** (`MAP:222-228`): observe-only root cause, evidence needed first, disjoint bands.
10. **§12** (`MAP:232-243`): the honesty log and the meta-lesson ("trace the live path end to end").
    Item 4 needs the owner's NN-Q/NN-A ruling beside it.

Kept as history only (not as status or authority): §2, §3, §13, §14, §15, and the Phase-6 list in §7.1.

---

## 5. MAP compared with OVW, point by point

### 5.1 Where they agree

| Point | MAP | OVW |
|---|---|---|
| The sieve keeps a population; learning ranks it; pools are the output | `MAP:29-35` | `OVW:18` |
| Ch13 grades each draw against pools | `MAP:35`, `:48-50` | `OVW:37`, `:94` |
| Selfplay is a discovery front end, not a second learner | `MAP:60`, `:75`; via `TB_UPDATE_SELFPLAY_REFRAMING` | `OVW:110` |
| Human approval for changes | `MAP:57`, `:259` | `OVW:47`, `:110` |
| RANGE-MINER is the sieve engine, scoped to the 22 arrays | `MAP:30`, `:140-153` | `OVW:100` |

### 5.2 Where they differ

| Point | MAP | OVW | Note |
|---|---|---|---|
| Step numbers | conceptual: Step 2 = sieve, no Step 0 or 4 (`MAP:28-36`) | executable: Step 0 TRSE, Step 1 optimizer/miner, Step 2 scorer meta, Step 4 ML meta (`OVW:28-36`, `:100`) | OVW matches `PBM:106-121` and `CLAUDE.md:47-52`. MAP is the outlier (D1, `PBM:57-73`) |
| Beta's authority | "binding" (`MAP:7`, `:16`, `:247`, `:263`) | reviews only; owner rulings govern (`OVW:140`, `:142`) | OVW matches `CLAUDE.md:10-15` |
| What the loop is for | defensive feedback; gap is "offense" (`MAP:129-134`) | regime change → new window search; selfplay continuous (`OVW:102-110`) | OVW matches `CLAUDE.md:54-62` |
| Who judges a candidate | Ch13 + human promotion (`MAP:259`) | walk-forward on reserved back draws, then human, then WATCHER (`OVW:44-48`, `:97`) | OVW matches contract amendment `:15-21` |
| NN place | NN-Q + NN-A gates (`MAP:237`) | trees and NN; poor health → why-report, never drop (`OVW:95`) | OVW matches `CLAUDE.md:51-52` and the item-3 ruling |
| Selfplay reward | not stated | hits on permitted historical draws (`OVW:110`) | OVW matches amendment `:22-24` |

### 5.3 What OVW adds that MAP lacks

- The yardstick in one line (`OVW:20`) and the "one frozen pass" warning (`OVW:20`; `CLAUDE.md:65-66`).
- Step 0 TRSE role and its planned repair and switches (`OVW:112-125`; `TODO_CONSOLIDATED.md:132-133`).
- Chapter 14 as the why-report (`OVW:41`, `:95`); unit W built since (`2b03fe8`).
- The walk-forward gate and continuous selfplay (`OVW:42-48`).
- A diagram that marks intent vs proof (`OVW:24`: "not proof of production wiring").
- A rule that status lives in maintained records, not a duplicate table (`OVW:140`).

### 5.4 What MAP holds that OVW drops

Everything in §4 of this report: the attribution blockers and A-NORM, the ranked-record contract,
signed contributions, the 91/89 breakdown and namespaces, the three Step-3 defects and F-PARITY, the
forward/reverse decision, the `holdout_hits` label rule, disjoint bands, the honesty log. OVW cites MAP
for "historical technical detail" (`OVW:134`) but never names these, so a reader of OVW alone would not
know they exist. Suggest one line in OVW §6 listing MAP §4-§5 and §7-§12 by name.

### 5.5 Status wording in OVW to check (Part B owns OVW; noted here because it touches MAP)

1. "the **existing** walk-forward gate evaluates candidates" (`OVW:108`). A walk-forward harness exists
   (`scripts/diagnostics/e2e_walk_forward.py`), but the selfplay-candidate → gate → WATCHER link is not
   built: lane 3 and promotion moved to item 6 (`OR/OWNER_RULING_item3_scope_20261127.txt`), the
   walk-forward comparison is item 7 (`OR/OWNER_RULING_next_work_20261126.txt` 16:07), and
   `SelfplayCandidate` still has no `transforms` (`chapter_13_acceptance.py:224-237`). Suggest
   "the walk-forward gate (harness built; candidate link planned, items 6-7)".
2. "Routine learning: new draws feed the authorized Steps 3, 5 and 6 path" (`OVW:106`). Matches the
   chapter design (`PBM:648-651`). Whether Ch13 really dispatches Steps 3→5→6 today was not checked
   (UNVERIFIED).
3. Neither MAP nor OVW says Step 6 ranks placeholder survivors today (`CHAPTER_7_AUDIT.md:175-192`;
   W2 ruling). This affects any reading of a pool result.
4. "RANGE-MINER is the Step 1 execution backend" (`OVW:100`). PBM calls it "the engine inside Step 1"
   among four backends with one certifying (`PBM:293`, `:336`). Suggest "a Step 1 backend".

---

## 6. Where PBM already carries the status MAP duplicates

PBM restates MAP status, so both go stale together:

| Topic | MAP | PBM | Note |
|---|---|---|---|
| Two numbering schemes | `MAP:28-36` (uses conceptual) | `PBM:57-90` (explains both) | PBM is the better record |
| Carriers | `MAP:38` | `PBM:92-104` (with code anchors) | PBM fuller |
| Executable map | absent | `PBM:106-151` | PBM only |
| 91/89, namespaces, Step-3 defects, forward/reverse | `MAP:140-200` | PBM §5 (`:464-500`, cites MAP) | duplicate; both stale on LL-1/LL-2 |
| Triggers all defensive | `MAP:132-134` | `PBM:653-663` | duplicate |
| Attribution classification and four blockers | `MAP:89-107` | `PBM:673-685` | duplicate; both stale on LL-6/7/8; `PBM:678` says "Never say wired; never say not implemented" |
| Selfplay is not a learner; promotion seam | `MAP:60-62` | `PBM:687-696` | duplicate; PBM calls the contract "RATIFIED" (`PBM:692`), which its own note `:13-16` qualifies |

PBM has a currency note (`PBM:11-25`); MAP does not. If the owner wants one record of current status,
the TODO row set plus the chapter audits are closest; PBM and MAP would both point there.

---

## 7. Questions for the owner (not resolved here)

1. **MAP's "binding" (`MAP:7`, `:16`, `:247`, `:263`).** Read it as Beta's recorded position, the way
   `PBM:13-16` does? If yes, where should that note sit — the catalog line `:325`, an appended notice
   after `MAP:292`, or both? (An insert at the top would move every line anchor listed in Prior record §2.)
2. **Catalog wording.** `docs/PROJECT_FILE_CATALOG.md:325` calls MAP "The canonical system map". Keep
   that, or "the 2026-07-28 technical map; for intended architecture read the learning-loop overview"?
3. **Contract weight.** OVW says the contract amendment "governs" (`OVW:133`). The owner said the
   contract is "a beta rule - not binding unless you say" (2026-11-23) and then amended it with his own
   statements (2026-11-24, contract `:10-26`). Do the three amendment points carry owner authority while
   the body stays a Beta rule?
4. **"Defense vs offense" (`MAP:129-134`).** Under the 2026-11-24 intent, the answer to decay is a new
   window search and continuous selfplay (`CLAUDE.md:54-62`). Is an "opportunity trigger" still a wanted
   item, or is it replaced by continuous selfplay plus walk-forward?
5. **MAP §15 documents** (`MAP:282-288`). Three documents were to "exist before coding"; none does
   (`TODO_CONSOLIDATED.md:141`) and the LL work went ahead. Retire that requirement?
6. **Pointers from `AGENTS.md` and `CLAUDE.md`.** Neither names MAP or PBM today (grep). Add one line
   each in the learning-loop sections (`CLAUDE.md:70-73`, `AGENTS.md:38`) pointing to OVW, with OVW
   pointing on to MAP and PBM? That gives one entry point and no new authority.
7. **Forward/reverse decision.** LL-2 built Option A as a switch, default off (`survivor_scorer.py:80-82`).
   Is the A-vs-B decision now "decide by walk-forward hit rate with the switch on vs off"?

---

## 8. Suggested catalog entry (for the owner to land; not written into the catalog)

Under `docs/PROJECT_FILE_CATALOG.md` §3.1, next to `:325`:

> `TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md` — One-screen picture of the owner's intended
> learning loop (`CLAUDE.md` "The learning loop"). Intent, not status. Points to the system map for the
> technical findings and to the TODO and chapter audits for current status. Creates no authority.

And amend `:325` to add: "Snapshot of 2026-07-28. Its status tables (§2, §3, §14) and the word
'binding' predate LL-1..LL-8 and the 2026-11-11 rulings; read them as history."

---

END
