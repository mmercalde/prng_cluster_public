# REPORT · Bringing `docs/TODO_CONSOLIDATED.md` current · 2026-12-01

Team Alpha documentation session s32a. Worktree `/mnt/scratch/tfm_worktrees/sub/20261201-090734-s32a_todocurrent`
at `62b3ad7`. One tracked file was edited (`docs/TODO_CONSOLIDATED.md`), and this report was written. Nothing was
committed, pushed or launched. No GPU, ssh or network use. No draw value was read or printed. Owner request:
"bring the file up to date and current. That may be more than one line"
(`logs/e2e_session/OWNER_RULING_todo_bring_current_20261201.txt`).

Yardstick: this is a status document. Nothing here measures or judges hit rate.

## Prior record

**1. Searches run.** Scope `S` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_*
docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`. The lead did
section 0. Four read-only subagents did groups (a); (b)+(c); (d)+(e); (f)+section 4. Each ran per row:

- `git log --format='%h %ad %s' a15b524..HEAD` (148 commits), plus `git log -- <each cited file>`, `git log -S <term>`
  and `git log -i --grep <term>` over `a15b524..HEAD` for each row's subject;
- `/bin/grep -rn` over `S`, `docs/drafts/`, `docs/TFM_SESSION_HANDOFF_202611*.md` and `docs/CLAUDE_CODE_REPORT_*`,
  for each row's keywords (lists in the agents' returns, summarised in §5);
- `git show a15b524:<file>` against the HEAD text for every cited code line;
- owner ruling files in the main tree's git-ignored `logs/e2e_session/`: all `OWNER_RULING_item7_*_20261201.txt`,
  `OWNER_RULING_todo_bring_current_20261201.txt`, `OWNER_RULING_item6_no_beta_r2_20261201.txt`,
  `OWNER_RULING_no_manual_approval_20261130.txt`, `OWNER_RULING_brief2_goes_ahead_20261123.txt`,
  `OWNER_RULING_next_work_20261126.txt` and others named in the rows.

The lead also ran `git show --stat 62b3ad7`, read `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md:755-800` and
`docs/drafts/grading_v1/READY_K3_20261130.md` in full, and read code at HEAD: `agents/watcher_loop.py:255-500, :880-905`,
`scripts/stage_release.py:20-121, :220-230`, `pool_contract.py:500-675, :836-848`, `chapter_13_diagnostics.py:1096-1121`,
`chapter_13_orchestrator.py` (grep `audit_only`, stream), `agent_manifests/reinforcement.json:120-130, :198-204`,
`.gitignore` (grep `outcome_known`).

**2. Documents that decide or record the subject.** The file itself (section 0 is the tracked copy of the build order,
CLAUDE.md §1 rule 8). The owner ruling of 2026-12-01 09:06 above authorises this pass. The item 7 rulings of 2026-12-01
are listed in the item 7 row. `PLAN_ITEM6_v4_20261130.md:788-791` records lane 3 as outside item 6 v1.

**3. Labels.** Every row change below is ALREADY RECORDED elsewhere: the anchor in each note is that record. This pass
writes no new finding into the file. Labelled NEW are three observations that appear only in this report (§4).
CHANGES A RULING: none. The 30-grade BOOTSTRAP bar is recorded as removed because the owner removed it
(`OWNER_RULING_item7_q1_gate_slice_20261201.txt`, `_q2_bootstrap_`); this pass does not change it.

**4. Not searched.** See §6.

## 1. Section 0 (build order): rows changed

| Row | Old status | New status | Anchor |
|---|---|---|---|
| 3 / — item 3 | LANDED `5c0e8d2` | same, plus "lane 3 not built at `62b3ad7`" | PLAN_ITEM6_v4:788-791 |
| 4 / 3 item 4 | 4c "LANDED (this commit, 2026-11-30 night…)" | 4c LANDED `883f39d` (committed 2026-12-01) | `git log` |
| — / 3 compare-models failure | "follow-up after 4c lands" | 4c landed `883f39d`; option-2 follow-up not built at `62b3ad7` | no commit after `883f39d` touches `meta_prediction_optimizer_anti_overfit.py` |
| — / 4 grading link | "LANDED (this commit…)"; K3 "not built" | LANDED `d1dfa3f`; K3 landed `62b3ad7` practice only; K1 called only via the K3 intake; real-stream sealed grades still `ERROR_SEAL_UNPROVEN` | `pool_contract.py:634`; `scripts/stage_release.py:299`; `scripts/make_loop_workspace.py:499` |
| — / 4b K1+K2+K5 | "LANDED (this commit…)"; "NOT BUILT: K3" | LANDED `2eb65de`; K3 LANDED `62b3ad7`, practice streams only; K3 open points §7.1-7.2 | `scripts/stage_release.py:34-36, :92-121, :227`; READY_K3 §7 |
| `.previous_diagnostics.json` | NEW 2026-11-30 | still OPEN; in-place write at HEAD; item 6 single-writer; plan v4 §7 P4 | `chapter_13_diagnostics.py:1108-1115`; PLAN_ITEM6_v4:767 |
| audit-only triggers | RECORDED | loop calls are audit-only (lane G); daemon and non-loop callers still open (P2) | `chapter_13_orchestrator.py:1269-1300`; `agents/watcher_loop.py:899-901` |
| Step 6 re-read | RECORDED | item 6 adds digest read-back only; general fix still open (P3) | PLAN_ITEM6_v4:766 |
| K2 crossed paths | RECORDED, guard "lands with item 6" | LANDED for the loop (`bind_stream`); direct Chapter 13 runs not bound | `agents/watcher_loop.py:457-485` |
| K1 writer (a)(b)(c) | RECORDED, due before activation | CLOSED for the intake path by K3; direct K1 callers (K4, not built) keep first-write-wins | `pool_contract.py:562-586, :634-675`; READY_K3 §2, §5 |
| K5 malformed key | RECORDED | CLOSED by K3 | `pool_contract.py:841-844`; gate KD5 |
| small K1 notes | RECORDED, low | PARTLY CLOSED by the K3 intake; N7 unchanged | `pool_contract.py:589-593` |
| `.gitignore` lines | OWNER by hand | still absent; K3 adds three more unignored names | `.gitignore` grep; READY_K3 §7 item 4 |
| 6 / 5 item 6 | "LANDED (this commit…)" | **PARTLY LANDED** `62b3ad7`; what landed listed; **lane 3 (LL-12, LL-13, LL-14, CD-17) NOT BUILT, own plan owed**; loop status: replay only, K3 refuses a real stream, counted-route preconditions P1-P7 | PLAN_ITEM6_v4:788-791, :757-770, :772-773; `agents/watcher_loop.py:281-282`; `scripts/stage_release.py:34-36`; branch `origin/selfplay-nn` `1338194` |
| 7 / 6 item 7 | NOT BUILT; "BOOTSTRAP is left automatically at 30 counted grades" | NOT BUILT; plan v2 being written, goes to Beta; three lanes; finish line; Q1-Q12 owner answers quoted; 30-grade bar removed | `OWNER_RULING_item7_*_20261201.txt` (14 files) |
| 8 / not placed | NOT STARTED | same, plus "K3 v1 practice-only; K6 not built" | `scripts/stage_release.py:34-36` |
| "Not numbered" paragraph | "K3 with item 6" | "K1+K2+K5 landed `2eb65de`; K3 landed `62b3ad7`, practice streams only" | `git log` |
| line "No item below has had a live counted run" | — | adds: loop replay-only, K3 refuses a real stream | as item 6 |

I checked every other claim in the item 6 row against `git show --stat 62b3ad7` and the READY files. Each file named
in the row is in the commit: `agents/watcher_loop.py`, `watcher_applied_record.py`, `watcher_regime_step0.py`,
`utils/rule_a_cap.py`, `scripts/stage_release.py`, `scripts/make_loop_workspace.py`, the three Rule A
`window_optimizer*.py` files, the five manifests, `agents/registry/parameter_registry.py` (`diagnostics_level`) and the
READY files s27a, s27b and s28a. `agent_manifests/reinforcement.json:202` gives `default_params.diagnostics_level` as
`full`, and the CLI default is still `legacy` (`meta_prediction_optimizer_anti_overfit.py:3393`). The approve command
is marked as a test hook (`agents/watcher_agent.py:4163`).

**Section 0 rows checked and left unchanged: 9.** These are items 1, 1b and 2; pos 1 (`fcd2aeb`) and pos 2 (`435a46b`);
the 4c follow-ups; the root `test_prediction_generator.py` row (no commit to it after `d1dfa3f`); the item 6 follow-ups;
and item 5 (no commit names it).

## 2. Sections 2-4: rows changed

Each change is a bracketed dated note at the start of the row. The full text is in the file. The new count each row
falls under is given in brackets.

**(a) RANGE-MINER / S172. 17 changed, 8 unchanged.**

| Row | Old | New | Anchor |
|---|---|---|---|
| Run 4 | OPEN FLEET | RAN 2026-11-15, attempt 3 credited (DONE); Phase-5 publication UNVERIFIED | `docs/CLAUDE_CODE_REPORT_RIG_GPU_FAULT_DECODE_20261115.md:154`; `3579088` |
| Pre-Run-4 power check | OPEN FLEET | DROPPED by owner ruling 3 (SUPERSEDED) | `docs/PROPOSAL_S172_COMPLETION_PLAN_v1_1.md:21` |
| Netconsole re-arm | OPEN FLEET | still OPEN; boot-time arming measured failing | `docs/CLAUDE_CODE_REPORT_RIG_GPU_FAULT.md:79-85` |
| Physical circuit check | OPEN OWNER | DROPPED by owner ruling 3 (SUPERSEDED) | completion plan v1.1:21; `docs/RIG6600_RESET_CAUSE_20261122.md` |
| L-3 freeze | OPEN FLEET | still OPEN; freeze time corrected | `docs/LEADS.md` L-3 correction |
| Brief I acceptance | OPEN REVIEW | still OPEN; no longer blocks Brief II | `OWNER_RULING_brief2_goes_ahead_20261123.txt` |
| B7 | OPEN FLEET | PARTLY (`b10e1ef`) | `docs/CLAUDE_CODE_REPORT_PROD_SHAPE_RUN_SCOPING.md` §1.5 |
| G-PROD-SHAPE not run-scoped | OPEN REVIEW | BUILT (DONE) | `b10e1ef`; `tests/test_gate_prod_shape_scoping.py`; `docs/exchange/LEDGER.md:11-12` |
| Brief II | OPEN REVIEW | PARTLY LANDED | `bd5eb56`, `abdf9f7`; `docs/drafts/anchor_v1/READY_ANCHOR_BRIEF2.md` |
| Phase-7 soak | OPEN FLEET | NOT RUN; Blocks note corrected | `6d75f71` |
| WATCHER failure authority | OPEN REVIEW | REPAIRED (DONE); no Beta read found | `b6cb789`, `cf9edaa`; `docs/CLAUDE_CODE_REPORT_WATCHER_SAFETY_REPAIRS.md` |
| `use_range_miner` default | OPEN REVIEW | DECIDED (DONE) | `6d75f71` |
| rrig6600c Python | OPEN FLEET | still OPEN; freeze gate tool exists | `0066b6e` |
| Red S172 suites | OPEN REVIEW | still OPEN; counts refreshed | `docs/CLAUDE_CODE_REPORT_RUN4_LAUNCH_PREP.md:193-200` |
| RXP flake | OPEN REVIEW | still OPEN; more observations | RUN4_LAUNCH_PREP:189 |
| `chapter1_p0` | OPEN NONE | CLOSED (DONE) | `4135951`; `docs/drafts/ch1p0_fixture/READY_CH1P0_FIXTURE_20261129.md:90-116` |
| L-2 ingress | OPEN | still OPEN; Run O evidence | `docs/TFM_SESSION_HANDOFF_20261119.md:76-78` |

Unchanged: OBSERVABILITY_GAP_1 (`miner/range_miner_coordinator.py:8724-8727` still has no log line);
HARNESS-LEDGER-ORDER-1; no worker-launch mechanism; F1/F2 heartbeat; attempt-5 reader exit; L-1; WATCHER-MANIFEST-ROUTING-1;
the multi-stripe loopback.

**(b) Self-learning. 9 changed, 17 unchanged.**

| Row | Old | New | Anchor |
|---|---|---|---|
| Post-Step-6 trigger | OPEN REVIEW | PARTLY: the loop runs Chapter 13 every cycle; selfplay dispatch not built | `agents/watcher_loop.py:899-901` |
| Phase 9B.3 | OPEN REVIEW | assigned to item 6 lane 3; NOT BUILT | PLAN_ITEM6_v4:788-791; `origin/selfplay-nn` `1338194` |
| Promotion seam | OPEN REVIEW | assigned to item 6 lane 3; NOT BUILT | same; `chapter_13_acceptance.py:224` |
| Selfplay NN enablement (2) | BUILT | LANDED `5c0e8d2` (DONE) | §0 item 3 |
| Multi-model `train_best` NN | BUILT | LANDED `5c0e8d2` (DONE) | same |
| P0-C | OPEN NONE | PARTLY (LL-5..LL-8) | `f7227e3`, `2384024`, `43caf0b`, `a85adb1` |
| Scraper / 6-P2 | OPEN REVIEW | still OPEN; REV5 reviewed, LIVE objections; "no design document" stale | `95fa8fa`; `docs/exchange/to_beta/X-6P2-SCRAPER_R1_ALPHA_REVIEW_REQUEST_rev5_design.md` |
| Step 0 repair | LANDED 2026-11-28 | hash added `435a46b` | `git log` |
| Step 0 two switches | OWNER | LANDED `62b3ad7` (not counted: row added after 11-11) | `agents/watcher_regime_step0.py`; `utils/rule_a_cap.py` |

Unchanged in status: B3 vocabulary, B12, Bundle Factory Track 2, `results/` history, opportunity trigger, vmap
batching, P1, Chapter 14 research, Ch14 Phase 8, Phase 9, Phase 4, Phase 5, task 3.6, `_record_training_incident`,
draw-ingestion daemon, 24-hour soak, PRNG autonomy. The text of these rows was left alone, but some of their anchors have
moved (§3).

**(c) Documentation. 7 changed, 8 unchanged.** The chapter audit is CLOSED (`741822b`, `955d0fd`, `040697f`, `6cc2af6`;
`docs/CHAPTER_{4..14}_AUDIT.md`). The skill revision is PARTLY done (`dd43c8b`, `f090c69`). The `run_step3_full_scoring.sh`
doc is CLOSED (`docs/CHAPTER_4_FULL_SCORING.md:19, :25, :70`). Chapter doc sync is PARTLY done. Chapter 2 F-7 is still
OPEN (`f186f2d`). The `definitions.json` role is documented and the file is still untracked. The Chapter 1 gate arms
are CLOSED (`4135951`). Unchanged: three named attribution docs absent, no Step 0 chapter, three binaries unread,
THRESHOLD_GOVERNANCE, VIR-6, no TB_RULING for the session-stream rulings, Gate-12 corpus, ser8 inventory.

**(d) Downstream. 6 changed, 9 unchanged.** Run Step 2 is REPAIRED and still OPEN, now waiting on FLEET (`4135951`;
`run_scorer_meta_optimizer.sh:1-13`). `forward_matches`/`reverse_matches` is PARTLY done (`7cac105`). P0-A is PARTLY
done (`7cac105`, `7f4505a`, `3216bc4`). P0-B is PARTLY done (`7cac105`; `tests/test_ll_feature_settings.py:665`). The
`java_lcg_cpu` audit is DONE (`29a6cb9`). Phase 3B now waits on OWNER as build-order item 5. Unchanged: D3.0-B,
`< 46` floor, 26 GPUs, skip-output, DEP-ABI-V2, k_folds clamp, Phase 3A vmap, sklearn warnings, low-variance warning.

**(e) Infrastructure. 1 changed, 16 unchanged.** The `[WATCHER][RETRY]` lines moved to `agents/watcher_agent.py:2888,
:2892, :2896` and the file is owner-by-hand. They are still OPEN.

**(f) Other. 4 changed, 26 unchanged.** Rule A literal 32: the item 6 cap switch can now lift it; still OPEN
(`window_optimizer_bayesian.py:656`). `--rig-profile`: PARTLY, the loop needs a declared execution set
(`agents/watcher_loop.py:295-317`). 2019-01-25: the gap was measured on keys only; still OPEN
(`docs/drafts/grading_v1/READY_GRADING_FIX1_20261128.md:100-104`). Walk-forward simulation: now §0 item 7. The TRSE
`logger` row was closed on 2026-11-28 and is now counted as DONE.

**Section 4 UNKNOWN. 8 changed, 6 unchanged.**

- S179 KPI implementation is SETTLED as not implemented and is now OPEN under (b) REVIEW
  (`docs/CLAUDE_CODE_REPORT_STEP6_CH13_GRADING_CONTRACT_STAGE_A.md:322-325`).
- Multi-trial dispatch is SETTLED as defined and is now OPEN under (d) OWNER
  (`docs/SESSION_CHANGELOG_20260220_S100.md:77`; build-order item 5).
- `SESSION_CHANGELOG_20260819_S1` has a location lead and is still UNKNOWN.
- The regression gate was read and has no switch by that name (`chapter_13_orchestrator.py:398`). It is still UNKNOWN.
- Four rig and host rows are now indexed in `docs/REGISTER_GPU_FAULT_PRIOR_WORK.md` and are still UNKNOWN.

**Section 1.** I recounted it with the rule stated in the file, as a second table next to the 2026-11-11 table, which
is kept. Results: DONE 65 → 78, SUPERSEDED 71 → 73, OPEN 144 → 131, UNKNOWN 20 → 18; the total is still 300.
**Section 2.** I marked 10 entries. The NONE count went from 28 entries to 23.

**Not changed: sections 5, 6 and 7, and the duplicates table.** They were not re-checked, and the currency line says so.

## 3. Anchor drift only

These rows have the same status, but their cited line has moved. The row text was not changed.

| Row | Cited | At `62b3ad7` |
|---|---|---|
| Ch14 Phase 8 / 9 / 4 / 5 / 3.6 | CHAPTER_14 :3071-3081, :3034-3048, :3031 | :3560-3570, :3523-3537, :3520 |
| `_record_training_incident` | watcher_agent.py:1402 | :1753 |
| Step 3 `< 46` | run_step3_full_scoring.sh:475-478 | :729-730 |
| k_folds guard | meta_prediction_optimizer_anti_overfit.py:2026 | :2182-2184 |
| `min_workers` | window_optimizer.py:1147, :1501 | :1337, :1714 |
| TRSE Rules B, C | window_optimizer_bayesian.py:632-641 | :641, :679-688 |
| B3 advisor grep | chapter_13_llm_advisor.py :23, :100 | 0 hits now |
| `use_range_miner` | window_optimizer.json:215, :261, :269 | :217-220, :266, :275 |
| L-2 queue | range_miner_coordinator.py:9602 | :9670 |
| root clutter | 836 entries | 845 in this worktree |

## 4. Observations not written into the file (NEW, facts only)

1. `docs/LEADS.md:303` (L-4) and the L-5 status still read "REPAIRED ON CPU, NOT YET COMMITTED". Both repairs were
   committed in `80d2bb4` on 2026-11-14. LEADS.md is outside this session's edit scope.
2. `62b3ad7` added three READY files at the repo root (`READY_ITEM6_s27a_publisher_20261201.md`,
   `READY_ITEM6_s27b_k3release_20261201.md`, `READY_ITEM6_s28a_lanec_regress_20261201.md`). Each is byte-identical
   (`cmp`) to its copy in `docs/drafts/item6_v1/`. Whether to remove the root copies is the owner's call.
3. Owner-memory note "KPI governance … awaiting TB" is stale against
   `CLAUDE_CODE_REPORT_STEP6_CH13_GRADING_CONTRACT_STAGE_A.md:322-325` ("S179 is approved but not implemented").

## 5. Rows that could not be fully checked, and why

- Run 4 attempt 3: no record says whether it reached Phase-5 publication. That would be in the host ledger, which was
  not read.
- Fact-file skill copies on ser8 and the Claude Project: outside the repo.
- Host-state rows (rig settings, DPM service, crash monitors, `crash_forensic_daemon.py`, dashboard, `definitions.json`
  content, `SESSION_CHANGELOG_20260819_S1`): rigs, ser8 and the host were not read. Only the git-ignored
  `logs/e2e_session/` and one file header in `~/piece_matcher_project/` (read for the 20260819_S1 row) were read.
- Two doc-generator defects: the original statement was not found.
- Chapter 2 F-3: needs the ser8 archive.
- P0-A "remove other duplicated static lists": only the Step 3 merge list was checked.
- WATCHER step-filter behaviour behind the `[RETRY]` row: not read.
- Item 7 plan v1 and v2: read in their agent worktrees only (`/mnt/scratch/tfm_worktrees/sub/20261130-185427-s25a_item7plan/`;
  v2 is in progress in `…/20261201-085926-s31a_item7planv2/`). Neither is in the repository.

No suite was run. This session touched no code.

## 6. Not searched

The host outside `logs/e2e_session/` and the paths named; ser8 archives; the private repository; project files that are
not in the repository; the rigs; other agent worktrees, except as named in §5; `docs/exchange/LEDGER.md` row by row;
each handoff in full (searched by keyword).

## 7. `git diff --stat`

Run after the report was written. The report itself is a new untracked file, so it is not in the stat:

```
 docs/TODO_CONSOLIDATED.md | 183 ++++++++++++++++++++++++++--------------------
 1 file changed, 103 insertions(+), 80 deletions(-)
```

The method: one script (`/home/michael/agent_lanes_20261201/s32a_todocurrent/apply_notes.py`) inserted the 49 row
notes and refused any key that did not match exactly one row. A copy of the file before the edit is
`/home/michael/agent_lanes_20261201/s32a_todocurrent/TODO_before.md`. The section 0 and section 1-2 changes were made
with single-match edits.

API-credit agents were not used. `api-agent budget` showed $4.00 available against a $5.00 per-agent cap, so the four
read-only agents ran as subscription subagents.
