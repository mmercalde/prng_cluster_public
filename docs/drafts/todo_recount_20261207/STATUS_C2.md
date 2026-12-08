# STATUS_C2 — TODO_CONSOLIDATED.md recount, section 3 (f) and section 4 (lines 559-644)

Task todoC2, 2026-12-07. Main `f2da380`. Docs only, read-mostly; no code changed, nothing committed.

## Prior record

**Searches run** (worktree at `f2da380`):

1. `git log --since=2026-12-03 --format='%h %ad %s' f2da380` — the commits after the last recheck of these rows (s98s2, 2026-12-04, at `7cd4158`/`549b73a`).
2. `git diff --stat 7cd4158 f2da380 -- . ':!docs' ':!logs'` — every code file changed since that recheck (43 non-test files; includes `agents/walk_forward_gate*.py`, `agents/watcher_loop.py`, `window_optimizer.py`, `window_optimizer_bayesian.py`, `utils/step1_sampler.py`, `watcher_policies.json`).
3. Keyword count over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` with `/bin/grep -rli` for: recommended_window_size, run_with_config, min_workers, GridSampler, TRSE Rule, java_lcg_xor, walk-forward gate, regression diagnostic, doc-generator, crash_forensic, SESSION_CHANGELOG_20260819_S1, sampler provenance, BoTorch, legacy-format.
4. `/bin/grep -n` of the same terms (plus NP2, combined-session, rig-profile, throughput metrics, Walk-forward simulation) inside `docs/TODO_CONSOLIDATED.md`, to find other rows on the same subject (hits outside the range: :272 B106 and :444 both on `run_with_config`; :658 NP2 ancestor; :791 manifest catalogue; :96 §0 item 7 row).
5. `git log -i --grep=<terms> --since=2026-12-04 f2da380` — no commit message after 12-04 names NP2, n_parallel, dataset authority, per-session, GridSampler, TRSE, battery, java_lcg_xor, throughput, heatmap or legacy.
6. Per row: the code at the anchor, read by line range (`sed -n`, `/bin/grep -n`), and `git log -1 -- <file>` to see whether the file moved after the recheck.

**Records found that decide or record subjects in this range:**
- `docs/TODO_CONSOLIDATED.md:96` (§0 item 7 row) — still says "NOT BUILT … BUILT, UNLANDED"; the code it describes landed in `c265d3c` (see row 588). That row is outside this range and is also stale.
- `docs/TODO_CONSOLIDATED.md:272` (B106, NEW 2026-12-06) — a second, different defect in the same `run_with_config` (manual path writes the NPZ alias directly). Related to row 572, not a duplicate.
- `docs/BACKLOG.md:104-120` (§5) — session-separated authority still open.
- `TODO_MASTER_S147.md`, `TODO_MASTER_S159.md` — now carry a "SUPERSEDED (owner 2026-12-02)" banner (changed after 7cd4158); the banner says their checkboxes are not a status. It does not close any row here.

**Labels:** every item in this file is `ALREADY RECORDED` (it is a row of `docs/TODO_CONSOLIDATED.md`); this file proposes status changes only. No `NEW` item; nothing here `CHANGES A RULING`.

**Not searched:** the host (VM101 outside this worktree: `~/piece_matcher_project`, `~/dashboard_work`, running dashboard), the rigs, Zeus, ser8 archives, the private repository, the Claude Project files, `logs/e2e_session/` ruling files (git-ignored, not in this clone). The §3 (f) "Duplicates across sources" table (lines 593-625) is a cross-reference table with no status column; it was read but has no rows to re-status.

## Rows

| Row (line, first words) | Old status | New status | Evidence |
|---|---|---|---|
| 563 Hybrid kernels ignore sampled `skip_min`/`skip_max` | OPEN (REVIEW) | CURRENT — OPEN (REVIEW) | `prng_registry.py:805`, `:885` still `int expected_skip = 5;`; file last changed `7313a43` (2026-05-03) |
| 564 Certifying TPE-vs-random sampler comparison | OPEN (REVIEW) | CURRENT — OPEN (REVIEW). Note: `07e018b` (2026-12-04) built the random sampler through the cheap screen, default off; it does not certify the comparison and does not touch the skip-bound blocker (row 563 unchanged) | `utils/step1_sampler.py` (new in `07e018b`); `prng_registry.py:805` |
| 565 `recommended_window_size` is read and never used | OPEN (REVIEW) | CURRENT — OPEN (REVIEW). Anchor drifted: now `window_optimizer_bayesian.py:653` (row says :710); `_rec_ws` has no other reference in the file | `/bin/grep -n _rec_ws window_optimizer_bayesian.py` → :653 only |
| 566 `skip_learning_rate` configured 0.2–0.7, kernel adapts at 1.0 | OPEN (REVIEW) | CURRENT — OPEN (REVIEW) | kernel sets `expected_skip = test_skip` (`prng_registry.py:825`); `skip_learning_rate` is passed by `coordinator.py:2352`, `:2511` but appears nowhere in `prng_registry.py` |
| 567 Sampler provenance guard (fail before study) | PARTLY (REVIEW) | CURRENT — PARTLY (REVIEW). Anchors drifted: check at `utils/step1_sampler.py:126-162`, called at `window_optimizer_bayesian.py:487` (row says :544); `optuna_version` is recorded (`window_optimizer_bayesian.py:1052`) and printed (:493) but not checked | read `utils/step1_sampler.py:126-162` |
| 568 BoTorch dual-GPU sampler | OPEN (REVIEW) | CURRENT — OPEN (REVIEW). No code: `botorch` appears in no tracked .py file | `git ls-files \| xargs grep -li botorch` → docs only |
| 569 NP2 checkpoint transaction design for `n_parallel > 1` | OPEN (REVIEW) | CURRENT — OPEN (REVIEW) | manifest `default_params.n_parallel` = 1; no commit since 12-04 names NP2/n_parallel |
| 570 Session-separated dataset authority artifact | OPEN (REVIEW) | CURRENT — OPEN (REVIEW) | `docs/BACKLOG.md:117-120` authority question still open; `miner/dataset_authority.py` last changed `63e627f` (2026-08-01) |
| 571 Combined-session mode is still offered first and sampled | OPEN (REVIEW) | CURRENT — OPEN (REVIEW). Anchor `window_optimizer.py:182-186` still exact | `session_options` first entry `['midday','evening']` (`window_optimizer.py:183-187`); sampled at `window_optimizer_bayesian.py:541-551`, `:592` |
| 572 `run_with_config` writes `[]` and prints success | OPEN (NONE) | CURRENT — OPEN (NONE). Related, separate defect in the same function: B106 (`docs/TODO_CONSOLIDATED.md:272`) | `window_optimizer.py:1641-1694`: accumulator starts `[]`, files written and "✅ Saved" printed with no empty check |
| 573 `min_workers` defaults: 1 in the signature, 24 at the CLI | OPEN (REVIEW) | CURRENT — OPEN (REVIEW). Anchors drifted: `window_optimizer.py:1471` and `:1848` (row says :1463, :1840) | read both lines |
| 574 `args_map` maps two fail-closed threshold flags | OPEN (OWNER) | CURRENT — OPEN (OWNER) | `agent_manifests/window_optimizer.json:30-31` maps `forward-threshold`/`reverse-threshold`; CLI aborts on them (`window_optimizer.py:1789-1797`, `:2059-2060`); manifest last changed `62b3ad7` (12-01) |
| 575 `parameter_bounds` admits `window_size` 2 | OPEN (REVIEW) | CURRENT — OPEN (REVIEW) | manifest `parameter_bounds.window_size` min 2, max 50; `window_optimizer.py:74`, `:141` also min 2; manifest unchanged since `62b3ad7` |
| 576 `--rig-profile` / `--execution-set-nodes` not in `args_map` | PARTLY (OWNER) | CURRENT — PARTLY (OWNER) | neither flag in `agent_manifests/window_optimizer.json`; loop refusal at `agents/watcher_loop.py:291-306` (row says :295-317; drifted) |
| 577 `GridSampler` unconstructible at live bounds | OPEN (REVIEW) | CURRENT — OPEN (REVIEW) | no `GridSampler` in `window_optimizer*.py`; `GridSearch.search` still a placeholder returning `{}` (`window_optimizer.py:436-448`) |
| 578 Search-strategy repair (`random`/`grid`/`evolutionary` gated at CLI) | OPEN (REVIEW) | CURRENT — OPEN (REVIEW). Do not confuse with `07e018b`: that is the Optuna random *sampler* under `--strategy bayesian`; the `random` *strategy* class still fails closed | `window_optimizer.py:1753-1757` help text, `:2072-2083` `require_supported_strategy` |
| 579 TRSE Rules B and C activation decision (logged only) | OPEN (REVIEW) | CURRENT — OPEN (REVIEW). Anchor drifted: `window_optimizer_bayesian.py:676-688` (row says :733-744) | Rule B/C print only, "disabled per TB S121" comments at :676, :682 |
| 580 TRSE `confirmed_windows` accumulation analysis | OPEN (OWNER, needs run artifacts) | CURRENT — OPEN (OWNER). Not checkable here: `trse_context_confirmed_windows.json` is not tracked | `git ls-files` no hit; no commit since 12-04 names it |
| 581 `2019-01-25` evening-only record | OPEN (OWNER) | CURRENT — OPEN (OWNER); the source-site check is still owed | no commit since 12-04 names the date; dataset is git-ignored |
| 582 Battery Tier 1B and related features (7 entries) | OPEN (REVIEW) | CURRENT — OPEN (REVIEW). The only spectral feature present is `batt_fft_spectral_conc` (FFT concentration, `survivor_scorer.py:292`, `:339`), which is not a spectral lattice test; none of the other six names found | `survivor_scorer.py` last changed `7cac105` (2026-11-25) |
| 583 PRNG registry experiments (`java_lcg_xor`, xorshift variants) | OPEN (OWNER) | CURRENT — OPEN (OWNER) | no `java_lcg_xor` in `prng_registry.py` (last changed 2026-05-03) |
| 584 Digit-triplet frequency drift probe | OPEN (OWNER) | CURRENT — OPEN (OWNER) | no tracked file matches triplet/drift_probe |
| 585 PA Pick 3 follow-up sweep | OPEN (OWNER) | CURRENT — OPEN (OWNER) | only `pa_pick3_scraper.py` tracked; no commit since 12-04 |
| 586 Threshold calibration follow-ups (3 entries) | OPEN (FLEET) | CURRENT — OPEN (FLEET) | no commit since 12-04; `docs/THRESHOLD_CALIBRATION_FINDINGS_S148.md` is the S148 record |
| 587 Post-sweep analyses (4 entries) | OPEN (OWNER) | CURRENT — OPEN (OWNER) | no commit since 12-04 |
| 588 Walk-forward simulation | OPEN (OWNER) — "item 7 Lane 1 BUILT, UNLANDED" | **LANDED `c265d3c`** (2026-12-07, "Land 2: item 7 walk-forward gate"). The gate is on main: `agents/walk_forward_gate.py`, `_apply.py`, `_io.py`, `_stats.py`, `configs/walk_forward_gate.json`, `scripts/walk_forward_gate.py`, 20+ `tests/test_walk_forward_gate_*.py`; the loop loads it at `agents/watcher_loop.py:1163-1172`. What is left (not checked here): a first gate run on real back draws, owned by §0 item 7. The §0 item 7 row (`docs/TODO_CONSOLIDATED.md:96`, outside this range) is stale in the same way | `git show --stat c265d3c`; `git diff --stat 7cd4158 f2da380 -- agents/` |
| 589 Add throughput metrics to Optuna trial metadata | OPEN (REVIEW) | CURRENT — OPEN (REVIEW) | `set_user_attr` calls at `window_optimizer_bayesian.py:556-619` record counts, survivors, `result_dict` (`window_optimizer.py:275-284`: counts, precision, recall, iteration) and `step1_screen`; no throughput or timing field |
| 590 Threshold optimization heatmap (Display 2.1, 2.2) | OPEN (NONE) | CURRENT — OPEN (NONE) | no `visualization/` directory |
| 591 Results-system integration remainder (`--legacy-format`, …) | OPEN (REVIEW, whether still wanted) | CURRENT — OPEN (REVIEW) | no `legacy_format`/`--legacy-format` flag in any .py; no sweep file in `integration/` |
| 633 (§4) `docs/SESSION_CHANGELOG_20260819_S1.md` — untracked, unattributed | UNKNOWN (proposed CLOSED on owner's yes) | CURRENT — UNKNOWN, waits on OWNER. Re-confirmed on the host (read-only `ls`): absent from `/home/michael/distributed_prng_analysis/docs/`; `~/piece_matcher_project/SESSION_CHANGELOG_20260819_S1.md` sha256 prefix `15b14d33` matches the 12-04 note. No owner disposition found in the repo | `ls`, `sha256sum` 2026-12-07 |
| 634 (§4) Two doc-generator defects "carried forward" | UNKNOWN | UNKNOWN, with a **candidate** (not settled). The Chapter 1 audit names two defects in the doc-patcher scripts: (1) `apply_s146_doc_updates.py:48` idempotency guard tested a label never written, so each run re-appended the S146 section (`docs/CHAPTER_1_AUDIT_v1.md:312`, `:563`; fixed in `19b29eb`, 2026-07-31, docstring at `apply_s146_doc_updates.py:44-50`); (2) the patcher scripts wrote the non-existent `execute_local_sieve_job()` into Appendix A (`docs/CHAPTER_1_WINDOW_OPTIMIZER.md:2074-2081`, citing `apply_s136_doc_updates.py:234`, `:464`; `apply_s146_doc_updates.py:248`). BACKLOG §9 (added `55daf4b`, 2026-08-02, after both) does not name them, so the match is unconfirmed. Settles by the author of BACKLOG §9 (owner/Beta) confirming or naming the pair | as cited |
| 635 (§4) Chapter 2 F-3: three-lane redundancy residue of an unbuilt CRT design | UNKNOWN | CURRENT — UNKNOWN (needs ser8 archive) | no commit since 12-04 touches it |
| 636 (§4) Regression diagnostic gate → True | UNKNOWN | **PARTLY settled — meaning found; done-ness UNKNOWN.** "gate=True" is not a production switch: it is the Phase 8 soak harness's count of cycles where `_detect_hit_regression` returns True (`test_phase_8_soak.py:552-563`). The task was "create controlled regression diagnostics (Option A) to force gate=True and exercise the full downstream path" (`docs/SESSION_CHANGELOG_20260214_S86.md:164`). S87 did that once: synthetic `regression_trigger_s87.json`, `gate=True` on cycles 1-5, all five downstream methods ran (`docs/SESSION_CHANGELOG_20260215_S87_FINAL.md:74`, `:87-91`, `:166-170`; commit `e704e35` exists). Yet S91-S97 still carry "regression diagnostics for gate=True validation (deferred from S90)" (`SESSION_CHANGELOG_20260215_S91.md:110`, `…S97.md:228`); the S90 changelog is not in the repo. Proposed: re-word the row to "soak synthetic regression trigger (gate=True), done once at S87; why S90 re-opened it is unknown (ser8 S90 changelog)"; candidate for SUPERSEDED if the owner agrees S87 discharged it | as cited |
| 637 (§4) Write SESSION_CHANGELOG for S159 | UNKNOWN | CURRENT — UNKNOWN (ser8 backfill). Note: `TODO_MASTER_S159.md` now carries "SUPERSEDED (owner 2026-12-02) … checkboxes are not a status" (added after `7cd4158`), and CLAUDE.md rule 8 replaced per-session changelogs with handoffs (owner 2026-11-26). Candidate for SUPERSEDED on the owner's yes | `git diff 7cd4158 f2da380 -- TODO_MASTER_S159.md` |
| 638 (§4) Claude Project housekeeping (2 entries) | UNKNOWN | CURRENT — UNKNOWN (outside the repo; owner) | — |
| 639 (§4) Display Phase 1 live items 1.2–1.5 | UNKNOWN | CURRENT — UNKNOWN for the running dashboard. Note update: the Phase A miner-dashboard design is now on main — `docs/drafts/dashboard_v1/DESIGN_DASHBOARD_MINER_v1.md` and `CCODE_BRIEF_DASHBOARD_MINER_INTEGRATION_v1_0.md` landed in `1637ebe` (2026-12-05); its status line says "Phase A investigation complete" (:5), nothing built | `git log -- docs/drafts/dashboard_v1/` |
| 640 (§4) Rig host settings from S154 (syncthing, swap, overcommit) | UNKNOWN | CURRENT — UNKNOWN (rig host state; not read, no rigs touched) | — |
| 641 (§4) DPM harness as a persistent service | UNKNOWN | CURRENT — UNKNOWN (fleet host state) | — |
| 642 (§4) `crash_forensic_daemon.py` three bugs | UNKNOWN | CURRENT — UNKNOWN. File still not tracked; `docs/RIG_CRASH_FORENSIC_20260822.md` does not name it | `git ls-files` no hit |
| 643 (§4) rig crash monitors deployed before launch | UNKNOWN | CURRENT — UNKNOWN (rig state); `rig_crash_monitor.sh` still not tracked | `git ls-files` no hit |

Rows 593-625 (§3 (f) "Duplicates across sources") carry no status and are not counted.

## Counts for the range (lines 559-644; 29 rows in §3 (f), 11 in §4)

| | Before (as written at f2da380) | After (proposed) |
|---|---|---|
| OPEN — waits on REVIEW | 17 (incl. 567 PARTLY) | 17 (incl. 567 PARTLY) |
| OPEN — waits on OWNER | 9 (incl. 576 PARTLY) | 8 (incl. 576 PARTLY) |
| OPEN — waits on FLEET | 1 | 1 |
| OPEN — waits on NONE | 2 | 2 |
| DONE / LANDED | 0 | 1 (588, `c265d3c`) |
| SUPERSEDED | 0 | 0 (two candidates on the owner's yes: 636, 637) |
| UNKNOWN | 11 | 11 (636 now has its meaning found and S87 evidence; 634 has a candidate identification) |

Anchor drift only (status unchanged, line numbers in the row are stale): 565, 567, 573, 576, 579.
Outside this range but found stale on the way: §0 item 7 row, `docs/TODO_CONSOLIDATED.md:96` (says BUILT, UNLANDED; landed `c265d3c`).
