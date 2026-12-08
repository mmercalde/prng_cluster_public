# X-STEP1-RESUME R1 - Alpha review request: CODE review before commit (Step 1 resume, trial accounting, B106, B107)

**Revision 2 (s129b, 2026-12-07).** Revision 1 was written by s128c from the s127b tree while the s128b
re-attack was still running (sha256 `692067b41f91d38a8fafd946fb06900909c6978db569ca592d891263d66204eb`;
never sent; the relay was not run). s128b has now reported. This revision replaces revision 1. It points at
the s129b landing set, which fixes s128b's findings, and adds s128b's findings with their fixes, a new sha256
table and a new test table. It is still Round 1: nothing has gone to Beta on this thread.

## Prior record

**Thread check.** There is no existing thread on this package. `docs/exchange/to_beta/` and
`docs/exchange/from_beta/` hold no `X-STEP1-RESUME`, `X-B106` or `X-B107` entry (checked 2026-12-07 in
worktree `~/.local/state/api-agents/worktrees/20261207-134512-s128c` at `d97d26a`, and again in
`…/20261207-141119-s129b` at `d97d26a`). The nearest threads are X-STEP1-SEARCH-CODE R1-R3 (which holds the S8
budget refusal this package retargets) and the Gemini thread X-B39-S149 R1 (where B106 and B107 came from).

**Searches run** (worktree at `d97d26a`, 2026-12-07; `/bin/grep -niE`; hits were read):
- s128c (revision 1): the pattern `B106|B107|\bS8\b|S145|S166|option i\b|option \(i\)|resume-study|resume_study|window_trials|\bB37\b|U-34`
  over `docs/PROJECT_FILE_CATALOG.md` (5 hits), `docs/TB_RULING_*` (3), `docs/TB_RULING_REQUEST_*` (0),
  `docs/PROPOSAL_*` (41, in 12 files), `docs/CHAPTER_*` and `docs/*_AUDIT.md` (73 and 15),
  `docs/TODO_CONSOLIDATED.md` (34), `docs/BACKLOG.md` (0), `docs/LEADS.md` (0), and `docs/exchange/`
  (`-rl`, 39 files; the Step 1 and skip-switch threads were read). Also `budget` and `auto-select|automatic` in the
  X-STEP1-SEARCH-CODE and X-MINER-SKIP-SWITCH Beta reviews, and the names of the touched and run suites over `docs/`
  (`-rl`, filtered to TB_RULING, TODO, catalog, PROPOSAL, from_beta and LEADS).
- s129b (revision 2), for the new items: the pattern `study_identity|step1_study_identity|Autopick|auto-?pick|s128b|s129b|legacy route|B107`
  over the same set. Hits: `docs/PROJECT_FILE_CATALOG.md` 0, `docs/TB_RULING_*` 2, `docs/TB_RULING_REQUEST_*` 0,
  `docs/PROPOSAL_*` 2, `docs/CHAPTER_*` 2, `docs/*_AUDIT.md` 0, `docs/TODO_CONSOLIDATED.md` 2, `docs/BACKLOG.md` 0,
  `docs/LEADS.md` 0, and `docs/exchange/` 6 files. All were read. None governs the new items:
  - `TB_RULING_WINDOW_ANCHOR_BRIEF_I_CODE_REVIEW.md:17,66` and `X-STEP1-SEARCH-CODE_R1_BETA_REVIEW.md:91-93` are about
    other "legacy routes" (`coordinator_sieve_dynamic.py`; S7 evidence on the legacy route).
  - `CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md:1210,1225` is an older session label, "S129B-A".
  - `PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_0/1:13-14` are grep command lines.
  - `TODO_CONSOLIDATED.md:273` is the B107 row, already cited below; `:722` is unrelated.
  - The other exchange hits are ledger hashes and unrelated replies.
- Also read: the build records `*.result.json` of s117b, s120a, s124a, s126c, s127b and **s128b** (in full) under
  `~/.local/state/api-agents/worktrees/`, and the owner ruling below.
- Many `S145` and `S166` hits are session-number labels or the S166 accumulator. They do not govern this
  package. `S8` in `CHAPTER_13_AUDIT.md:221` and `CHAPTER_14_AUDIT.md:283` is a different item with the same label.

**Documents that decide, authorise, schedule or record the subject:**

| Document | What it settles |
|---|---|
| `logs/e2e_session/OWNER_RULING_run3_option_i_20261207.txt` (sha256 `381b2397…2f79a88e`) | Owner 2026-12-07 08:46 PST, "agreed": Step 1 `--trials` means trials to ADD in this run, so a series of one-trial runs continues one Optuna study (S145-R1 3.2 design); S8 keeps refusing a run that would run no trial; B37 (b) later; "Step 1 code: Beta before commit." No tracked document names this ruling yet; landing owes a line (CLAUDE.md §1 rule 8) |
| `docs/TODO_CONSOLIDATED.md:272` | B106 row: `--config-file` → `convert_survivors_to_binary.py` writes the finalizer-owned `bidirectional_survivors_binary.npz`. NEW 2026-12-06, OPEN. Next step: "make `run_with_config` / the converter fail closed on a finalizer-owned name" |
| `docs/TODO_CONSOLIDATED.md:273` | B107 row: the unflushed tail below `PRNG_FLUSH_EVERY`. OPEN, owner-accepted for now. Next step: "force a D6 flush at trial end" |
| `docs/exchange/from_gemini/X-B39-S149_R1_GEMINI_REVIEW.md` | Source of B106 (its Q1) and B107 (its Q2 caveat). Not binding |
| `docs/TODO_CONSOLIDATED.md:205` | B39 (the S149 per-trial write removed, `75b4e8c`), the change B106 and B107 follow from |
| `docs/TODO_CONSOLIDATED.md:203` | B37 / U-34: the miner worker exits after every trial; all 27 rig runs used `--trials 1`. The ruling puts option (b) "later". **Not changed** by this package |
| `docs/TODO_CONSOLIDATED.md:158` | A22: the s166 warm-start commits, pinned, not on main. Not touched |
| `docs/PROPOSAL_S145_R1_Progressive_Empirical_Sweep.md:36,111,113-128` | Cross-session Optuna continuity by study resume. §3.2 is the WATCHER fresh-study invariant, conditional on an explicit `study_name` |
| `docs/PROJECT_FILE_CATALOG.md:593` | Catalog entry for S145-R1 (Beta-approved conditionally) |
| `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:129,369` | M1 ordered: continue a study whose completed count equals the budget, before any edit |
| `docs/CLAUDE_CODE_REPORT_STEP1_SEARCH_RECORD_STAGE1.md:21-25,194-221,303,408` | M1 measured: a resumed study that met its budget ran **0** objective calls and still published and certified. S8 refuses a met budget before dispatch (gate G2, "M1 case") |
| `docs/exchange/from_beta/X-STEP1-SEARCH-CODE_R2_BETA_REVIEW.md:95` | Beta executed the old S8: `named-study resume: Step1ChunkBudgetError (completed=1, budget=1)`. This package retires that behaviour for N ≥ 1 |
| `docs/exchange/from_beta/X-MINER-SKIP-SWITCH_R3_BETA_REVIEW.md:6-7,69` | ALREADY RECORDED: "the direct CLI's legacy study auto-selection"; an unnamed direct-CLI resume can select a switched study |
| `docs/TB_RULING_RUN4_ROUTING_AND_PINNED_GEOMETRY.md:16,121,144` | Run 4: `window_trials=1`; "`window_trials=1` produces exactly the pinned trial, not a second TPE sample" |
| `docs/CHAPTER_1_WINDOW_OPTIMIZER.md:914,1151,1401` | `--resume-study` "resume the most recent **incomplete** study" (`:1401`). Stale once this lands |
| `docs/CHAPTER_12_WATCHER_AGENT.md:627,792` | WATCHER maps `trials` → `window_trials`; `--resume-study` is an Optuna/miner checkpoint option |
| `docs/STRATEGY_ORIGIN_AUDIT.md:166-184,351-352` | History of `resume_study`/`study_name` (S115 `c3c337e`, S116 `cd213e9`) |
| `docs/TODO_CONSOLIDATED.md:466` | Red S172 suites, including `test_s172_phase5_d6_production_adapter` (0/9), OPEN since 2026-11-14: the pre-existing red named in the test table |
| `docs/TODO_CONSOLIDATED.md:113,119` | Pre-existing measured reds, and the random-screen row that references `test_pwc_backup_stage3` / `test_step1_random_screen` |

**Labels:**

| Item | Label |
|---|---|
| B106 alias guard in the converter and `run_with_config` | ALREADY RECORDED: `docs/TODO_CONSOLIDATED.md:272`. Built here |
| B106 BREAK-1 widening (suffix normalisation; any path under `.s172_accumulator/`) | NEW (s126c attack, fixed s127b) |
| B107 forced flush at trial end | ALREADY RECORDED: `docs/TODO_CONSOLIDATED.md:273`. Built here |
| B107 BREAK-2: forced flush at the end of the objective, before Optuna marks COMPLETE (PW/ZMQ, miner) | NEW (s126c, fixed s127b) |
| B107 on the **legacy** route: forced flush at the end of `run_bidirectional_test`'s legacy branch | NEW (s128b RISK 1, fixed s129b) |
| `--trials` = trials this run adds; resume of a study with any COMPLETE trial | ALREADY RECORDED as owner intent (`OWNER_RULING_run3_option_i_20261207.txt`; S145-R1 §3.2). Implementation NEW. **CHANGES** the S8 met-budget refusal recorded in `CLAUDE_CODE_REPORT_STEP1_SEARCH_RECORD_STAGE1.md:25,303`, as that owner ruling authorises |
| S8 refuses N ≤ 0 and non-integer N, fresh or resumed | N ≤ 0: ALREADY RECORDED (ruling). Non-integer refusal: NEW (s126c RISK 6) |
| Auto-select identity rule (`step1_study_identity`, `Step1AutopickRefusal`) | NEW (s126c RISK 3). The legacy auto-selection itself is ALREADY RECORDED (`X-MINER-SKIP-SWITCH_R3_BETA_REVIEW.md:6`) |
| Identity **plumbing**: the run's dataset sha256 / PRNG / seed range reach the study body in production | NEW (s128b RISK 2, fixed s129b) |
| Suite oracles: AST strip of the declared forced keyword (production_adapter, pwc) | NEW (s128b RISK 3 and RISK 4, fixed s129b) |
| The `n_parallel > 1` route's own automatic study pick does not apply the identity rule | NEW (found by s129b while plumbing). **Not fixed**; open below |
| Help text "most recent incomplete study" fixed in `window_optimizer.py` | NEW (s126c RISK 7). `docs/CHAPTER_1_WINDOW_OPTIMIZER.md:1401` still carries the old wording; a docs row is owed at landing |
| Runbook note: a crashed resumed run re-issued unchanged runs N more | NEW (s126c RISK 4) |
| One-trial series re-runs the pinned geometry only on run 1 | NEW (s126c RISK 5). **Owner question, not fixed.** Bears on `TB_RULING_RUN4_ROUTING_AND_PINNED_GEOMETRY.md:121` |
| Manifest wording (`agent_manifests/window_optimizer.json`) | NEW; the owner hand-lands it |

No item changes a ruling without owner authority. **Not searched:** the host, ser8 archives, `.127`, the
rigs, the private repository's other refs, `logs/e2e_session/` beyond the one ruling named, `~/tfm_inbox/`
(s120a cites `STEP1_CROSS_RUN_OPTUNA_20261207.md` there; not re-read), worktree folders other than the seven
named, `docs/drafts/`.

## Request

- Date 2026-12-07. From Team Alpha to Team Beta. **Review class: CODE review before commit** (Step 1 code:
  `window_optimizer_bayesian.py`, `window_optimizer_integration_final.py`, `window_optimizer.py`, the
  converter). Round 1, required by the owner ruling above. Nothing is committed.
- **Base commit:** `d97d26a` (`d97d26a23754d5b0fed3e68d856f4407c641c097`).
- **Landing set (read-only for you):** `/home/michael/.local/state/api-agents/worktrees/20261207-141119-s129b/`
  (worktree of s129b; `HEAD` = `d97d26a`). The landing set is the 16 files below and nothing else. The worktree
  also holds:
  - s129b's scratch folder `_s129b/` (logs and verify scripts, not part of the package);
  - three git-ignored dataset files copied from the main tree (`daily3.json`, `daily3_current.json`,
    `daily3-20260801T145551443433Z-513648160d35.json`), which the stage1 suite needs;
  - this request.

  `git status --porcelain` shows exactly 14 modified and 2 untracked package files plus `_s129b/` and this
  request. Seven files changed relative to s127b (marked ★); the other nine are byte-identical to s127b's
  and to revision 1's table. All sha256 values were computed by s129b on 2026-12-07 from that tree.

| sha256 | file |
|---|---|
| `cbd2a987161355433989dcb2fcf389deebf7d730c117a10af1dcd8c961566e50` | convert_survivors_to_binary.py |
| `bcbb258f65e1503fdde40faa29d07396fb93d9614cd7d211bbf0ec967a4e99bd` | window_optimizer.py |
| `56cc4832c0a4dfc52e044c67fda52cdb90ce4391ea9ec849e867029866ebf8bd` | ★ window_optimizer_bayesian.py |
| `6624b311a9883e737a557ee788366c34ab45fb08b509932684a9a8ca2e81fc91` | ★ window_optimizer_integration_final.py |
| `f965f4c5957df26b16c58986a15ab977e3abc7498c9335c8ae3857ab30b63dfc` | utils/step1_search_ledger.py |
| `45da85408a6b3ec6ca860927e96c2f29beaea9e6ab228700041eddc63fce4629` | tests/test_b106_finalizer_alias_guard.py (new) |
| `69bce80aa458d6ce704097ab69dd17cca622476402d241ca919b2b264795832d` | ★ tests/test_b107_trial_end_flush.py (new) |
| `8e81d7545702c76a28f83eb26a42df137283e20e31272f1374512c40fb8d961d` | ★ tests/test_miner_skip_switch.py |
| `f394cdc6a443dbf8dd9a2a6741b6362079a098cdf82c50962cb120eec30d44e5` | ★ tests/test_pwc_backup_stage3.py |
| `0bbfaba14c2836589dd0cab5c0ffd4756b0d799134b93c679120223f35bdc5de` | tests/test_step1_search_record_stage1.py |
| `93dadf93e50b699b9581c942c9b149585a9cfedfc46b29b6b27d054ca673bc31` | ★ tests/test_step1_random_screen.py |
| `5597a4654bbb5cc162fbb62a803412ff75b8fa69cb5736901a94393b12c488bd` | tests/test_discovery_boundary.py |
| `fb1b2dc7f9e0c19bd361fc19ce27cb48b92c5bb9061a0787308dd5ff999ce8c8` | tests/test_s172_d6_1_flush_durability.py |
| `f2617159960440a38dd304c3c29e0112befb7379f4ef8045b27cd1d1d43a0ed8` | tests/test_s172_d6_2_checkpoint_reconciliation.py |
| `93ca443dafce80a5729b531116eab8137a102b8de4f915d3d1126f14d33b4fa8` | ★ tests/test_s172_phase5_d6_production_adapter.py |
| `f86f15c6ee82c8643f12b1e37be0c4101f8f42c3822933acfaf56a3e878f952c` | tests/test_s172_phase5_d3_25_candidate_ingress.py |

`agents/watcher_agent.py` and `agent_manifests/` are unchanged in the landing set (`git diff --quiet agents/
agent_manifests/` exit 0).

**History.**
1. **s117b** built B106 (converter guard + `run_with_config` pre-check) and B107 (a `force` parameter on
   `_flush_npz_incremental`; the trial-end callback forces the flush).
2. **s120a** built owner option i: `--trials` = trials this run adds; S8 retargeted to N ≤ 0; resume of any study
   with a COMPLETE trial; NP2 ceiling = N.
3. **s124a** merged s117b and s120a: two shared files hand-merged, plus one suite fix (the B106 hash pin in
   `test_miner_skip_switch`).
4. **s126c** attacked the merge: 2 BREAKS, 5 RISKS; merge verified (`git merge-file` reproduces the shared files).
5. **s127b** fixed BREAK 1, BREAK 2, RISK 3, RISK 6 and RISK 7. RISK 4 became a runbook note; RISK 5 was left as
   an owner question.
6. **s128b** re-attacked the s127b tree. No new BREAK in the code. The B107 hole is still open on the legacy
   route, and four RISKs remain (below).
7. **s129b** (this landing set) fixes s128b's findings, from the s127b package (all 16 hashes verified
   against s127b's record before work began).

### s128b findings and their fixes (s129b)

| s128b finding | Fix | Test (credited) and strict mutant |
|---|---|---|
| **RISK 1: B107 still open on the legacy route.** The command-line default route (no `--use-range-miner`, `--use-persistent-workers` or `--use-zmq-sqlite`) appended records to the accumulator and never flushed them. Only the trial-end callback covered it, which s126c showed runs too late | `run_bidirectional_test`'s legacy branch now calls `_flush_npz_incremental(accumulator, label=f"chunk/trial-{trial_number}", force=True)` as its last accumulator action (`int:2705-2711`). This is inside `if accumulator is not None`, after both mode blocks; nothing after it touches the accumulator, and only the S7 evidence and `return` follow | `test_b107_trial_end_flush.py::test_legacy_route_objective_end_flush_lands_tail[1,9]` drives the REAL `run_bidirectional_test` through a fake coordinator that has no route attribute and returns the coordinator's own result shape. It asserts the 1..9-record tail is in checkpoint member B and gone from memory before return. Mutants: `..._threshold_gated_reds` (force dropped) and `..._call_removed_reds` (the s127b tree) both red. `test_forced_call_sites_are_where_declared` pins the three forced calls to PW → miner → legacy, so the index-based mutants degrade the call they name |
| **RISK 2: RISK-3 refused every correct study in production.** No caller passed `study_identity`; the wrappers at `bay:485`/`:1199` did not forward it and no CLI flag set it, so no fresh study recorded one and every unnamed auto-resume raised `Step1AutopickRefusal` | (a) `optimize_window` builds the identity from the D6.2 run context it has already frozen (one source, not re-derived): `dataset_identity` = `components["dataset"]["sha256"]` (the frozen dataset's sha256, else the file's), `prng_base`, `seed_start`, `seed_end_exclusive` = `components["seed_end"]`. It sets the identity on the INNER search object after any sampler swap (`int:3867-3884`). (b) Both wrappers, `OptunaBayesianSearch.search` (`bay:487`, `:512`) and `OptunaRandomSearch.search` (`bay:1215`, `:1227`), take `study_identity=None` and forward `_resolve_study_identity(self, study_identity)` (`bay:96-109`): an explicit argument wins, otherwise the seam value. (c) Unchanged from s127b: a fresh study records it (`bay:982-988`); the unnamed auto-pick resumes only a full match and refuses a mismatch or an unrecorded study by name (`bay:878-893`, `:926-929`). This does **not** use `OPTIMIZE_FORWARDED_KWARGS`, which is AST-gated and is the contract the gated strategies are measured against (precedent: `int:3780-3786`). No new CLI flag. Named resumes (`--study-name`) are unchecked, as before | `test_step1_random_screen.py` gate **G-RISK2-PLUMB**, end to end through `optimize_window` → seam → `BayesianOptimization.search` → wrapper → study body (`_ow_real`; the sieve, run context and save are stubbed, and the run context hashes the real fixture file). (1) A fresh default run's study records exactly `{dataset sha256 of the fixture, java_lcg, 0, 1000}`. (2) An unnamed `--resume-study` with the same identity RESUMES it: no new study, trials 4 → 8. (3) The same with `seed_start=1000` raises `Step1AutopickRefusal` naming the study and `seed_start`; the store is unchanged. (4) A study with no recorded identity is refused by name and no study is created. (5) The random-control wrapper records the identity on its fresh study. Strict mutants: **P1** (wrapper ignores the seam), **P2** (integration never sets the seam), **P3** (random wrapper loses it), all DETECTED with marker-proven execution |
| **RISK 3: the production_adapter oracle reds its own package.** The text strip removed only `force=True`, not the comment lines above the PW builder's call, and the G-FLUSH-CADENCE spy `def _spy(accumulator, label="")` had no `force` keyword | G-TESTRESULT part (2) is now a **syntax-tree** oracle. `_strip_break2_force` removes only a literal `force=True` keyword from `_flush_npz_incremental` calls and requires exactly one on the PW builder; the tree must then equal the frozen `2a6e0f8` tree (comments are not code; any code edit reds). The spy takes `force=False` and records it; part (3) expects `("chunk/trial-11", rows, True)`. G-FLUSH-CADENCE part (2) also requires the miner builder's one call to carry `force=True` | Suite still pre-existing wholesale red (fixture drift, `TODO:466`), identical to pristine main. So s129b checked the edited parts behind the red (`_s129b/pa_verify.py.txt`). G-TESTRESULT(2): live PASS; M13 (PW builder edited) RED; **new M13b** (PW forced keyword dropped) RED. G-FLUSH-CADENCE static parts: live PASS; **new M14b** (miner call not forced) RED. The new spy accepts the real call shape. The s127b text oracle on the live tree reproduces s128b's finding (it DIFFERS) |
| **RISK 4: the pwc suite lost a pin.** Moving `_build_test_result_from_pw` into `WOI_EDITED` and `_build_test_result_from_miner` out of `MINER_REACHED` dropped both comparisons against `b2efdef` | Both names are back in their original lists (`WOI_EDITED` no longer holds them; `MINER_REACHED` holds the miner builder again). `strip_b107_force` removes exactly the declared literal `force=True` from each builder's one flush call in the syntax tree, requiring exactly one per builder, as `_StripPwc` does for the PWC keywords. It runs before the prover and the MINER_REACHED comparison | Suite still pre-existing red (skip-switch anchors), FAIL lines identical to pristine main. Checked behind the red (`_s129b/pwc_verify.py.txt`): after the strip the PW builder equals `b2efdef` (True). The miner builder equals pristine main's (True), and both main's and the stripped live one differ from `b2efdef` (the pre-existing `keep_screen_records` drift s128b named), so that pin is red exactly as on main. Mutants: PW force dropped → strip RED; PW label edited → comparison False |
| Nit: MS40 used for two mutants in `test_miner_skip_switch` | s127b's identity mutant renamed **MS48** | 32/32 gates, 49/49 mutants |

### What the package changes

Line numbers refer to the landing-set files: `bay` = window_optimizer_bayesian.py, `int` =
window_optimizer_integration_final.py, `conv` = convert_survivors_to_binary.py, `wo` = window_optimizer.py.

1. **`--trials` means trials this run adds (owner option i).**
   - `run_optimization` resumes any candidate study with at least one COMPLETE trial (`bay:878`; the old
     `_candidate_completed < max_iterations` cap is gone).
   - It runs `_trials_to_run = max_iterations` (`bay:1047`, `:1070`; was `max_iterations - _resumed_completed`).
   - The NP2 (`n_parallel>1`) ceiling is `int(max_iterations)` (`int:3365-3377`).
   - `utils/step1_search_ledger.py` changes docstrings and comments only: `trials_per_chunk` now reads "new
     trials each run adds"; the recorded value and the column are unchanged.
2. **S8 preflight** (`int:1692-1720`). It is called unconditionally in `optimize_window` at `int:2926`, before the
   chunk state and any study.
   - It refuses a non-integer or `bool` count and N ≤ 0, fresh or resumed.
   - The met-budget refusal is retired.
   - A named resume still loads its study, so an unreadable store refuses before dispatch.
   - The study body has its own wall for direct callers (`bay:564-573`).
3. **Auto-select identity rule (RISK 3), now plumbed (s128b RISK 2).**
   - An unnamed `--resume-study` refuses any candidate whose recorded `step1_study_identity`
     (dataset_identity, prng_base, seed_start, seed_end_exclusive) does not fully match the run's (`bay:112-131`,
     `:878-893`).
   - If a candidate was refused and none was resumed, the whole pick raises `Step1AutopickRefusal` naming the
     studies (`bay:926-929`) instead of falling back to a fresh study.
   - A fresh study records the identity (`bay:982-988`).
   - Production now supplies the identity: `int:3867-3884` → wrappers `bay:512`, `:1227` → `run_optimization`.
   - Named resumes are unchecked.
   - A study created before this package carries no identity, so an unnamed auto-resume over it is refused, by
     name. The operator names it (`--study-name`) or starts fresh.
4. **B106** (`conv:67-150`, called first in `convert_json_to_npz`, `conv:193`).
   - The output name is normalised with `.npz`, as numpy does.
   - It is refused if the basename is a finalizer-owned alias, if it resolves to the alias target, or if the
     resolved path lies under a resolved `.s172_accumulator/`.
   - `run_with_config` checks its derived converter output before any coordinator exists (`wo:1533-1557`).
5. **B107** (`int:695-784`). `force=True` skips the cadence threshold; with nothing pending it writes nothing.
   - Forced calls run at the end of the objective's accumulator work, before it returns, on every route:
     `_build_test_result_from_pw` (`int:1291`, PW and ZMQ), `_build_test_result_from_miner` (`int:1394`), and
     **the legacy branch of `run_bidirectional_test` (`int:2711`, s129b)**.
   - The trial-end callback (`bay:300-305`) stays as a second line of defence.
6. **Help text** (`wo:1826-1835`) no longer says "most recent incomplete study".

### Test table

s129b, 2026-12-07. CPU only, CUDA hidden (`CUDA_VISIBLE_DEVICES=`), one suite at a time, venv torch, run
from the landing-set worktree with `python tests/<suite>`, or `-m pytest` for the two new pytest files. Logs are in
`_s129b/live.*.log`, `_s129b/live2.*.log` and `_s129b/pristine.*.log`. Per the task, s129b ran only the suites
it touched plus stage1, b106 and b107. The other rows are s127b's results on files s129b did not change; any
production-code effect on them is unverified until the lead's fresh-copy proof.

| suite | result | run by |
|---|---|---|
| test_b106_finalizer_alias_guard.py | **20 passed** | s129b |
| test_b107_trial_end_flush.py | **14 passed** (s127b's 9 + 5 new: legacy-route drive n=1/9, call-site order pin, 2 strict legacy mutants) | s129b |
| test_miner_skip_switch.py | **32/32 gates, 49/49 mutants** (MS40 duplicate → MS48) | s129b |
| test_step1_search_record_stage1.py | **43/43 gates, 38/38 mutants** (first run red on every gate with `PointerResolutionError`: the fresh worktree lacked the git-ignored `daily3_current.json` pointer and its versioned dataset; after copying the three ignored files from the main tree, verified with `cmp`, the rerun PASSED) | s129b |
| test_step1_random_screen.py | **24/24 gates, 67/67 mutants, COMPLETION SENTINEL PASS** (new G-RISK2-PLUMB + P1/P2/P3) | s129b |
| test_pwc_backup_stage3.py | **21 pass / 21 fail: pre-existing red, gate-level and FAIL-line identical to pristine main `d97d26a`** (skip-switch anchors vs pinned `b2efdef`; G-MANIFEST, G-WATCHER-FLEET) | s129b, both trees |
| test_s172_phase5_d6_production_adapter.py | **0/9: pre-existing wholesale red, FAIL-line identical to pristine main** (`MinerMetadataError` fixture drift: `trial_context` lacks `window_anchor`/`generator_phase`, and past that the fixture's `expected_substripes` is `None`; `TODO:466`). Edited parts checked behind the red (see RISK 3 row) | s129b, both trees |
| test_step1_bayes_storage_path.py | PASS | s127b |
| test_s172_d6_1_flush_durability.py | 15/15 + 8 mutants | s127b |
| test_s172_d6_2_checkpoint_reconciliation.py | 31/31 + 25 mutants (needs the git-ignored `optuna_studies/` directory to exist; same gap on pristine main) | s127b |
| test_s172_d6_integration_repair.py | 84/84 | s127b |
| test_s172_d6_liveness_gate.py | 59/59 | s127b |
| test_s172_phase5_d3_25_candidate_ingress.py | 13/13 (s129b did not change the miner builder G13 inspects; by reading only) | s127b |
| test_s172_phase5_d3_0_encoding_contract.py | PASS | s127b |
| test_b39_s149_no_alias_write.py | 4 passed | s127b |
| test_discovery_boundary.py | 27/28 + 82/83: pre-existing red, byte-identical on pristine main (G-NONSCREEN pins `549b73a`) | s127b |

Not run: `test_hash_policy_b1_b6.py` (s124a: 12/12 + 54/54 mutants on the merged tree, before s127b and s129b)
and `test_chapter1_p0_corrections.py` (`OPTIMIZE_FORWARDED_KWARGS` and `WindowOptimizer.optimize` are untouched).
The lead's fresh-copy proof over the full list has not run yet.

### Suite edits and why

The package edits 11 existing suites; the s127b and s129b edits are listed in full.
- **s117b:** `test_s172_d6_1_flush_durability` G-CADENCE and `test_s172_phase5_d6_production_adapter`
  G-FLUSH-CADENCE now pin "frozen S152 rule + the B107 force branch, nothing else".
- **s120a:**
  - `test_step1_search_record_stage1`: 4 gates + 4 mutants; `g1_complete_trial_of_other_chunk` and the old M1 gate
    updated to the new meaning.
  - `test_discovery_boundary`: `k+1` → `1`.
  - `test_s172_d6_2_checkpoint_reconciliation`: 2 × `max_iterations → 1`.
  - `test_step1_random_screen`: resume inputs; `gate_default_resume`; Q1c re-credited to RID-same-seed-refused.
  - `test_pwc_backup_stage3`: `WOI_EDITED` += `_step1_budget_preflight`, `add_window_optimizer_to_coordinator`.
- **s124a:** `test_miner_skip_switch` B106 converter hash pin.
- **s127b:**
  1. `test_miner_skip_switch`: `G-R3-Q2-AUTOSELECT` rewritten to the RISK-3 rule + identity mutant. The converter
     sha256 pin (`:291`) is kept with the new hash.
  2. `test_step1_random_screen`: `RID-auto-skips` expects the refusal; `RID-same-seed-refused` re-credited;
     `gate_default_resume` auto part expects `Step1AutopickRefusal`. These drive the study body directly without
     an identity, so they still describe a study made by such a caller, and they still pass on the s129b tree.
  3. `test_s172_phase5_d3_25_candidate_ingress`: `_flush_spy` records `force`; the mutant anchor moved to the forced call.
  4. `test_s172_phase5_d6_production_adapter`: M14 anchor moved to the forced call (the `g_testresult` text strip
     is **replaced** in s129b).
  5. `test_pwc_backup_stage3`: the two builder-name list moves are **reverted** in s129b.
  6. One production comment reworded for G13's substring check.
- **s129b:**
  1. `test_b107_trial_end_flush`: three forced call sites (the count assertion is now 3, mutants by site
     index); legacy-route drive + 2 mutants; call-site order pin.
  2. `test_step1_random_screen`:
     - The two run-context stubs carry `components`, as the real `RunContext` does; the dataset sha256 is the
       real hash of the dataset file.
     - New G-RISK2-PLUMB + mutants P1-P3.
     - G-DEFAULT-OW still compares HEAD vs live on every scalar of the inner search object. The seam value is a
       dict, which that capture does not include. The gate passes.
  3. `test_s172_phase5_d6_production_adapter`: tree oracle + M13b; spy `force` + M14b.
  4. `test_pwc_backup_stage3`: `strip_b107_force`; lists restored.
  5. `test_miner_skip_switch`: MS40 → MS48.

### Open, not fixed here

- **NP2 automatic pick (new, s129b).** The `n_parallel > 1` route chooses its own study when `--resume-study` is
  given without a name (`int:3254-3262`, `utils/step1_sampler.default_resume_pick`). It does not apply the
  identity rule, and its fresh studies do not record one. That route is uncertified for D6.2 and is not
  reachable from WATCHER with an unnamed resume. **Not fixed.** Applying the rule there would make NP2 refuse
  every unnamed resume until its own fresh studies record the identity. Owner/Beta call whether that belongs in
  this package.
- **s126c RISK 5.** In a one-trial series with all seven pins, only run 1 enqueues the pinned geometry
  (`bay:1008`, `if not _resume`, the S144 warm-start enqueue); resumed runs sample TPE. Owner question.
- **Legacy-route flush without a run context.** A caller of `run_bidirectional_test` that never installs a D6.2
  run context (none in production; `optimize_window` installs one before the first trial) now hits the flush's
  existing fail-closed path each trial: one stderr line, nothing cleared, the trial continues. The trial-end
  callback already did this before s129b.

**Owner hand-land items** (not in the landing set; `agents/watcher_agent.py` is untouched):
- `agent_manifests/window_optimizer.json` → `param_docs.study_name.description` (now "Empty = auto-select most
  recent incomplete study."). Wording, unchanged from s127b and now true in production: **"Optuna study DB name to
  resume (e.g. 'window_opt_1772507547'). Empty = auto-select the most recent study whose recorded dataset / PRNG /
  seed-range identity matches this run; the run refuses (naming the study) if none matches. Only used when
  --resume-study is set."**
- Same file, `window_trials` description, s120a wording: **"Number of new trials this run adds to the study (a
  resumed study runs this many more; the study's total grows across runs)."**
- The two new test files join the Phase-4 coexistence gate whitelist at landing.

**Runbook note.** After this package, a crashed run re-issued with the same `--trials N --resume-study
--study-name X --resume-checkpoint RID` runs **N more** trials (total k+N), not the remainder. Any runbook that
says "re-issue the same command" must say this. The ledger's `chunk_open` keeps the first `study_trials_at_open`,
and credit counts only trials the process ran, so nothing is counted twice (s126c RISK 4, by reading). An
**unnamed** `--resume-study` over a study made before this package is refused by name: name the study.

No hit rate is measured or claimed anywhere in this item.

Allowed answers: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`.

## Questions (eight)

Q1. **Trial accounting across resumed runs.** A run asked for N must run exactly N objective calls, fresh or
   resumed, serial or NP2, and nothing may be counted twice. Gap to check:
   - `bay:878,1047,1070`, the NP2 split `int:3365-3377`, and the ledger's `chunk_open` / credit
     (`utils/step1_search_ledger.py`);
   - the progress JSON, which s120a reports still shows `total_trials=N` against a study-wide
     `completed_trials`: does any record or consumer read that as a budget?
   - whether failed or pruned trials make a run do fewer than N COMPLETE trials in a way any record misstates.

   Out of scope: B37/U-34 (one trial per miner process) and the seed cursor. The NP2 path is uncertified (D6.2
   scope) and no CPU suite exercises it; say if that matters.

Q2. **S8 on every path.** S8 must refuse N ≤ 0 and non-integer N before dispatch on every route into Step 1.
   Alpha checked this only by reading: `int:2926` (in `optimize_window`) and `bay:564-573` (direct callers). Gap
   to check: any route that reaches `study.optimize` or publication without either wall, in particular
   `run_with_config` (`--config-file`), the NP2 workers, and JSON/manifest callers. Out of scope: S4/S6/S7/S9,
   which this package does not change.

Q3. **Auto-select identity rule and its plumbing.** The run's identity now comes from the frozen D6.2 run context
   (`int:3867-3884`) through the inner search object to both wrappers (`bay:96-109`, `:512`, `:1227`). G-RISK2-PLUMB
   shows the identity is recorded, a matching study is resumed, and a mismatched or unrecorded study is refused by
   name. Gap to check:
   - is the attribute seam (rather than a forwarded keyword) sound on every serial route, including the sampler
     swap and a `--resume-checkpoint` run?
   - is the dataset sha256 (frozen version, else the file's bytes) the right identity, and should
     `skip_modes_executed`, the skip-delivery arm or the window-anchor tag be part of it?
   - does the compare (`bay:112-131`) admit a partial or malformed record?
   - should the NP2 route's own pick (Open, above) be closed in this package?

   Out of scope: named resumes (the operator's explicit choice, unchecked by design) and the skip-switch rule
   (X-MINER-SKIP-SWITCH).

Q4. **B106 guard completeness.** The guard must refuse every output path that writes into the certified
   generation (`conv:67-150`; the BREAK-1 cases are now tested). Gap to check:
   - any other writer or path form that still reaches `.s172_accumulator/`: relative paths, `..`, a symlinked
     parent folder, hard links, a second converter entry point other than `convert_json_to_npz`;
   - whether the `run_with_config` pre-check (`wo:1533-1557`) derives the same name the converter will write.

   Out of scope: `utils/run_finalizer` and D3.5 (untouched; only name constants are imported).

Q5. **B107 flush order vs Optuna COMPLETE.** The claim: on every route (PW/ZMQ `int:1291`, miner `int:1394`,
   legacy `int:2711`), the pending tail is in the D6.2 checkpoint before the objective returns, so a kill -9 after
   Optuna marks COMPLETE loses nothing. Gap to check:
   - any record added after those calls and before return;
   - a flush that fails (non-fatal by contract) while the trial still goes COMPLETE;
   - the legacy branch's placement inside `if accumulator is not None`, after both mode blocks.

   Out of scope: NP2 workers sharing one `.s172_checkpoint/<run_id>/` (pre-existing; s126c "not checked").

Q6. **Do the suite edits weaken any gate?** Gap to check: each edit admits only the declared change, and every
   replaced gate still has a mutant that reds. Look especially at:
   - the s129b syntax-tree strips (`_strip_break2_force` in production_adapter, `strip_b107_force` in pwc): do
     they admit anything beyond one literal `force=True`?
   - the restored pwc lists;
   - the run-context stubs' new `components` in random_screen;
   - the retired M1 met-budget gate and the `random_screen` re-credit of Q1c;
   - the kept sha256 pin in `test_miner_skip_switch.py:291`.

   Out of scope: the three pre-existing reds (identical on main; re-anchoring them is a separate task).

Q7. **WATCHER unaffected.** `agents/watcher_agent.py` and `agent_manifests/` are byte-identical to base. Gap to
   check:
   - WATCHER's Step 1 runs (fresh study, `window_trials` from the manifest, explicit `study_name` under S145-R1
     §3.2) behave the same. In the Step 1 search branch WATCHER forces a fresh study unless a name is given
     (`agents/watcher_agent.py:2617-2622`); otherwise the manifest default is `resume_study: false`.
   - The only meaning changes are that a named resume now adds N, and that every fresh study now carries one
     more user attribute (`step1_study_identity`).
   - Is the owner-hand-land manifest wording above accurate to the code?

   Out of scope: WATCHER's Steps 2-6.

Q8. **Yardstick.** Confirm nothing in the 16 files tests, claims or gate-checks state recovery ("the true
   seed", survival of a generating candidate) and no hit rate is measured or claimed. Out of scope: the
   package's effect on hit rate, which the item 7 walk-forward gate on back draws measures later, and RISK 5
   (pinned geometry in a series), which is the owner's question.
