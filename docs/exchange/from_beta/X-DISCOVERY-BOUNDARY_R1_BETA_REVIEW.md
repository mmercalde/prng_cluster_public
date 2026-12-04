# X-DISCOVERY-BOUNDARY R1 · Team Beta pre-commit review

## Prior record

**Searches.** Checked the request's referenced READY and attack searches. Searched the Beta rulings, proposals, chapter audits, consolidated TODO, exchange and sync records for the discovery cutoff, reads before refusal, study ownership and resume, and the prefix tool. Read the relevant sections of the owner ruling, item 7 plans, cheap-screen design, prior Beta reviews, and the first-trial draft and readiness check in `s95b`.

**Finding 1 · ALREADY RECORDED.** The request and its referenced prior-record sections omit two governing records. The item 7 v3 plan specifies default reservation enforcement at the ordinary entry points and horizon evidence for inherited inputs. The owner-accepted Step 1 search-record design specifies study ownership and counts each attempted trial, including FAIL, against its chunk budget for recorded searches. Both are already cited in the prior Beta exchanges. The reservation informs Q2, and the study design informs Q4. The first development run omits the search ledger, as the draft records. `docs/drafts/item7_v1/PLAN_ITEM7_v3_20261201.md:186–220`, `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:5–8,159–168,248–257`, `docs/exchange/from_beta/X-SELFPLAY-DESIGN_R1_BETA_REVIEW.md:56`, `docs/exchange/from_beta/X-RANDOM-SCREEN_R1_BETA_REVIEW.md:23`, `s95b:RUNBOOK_SCREEN_TRIAL_1_DRAFT_20261204.md:307–310`.

**ALREADY RECORDED.** The owner decided on `[0, 4402)` and later put the first screen trial before run 1. The source slices, trusted-prefix requirement, and pre-existing whole-file parsing concern are in the prior record. Walk-forward on eligible back draws remains the evaluation gate. `logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt:8–13,42`, `docs/TODO_CONSOLIDATED.md:98,164`, `docs/drafts/item7_v1/PLAN_ITEM7_v2_20261201.md:153–166`, `docs/exchange/from_beta/X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md:43–46`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10–26`, `CLAUDE.md:43–65`.

**NEW.** Evidence on the candidate's read order, the persisted effect of a mismatched named resume, the exact digest accepted after an append-only refresh, and the independent test results below. **CHANGES A RULING.** None.

**Not searched.** Ser8 archives, private remotes, rigs, live ledgers, and unrelated project files outside the named worktrees.

## Review record

2026-12-04 PST. Candidate `/mnt/scratch/tfm_worktrees/s95a`, base `549b73a26fd565a8d9551091f399cb1dfb116ca2`. All eleven SHA-256 values match the request on the initial and closing reads. Code anchors refer to `s95a`. `s95b:` refers to the named drafts under `/mnt/scratch/tfm_worktrees/s95b/docs/drafts/item6_v1/`.

Candidate `git status --porcelain` at initial read:

```text
 M .gitignore
 M tests/test_step1_random_screen.py
 M utils/step1_screen.py
 M window_optimizer_integration_final.py
?? configs/discovery_boundary.json
?? docs/drafts/item6_v1/ATTACK_s95x_DISCOVERY_BOUNDARY_20261204.md
?? docs/drafts/item6_v1/READY_S95A_DISCOVERY_BOUNDARY_20261204.md
?? scripts/make_discovery_prefix.py
?? tests/attack_s95x/
?? tests/test_discovery_boundary.py
?? utils/discovery_boundary.py
```

The exchange checkout was at the same base and listed `?? docs/exchange/to_beta/X-DISCOVERY-BOUNDARY_R1_ALPHA_REVIEW_REQUEST_screen_boundary.md` at initial read.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 | NO OBJECTION | — |
| Q2 | OBJECTION | LIVE — The ordinary Step 1 CLI can parse reserved rows from a full-history argument before the new check refuses it. |
| Q3 | NO OBJECTION | — |
| Q4 | OBJECTION | LIVE — A named resume against an incompatible study can sample from that study's history and append a failed trial to it before the screen check rejects the run. |
| Q5 | SUGGESTION | — |
| Q6 | SUGGESTION | — |
| Q7 | SUGGESTION | — |

## Reasoning

### Q1 · Settings authority

The checked-in file is the sole boundary settings source on the normal screen path. The call resolves a fixed module-relative `SETTINGS_PATH`, checks the plan and domain digests, and checks the plan's dataset digest and row count against that file. The configured source-history entry can match for diagnosis and then hits the over-length refusal. The CLI dataset argument supplies a candidate input, and screen settings can narrow the admitted range. Neither takes the place of the boundary file. This conclusion covers the ordinary path with the project's pinned grader. Tests reassign the module attribute in process. `configs/discovery_boundary.json:1–18`, `utils/discovery_boundary.py:45–53,65–121,185–208`, `utils/step1_screen.py:118–135,431–458`, `window_optimizer_integration_final.py:3750–3795`, `tests/test_discovery_boundary.py:261–281`.

### Q2 · Readers and order

With the verified prefix supplied and stable, the traced sieve and selection readers stay inside `[0, 4402)`. The direct CLI freezes that path, the coordinator resolves residues from it, and the miner assignment carries the same dataset path and digest. The worker checks the digest before loading and checks the reconstructed residues against the assignment hash. The final train/holdout split uses the bytes retained by the CLI precheck. This is a source trace with CPU fixture evidence for the plan and resolver. Live worker ingress is **UNAVAILABLE**. `window_optimizer.py:748–775,2287–2304,1288–1315`, `window_optimizer_integration_final.py:2120–2139,3750–3795`, `utils/discovery_boundary.py:129–159`, `miner/range_miner_coordinator.py:9376–9383`, `miner/range_miner_worker.py:973–979,1001–1044`.

The guard is too late to enforce the owner's read boundary at the entry point. The normal `--lottery-file` argument can name the published history. P0.5 resolves the `daily3.json` alias and parses the version's entire JSON array to count rows. I exercised that resolver with a synthetic publication and observed it parse all 6,001 rows. Hop 2 then reads and retains the supplied bytes. Hop 3 parses the dataset in the derived domain, loads the last filtered row in the count proof, and parses every draw into the screen plan before the boundary check. The existing reader concern remains open for a refused launch. The refusal protects study execution and the post-search copies on that launch. I have no hit-rate estimate for this ordering. Place prefix admission before discovery opens or decodes the supplied history, with the canonical source kept on the trusted preparation side. The deciding fixture should send a canonical-shaped over-limit input through the ordinary entry order and assert refusal before its first discovery-side record read. `miner/dataset_authority.py:194–208,437–451,510–518,1274–1278`, `window_optimizer.py:976–980,2287–2304`, `utils/window_anchor_domain.py:285–320`, `utils/step1_screen.py:440–454`, `window_optimizer_integration_final.py:3750–3791`.

The Step 0 context check uses its declared count. The ordinary frozen search also checks context identity before using it. For launch 1, the draft's fresh trees with no Step 0 context avoid the pre-search context and the post-search default-path fallback. The worker's two-open ordering remains the recorded limitation. `utils/discovery_boundary.py:162–182`, `trse_context_io.py:235–267`, `window_optimizer.py:1370–1414`, `miner/range_miner_worker.py:1005–1042`, `s95b:RUNBOOK_SCREEN_TRIAL_1_DRAFT_20261204.md:224–242`.

### Q3 · Count objective

The boundary import and call require a screen configuration. The new one-read plan and saved boundary field stay on the screen route. The study guard's extra trial-state scan requires an active screen tag. The plain capture still reaches `BidirectionalCountScorer` with an absent settings file and a sabotaged boundary callback, and its full capture matches the base fixture. `window_optimizer_integration_final.py:3760–3797`, `utils/step1_screen.py:203–207,431–445,497–518`, `tests/test_discovery_boundary.py:1125–1178`.

### Q4 · Study resume

The screen guard accepts an exact tag match and refuses any mismatched tag before the sieve. The tag includes objective, resolved screen settings, dataset digest and the boundary file's raw-byte digest. With synthetic draws, the real Bayesian search and real `Step1ChunkState.before_trial`, 30 sequential invocations with the same tag completed one trial each in the same named scratch study. A byte change to the boundary file deliberately changes its identity. `utils/step1_screen.py:185–186,479–484,497–518`, `utils/discovery_boundary.py:65–71,96–98`, `window_optimizer_integration_final.py:1973–1990,3771,3792–3793`.

The check runs after `suggest_*`. In the same scratch study I resumed by name with a different boundary digest. TPE entered its adaptive sampling path and Optuna appended trial 30 as FAIL with sampled parameters. The stub sieve was called zero times. A normal named resume against the wrong eligible DB can therefore consult incompatible history and change the wrong study. No scored result crossed the guard in this check. Move screen compatibility checks before Optuna asks for a trial on an existing study. Verify that named mismatches preserve the existing study's rows, automatic selection skips them, and matching named resumes still add exactly one trial. The draft separately records that a named store with zero COMPLETE trials falls back to a fresh study before this guard. Its launch-2 requirement of one COMPLETE trial addresses that case. `window_optimizer_bayesian.py:583–657,789–846,872–887,974–976`, `window_optimizer_integration_final.py:3678–3683,1980–1990`, `s95b:RUNBOOK_SCREEN_TRIAL_1_DRAFT_20261204.md:324–345`.

### Q5 · Prefix output

The chosen settings name the output **bytes** by SHA-256. The caller can choose a different output basename, and `--settings` can select a different preparation file. The runtime independently checks the digest and count from its fixed settings. The tool's final hard link fails if the target exists. The real-path ancestor check catches normal checkouts and linked worktrees before sourcing data and again before writing. The alternate Git worktree configuration limitation is already recorded. Nothing in the draft's chosen output location requires that configuration. `scripts/make_discovery_prefix.py:60–67,97–128,149–195`, `utils/discovery_boundary.py:101–120,194–202`, `tests/test_discovery_boundary.py:918–947`, `s95b:RUNBOOK_SCREEN_TRIAL_1_DRAFT_20261204.md:144–163`.

Correct the request's source-growth note. I used an append-only synthetic publication with the same first 4,402 rows and the same settings. The tool returned the identical prefix and reported `source_matches_settings: false`. A changed prefix digest is the refusal condition. The canonical publication's historical-row contract is append-only. `scripts/make_discovery_prefix.py:67–76,85–109`, `docs/DAILY3_CONSUMER_CONTRACT_v1.md:437–451`.

### Q6 · First development launch

Scope the first launch to the bounded ingress smoke. Use the candidate code and settings in fresh arm trees, a verified prefix as the supplied dataset, isolated study and output paths, the pinned grader, and absent Step 0 context and warm-start inputs. The current draft's commit prerequisite predates the boundary change, and P05 builds only the screen plan. Update the launch record to identify the candidate and check its actual boundary admission before launch. That controlled input addresses Q2 for this launch. A fresh study avoids Q4. The owner decides whether to proceed with that scope. `s95b:RUNBOOK_SCREEN_TRIAL_1_DRAFT_20261204.md:73–82,224–265,276–310,318–345`, `configs/discovery_boundary.json:1–11`, `window_optimizer_integration_final.py:3750–3795`.

The listed gaps can stay tracked for this smoke within their documented limits. Keep the B25 checks before the first trial and record real miner ingress as an outcome of the smoke. Use TODO-SCREEN-2 for ledger integration and -3 for walk-forward admission. Record the base-PRNG voting convention for both modes, declared selection sessions, and spawn-pool coverage separately for -4, -6 and -7. Check the boundary record and same-study identity before subsequent named launches. Selfplay's separate readers and later walk-forward still need their own enforcement. The smoke can establish bounded execution and development screen scores. A comparative result needs predictions frozen before grading on eligible unseen draws, with distinct `k`, hits against `k/1000`, and the baseline on the same targets. `docs/TODO_CONSOLIDATED.md:98,164`, `docs/drafts/anchor_v1/DESIGN_CHEAP_SCREEN_20261123.md:369–378`, `utils/step1_screen.py:312–332,415–428`, `s95b:RUNBOOK_SCREEN_TRIAL_1_DRAFT_20261204.md:324–345,395–410,493–495`, `CLAUDE.md:43–65`.

### Q7 · Evidence and test limits

| Gate | What the check establishes |
|---|---|
| G-NO-ENV | Checks AST names, records environment access, and compares inherited-environment cases in a child. The child runs the production bytes and is bypassed during mutant execution, as READY records. `tests/test_discovery_boundary.py:581–635` |
| G-PLAN-ONE-READ | Forces the pathname swap at close, checks that the plan's digest and draws come from the first read, then checks worker refusal when the replacement already exists at hash time. The worker hash-to-load interval remains outside this check. `tests/test_discovery_boundary.py:981–1045` |
| G-STUDY-PRUNED | Tests the guard on untagged PRUNED and FAIL-with-intermediate cases and a fresh enqueued case. It calls the guard directly. The independent resume check above covers the ordering that this gate bypasses. `tests/test_discovery_boundary.py:1048–1090` |
| G-TOOL-REPO | Covers normal worktree paths, symlinks, and a kill at the substitute `chmod` before the real chmod runs. The mode observed is for that interruption point. The tool changes the temp inode to 0444 before linking. `tests/test_discovery_boundary.py:908–975`, `scripts/make_discovery_prefix.py:156–174` |
| G-NONSCREEN | The sabotaged callback, base and live plain captures, and source comparison establish the scoped count-path result. They stub the search and final save. The screen capture compares the rest of the record after checking and removing the added key. `tests/test_discovery_boundary.py:1125–1178`, `tests/test_step1_random_screen.py:851–923` |

I activated `~/venvs/torch` and ran `tests/test_discovery_boundary.py` on a scratch clone with synthetic fixtures. Its gate count was 22/24. G-TOOL and G-TOOL-REPO stopped at the outside-temp precondition because this sandbox supplies `/tmp/.git`. Their full independent results are **UNAVAILABLE**. The runner printed 56/56 mutants detected, including nine tool mutants that only hit the same fixture failure. T8 did reach the intended refusal assertion. Read Alpha's separate completed logs for 24/24 and 56/56, 16/16 and 15/15, and 23/23 and 64/64 respectively. I also ran the synthetic resolver, append-only preparation and named-resume checks described above and confirmed the final settings path is unignored. GPU execution, real-draw scoring and live assembly are **UNAVAILABLE**. `tests/test_discovery_boundary.py:843–849,1386–1418`, `.gitignore:185–187`, `/tmp/beta-s95a.XBYLbTnm/boundary.log:19–25,64–73,83–84`, `/tmp/beta-s95a.XBYLbTnm/read-only-probes.log:31–47`, `/tmp/s95e_lanes2/db.log:25,83–84`, `/tmp/s95e_lanes2/screen.log:198,215–216`, `/tmp/s95e_lanes2/rscreen.log:68,134–135`.

## Additional finding

**Finding 2 · NEW discrepancy in the first-trial draft.** The draft budgets five startup trials and 25 adaptive trials. The integrated Bayesian strategy explicitly passes `n_initial=3`. The wrapper forwards it to Optuna, and the synthetic sequential resume used this setting. Describe three startup trials and up to 27 adaptive trials for a 30-COMPLETE chain. This changes the interpretation of the development comparison. `s95b:RUNBOOK_SCREEN_TRIAL_1_DRAFT_20261204.md:62–67,462–464`, `window_optimizer_integration_final.py:3701–3709`, `window_optimizer.py:457–469`, `window_optimizer_bayesian.py:488–502`.
