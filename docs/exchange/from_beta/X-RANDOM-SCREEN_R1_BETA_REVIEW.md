# X-RANDOM-SCREEN R1 — Team Beta pre-commit review

2026-12-04 PST · Base `f66b5347b6f5dd9fe45c1a1e1db8619842265615` · Candidate `/mnt/scratch/s91/beta-s90d`

Candidate `git status --porcelain` at inspection:

```text
 M window_optimizer.py
 M window_optimizer_bayesian.py
 M window_optimizer_integration_final.py
?? docs/drafts/item6_v1/ATTACK_s90dx-attack_20261204.md
?? docs/drafts/item6_v1/READY_S90D_RANDOM_SCREEN_20261204.md
?? tests/test_step1_random_screen.py
?? utils/step1_sampler.py
```

The relay checkout was at the same base with only the Alpha request untracked. The patch SHA-256 and all seven file SHA-256 values matched the request at inspection. I rechecked the candidate status and file hashes before writing. Code anchors below refer to the candidate.

## Prior record

I checked the seven searches listed in the READY note. I separately searched `docs/` for sampler identity on resume, incremental outputs, the Step 1 search record and trial-history collisions, including the Beta rulings, proposals, audits, backlog, TODO and exchange. I checked the December 4 ruling in the local owner log. I used the request’s transcription of the December 3 21:12 decision. The ser8 archives, private remote, rigs and live study or ledger files were outside the search. `docs/drafts/item6_v1/READY_S90D_RANDOM_SCREEN_20261204.md:9–45`, `logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt:3–13`.

**Finding 1 · ALREADY RECORDED.** The request and its referenced prior-record table omit the owner-accepted Step 1 search-record design. It binds sampler and search budget to the search identity and designates `step1_trial_history` as telemetry. R2 Q3 also points to that rule. The cheap-screen design expressly anticipates named study resume, and the sampler bearing already describes the exact hazard of a TPE invocation resuming a random study. That hazard is now reproducible through the code this patch connects. Carry all three records into the next request. `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:3–8,159–171,259–269`, `docs/exchange/from_beta/X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md:45,66`, `docs/drafts/anchor_v1/DESIGN_CHEAP_SCREEN_20261123.md:199–215`, `docs/SAMPLER_BEARING_v1.md:355–368`.

**ALREADY RECORDED.** Operator-selected random alongside TPE, the legacy `--strategy random` refusal, the screen’s current WATCHER limits and the limits of sampler comparison evidence. The chapter and backlog also track verification of sampler class, module and Optuna version. The owner agreed to discovery reads bounded to `[0, 4402)`. `docs/TODO_CONSOLIDATED.md:85,303,306`, `docs/CHAPTER_1_WINDOW_OPTIMIZER.md:999–1015`, `docs/BACKLOG.md:179–191`, `logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt:7–13`.

**NEW.** The two CLI options and their wiring, the object check and the returned-record check, and the measurements in Q1 and Q3 on the exact candidate. **CHANGES A RULING.** None.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 | OBJECTION | LIVE — A normal TPE resume can append trials to a random screen study and report the combined study as Bayesian. |
| Q2 | NO OBJECTION | — |
| Q3 | OBJECTION | LIVE — The study writes a config marked complete without sampler provenance before the final check, and an alternate `--output` leaves that file in place. |
| Q4 | NO OBJECTION | — |
| Q5 | SUGGESTION | — |
| Q6 | SUGGESTION | — |

## Q1 · Default TPE and existing studies

**Fresh TPE passes on VM101.** The default path constructs `TPESampler` with `seed=None` and records that value. On Optuna 4.4.0 the unseeded RNG satisfies the new check. `G-LABEL` exercises that exact seed contract, and my scratch probe exercised the unseeded entrypoint in the real study body. The two hop calls omit the new kwargs with the flag absent. `window_optimizer.py:457–469,1144–1146,2334–2338`, `window_optimizer_bayesian.py:438–455,492–495`, `utils/step1_sampler.py:105–123,139–162`, `tests/test_step1_random_screen.py:207–212`.

**Resume can mix the two arms.** The random refusal applies when the current request selects random. The default resume path opens named or automatically selected databases in the same `window_opt_*` storage, and installs the current sampler. The pre-study check sees only that current sampler and record. The anchor and screen checks before the sieve accept the same domain, objective and screen settings under both samplers. `utils/step1_sampler.py:70–83`, `window_optimizer_bayesian.py:492–495,722–770,813–820,950–965`, `window_optimizer_integration_final.py:1973–1990,3657–3659`, `utils/step1_screen.py:185–186,491–509`.

I made two fresh scratch studies with `screen_hits`, a synthetic draw fixture and a stub sieve. Each completed trials 0–2 under `RandomSampler(seed=11)`. Using the real `BayesianOptimization` default entrypoint, unchanged settings, the actual `Step1ChunkState.before_trial` guards and a budget of five, both the named and automatic resume appended trials 3–4 to the original study under unseeded `TPESampler`. Both returned `optuna_bayesian`. This makes it possible to attribute a later pool hit rate to the wrong sampler. It gives no estimate of the direction or size of a hit-rate difference. Persist sampler identity on a fresh random study before its first trial. Have default resume refuse a named random study and skip it during automatic selection. Keep legitimate legacy TPE resume and prove all three cases on a fixture. `window_optimizer_bayesian.py:725–770,813–835,950–965`, `window_optimizer_integration_final.py:1973–1990`.

## Q2 · Refusal order

The CLI applies the Brief II and screen configuration guards before sampler admission. The child requires the permitted route, single trial process and no checkpoint resume, loads the screen config, resolves the anchor domain and builds the screen plan before the swap and search. `G-OW-RANDOM` also reached the actual plan and refused a duplicate date/session pair and an overlapping confirmation block with zero calls to the search stub. Window/session choice and effective anchor checks still run inside each Optuna trial before the sieve. A direct named resume can inspect storage in existing preflight code, and that inspection does not create a study or run an objective. `window_optimizer.py:2095–2144`, `window_optimizer_integration_final.py:1654–1675,2847–2909,3724–3775,3798–3812`, `window_optimizer_bayesian.py:535–564,606–607`, `tests/test_step1_random_screen.py:873–916`.

## Q3 · Saved sampler provenance

The successful `window_optimization_results.json` write is guarded against missing or mismatched sampler label and seed. Hop 2 copies the validated record into the final config. I reproduced a separate write in both scratch runs. Immediately after the random study returned, the actual `optimal_window_config.json` said `status: complete` and contained neither `sampler` nor `step1_sampler`, even though the study return named `RandomSampler` and seed `11`. The callback writes the standard filename after each trial, the study marks it complete, and only then does hop 3 check the returned record. With the default path, a stop or failure before the hop-2 write can leave the earlier file. With `--output` pointing elsewhere, a successful final write still leaves the earlier file at the standard path. `window_optimizer_bayesian.py:173–223,306–311,345–360,877–906,950–965`, `window_optimizer_integration_final.py:3820–3835`, `utils/step1_sampler.py:165–178`, `window_optimizer.py:1111,1213–1218,1344–1345,1740–1741,2302`.

Give the random study’s provisional output the verified sampler record and reserve `complete` for the validated final config. Exercise the actual writes with a failure after the study and with an alternate output path. This is distinct from attack #13’s missing search-chunk event. The record guard also verifies the known class and seed while leaving `sampler_module` and `optuna_version` unchecked for the neutral core’s caller-supplied record. Both current wrappers derive those fields directly, so that part of the chapter’s open provenance item remains a status. `window_optimizer_bayesian.py:446–455,992–999,1033–1043`, `utils/step1_sampler.py:133–162`, `docs/CHAPTER_1_WINDOW_OPTIMIZER.md:1005–1011`, `docs/drafts/item6_v1/ATTACK_s90dx-attack_20261204.md:174–180`.

## Q4 · R2 Q3 sampler connection

The opt-in CLI now routes to the existing `OptunaRandomSearch` with the screen scorer and resolved domain. The fixture demonstrates both arms over the same declared space and confirms that the random seed reaches the study. The legacy strategy refusal still applies. That closes the CLI wiring part of R2 Q3. The Q1 and Q3 provenance objections apply before landing. R2’s real-history boundary still requires a verified `[0, 4402)` input and corresponding lineage. The screen reads the supplied dataset before applying its selection bounds. `window_optimizer.py:562–610,1910–1925,2334–2338`, `window_optimizer_integration_final.py:3724–3775,3798–3812`, `tests/test_step1_random_screen.py:269–314,873–891`, `utils/step1_screen.py:426–469`, `logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt:7–13`.

## Q5 · Deferrals and comparison inputs

- **#12 can wait with isolated runs.** Use a fresh checkout/output root and its own database for each arm. Bind each study identity and its final results JSON to that arm’s canonical NPZ and verify that the generation has no parent. Same-start trials collide in shared history, the multiprocess warm-start reader ranks that history without a sampler or objective filter, and the finalizer merges a prior generation under a reused output root. Selecting the right study and JSON after the run leaves those shared-state effects in place. Record the history limitation in the TODO. `window_optimizer_bayesian.py:16–23,316–338,722–723`, `window_optimizer_integration_final.py:2952–2969,3777–3784,4007–4031`, `database_system.py:45–54,123–149,489–499,529–542`, `utils/run_finalizer.py:1622–1642`.
- **#13’s missing chunk event can wait.** A random request cannot use a search ID, so there is no search chunk to mark uncredited. Q3’s file publication precedes the check and still needs correction. `utils/step1_sampler.py:79–83`, `window_optimizer_integration_final.py:2007–2035,3813–3835`.
- **Keep the explicit pin optional.** A complete warm start enqueues trial 0 and consumes part of the budget. For a fresh sampler comparison leave the pin absent in both arms, or declare the same pin and budget in both and report how many trials came from each sampler. Freeze the arms, then measure pool hits on the same unseen walk-forward draws at the declared distinct `k`, against the comparator and `k/1000`. `window_optimizer_integration_final.py:3777–3793`, `window_optimizer_bayesian.py:837–860,873–898`, `docs/exchange/from_beta/X-SELFPLAY-DESIGN_R2_BETA_REVIEW.md:43–46`, `CLAUDE.md:43–73`.

## Q6 · Default-path evidence

The gates establish fresh-run parity within their fixtures. `G-DEFAULT-OBJ` compares trial choices, user-attribute keys, best score and sampler records under seeded TPE. `G-DEFAULT-CLI` compares six refusal cases and one valid argv through the execution-set stub. `G-DEFAULT-OW` compares all three changed production files against the base, stubbing the search and capturing the save. That addresses attack #10’s missing integration-file comparison. These gates leave out the persisted-study transition in Q1 and the actual output writes in Q3. Use those two regressions alongside the existing parity proof. `tests/test_step1_random_screen.py:524–553,602–718,796–855,919–977`, `docs/drafts/item6_v1/ATTACK_s90dx-attack_20261204.md:141–148`.

## Verification record

With `~/venvs/torch` activated, I ran the submitted suite against the hashed candidate code in a temporary source-only checkout. **15/15 gates passed, 26/26 mutants were detected, and the completion sentinel passed.** I ran the two independent scratch Optuna cases in Q1 and Q3 with the real study body and pre-sieve study guards, using synthetic draws and a stub sieve. I checked the supplied s90p manifest and all 27 listed file hashes. The A/B regression results are Alpha’s recorded runs. GPU and live launch behaviour, real-draw walk-forward and held-out hit rate are **UNAVAILABLE** in this review. Michael decides landing and run acceptance.
