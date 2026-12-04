# X-DISCOVERY-BOUNDARY R3 · Team Beta pre-commit review

## Prior record

**Searches.** Checked Alpha’s R3 search list and searched `docs/`, including Beta rulings, proposals, chapter audits, the consolidated TODO, sync records and earlier exchanges, for the discovery cutoff, full-history reads, entry admission, P0.5 provisioning, study ownership and resume, and mutant credit. Read the relevant owner ruling, learning-loop section, previous reviews, candidate fix-pass notes and first-trial runbook sections.

**Finding 1 · ALREADY RECORDED · P0.5 provisioning.** The request omits the governing run-start provisioning contract from its prior record. The item 7 plan itself lists it. The contract ties node verification to the frozen dataset identity and requires a failed verification to stop before dispatch. This governs the interpretation of the local prefix path and the limits of the new CPU check in Q4. The first-trial readiness record already identifies how the local node is selected for verification. `docs/RUNTIME_DATASET_PROVISIONING_CONTRACT.md:45–79`, `docs/drafts/item7_v1/PLAN_ITEM7_v3_20261201.md:39–40`, `docs/drafts/item6_v1/CHECK_SCREEN_TRIAL_READINESS_20261204.md:175–182`.

**ALREADY RECORDED.** The owner set the discovery limit to `[0, 4402)`. The prior Beta review requires a trusted preparation step and no discovery read path to full history. The item 7 reservation and Step 1 study-ownership records cited by Alpha apply. The first-trial runbook now records three TPE startup trials. Its P05 still checks the screen plan, and the pre-launch admission check remains a recorded R1 action. `logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt:8–12,47`, `docs/TODO_CONSOLIDATED.md:100,168`, `docs/exchange/from_beta/X-SELFPLAY-DESIGN_R1_BETA_REVIEW.md:56`, `docs/drafts/item7_v1/PLAN_ITEM7_v3_20261201.md:186–220`, `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:248–257`, `docs/exchange/from_beta/X-DISCOVERY-BOUNDARY_R1_BETA_REVIEW.md:59,79–83`, `docs/drafts/item6_v1/RUNBOOK_SCREEN_TRIAL_1_20261204.md:91,250–267,474`.

**NEW.** The measured raw reads on refusal, the pre-ask resume results, and the mutation evidence in Finding 2. **CHANGES A RULING.** None.

**Not searched.** Ser8 archives, private branches or remotes, past chats, other hosts, live ledgers and real draw history. Outside the exchange checkout I used the named candidate, Alpha’s proof logs and a synthetic scratch clone.

## Review record

2026-12-04 PST. Candidate `/mnt/scratch/tfm_worktrees/s95a` at base `549b73a26fd565a8d9551091f399cb1dfb116ca2`. Main at `166d911ba7cd37063644e2f2ac3dc676781c45ff`. All nine R3 hashes matched on intake and recheck. Candidate code and test anchors refer to `s95a`.

Candidate `git status --porcelain` at intake

```text
 M .gitignore
 M tests/test_step1_random_screen.py
 M utils/step1_screen.py
 M window_optimizer.py
 M window_optimizer_bayesian.py
 M window_optimizer_integration_final.py
?? configs/discovery_boundary.json
?? docs/drafts/item6_v1/ATTACK_s95x_DISCOVERY_BOUNDARY_20261204.md
?? docs/drafts/item6_v1/READY_S95A_DISCOVERY_BOUNDARY_20261204.md
?? scripts/check_discovery_admission.py
?? scripts/make_discovery_prefix.py
?? tests/attack_s95x/
?? tests/test_discovery_boundary.py
?? utils/discovery_boundary.py
```

Main `git status --porcelain` at intake

```text
?? docs/exchange/to_beta/X-DISCOVERY-BOUNDARY_R3_ALPHA_REVIEW_REQUEST_screen_boundary_fixes.md
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 | OBJECTION | LIVE — A screen CLI given the explicit published version as its dataset reads every reserved row’s bytes before it refuses. |
| Q2 | NO OBJECTION | — |
| Q3 | NO OBJECTION | — |
| Q4 | NO OBJECTION | — |
| Q5 | SUGGESTION | — |

## Reasoning

### Q1 · Reads before refusal

The new guard closes the early JSON decode on the tested stable paths. The publication alias and pointer are refused before any open. An explicit published version, which is an ordinary supported dataset argument, takes the binary read loop to EOF before the digest comparison. In the instrumented CLI I measured all 350,340 bytes of a 6,000-row synthetic version and all 257,084 bytes of a 4,403-row file read before exit 2. Both cases had zero dataset decodes and zero calls to P0.5 or the search entry. The alias and pointer each had zero opens. The distinction matters because the recorded boundary applies to discovery reads, and the explicit version needs neither a race nor a special launcher. The refusal message’s claim about when rows are read is stronger than the implementation. `utils/discovery_boundary.py:203–234`, `window_optimizer.py:2239–2251,2305–2315`, `miner/dataset_authority.py:493–496,532–548`, `/tmp/beta-discovery-r3.C5uX3e/probe.log:1–4`.

A refused run in this check produced no pool from which to infer a hit rate. For closure, supply the verified derivative from trusted preparation and require zero discovery-side data reads of a full publication and a renamed over-limit copy, with the valid prefix as a positive control. Instrument byte reads as well as decoding. The present gate records opens and JSON calls and explicitly expects one binary open for each over-limit case. A comparative prediction claim still needs pools frozen before scoring on eligible unseen draws against `k/1000`. `tests/test_discovery_boundary.py:1251–1277,1336–1369`, `docs/exchange/from_beta/X-SELFPLAY-DESIGN_R1_BETA_REVIEW.md:56`, `CLAUDE.md:43–65`.

### Q2 · Named study resume

The change closes the R1 sampling and trial-append objection on the serial screen path. The boundary tag reaches the inner search. A tagged mismatch is refused from the loaded study’s attributes before study creation, warm start or `study.optimize`. An untagged store is scanned for completed or pruned trials or intermediate values. The existing integration budget preflight also loads a named store and scans its trial states before the new compatibility check. These are reads of study history for compatibility or budget, so the guarantee concerns TPE sampling and trial appends. `window_optimizer_integration_final.py:1652–1675,2874–2875,3786–3794`, `window_optimizer.py:503–512`, `utils/step1_screen.py:497–513`, `window_optimizer_bayesian.py:795–831,841–869,908–915,976–1003`.

My `G-RESUME-SCREEN` run used real Optuna with a stub sieve. Both named mismatch cases preserved the compared trial rows and called neither the objective nor the sieve. Automatic selection skipped both stores. The 30-launch matching chain added exactly one COMPLETE trial per resume with the requested total set to the previous COMPLETE count plus one. A matching named store with zero COMPLETE trials still takes the documented fresh-study fallback. `tests/test_discovery_boundary.py:1404–1433,1449–1488`, `window_optimizer_bayesian.py:841–871,976–978`, `docs/drafts/item6_v1/RUNBOOK_SCREEN_TRIAL_1_20261204.md:305–307,346–352`, `/tmp/beta-discovery-r3.C5uX3e/G-RESUME-SCREEN.log:28`.

### Q3 · Count objective

Both CLI guards require a screen objective. The strategy in a fresh count invocation receives no screen tag, so forwarding and both new study-loop blocks are skipped. I ran `G-NONSCREEN`. It passed the guarded source comparison, the plain CLI capture with a sabotaged admission callback and missing settings, and the base-to-candidate capture comparison. Those fixtures stop before real sieve execution. `window_optimizer.py:503–512,2239–2251,2324–2331`, `window_optimizer_bayesian.py:814–831,861–869`, `window_optimizer_integration_final.py:3701–3721,3786–3794`, `tests/test_discovery_boundary.py:1157–1222,1378–1401`, `/tmp/beta-discovery-r3.C5uX3e/G-NONSCREEN.log:1`.

### Q4 · First development launch

For the specified stable, verified prefix, fresh arm trees and study, and absent Step 0 context, none of a–e is LIVE. The runbook invokes the guarded CLI. I passed a synthetic prefix through the real P0.5 gate with local digest verification and stopped at the search entry. In a separate probe I substituted an over-limit file at the P0.5 call. P0.5 decoded it before the later identity check refused it, confirming the disclosed ordering in b. The launch as specified relies on the prepared prefix remaining stable. The worker also has distinct hash and load calls. `docs/drafts/item6_v1/RUNBOOK_SCREEN_TRIAL_1_20261204.md:218–248,276–294`, `window_optimizer.py:2239–2251,2305–2332`, `miner/dataset_authority.py:194–208,572–581,1274–1278,1303–1321`, `miner/range_miner_worker.py:1005–1042`, `/tmp/beta-discovery-r3.C5uX3e/probe.log:5–6`.

Alpha’s final-byte logs report four successful suites. I read those logs and the `W-NO-WEAKENING` assertion. It compares the changed producer and ignore file to HEAD and checks four runtime-residue patterns. The reported dirty-candidate failure is consistent with that assertion. I did not rerun the wider matrix. Real-prefix P0.5, worker ingress and GPU scoring remain **UNAVAILABLE** in this review. The bounded smoke can measure ingress, and walk-forward remains the promotion gate. `tests/test_gate12_cleantree_admission.py:938–958`, `/tmp/s95f_proof2/results.txt:1–5`, `docs/drafts/item6_v1/READY_S95A_DISCOVERY_BOUNDARY_20261204.md:395–429`, `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:10–26`.

### Q5 · Additional delta

Finding 2 concerns the reliability of the mutation evidence. The new CPU check passed `G-ADMIT-CHECK`, and the real-bounds synthetic check returned `ADMITTED`. It uses the same byte-admission helper as the CLI, so Q1 applies to it as well. The known runbook action is to record this check from each arm tree with the launch inputs. Its stated scope covers the dataset admission and screen plan, with P0.5 and worker ingress covered separately. `scripts/check_discovery_admission.py:25–26,39–66,69–85`, `tests/test_discovery_boundary.py:1545–1603`, `docs/drafts/item6_v1/RUNBOOK_SCREEN_TRIAL_1_20261204.md:250–267`, `/tmp/beta-discovery-r3.C5uX3e/G-ADMIT-CHECK.log:1`, `/tmp/beta-discovery-r3.C5uX3e/probe.log:7`.

## Additional finding

**Finding 2 · NEW instance of false mutant credit.** The runner accepts any failure from the credited gate once a mutant applies. I applied Q2c, the alias-refusal mutant, and reproduced the same `TOOL-outside` fixture failure as the unmutated gate before the alias case ran. The runner’s predicate would credit that result as a detection. Alpha’s Q2c log did reach `ENTRY-alias`. Its Q4b, Q4c and Q4f lines instead show `UNEXPECTED` against named expected assertions. Credit a matching assertion or explicitly verified failure mechanism, and record environment failures as unavailable. `tests/test_discovery_boundary.py:875–881,1352–1361,1803–1804,1873–1893`, `/tmp/beta-discovery-r3.C5uX3e/G-ENTRY-ADMIT.log:1`, `/tmp/beta-discovery-r3.C5uX3e/Q2c.log:1–2`, `/tmp/s95f_proof2/logs/tests_test_discovery_boundary.log:100–109`.

## Evidence run

I activated `~/venvs/torch` and ran CPU fixtures against a scratch copy of the candidate. `G-RESUME-SCREEN`, `G-NONSCREEN` and `G-ADMIT-CHECK` passed. Full independent `G-ENTRY-ADMIT` and `G-TOOL-GROWTH` are **UNAVAILABLE** because the sandbox’s `/tmp/.git` trips the outside-worktree fixture precondition. The independent byte-read and local P0.5 probes covered the entry cases described above. I read Alpha’s separate 28/28 discovery gates and 74/74 reported mutations, 16/16 and 15/15 for screen, 23/23 and 64/64 for random screen, and grading-link pass. `tests/test_discovery_boundary.py:875–881,1901–1933`, `/tmp/beta-discovery-r3.C5uX3e/G-TOOL-GROWTH.log:1`, `/tmp/beta-discovery-r3.C5uX3e/probe.log:1–7`, `/tmp/s95f_proof2/logs/tests_test_discovery_boundary.log:53–56,132–133`, `/tmp/s95f_proof2/logs/tests_test_step1_screen.log:198,215–216`, `/tmp/s95f_proof2/logs/tests_test_step1_random_screen.log:68,134–135`, `/tmp/s95f_proof2/logs/tests_test_grading_link.log:178`.
