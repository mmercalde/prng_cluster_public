# X-RANDOM-SCREEN R2 — Team Beta pre-commit review

2026-12-04 PST · Base `7cd41587594ef0586adabe2fd19c92fbced5694a` · Candidate `/mnt/scratch/s92/beta-r2`

Candidate `git status --porcelain` at inspection

```text
 M window_optimizer.py
 M window_optimizer_bayesian.py
 M window_optimizer_integration_final.py
?? docs/drafts/item6_v1/ATTACK_s90dx-attack_20261204.md
?? docs/drafts/item6_v1/ATTACK_s92x-attack_20261204.md
?? docs/drafts/item6_v1/READY_S90D_RANDOM_SCREEN_20261204.md
?? tests/test_step1_random_screen.py
?? utils/step1_sampler.py
```

The relay checkout was at the same base with the two R2 Alpha messages untracked. The patch and all eight file hashes matched the request at inspection and recheck. Code anchors refer to the candidate unless marked otherwise.

## Prior record

- **ALREADY RECORDED.** I searched the Beta rulings, proposals, chapter audits, TODO, exchange and sampler notes for study identity, resume failures, name collisions and config publication. The request carries forward R1’s three governing records and both objections. I checked the owner’s 06:50 instruction to fix the locked-study selection and the 06:53 limit to this final round. `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:3–8,159–171,259–269`, `docs/drafts/anchor_v1/DESIGN_CHEAP_SCREEN_20261123.md:199–215`, `docs/SAMPLER_BEARING_v1.md:355–368`, `docs/TODO_CONSOLIDATED.md:92–93`, `logs/e2e_session/OWNER_RULING_s90_landing_20261204.txt:15–22`.
- **NEW.** The same-second fallback, the named-resume preflight’s effect on pass 4, and the failure during the second config write.
- **CHANGES A RULING.** None. The ser8 archives, private remote, rigs and live stores were outside the search.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 | OBJECTION | THEORETICAL — The remaining case requires two invocations sharing a study directory to select the same timestamped name within one second. |
| Q2 | NO OBJECTION | — |
| Q3 | SUGGESTION | — |

## Q1 · Study identity

The ordinary R1 resume failure is closed for R2 studies. Random records its identity before enqueue or optimization. Both selectors refuse a named tagged study and skip a tagged automatic candidate. The request already records that pre-R2 development studies lack the tag. `window_optimizer_bayesian.py:763–780,848–883,941–943`, `utils/step1_sampler.py:188–233,319–343`.

The parallel automatic fallback can still hand a tagged study to TPE. I ran the route’s selection block with scratch SQLite and a fixed clock matching a tagged study’s creation second. It logged that it skipped the study, then assigned the same name as fresh. The store’s presence bypassed creation, and the subsequent load constructed TPE. The worker path would then optimize that study. The probe stopped at loading. This requires a shared store and same-second overlap, outside the isolated comparison setup recorded in R1. Exclude existing store names when allocating the fallback. A mixed study compromises attribution of held-out pool hits to the sampler. The effect on hit rate is unmeasured. `window_optimizer_integration_final.py:3116–3123,3164,3202–3251`, `tests/test_step1_random_screen.py:1265–1296`, `docs/exchange/from_beta/X-RANDOM-SCREEN_R1_BETA_REVIEW.md:62–66`.

## Q2 · Config provenance

R1 Q3 is closed for the completed JSON writes. Both provisional branches write `in_progress` with the study record. Hop 2 validates and includes the record at either output path. At the standard path, the final write already carries `complete`. With an alternate output, the provisional standard file advances to `complete` after the final write and an exact record check. The gate exercises both paths, a failure before the final write, and a missing or wrong record. Finding 1 concerns the subsequent write itself. `window_optimizer_bayesian.py:189–228,311–318,352–375,924–957`, `window_optimizer_integration_final.py:3835–3852`, `window_optimizer.py:1213–1218,1344–1356`, `utils/step1_sampler.py:165–178,251–256`, `tests/test_step1_random_screen.py:1672–1737`.

## Q3 · Default behavior

The single-process comparison matched seeded fresh, named and automatic cases on trials, attributes and file snapshots with timestamps masked. The unseeded entry point matched trial counts, attributes and file shape. The parallel fixture matched readable legacy selection and creation of a missing named study. Automatic parallel selection now skips unreadable stores by design. The named preflight reaches a different outcome than the isolated selector test describes. Exercise it through `optimize_window` when claiming full-route parity. `tests/test_step1_random_screen.py:1277–1296,1338–1365,1907–1930`, `utils/step1_sampler.py:319–343`.

## Findings

1. **NEW · LIVE — The second standard-path write can destroy a completed config.** With the default `--output`, hop 2 has already written a complete config with the matching sampler record and agent metadata. The new call then opens that same file in truncate mode. I injected a partial write and `OSError` at that second dump. The previously valid file became unreadable JSON. Publish the complete standard-path config once. For an alternate output, use atomic replacement when marking the provisional file complete. `window_optimizer.py:1220–1237,1344–1356,1746–1750`, `window_optimizer_bayesian.py:361–375`.
2. **NEW · Evidence limit — Named unreadable stores can fail in the earlier preflight.** The actual `optimize_window` entry point raised SQLite’s lock error for a named locked store on both routes, with zero calls to the new selector. A zero-byte named store grew to 114,688 bytes before `KeyError`. The same mutation reproduced on `f66b534`. Both cases stop before trial dispatch. The new selector’s read-only guarantee and diagnostic are therefore proven for its own block. The named single-process fallback described in the request is behavior of the inner study loop. `window_optimizer_integration_final.py:1646–1669,1805–1816,2834–2835,2874–2875,3192–3199`, `window_optimizer_bayesian.py:803–811`, `tests/test_step1_random_screen.py:1265–1296,1438–1445`.

## Verification

With `~/venvs/torch` active, I ran `tests/test_step1_random_screen.py` in a temporary checkout of the hashed candidate code. **20/20 gates passed, 60/60 mutants were detected, and the completion sentinel passed** (`/tmp/tfm-beta-random-r2.ikilaf/random-screen.log`). I ran the three scratch probes described above and the base comparison for the zero-byte named store. I read Alpha’s seven proof return codes and the landing hashes. Real partition workers, fleet execution and held-out pool hit rate were **UNAVAILABLE** in this review. This is Beta’s final position for the owner’s decision.
