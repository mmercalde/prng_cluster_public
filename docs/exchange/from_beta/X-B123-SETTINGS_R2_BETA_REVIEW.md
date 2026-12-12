# X-B123-SETTINGS R2 — Team Beta review

2026-12-12 PST · Before commit. Declared base read: `336063b536350fc85ad6420a7847d29f1d0e44b8`. Applied candidate read in `/home/michael/tfm_worktrees/b123-20261211` at `c832b4fc0689bf0919f3a684183a47f3152c6087`. Main was clean at `74e3c8d86e0d2ccbae0abc6184c01137896b86c3`. The six staged files and `package_s285a.diff` matched Alpha's SHA-256 values on both reads. The six paths had no committed changes from the declared base through current main.

`git status --porcelain` in the candidate checkout at review time

```text
 M agents/contexts/window_optimizer_context.py
 M docs/exchange/GEMINI_LEDGER.md
 M tests/test_step1_random_screen.py
 M window_optimizer.py
 M window_optimizer_bayesian.py
 M window_optimizer_integration_final.py
?? docs/drafts/step1_b123_20261210/
?? docs/exchange/to_beta/X-B123-SETTINGS_R2_ALPHA_REPLY_step1_published_trial_settings.md
?? docs/exchange/to_gemini/X-B123-SETTINGS_R2_ALPHA_REPLY_step1_published_trial_settings.md
?? tests/attack_s292a/
?? tests/test_step1_b123_published_trial_config.py
```

## Prior record

I checked Alpha's search record and the R1 exchange hashes against the ledger. I searched the Beta rulings, proposals, chapter audits, consolidated to-do list, exchange, B123 build and attack reports, and local owner rulings for B123, checkpoint ownership and ordinals, lost flushes, skip-bound defaults, study hashes and fresh-copy proof. Rig hosts, remote repositories, live ledgers and run clones were outside my searches.

| Item | Label | Record |
|---|---|---|
| Report last-published contributors, keep latest trial separate, and report unavailable settings on missing or damaged evidence | ALREADY RECORDED | `docs/TODO_CONSOLIDATED.md:345`, `logs/e2e_session/OWNER_RULING_open_questions_20261209.txt:16`, `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:18`, `:30`, `:275–276`, `:289–290`, `:625–631` |
| Serial checkpoint resume and the recovered ordinal floor, effective thresholds, and file provenance | ALREADY RECORDED | `docs/CLAUDE_CODE_INSTRUCTIONS_S172_D6_2_BOUNDED_REPAIR.md:62`, `:72`, `:84`, `:128`, `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:255–264`, `docs/SESSION_CHANGELOG_20260731_S178.md:50–59`, `CLAUDE.md:158` |
| Full fresh-copy proof for these four Step 1 paths | ALREADY RECORDED | Owner ruling of December 11 at 22:05, omitted from the request. See Finding 1. |
| L-B silent attribution after a lost flush, without a checkpoint ID override | ALREADY RECORDED | Alpha's R2 reply and staged `docs/drafts/step1_b123_20261210/ATTACK_s292a.md:45–95` |
| Validation after a skip bound defaults, and the unrecorded inputs to the study snapshot and retry | NEW | Q3 and Finding 2 below. R1 Finding 2 already records the requirement to trace all inputs used to establish a unique match. |

No item changes a ruling. The December 12 07:56 ruling allows one unchanged Codex retry and makes a completed reply B123's R2. The earlier relay outcome stays in the ledger as recorded. (`logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:788–792`, `:813–821`, `docs/exchange/LEDGER.md:144`.)

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 | NO OBJECTION | — |
| Q2 | NO OBJECTION | — |
| Q3 | OBJECTION | LIVE — a normal hand-written config with `skip_min: 51` as its only skip bound passes validation and sends the inverted range `[51, 50]` to the sieve call. |
| Q4 | OBJECTION | THEORETICAL — the recorded L-B reproduction silently attributes the wrong settings after an injected checkpoint rollback and loss of the actual trial's record, and the review found no operational instance of those conditions together. |

## Reasoning

**Q1.** I agree with restricting checkpoint lookup to the run ID and row ordinal when those keys identify a single intact record. The matcher checks the seal and the record's internal fields before trusting its claimed identity. For the named record, the window, seed range, counts and timing can disqualify it. A second hit, a doubt, or an unreadable study prevents attribution. A trial with no run record supplies no identity, which is the remaining limitation in Q4. (`window_optimizer_bayesian.py:669–700`, `:761–809`, `:1029–1066`.)

**Q2.** A missing settings file, a missing digest, or a file that fails verification leaves the settings unavailable. A reader retries only when the verified settings file explicitly gives the checkpoint ID. The surviving rows and their generation fields can still be reported. Alpha's inventory reports **28 of 28 published-trial entries across 27 VM101 roots** as unavailable. That figure counts entries and comes from Alpha's inventory. I verified the reader behavior with fixtures. (`window_optimizer_bayesian.py:961–989`, `:1130–1164`, `tests/test_step1_b123_published_trial_config.py:612`, `:1080`, R2 request lines 99–108.)

**Q3.** The new validator compares the bounds only when the JSON contains both keys. `run_with_config` later inserts `50` for a missing maximum. I used the package's stubbed coordinator and sieve fixture. With only `skip_min: 51`, the coordinator was constructed and the sieve call received `51, 50`. Controls received `50, 50` with just the lower bound and `0, 12` with just the upper bound. The legacy route forwards these fields in its coordinator arguments. Resolve the pair using the existing defaults, validate it before coordinator construction, and use that same pair for dispatch. Cover the omitted-maximum case and the equality boundary. The existing reversed-range fixture supplies both keys. (`window_optimizer.py:1513–1534`, `:1752–1758`, `:1779–1781`, `:1839–1873`, `window_optimizer_integration_final.py:2452–2489`, `coordinator.py:2327–2332`, `tests/test_step1_b123_published_trial_config.py:1221–1247`, `:2363–2402`.)

**Q4.** Alpha would carry L-B as a stated limit. My position is a theoretical objection with no commit hold. The recorded reproduction reaches silent wrong attribution without setting a checkpoint ID override. Losing a flush allows a serial resume to reuse the row ordinal under the same ID. A prior intact record wins when it fits the same row metadata and the actual trial's record is absent. The report's control with both records present yields `unavailable`. I read that reproduction and traced the matching and ordinal paths. L5, L6, L13 and L17 concern the stated consistency or seal limitations. L-D replays a well-formed edit to a legacy threshold record. L14 accepts identical bytes, L15 concerns comparison tolerances, and L16 treats a missing seed-range attribute as unknown. I have no separate objection on those cases. Any acceptance of L-B is Michael's decision. (`docs/drafts/step1_b123_20261210/ATTACK_s292a.md:45–95` in staging, `window_optimizer_integration_final.py:1087–1115`, `:2770–2789`, `window_optimizer_bayesian.py:719–749`, `:789–823`, `:895–909`, `:965–989`, `:1053–1066`, `window_optimizer.py:1543–1564`.)

## Findings outside the numbered questions

1. **Prior record omission — full fresh-copy proof.** The December 11 22:05 owner ruling names all four Step 1 paths changed by this package. It requires the lead's full proof in two clean copies of main, with and without the package. The staged suite and attack results are scoped evidence. A completed full comparison for this package is **UNAVAILABLE** in the submitted evidence and remains due before landing. (`logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:744–765`, `CLAUDE.md:334–341`, R2 request lines 110–125.)
2. **Study input provenance remains incomplete.** The writer now persists the selected study digest and its lookup digest map, which closes part of R1 Finding 2. The snapshot copies the database plus any journal or WAL, then hashes only the base file. A scratch SQLite database returned values 1 and 2 on successive snapshots with identical reported SHA-256 after a committed WAL-only update. The digest therefore identifies the base file while other bytes can determine the result. Separately, the reader's successful retry clears the digest of the settings file that authorized it and records the selected study digest without the other study digests used to establish uniqueness. That behavior is explicit in the retry test. Record those input digests, including any copied SQLite sidecars, to close the provenance gap. Actual B123 studies using this WAL condition were **UNAVAILABLE** as independent evidence. (`CLAUDE.md:158`, `window_optimizer_bayesian.py:826–860`, `:910–917`, `:1029–1038`, `:1130–1163`, `tests/test_step1_b123_published_trial_config.py:1045–1064`, `:1420–1457`.)

## Verification and impact

Executed in a throwaway copy with the Torch environment and GPU visibility disabled. The focused selection from the existing B123 suite finished with **51 passed, 5 expected L-B failures, 414 deselected**. Four focused checks passed, covering the inverted pair, both valid controls, and the SQLite snapshot digest. I read the staged attack report and the prior inventory. I stopped the full suite in favor of the focused selection. Independent package-wide and random-screen results, mutant runs, the VM101 inventory, and fleet behavior were **UNAVAILABLE**.

Q3 can send an empty skip interval to a sieve that honors the configured bounds, which could change survivor counts or leave a run without a pool. The stub stops at dispatch, so actual survivor and hit-rate effects are unmeasured. The attribution and provenance findings concern the settings record. Their effect on hit rate is unmeasured. Any comparison between valid replay configurations should hold information cutoffs fixed and score pools on draws the sieve never saw against `k/1000`. (`window_optimizer.py:1862–1873`, `window_optimizer_bayesian.py:1151–1164`, `CLAUDE.md:43–67`.)
